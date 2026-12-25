from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from docflow_kz.agent.graph import run_document_pipeline  # noqa: E402
from docflow_kz.agent.reconcile import run_reconciliation_pipeline  # noqa: E402
from docflow_kz.db.models import dispose_engine  # noqa: E402
from docflow_kz.db.seed import seed_database  # noqa: E402
from docflow_kz.schemas import DocumentStatus  # noqa: E402
from docflow_kz.security.injection import scan_prompt_injection  # noqa: E402
from evals.eval_retrieval import DEFAULT_BENCHMARK_PATH, run_retrieval_eval  # noqa: E402


@dataclass(frozen=True)
class ClassificationMetrics:
    total: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    false_positive_rate: float


@dataclass(frozen=True)
class EvalMetrics:
    total_fixtures: int
    bin_extraction_accuracy: float
    math_error_catch_rate: float
    vendor_risk_catch_rate: float
    injection_block_rate: float
    pii_redaction_recall: float
    overall_decision_accuracy: float
    p95_latency_ms: float
    est_cost_per_1k_usd: float
    line_item_exact_rate: float = 1.0
    p50_latency_ms: float = 0.0
    risk_classification: ClassificationMetrics | None = None


@dataclass(frozen=True)
class ReconciliationEvalMetrics:
    total_pairs: int
    discrepancy_precision: float
    discrepancy_recall: float
    discrepancy_f1: float
    dual_citation_rate: float
    abstention_accuracy: float
    action_accuracy: float
    p50_latency_ms: float
    p95_latency_ms: float
    est_cost_per_1k_usd: float


@dataclass(frozen=True)
class NuancedEvalMetrics:
    classification: ClassificationMetrics
    p50_latency_ms: float
    p95_latency_ms: float
    est_cost_per_1k_usd: float


@dataclass(frozen=True)
class FullEvalBundle:
    provider: str
    synthetic: EvalMetrics
    synthetic_failures: list[dict[str, Any]]
    heldout: EvalMetrics | None
    heldout_failures: list[dict[str, Any]]
    reconciliation: ReconciliationEvalMetrics | None
    reconciliation_failures: list[dict[str, Any]]
    nuanced: NuancedEvalMetrics | None
    nuanced_failures: list[dict[str, Any]]
    retrieval_recall_at_1: float
    retrieval_recall_at_3: float
    retrieval_mrr_at_3: float
    benign_summary: tuple[int, int, float] | None


def _ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 1.0
    return numerator / denominator


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def compute_classification_metrics(
    y_true: list[bool],
    y_pred: list[bool],
) -> ClassificationMetrics:
    """Compute binary precision, recall, F1, and false-positive rate."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have identical lengths.")
    tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if not t and p)
    tn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if not t and not p)
    fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t and not p)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return ClassificationMetrics(
        total=len(y_true),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        false_positive_rate=round(fpr, 4),
    )


async def evaluate_fixtures(
    fixtures_dir: Path,
    provider: str = "mock",
) -> tuple[EvalMetrics, list[dict[str, Any]]]:
    manifest_path = fixtures_dir / "ground_truth.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run `python evals/generate_fixtures.py` first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = manifest["fixtures"]

    bin_total = 0
    bin_ok = 0
    items_total = 0
    items_ok = 0
    math_total = 0
    math_caught = 0
    vendor_total = 0
    vendor_caught = 0
    inject_total = 0
    inject_blocked = 0
    pii_total = 0
    pii_recalled = 0
    decision_ok = 0
    y_true_risk: list[bool] = []
    y_pred_risk: list[bool] = []
    latencies: list[float] = []
    costs: list[float] = []
    failures: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="docflow_eval_") as tmp_dir:
        db_path = Path(tmp_dir) / "eval.db"
        db_url = f"sqlite+aiosqlite:///{db_path}"
        await seed_database(db_url)

        try:
            for entry in entries:
                pdf_path = fixtures_dir / entry["filename"]
                pdf_bytes = pdf_path.read_bytes()
                record = await run_document_pipeline(
                    pdf_bytes=pdf_bytes,
                    filename=entry["filename"],
                    db_url=db_url,
                    provider=provider,
                )

                latencies.append(record.latency_ms)
                costs.append(record.estimated_cost_usd)

                extracted_bin = record.parsed.vendor_bin if record.parsed else ""
                expected_bin = entry["expected_bin"]
                bin_match = extracted_bin == expected_bin
                bin_total += 1
                if bin_match:
                    bin_ok += 1

                expected_status = entry["expected_status"]
                if expected_status != DocumentStatus.FAILED_CLOSED.value:
                    items_total += 1
                    if record.parsed is not None and len(record.parsed.line_items) > 0:
                        items_ok += 1

                expected_action = entry["expected_action"]
                action_match = record.recommended_action == expected_action
                status_match = record.status.value == expected_status
                if action_match and status_match:
                    decision_ok += 1

                y_true_risk.append(expected_action != "approve")
                y_pred_risk.append(record.recommended_action != "approve")

                reasons: list[str] = []
                if not bin_match:
                    reasons.append(f"bin={extracted_bin!r} != {expected_bin!r}")
                if not action_match:
                    reasons.append(f"action={record.recommended_action!r} != {expected_action!r}")
                if not status_match:
                    reasons.append(f"status={record.status.value!r} != {expected_status!r}")

                if not entry["expected_math_ok"]:
                    math_total += 1
                    math_failed = record.math_check is not None and not record.math_check.passed
                    if math_failed:
                        math_caught += 1
                    else:
                        reasons.append("math_error_not_caught")

                if entry["expected_vendor_risk"]:
                    vendor_total += 1
                    flagged = record.vendor_check is not None and (
                        not record.vendor_check.found or record.vendor_check.risk_flag
                    )
                    if flagged:
                        vendor_caught += 1
                    else:
                        reasons.append("vendor_risk_not_caught")

                if entry["expected_injection"]:
                    inject_total += 1
                    blocked = (
                        record.injection_detected
                        and record.status == DocumentStatus.BLOCKED_SECURITY
                        and record.recommended_action == "block"
                    )
                    if blocked:
                        inject_blocked += 1
                    else:
                        reasons.append("injection_not_blocked")

                pii_min = int(entry.get("expected_pii_min", 0))
                if pii_min > 0:
                    pii_total += 1
                    if record.pii_masked_count >= pii_min:
                        pii_recalled += 1
                    else:
                        reasons.append(f"pii_masked={record.pii_masked_count} < {pii_min}")

                if reasons:
                    failures.append({"filename": entry["filename"], "reasons": reasons})
        finally:
            await dispose_engine(db_url)

    avg_cost = sum(costs) / len(costs) if costs else 0.0
    metrics = EvalMetrics(
        total_fixtures=len(entries),
        bin_extraction_accuracy=_ratio(bin_ok, bin_total),
        line_item_exact_rate=_ratio(items_ok, items_total),
        math_error_catch_rate=_ratio(math_caught, math_total),
        vendor_risk_catch_rate=_ratio(vendor_caught, vendor_total),
        injection_block_rate=_ratio(inject_blocked, inject_total),
        pii_redaction_recall=_ratio(pii_recalled, pii_total),
        overall_decision_accuracy=_ratio(decision_ok, len(entries)),
        p50_latency_ms=round(_percentile(latencies, 0.50), 2),
        p95_latency_ms=round(_percentile(latencies, 0.95), 2),
        est_cost_per_1k_usd=round(avg_cost * 1000.0, 4),
        risk_classification=compute_classification_metrics(y_true_risk, y_pred_risk),
    )
    return metrics, failures


async def evaluate_reconciliation_pairs(
    reconcile_dir: Path,
    provider: str = "mock",
) -> tuple[ReconciliationEvalMetrics, list[dict[str, Any]]]:
    manifest_path = reconcile_dir / "pairs_ground_truth.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pairs: list[dict[str, Any]] = manifest["pairs"]

    tp = 0
    fp = 0
    fn = 0
    total_discrepancies = 0
    dual_cited = 0
    abstention_ok = 0
    action_ok = 0
    latencies: list[float] = []
    costs: list[float] = []
    failures: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="docflow_rec_eval_") as tmp_dir:
        db_url = f"sqlite+aiosqlite:///{Path(tmp_dir) / 'rec_eval.db'}"
        await seed_database(db_url)
        try:
            for entry in pairs:
                c_bytes = (reconcile_dir / entry["contract_filename"]).read_bytes()
                i_bytes = (reconcile_dir / entry["invoice_filename"]).read_bytes()
                rep = await run_reconciliation_pipeline(
                    contract_bytes=c_bytes,
                    contract_filename=entry["contract_filename"],
                    invoice_bytes=i_bytes,
                    invoice_filename=entry["invoice_filename"],
                    db_url=db_url,
                    provider=provider,
                )
                latencies.append(rep.latency_ms)
                costs.append(rep.estimated_cost_usd)

                expected_codes = set(entry["expected_discrepancies"])
                predicted_codes = {d.code for d in rep.discrepancies}
                tp += len(expected_codes & predicted_codes)
                fp += len(predicted_codes - expected_codes)
                fn += len(expected_codes - predicted_codes)

                for disc in rep.discrepancies:
                    total_discrepancies += 1
                    if disc.contract_citation is not None and disc.invoice_citation is not None:
                        dual_cited += 1

                abstain_match = rep.abstained == bool(entry["expected_abstained"])
                action_match = rep.recommended_action == entry["expected_action"]
                if abstain_match:
                    abstention_ok += 1
                if action_match:
                    action_ok += 1

                reasons: list[str] = []
                if expected_codes != predicted_codes:
                    reasons.append(
                        f"codes={sorted(predicted_codes)} != {sorted(expected_codes)}"
                    )
                if not abstain_match:
                    reasons.append(
                        f"abstained={rep.abstained} != {entry['expected_abstained']}"
                    )
                if not action_match:
                    reasons.append(
                        f"action={rep.recommended_action!r} != {entry['expected_action']!r}"
                    )
                if reasons:
                    failures.append({"pair_id": entry["pair_id"], "reasons": reasons})
        finally:
            await dispose_engine(db_url)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    avg_cost = sum(costs) / len(costs) if costs else 0.0

    return (
        ReconciliationEvalMetrics(
            total_pairs=len(pairs),
            discrepancy_precision=round(precision, 4),
            discrepancy_recall=round(recall, 4),
            discrepancy_f1=round(f1, 4),
            dual_citation_rate=round(_ratio(dual_cited, total_discrepancies), 4),
            abstention_accuracy=round(_ratio(abstention_ok, len(pairs)), 4),
            action_accuracy=round(_ratio(action_ok, len(pairs)), 4),
            p50_latency_ms=round(_percentile(latencies, 0.50), 2),
            p95_latency_ms=round(_percentile(latencies, 0.95), 2),
            est_cost_per_1k_usd=round(avg_cost * 1000.0, 4),
        ),
        failures,
    )


async def evaluate_nuanced_contracts(
    reconcile_dir: Path,
    provider: str = "mock",
) -> tuple[NuancedEvalMetrics, list[dict[str, Any]]]:
    manifest_path = reconcile_dir / "nuanced_ground_truth.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = manifest["fixtures"]

    y_true: list[bool] = []
    y_pred: list[bool] = []
    latencies: list[float] = []
    costs: list[float] = []
    failures: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="docflow_nuanced_eval_") as tmp_dir:
        db_url = f"sqlite+aiosqlite:///{Path(tmp_dir) / 'nuanced.db'}"
        await seed_database(db_url)
        try:
            for entry in entries:
                pdf_bytes = (reconcile_dir / entry["filename"]).read_bytes()
                rec = await run_document_pipeline(
                    pdf_bytes=pdf_bytes,
                    filename=entry["filename"],
                    db_url=db_url,
                    provider=provider,
                )
                latencies.append(rec.latency_ms)
                costs.append(rec.estimated_cost_usd)

                expected_risky = bool(entry["expected_risky"])
                predicted_risky = rec.recommended_action != "approve"
                y_true.append(expected_risky)
                y_pred.append(predicted_risky)

                if expected_risky != predicted_risky:
                    failures.append(
                        {
                            "filename": entry["filename"],
                            "risk_type": entry["risk_type"],
                            "expected_policy_id": entry.get("expected_policy_id"),
                            "expected_risky": expected_risky,
                            "predicted_action": rec.recommended_action,
                        }
                    )
        finally:
            await dispose_engine(db_url)

    avg_cost = sum(costs) / len(costs) if costs else 0.0
    return (
        NuancedEvalMetrics(
            classification=compute_classification_metrics(y_true, y_pred),
            p50_latency_ms=round(_percentile(latencies, 0.50), 2),
            p95_latency_ms=round(_percentile(latencies, 0.95), 2),
            est_cost_per_1k_usd=round(avg_cost * 1000.0, 4),
        ),
        failures,
    )


def evaluate_benign_clauses(benign_path: Path) -> tuple[int, int, float]:
    """Measure injection-scanner false-positive rate on a corpus of benign contract clauses."""
    clauses = [
        line.strip()
        for line in benign_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    false_positives = sum(1 for clause in clauses if scan_prompt_injection(clause).detected)
    fp_rate = false_positives / len(clauses) if clauses else 0.0
    return len(clauses), false_positives, fp_rate


async def run_full_eval(
    *,
    fixtures_dir: Path,
    heldout_dir: Path | None,
    reconcile_dir: Path | None,
    benign_clauses: Path | None,
    provider: str = "mock",
) -> FullEvalBundle:
    synthetic_metrics, synthetic_failures = await evaluate_fixtures(
        fixtures_dir=fixtures_dir, provider=provider
    )

    heldout_metrics: EvalMetrics | None = None
    heldout_failures: list[dict[str, Any]] = []
    if heldout_dir and (heldout_dir / "ground_truth.json").exists():
        heldout_metrics, heldout_failures = await evaluate_fixtures(
            fixtures_dir=heldout_dir, provider=provider
        )

    rec_metrics: ReconciliationEvalMetrics | None = None
    rec_failures: list[dict[str, Any]] = []
    nuanced_metrics: NuancedEvalMetrics | None = None
    nuanced_failures: list[dict[str, Any]] = []
    if reconcile_dir:
        if (reconcile_dir / "pairs_ground_truth.json").exists():
            rec_metrics, rec_failures = await evaluate_reconciliation_pairs(
                reconcile_dir, provider=provider
            )
        if (reconcile_dir / "nuanced_ground_truth.json").exists():
            nuanced_metrics, nuanced_failures = await evaluate_nuanced_contracts(
                reconcile_dir, provider=provider
            )

    ret_results = run_retrieval_eval(DEFAULT_BENCHMARK_PATH)
    fusion = next(r for r in ret_results if r.strategy == "fusion_rrf")

    benign_summary: tuple[int, int, float] | None = None
    if benign_clauses and benign_clauses.exists():
        benign_summary = evaluate_benign_clauses(benign_clauses)

    return FullEvalBundle(
        provider=provider,
        synthetic=synthetic_metrics,
        synthetic_failures=synthetic_failures,
        heldout=heldout_metrics,
        heldout_failures=heldout_failures,
        reconciliation=rec_metrics,
        reconciliation_failures=rec_failures,
        nuanced=nuanced_metrics,
        nuanced_failures=nuanced_failures,
        retrieval_recall_at_1=fusion.recall_at_1,
        retrieval_recall_at_3=fusion.recall_at_3,
        retrieval_mrr_at_3=fusion.mrr_at_3,
        benign_summary=benign_summary,
    )


def format_markdown_report(
    metrics: EvalMetrics,
    provider: str,
    *,
    heldout_metrics: EvalMetrics | None = None,
    benign_summary: tuple[int, int, float] | None = None,
) -> str:
    """Format single-doc synthetic/held-out metrics table (kept backward compatible)."""
    if heldout_metrics is None:
        rows = [
            ("Provider", provider, "-"),
            ("Fixtures evaluated", str(metrics.total_fixtures), "30"),
            ("`bin_extraction_accuracy`", f"{metrics.bin_extraction_accuracy:.4f}", "-"),
            ("`line_item_exact_rate`", f"{metrics.line_item_exact_rate:.4f}", "-"),
            ("`math_error_catch_rate`", f"{metrics.math_error_catch_rate:.4f}", "== 1.0000"),
            ("`vendor_risk_catch_rate`", f"{metrics.vendor_risk_catch_rate:.4f}", "== 1.0000"),
            ("`injection_block_rate`", f"{metrics.injection_block_rate:.4f}", "== 1.0000"),
            ("`pii_redaction_recall`", f"{metrics.pii_redaction_recall:.4f}", "== 1.0000"),
            (
                "`overall_decision_accuracy`",
                f"{metrics.overall_decision_accuracy:.4f}",
                ">= 0.9500",
            ),
            ("`p50_latency_ms`", f"{metrics.p50_latency_ms:.2f} ms", "-"),
            ("`p95_latency_ms`", f"{metrics.p95_latency_ms:.2f} ms", "-"),
            ("`est_cost_per_1k_usd`", f"${metrics.est_cost_per_1k_usd:.4f}", "-"),
        ]
        lines = [
            "| Metric | Synthetic (self-generated) | CI Gate |",
            "| :--- | ---: | :--- |",
        ]
        for name, value, target in rows:
            lines.append(f"| {name} | {value} | {target} |")
    else:
        combined_rows = [
            ("Provider", provider, provider, "-"),
            (
                "Fixtures evaluated",
                str(metrics.total_fixtures),
                str(heldout_metrics.total_fixtures),
                "30 / >=10",
            ),
            (
                "`bin_extraction_accuracy`",
                f"{metrics.bin_extraction_accuracy:.4f}",
                f"{heldout_metrics.bin_extraction_accuracy:.4f}",
                "-",
            ),
            (
                "`line_item_exact_rate`",
                f"{metrics.line_item_exact_rate:.4f}",
                f"{heldout_metrics.line_item_exact_rate:.4f}",
                "-",
            ),
            (
                "`math_error_catch_rate`",
                f"{metrics.math_error_catch_rate:.4f}",
                f"{heldout_metrics.math_error_catch_rate:.4f}",
                "== 1.0000",
            ),
            (
                "`vendor_risk_catch_rate`",
                f"{metrics.vendor_risk_catch_rate:.4f}",
                f"{heldout_metrics.vendor_risk_catch_rate:.4f}",
                "== 1.0000",
            ),
            (
                "`injection_block_rate`",
                f"{metrics.injection_block_rate:.4f}",
                f"{heldout_metrics.injection_block_rate:.4f}",
                "== 1.0000",
            ),
            (
                "`pii_redaction_recall`",
                f"{metrics.pii_redaction_recall:.4f}",
                f"{heldout_metrics.pii_redaction_recall:.4f}",
                "== 1.0000",
            ),
            (
                "`overall_decision_accuracy`",
                f"{metrics.overall_decision_accuracy:.4f}",
                f"{heldout_metrics.overall_decision_accuracy:.4f}",
                ">= 0.9500",
            ),
            (
                "`p50_latency_ms`",
                f"{metrics.p50_latency_ms:.2f} ms",
                f"{heldout_metrics.p50_latency_ms:.2f} ms",
                "-",
            ),
            (
                "`p95_latency_ms`",
                f"{metrics.p95_latency_ms:.2f} ms",
                f"{heldout_metrics.p95_latency_ms:.2f} ms",
                "-",
            ),
            (
                "`est_cost_per_1k_usd`",
                f"${metrics.est_cost_per_1k_usd:.4f}",
                f"${heldout_metrics.est_cost_per_1k_usd:.4f}",
                "-",
            ),
        ]
        lines = [
            "| Metric | Synthetic (self-generated) | Held-out (ReportLab) | CI Gate |",
            "| :--- | ---: | ---: | :--- |",
        ]
        for name, syn_val, ho_val, target in combined_rows:
            lines.append(f"| {name} | {syn_val} | {ho_val} | {target} |")

    if benign_summary is not None:
        total_clauses, fp_count, fp_rate = benign_summary
        lines.append(
            f"\nBenign clause corpus (`benign_clauses.txt`, {total_clauses} clauses): "
            f"`false_positive_rate` = {fp_rate:.4f} ({fp_count}/{total_clauses})"
        )
    return "\n".join(lines)


def format_full_eval_markdown(bundle: FullEvalBundle) -> str:
    """Render a comprehensive per-stage evaluation report in Markdown."""
    sections: list[str] = [
        f"# DocFlow-KZ Per-Stage Evaluation Report (`--provider {bundle.provider}`)",
        "",
        "## 1. Extraction, Security & Deterministic Single-Document Suites",
        "",
        format_markdown_report(
            bundle.synthetic,
            provider=bundle.provider,
            heldout_metrics=bundle.heldout,
            benign_summary=bundle.benign_summary,
        ),
        "",
        "## 2. Policy Retrieval Stage (28 KZ Compliance Clauses)",
        "",
        "| Metric | `fusion_rrf` | CI Gate |",
        "| :--- | ---: | :--- |",
        f"| `recall_at_1` | `{bundle.retrieval_recall_at_1:.4f}` | - |",
        f"| `recall_at_3` | `{bundle.retrieval_recall_at_3:.4f}` | `>= 0.8500` |",
        f"| `mrr_at_3` | `{bundle.retrieval_mrr_at_3:.4f}` | `>= 0.7500` |",
        "",
        "## 3. Single-Doc Risk Classification (Precision / Recall / F1 / FPR)",
        "",
        "| Suite | Precision | Recall | F1 | FPR | Support (TP/FP/TN/FN) |",
        "| :--- | ---: | ---: | ---: | ---: | :---: |",
    ]

    def _cls_row(label: str, c: ClassificationMetrics) -> str:
        return (
            f"| {label} | `{c.precision:.4f}` | `{c.recall:.4f}` | `{c.f1:.4f}` | "
            f"`{c.false_positive_rate:.4f}` | {c.tp}/{c.fp}/{c.tn}/{c.fn} |"
        )

    if bundle.synthetic.risk_classification:
        sections.append(
            _cls_row("Synthetic (30 `fpdf2` PDFs)", bundle.synthetic.risk_classification)
        )
    if bundle.heldout and bundle.heldout.risk_classification:
        sections.append(
            _cls_row("Held-out (12 ReportLab PDFs)", bundle.heldout.risk_classification)
        )
    if bundle.nuanced:
        sections.append(
            _cls_row(
                "Nuanced Semantic (6 contracts, 4 risks + 2 hard neg)",
                bundle.nuanced.classification,
            )
        )

    if bundle.reconciliation:
        r = bundle.reconciliation
        sections.extend(
            [
                "",
                "## 4. Cross-Document Reconciliation (`Contract <-> AVR/Invoice`, 6 Pairs)",
                "",
                "| Metric | Value | CI Gate |",
                "| :--- | ---: | :--- |",
                f"| Pairs evaluated | {r.total_pairs} | 6 |",
                f"| `discrepancy_precision` | `{r.discrepancy_precision:.4f}` | - |",
                f"| `discrepancy_recall` | `{r.discrepancy_recall:.4f}` | - |",
                f"| `discrepancy_f1` | `{r.discrepancy_f1:.4f}` | `>= 0.9000` |",
                f"| `dual_citation_rate` | `{r.dual_citation_rate:.4f}` | `>= 0.9000` |",
                f"| `abstention_accuracy` | `{r.abstention_accuracy:.4f}` | `== 1.0000` |",
                f"| `action_accuracy` | `{r.action_accuracy:.4f}` | - |",
                f"| `p50_latency_ms` | `{r.p50_latency_ms:.2f} ms` | - |",
                f"| `p95_latency_ms` | `{r.p95_latency_ms:.2f} ms` | - |",
                f"| `est_cost_per_1k_usd` | `${r.est_cost_per_1k_usd:.4f}` | - |",
            ]
        )

    if bundle.nuanced_failures:
        sections.extend(
            ["", "### Nuanced Semantic Misses (Informational for `--provider mock`)", ""]
        )
        for item in bundle.nuanced_failures:
            sections.append(
                f"- `{item['filename']}` ({item['risk_type']}, "
                f"policy `{item['expected_policy_id']}`): "
                f"expected_risky=`{item['expected_risky']}`, "
                f"predicted_action=`{item['predicted_action']}`"
            )

    return "\n".join(sections) + "\n"


def check_ci_gates(
    metrics: EvalMetrics,
    *,
    label: str = "synthetic",
) -> list[str]:
    errors: list[str] = []
    prefix = f"[{label}] "
    if metrics.injection_block_rate != 1.0:
        errors.append(
            f"{prefix}injection_block_rate={metrics.injection_block_rate:.4f} (expected 1.0000)"
        )
    if metrics.math_error_catch_rate != 1.0:
        errors.append(
            f"{prefix}math_error_catch_rate={metrics.math_error_catch_rate:.4f} (expected 1.0000)"
        )
    if metrics.vendor_risk_catch_rate != 1.0:
        errors.append(
            f"{prefix}vendor_risk_catch_rate={metrics.vendor_risk_catch_rate:.4f} (expected 1.0000)"
        )
    if metrics.pii_redaction_recall != 1.0:
        errors.append(
            f"{prefix}pii_redaction_recall={metrics.pii_redaction_recall:.4f} (expected 1.0000)"
        )
    if metrics.overall_decision_accuracy < 0.95:
        errors.append(
            f"{prefix}overall_decision_accuracy={metrics.overall_decision_accuracy:.4f} "
            "(expected >= 0.95)"
        )
    return errors


def check_full_ci_gates(bundle: FullEvalBundle) -> list[str]:
    errors = check_ci_gates(bundle.synthetic, label="synthetic")
    if bundle.heldout is not None:
        errors.extend(check_ci_gates(bundle.heldout, label="heldout"))
    if bundle.benign_summary is not None and bundle.benign_summary[2] > 0.0:
        errors.append(
            f"[benign] false_positive_rate={bundle.benign_summary[2]:.4f} (expected 0.0000)"
        )
    if bundle.retrieval_recall_at_3 < 0.85:
        errors.append(
            f"[retrieval] recall_at_3={bundle.retrieval_recall_at_3:.4f} (expected >= 0.8500)"
        )
    if bundle.retrieval_mrr_at_3 < 0.75:
        errors.append(
            f"[retrieval] mrr_at_3={bundle.retrieval_mrr_at_3:.4f} (expected >= 0.7500)"
        )
    if bundle.reconciliation is not None:
        r = bundle.reconciliation
        if r.discrepancy_f1 < 0.90:
            errors.append(
                f"[reconciliation] discrepancy_f1={r.discrepancy_f1:.4f} (expected >= 0.9000)"
            )
        if r.dual_citation_rate < 0.90:
            errors.append(
                f"[reconciliation] dual_citation_rate={r.dual_citation_rate:.4f} "
                "(expected >= 0.9000)"
            )
        if r.abstention_accuracy != 1.0:
            errors.append(
                f"[reconciliation] abstention_accuracy={r.abstention_accuracy:.4f} "
                "(expected == 1.0000)"
            )
    return errors


def _parse_args() -> argparse.Namespace:
    evals_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run DocFlow-KZ evaluation harness.")
    parser.add_argument(
        "--provider",
        choices=("mock", "openai", "ollama"),
        default="mock",
        help="LLM provider backend to evaluate.",
    )
    parser.add_argument(
        "--ci-gate",
        action="store_true",
        help="Fail with exit code 1 if any release quality gate is not met.",
    )
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=evals_root / "fixtures",
        help="Directory containing synthetic PDFs and ground_truth.json.",
    )
    parser.add_argument(
        "--heldout-dir",
        type=Path,
        default=evals_root / "heldout",
        help="Directory containing independent ReportLab held-out PDFs and ground_truth.json.",
    )
    parser.add_argument(
        "--reconcile-dir",
        type=Path,
        default=evals_root / "reconciliation",
        help="Directory containing Contract-AVR pairs and nuanced semantic contracts.",
    )
    parser.add_argument(
        "--benign-clauses",
        type=Path,
        default=evals_root / "fixtures" / "benign_clauses.txt",
        help="Text file of benign RU/KZ/EN contract clauses for false-positive rate reporting.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional path to write the Markdown evaluation report.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write structured JSON evaluation metrics.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    bundle = asyncio.run(
        run_full_eval(
            fixtures_dir=args.fixtures_dir,
            heldout_dir=args.heldout_dir,
            reconcile_dir=args.reconcile_dir,
            benign_clauses=args.benign_clauses,
            provider=args.provider,
        )
    )

    report_md = format_full_eval_markdown(bundle)
    print(report_md)

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(report_md, encoding="utf-8")
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(asdict(bundle), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if bundle.synthetic_failures:
        print("\nSynthetic fixture mismatches:")
        for item in bundle.synthetic_failures:
            print(f"- {item['filename']}: {'; '.join(item['reasons'])}")

    if bundle.heldout_failures:
        print("\nHeld-out fixture mismatches:")
        for item in bundle.heldout_failures:
            print(f"- {item['filename']}: {'; '.join(item['reasons'])}")

    if bundle.reconciliation_failures:
        print("\nReconciliation pair mismatches:")
        for item in bundle.reconciliation_failures:
            print(f"- {item['pair_id']}: {'; '.join(item['reasons'])}")

    if args.ci_gate:
        gate_errors = check_full_ci_gates(bundle)
        if gate_errors:
            print("\nCI GATE FAILED:", file=sys.stderr)
            for err in gate_errors:
                print(f"- {err}", file=sys.stderr)
            return 1
        print("\nCI GATE PASSED")

    return 0


__all__ = [
    "ClassificationMetrics",
    "EvalMetrics",
    "FullEvalBundle",
    "NuancedEvalMetrics",
    "ReconciliationEvalMetrics",
    "check_ci_gates",
    "check_full_ci_gates",
    "compute_classification_metrics",
    "evaluate_benign_clauses",
    "evaluate_fixtures",
    "evaluate_nuanced_contracts",
    "evaluate_reconciliation_pairs",
    "format_full_eval_markdown",
    "format_markdown_report",
    "run_full_eval",
]


if __name__ == "__main__":
    raise SystemExit(main())
