from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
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
from docflow_kz.calibration import CalibrationFit, apply_temperature, fit_temperature  # noqa: E402
from docflow_kz.db.models import dispose_engine  # noqa: E402
from docflow_kz.db.seed import seed_database  # noqa: E402
from docflow_kz.schemas import DocumentStatus  # noqa: E402
from docflow_kz.security.injection import scan_prompt_injection  # noqa: E402
from evals.eval_retrieval import DEFAULT_BENCHMARK_PATH, run_retrieval_eval  # noqa: E402
from evals.generate_benchmark_v2 import (  # noqa: E402
    DEFAULT_CACHE_DIR as BENCHMARK_V2_CACHE_DIR,
)
from evals.generate_benchmark_v2 import (  # noqa: E402
    MANIFEST_PATH as BENCHMARK_V2_MANIFEST_PATH,
)
from evals.generate_benchmark_v2 import ensure_benchmark_v2_pdfs  # noqa: E402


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
class CalibrationBin:
    bin_low: float
    bin_high: float
    count: int
    avg_confidence: float
    avg_accuracy: float
    gap: float


@dataclass(frozen=True)
class SubgroupF1Metrics:
    name: str
    cases: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    f1_ci95: tuple[float, float]


@dataclass(frozen=True)
class PostHocCalibrationReport:
    temperature: float
    fitted_on_split: str
    fitted_train_n: int
    raw_brier: float
    calibrated_brier: float
    raw_ece_10bin: float
    calibrated_ece_10bin: float
    calibrated_bins: list[CalibrationBin]
    improved_brier: bool
    improved_ece: bool
    verdict: str


@dataclass(frozen=True)
class BenchmarkV2Metrics:
    provider: str
    split: str
    total_cases: int
    template_families: list[str]
    language_counts: dict[str, int]
    discrepancy_tp: int
    discrepancy_fp: int
    discrepancy_fn: int
    discrepancy_precision: float
    discrepancy_recall: float
    discrepancy_f1: float
    discrepancy_f1_ci95: tuple[float, float]
    deterministic_accounting: SubgroupF1Metrics
    semantic_only: SubgroupF1Metrics
    overall_discrepancy: SubgroupF1Metrics
    clean_total: int
    clean_fp: int
    false_positive_rate: float
    false_positive_rate_ci95: tuple[float, float]
    action_correct: int
    action_accuracy: float
    action_accuracy_ci95: tuple[float, float]
    citation_precision: float
    citation_recall: float
    dual_citation_rate: float
    abstention_correct: int
    abstention_accuracy: float
    abstention_accuracy_ci95: tuple[float, float]
    brier_score: float
    ece_10bin: float
    ece_bins: list[CalibrationBin]
    semantic_cases_total: int
    semantic_cases_caught: int
    p50_latency_ms: float
    p95_latency_ms: float
    est_cost_per_1k_usd: float
    failures: list[dict[str, Any]]
    raw_confidences: list[float]
    raw_outcomes: list[int]
    post_hoc_calibration: PostHocCalibrationReport | None = None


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


def wilson_ci(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def bootstrap_f1_ci(
    case_counts: list[tuple[int, int, int]],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute percentile 95% bootstrap CI for micro-F1 resampling at the case level."""
    n = len(case_counts)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        tp = fp = fn = 0
        for _ in range(n):
            c_tp, c_fp, c_fn = case_counts[rng.randrange(n)]
            tp += c_tp
            fp += c_fp
            fn += c_fn
        denom = 2 * tp + fp + fn
        samples.append((2.0 * tp / denom) if denom > 0 else 1.0)
    samples.sort()
    lo_idx = max(0, int(0.025 * len(samples)))
    hi_idx = min(len(samples) - 1, int(0.975 * len(samples)))
    return (round(samples[lo_idx], 4), round(samples[hi_idx], 4))


def compute_brier_score(confidences: list[float], outcomes: list[int]) -> float:
    """Compute Brier score mean((p_i - y_i)^2) over binary correctness outcomes."""
    if len(confidences) != len(outcomes):
        raise ValueError("confidences and outcomes must have identical lengths.")
    if not confidences:
        return 0.0
    total = sum((float(p) - float(y)) ** 2 for p, y in zip(confidences, outcomes, strict=True))
    return round(total / len(confidences), 4)


def compute_ece(
    confidences: list[float],
    outcomes: list[int],
    n_bins: int = 10,
) -> tuple[float, list[CalibrationBin]]:
    """Compute equal-width Expected Calibration Error with transparent per-bin sample counts."""
    if len(confidences) != len(outcomes):
        raise ValueError("confidences and outcomes must have identical lengths.")
    n = len(confidences)
    bins_out: list[CalibrationBin] = []
    ece = 0.0
    for b in range(n_bins):
        low = b / n_bins
        high = (b + 1) / n_bins
        if b == n_bins - 1:
            idxs = [i for i, p in enumerate(confidences) if low <= p <= high]
        else:
            idxs = [i for i, p in enumerate(confidences) if low <= p < high]
        cnt = len(idxs)
        if cnt == 0:
            bins_out.append(
                CalibrationBin(
                    bin_low=round(low, 2),
                    bin_high=round(high, 2),
                    count=0,
                    avg_confidence=0.0,
                    avg_accuracy=0.0,
                    gap=0.0,
                )
            )
            continue
        avg_conf = sum(confidences[i] for i in idxs) / cnt
        avg_acc = sum(outcomes[i] for i in idxs) / cnt
        gap = abs(avg_conf - avg_acc)
        ece += (cnt / max(n, 1)) * gap
        bins_out.append(
            CalibrationBin(
                bin_low=round(low, 2),
                bin_high=round(high, 2),
                count=cnt,
                avg_confidence=round(avg_conf, 4),
                avg_accuracy=round(avg_acc, 4),
                gap=round(gap, 4),
            )
        )
    return round(ece, 4), bins_out


def compute_citation_precision_recall(
    predicted_pairs: list[tuple[bool, bool]],
    total_expected: int,
) -> tuple[float, float]:
    """Compute verified dual-citation precision and recall over discrepancy predictions.

    Each tuple in predicted_pairs is (is_true_positive, has_verified_dual_citation).
    """
    dual_all = sum(1 for _, has_dual in predicted_pairs if has_dual)
    dual_tp = sum(1 for is_tp, has_dual in predicted_pairs if is_tp and has_dual)
    precision = dual_tp / dual_all if dual_all > 0 else 1.0
    recall = dual_tp / total_expected if total_expected > 0 else 1.0
    return round(precision, 4), round(recall, 4)


def compute_subgroup_f1(
    name: str,
    case_counts: list[tuple[int, int, int]],
) -> SubgroupF1Metrics:
    """Compute Precision, Recall, F1, and 95% bootstrap CI from per-case (tp, fp, fn) tuples."""
    tp = sum(c[0] for c in case_counts)
    fp = sum(c[1] for c in case_counts)
    fn = sum(c[2] for c in case_counts)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    f1_ci = bootstrap_f1_ci(case_counts) if (tp + fp + fn) > 0 else (0.0, 0.0)
    return SubgroupF1Metrics(
        name=name,
        cases=len(case_counts),
        tp=tp,
        fp=fp,
        fn=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        f1_ci95=f1_ci,
    )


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


_SPLIT_MAP: dict[str, set[str]] = {
    "all": {"dev", "calibration", "holdout"},
    "dev": {"dev"},
    "calibration": {"calibration"},
    "holdout": {"holdout"},
    "cal_holdout": {"calibration", "holdout"},
}

_DETERMINISTIC_CODES: frozenset[str] = frozenset(
    {
        "COUNTERPARTY_MISMATCH",
        "PRICE_OVERBILLING",
        "QUANTITY_EXCEEDED",
        "UNIT_MISMATCH",
        "OUT_OF_SCOPE_WORK",
        "AMOUNT_CAP_EXCEEDED",
        "CUMULATIVE_CAP_EXCEEDED",
        "VAT_TERM_MISMATCH",
        "TRANSITIONAL_VAT_2026_VIOLATION",
        "TERM_EXPIRED",
        "VENDOR_UNKNOWN",
        "VENDOR_RISK",
        "LINE_TOTAL_MISMATCH",
        "SUBTOTAL_MISMATCH",
        "VAT_MISMATCH",
        "GRAND_TOTAL_MISMATCH",
        "VAT_RATE_OUTDATED",
        "VAT_REGIME_INVALID",
        "REDUCED_VAT_ELIGIBILITY_CHECK",
        "ZERO_RATED_CONFIRMATION_REQUIRED",
        "B2B_SNR_NON_DEDUCTIBLE_CIT",
        "CASH_LIMIT_1000_MRP_VIOLATION",
        "ESF_BEFORE_TURNOVER_DATE",
        "ESF_DEADLINE_15D_EXCEEDED",
        "ESF_DEADLINE_EXCEEDED",
        "NON_RESIDENT_WHT_CHECK",
        "NON_RESIDENT_REVERSE_VAT_16",
        "VENDOR_VAT_THRESHOLD_RISK",
        "DUPLICATE_AVR",
        "PROMPT_INJECTION",
    }
)


async def evaluate_benchmark_v2(
    *,
    manifest_path: Path = BENCHMARK_V2_MANIFEST_PATH,
    cache_dir: Path = BENCHMARK_V2_CACHE_DIR,
    provider: str = "mock",
    split: str = "all",
    limit: int | None = None,
    checkpoint_file: Path | None = None,
    calibration_fit: CalibrationFit | None = None,
    calibration_source_split: str = "calibration",
) -> BenchmarkV2Metrics:
    """Evaluate benchmark_v2 with 95% CIs, citation P/R, Brier score, and 10-bin ECE."""
    target_splits = _SPLIT_MAP.get(split)
    if target_splits is None:
        raise ValueError(f"Unsupported split {split!r}; choose from {sorted(_SPLIT_MAP)}.")

    manifest = ensure_benchmark_v2_pdfs(manifest_path, cache_dir, splits=target_splits)
    cases: list[dict[str, Any]] = [
        c for c in manifest["cases"] if c["split"] in target_splits
    ]
    if limit is not None and limit > 0:
        cases = cases[:limit]

    cached_results: dict[str, dict[str, Any]] = {}
    if checkpoint_file is not None and checkpoint_file.exists():
        for raw_line in checkpoint_file.read_text(encoding="utf-8").splitlines():
            if raw_line.strip():
                obj = json.loads(raw_line)
                cached_results[obj["case_id"]] = obj

    per_case_records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="docflow_v2_eval_") as tmp_dir:
        for case in cases:
            cid = case["case_id"]
            if cid in cached_results:
                per_case_records.append(cached_results[cid])
                continue

            case_dir = cache_dir / cid
            db_url = f"sqlite+aiosqlite:///{Path(tmp_dir) / f'{cid}.db'}"
            await seed_database(db_url)
            try:
                c_bytes = (case_dir / "contract.pdf").read_bytes()
                i_bytes = (case_dir / "invoice.pdf").read_bytes()
                add_path = case_dir / "addendum.pdf"
                add_bytes = add_path.read_bytes() if add_path.exists() else None
                add_name = "addendum.pdf" if add_bytes is not None else None

                # Run prior AVRs in sequence for cumulative-ledger chains
                for p_idx in range(1, int(case.get("prior_invoice_count", 0)) + 1):
                    p_bytes = (case_dir / f"prior_{p_idx}.pdf").read_bytes()
                    await run_reconciliation_pipeline(
                        contract_bytes=c_bytes,
                        contract_filename="contract.pdf",
                        invoice_bytes=p_bytes,
                        invoice_filename=f"prior_{p_idx}.pdf",
                        addendum_bytes=add_bytes,
                        addendum_filename=add_name,
                        db_url=db_url,
                        provider="mock",
                        persist_run=True,
                    )

                rep = await run_reconciliation_pipeline(
                    contract_bytes=c_bytes,
                    contract_filename="contract.pdf",
                    invoice_bytes=i_bytes,
                    invoice_filename="invoice.pdf",
                    addendum_bytes=add_bytes,
                    addendum_filename=add_name,
                    db_url=db_url,
                    provider=provider,
                    persist_run=True,
                )
            finally:
                await dispose_engine(db_url)

            rec_entry = {
                "case_id": cid,
                "split": case["split"],
                "template_family": case["template_family"],
                "lang": case["lang"],
                "category": case["category"],
                "expected_action": case["expected_action"],
                "expected_discrepancies": case["expected_discrepancies"],
                "expected_abstained": bool(case["expected_abstained"]),
                "is_semantic_only": bool(case.get("is_semantic_only", False)),
                "predicted_action": rep.recommended_action,
                "predicted_abstained": rep.abstained,
                "overall_confidence": rep.overall_confidence,
                "latency_ms": rep.latency_ms,
                "estimated_cost_usd": rep.estimated_cost_usd,
                "discrepancies": [
                    {
                        "code": d.code,
                        "has_contract_citation": d.contract_citation is not None,
                        "has_invoice_citation": d.invoice_citation is not None,
                    }
                    for d in rep.discrepancies
                ],
            }
            per_case_records.append(rec_entry)
            if checkpoint_file is not None:
                checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
                with checkpoint_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec_entry, ensure_ascii=False) + "\n")

    # Aggregate statistics across completed cases
    total_tp = total_fp = total_fn = 0
    case_f1_counts: list[tuple[int, int, int]] = []
    det_case_counts: list[tuple[int, int, int]] = []
    sem_case_counts: list[tuple[int, int, int]] = []
    predicted_citation_pairs: list[tuple[bool, bool]] = []
    total_expected_for_citations = 0
    total_predicted_for_dual = 0
    total_dual_cited = 0

    clean_total = 0
    clean_fp = 0
    action_correct = 0
    abstention_correct = 0
    semantic_total = 0
    semantic_caught = 0
    confidences: list[float] = []
    outcomes: list[int] = []
    latencies: list[float] = []
    costs: list[float] = []
    lang_counts: dict[str, int] = {}
    families: set[str] = set()
    failures: list[dict[str, Any]] = []

    for r in per_case_records:
        families.add(r["template_family"])
        lang_counts[r["lang"]] = lang_counts.get(r["lang"], 0) + 1
        latencies.append(float(r["latency_ms"]))
        costs.append(float(r["estimated_cost_usd"]))

        exp_codes = set(r["expected_discrepancies"])
        pred_items: list[dict[str, Any]] = r["discrepancies"]
        is_sem = bool(r["is_semantic_only"])
        if is_sem:
            semantic_total += 1

        # Map semantic LLM discrepancies to "SEMANTIC_CONFLICT" on semantic-only cases
        normalized_preds: list[tuple[str, bool]] = []
        sem_matched_here = False
        for d in pred_items:
            code = d["code"]
            has_dual = bool(d["has_contract_citation"] and d["has_invoice_citation"])
            if is_sem and code not in _DETERMINISTIC_CODES and not sem_matched_here:
                normalized_preds.append(("SEMANTIC_CONFLICT", has_dual))
                sem_matched_here = True
            else:
                normalized_preds.append((code, has_dual))

        if is_sem and sem_matched_here:
            semantic_caught += 1

        pred_code_set = {code for code, _ in normalized_preds}
        c_tp = len(exp_codes & pred_code_set)
        c_fp = len(pred_code_set - exp_codes)
        c_fn = len(exp_codes - pred_code_set)
        total_tp += c_tp
        total_fp += c_fp
        total_fn += c_fn
        case_f1_counts.append((c_tp, c_fp, c_fn))

        # Split deterministic_accounting vs semantic_only subgroup metrics
        is_clean_pair = r["expected_action"] == "approve" and not exp_codes
        exp_det = exp_codes & _DETERMINISTIC_CODES
        pred_det = pred_code_set & _DETERMINISTIC_CODES
        if exp_det or is_clean_pair:
            det_case_counts.append(
                (
                    len(exp_det & pred_det),
                    len(pred_det - exp_det),
                    len(exp_det - pred_det),
                )
            )
        if is_sem or is_clean_pair:
            exp_sem = {"SEMANTIC_CONFLICT"} if is_sem else set()
            pred_sem = pred_code_set - _DETERMINISTIC_CODES
            sem_case_counts.append(
                (
                    len(exp_sem & pred_sem),
                    len(pred_sem - exp_sem),
                    len(exp_sem - pred_sem),
                )
            )

        for code in exp_codes:
            if code != "PROMPT_INJECTION":
                total_expected_for_citations += 1
        for code, has_dual in normalized_preds:
            if code == "PROMPT_INJECTION":
                continue
            total_predicted_for_dual += 1
            if has_dual:
                total_dual_cited += 1
            predicted_citation_pairs.append((code in exp_codes, has_dual))

        if r["expected_action"] == "approve" and not exp_codes:
            clean_total += 1
            if r["predicted_action"] != "approve" or bool(pred_code_set):
                clean_fp += 1

        act_ok = r["predicted_action"] == r["expected_action"]
        abs_ok = bool(r["predicted_abstained"]) == bool(r["expected_abstained"])
        if act_ok:
            action_correct += 1
        if abs_ok:
            abstention_correct += 1

        confidences.append(float(r["overall_confidence"]))
        outcomes.append(1 if (act_ok and abs_ok and c_fp == 0 and c_fn == 0) else 0)

        reasons: list[str] = []
        if not act_ok:
            reasons.append(f"action={r['predicted_action']!r} != {r['expected_action']!r}")
        if not abs_ok:
            reasons.append(f"abstained={r['predicted_abstained']} != {r['expected_abstained']}")
        if exp_codes != pred_code_set:
            reasons.append(f"codes={sorted(pred_code_set)} != {sorted(exp_codes)}")
        if reasons:
            failures.append(
                {
                    "case_id": r["case_id"],
                    "split": r["split"],
                    "lang": r["lang"],
                    "category": r["category"],
                    "reasons": reasons,
                }
            )

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 1.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    f1_ci = bootstrap_f1_ci(case_f1_counts)
    det_metrics = compute_subgroup_f1("deterministic_accounting", det_case_counts)
    sem_metrics = compute_subgroup_f1("semantic_only", sem_case_counts)
    overall_metrics = SubgroupF1Metrics(
        name="overall_discrepancy",
        cases=len(case_f1_counts),
        tp=total_tp,
        fp=total_fp,
        fn=total_fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        f1_ci95=f1_ci,
    )
    fpr = clean_fp / clean_total if clean_total > 0 else 0.0
    fpr_ci = wilson_ci(clean_fp, clean_total)
    n_cases = len(per_case_records)
    act_acc = action_correct / n_cases if n_cases > 0 else 0.0
    act_ci = wilson_ci(action_correct, n_cases)
    abs_acc = abstention_correct / n_cases if n_cases > 0 else 0.0
    abs_ci = wilson_ci(abstention_correct, n_cases)
    cit_p, cit_r = compute_citation_precision_recall(
        predicted_citation_pairs, total_expected_for_citations
    )
    dual_rate = _ratio(total_dual_cited, total_predicted_for_dual)
    brier = compute_brier_score(confidences, outcomes)
    ece, ece_bins = compute_ece(confidences, outcomes, n_bins=10)
    post_hoc_report: PostHocCalibrationReport | None = None
    if calibration_fit is not None:
        cal_probs = apply_temperature(confidences, calibration_fit.temperature)
        cal_brier = compute_brier_score(cal_probs, outcomes)
        cal_ece, cal_bins = compute_ece(cal_probs, outcomes, n_bins=10)
        imp_brier = cal_brier < brier
        imp_ece = cal_ece < ece
        if imp_brier and imp_ece:
            verdict = (
                f"Improved out-of-sample on `{split}` (Brier {brier:.4f} -> {cal_brier:.4f}, "
                f"ECE {ece:.4f} -> {cal_ece:.4f}; T={calibration_fit.temperature:.4f} fitted "
                f"strictly on `{calibration_source_split}`, N={calibration_fit.train_n})."
            )
        elif imp_brier or imp_ece:
            verdict = (
                f"Mixed out-of-sample effect on `{split}` (Brier {brier:.4f} -> {cal_brier:.4f}, "
                f"ECE {ece:.4f} -> {cal_ece:.4f}; T={calibration_fit.temperature:.4f} fitted "
                f"strictly on `{calibration_source_split}`, N={calibration_fit.train_n})."
            )
        else:
            verdict = (
                f"Did NOT improve out-of-sample on `{split}` (Brier {brier:.4f} -> "
                f"{cal_brier:.4f}, ECE {ece:.4f} -> {cal_ece:.4f}; "
                f"T={calibration_fit.temperature:.4f})."
            )
        post_hoc_report = PostHocCalibrationReport(
            temperature=calibration_fit.temperature,
            fitted_on_split=calibration_source_split,
            fitted_train_n=calibration_fit.train_n,
            raw_brier=brier,
            calibrated_brier=cal_brier,
            raw_ece_10bin=ece,
            calibrated_ece_10bin=cal_ece,
            calibrated_bins=cal_bins,
            improved_brier=imp_brier,
            improved_ece=imp_ece,
            verdict=verdict,
        )
    avg_cost = sum(costs) / len(costs) if costs else 0.0

    return BenchmarkV2Metrics(
        provider=provider,
        split=split,
        total_cases=n_cases,
        template_families=sorted(families),
        language_counts=dict(sorted(lang_counts.items())),
        discrepancy_tp=total_tp,
        discrepancy_fp=total_fp,
        discrepancy_fn=total_fn,
        discrepancy_precision=round(precision, 4),
        discrepancy_recall=round(recall, 4),
        discrepancy_f1=round(f1, 4),
        discrepancy_f1_ci95=f1_ci,
        deterministic_accounting=det_metrics,
        semantic_only=sem_metrics,
        overall_discrepancy=overall_metrics,
        clean_total=clean_total,
        clean_fp=clean_fp,
        false_positive_rate=round(fpr, 4),
        false_positive_rate_ci95=fpr_ci,
        action_correct=action_correct,
        action_accuracy=round(act_acc, 4),
        action_accuracy_ci95=act_ci,
        citation_precision=cit_p,
        citation_recall=cit_r,
        dual_citation_rate=round(dual_rate, 4),
        abstention_correct=abstention_correct,
        abstention_accuracy=round(abs_acc, 4),
        abstention_accuracy_ci95=abs_ci,
        brier_score=brier,
        ece_10bin=ece,
        ece_bins=ece_bins,
        semantic_cases_total=semantic_total,
        semantic_cases_caught=semantic_caught,
        p50_latency_ms=round(_percentile(latencies, 0.50), 2),
        p95_latency_ms=round(_percentile(latencies, 0.95), 2),
        est_cost_per_1k_usd=round(avg_cost * 1000.0, 4),
        failures=failures,
        raw_confidences=confidences,
        raw_outcomes=outcomes,
        post_hoc_calibration=post_hoc_report,
    )


def format_benchmark_v2_markdown(m: BenchmarkV2Metrics) -> str:
    """Format benchmark_v2 metrics with 95% CIs and transparent per-bin ECE counts."""
    non_empty_bins = [b for b in m.ece_bins if b.count > 0]
    sparse_bins = [b for b in non_empty_bins if b.count < 10]
    lines = [
        f"# DocFlow-KZ `benchmark_v2` Evaluation (`--provider {m.provider}`, split=`{m.split}`)",
        "",
        f"- **Cases evaluated:** {m.total_cases} | "
        f"**Templates:** `{', '.join(m.template_families)}`",
        f"- **Languages:** `{m.language_counts}`",
        "",
        "## Headline Metrics (with 95% Confidence Intervals)",
        "",
        "| Metric | Value | 95% CI / Raw Counts |",
        "| :--- | ---: | :--- |",
        f"| `discrepancy_precision` | `{m.discrepancy_precision:.4f}` | "
        f"TP={m.discrepancy_tp}, FP={m.discrepancy_fp} |",
        f"| `discrepancy_recall` | `{m.discrepancy_recall:.4f}` | "
        f"TP={m.discrepancy_tp}, FN={m.discrepancy_fn} |",
        f"| `discrepancy_f1` | `{m.discrepancy_f1:.4f}` | "
        f"95% bootstrap CI `[{m.discrepancy_f1_ci95[0]:.4f}, {m.discrepancy_f1_ci95[1]:.4f}]` |",
        f"| `false_positive_rate` (clean pairs) | `{m.false_positive_rate:.4f}` | "
        f"{m.clean_fp}/{m.clean_total}, Wilson 95% CI "
        f"`[{m.false_positive_rate_ci95[0]:.4f}, {m.false_positive_rate_ci95[1]:.4f}]` |",
        f"| `action_accuracy` | `{m.action_accuracy:.4f}` | "
        f"{m.action_correct}/{m.total_cases}, Wilson 95% CI "
        f"`[{m.action_accuracy_ci95[0]:.4f}, {m.action_accuracy_ci95[1]:.4f}]` |",
        f"| `citation_precision` (verified dual) | `{m.citation_precision:.4f}` | - |",
        f"| `citation_recall` (verified dual) | `{m.citation_recall:.4f}` | - |",
        f"| `dual_citation_rate` | `{m.dual_citation_rate:.4f}` | - |",
        f"| `abstention_accuracy` | `{m.abstention_accuracy:.4f}` | "
        f"{m.abstention_correct}/{m.total_cases}, Wilson 95% CI "
        f"`[{m.abstention_accuracy_ci95[0]:.4f}, {m.abstention_accuracy_ci95[1]:.4f}]` |",
        f"| `semantic_conflict_recall` | "
        f"`{(m.semantic_cases_caught / max(m.semantic_cases_total, 1)):.4f}` | "
        f"{m.semantic_cases_caught}/{m.semantic_cases_total} |",
        f"| `brier_score` | `{m.brier_score:.4f}` | lower is better (0.0 = perfect) |",
        f"| `ece_10bin` | `{m.ece_10bin:.4f}` | "
        f"{len(non_empty_bins)} populated bin(s), {len(sparse_bins)} bin(s) with n<10 |",
        f"| `p50_latency_ms` | `{m.p50_latency_ms:.2f} ms` | - |",
        f"| `p95_latency_ms` | `{m.p95_latency_ms:.2f} ms` | - |",
        f"| `est_cost_per_1k_usd` | `${m.est_cost_per_1k_usd:.4f}` | - |",
        "",
        "## Separated F1 Breakdown (Deterministic Accounting vs Semantic-Only vs Overall)",
        "",
        "| Subgroup | Cases | Precision | Recall | F1 | 95% Bootstrap CI | Raw TP / FP / FN |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for sg in (m.deterministic_accounting, m.semantic_only, m.overall_discrepancy):
        lines.append(
            f"| `{sg.name}` | {sg.cases} | `{sg.precision:.4f}` | `{sg.recall:.4f}` | "
            f"`{sg.f1:.4f}` | `[{sg.f1_ci95[0]:.4f}, {sg.f1_ci95[1]:.4f}]` | "
            f"{sg.tp} / {sg.fp} / {sg.fn} |"
        )
    lines.extend(
        [
            "",
            "## 10-Bin Confidence Calibration Breakdown (with Per-Bin `n_bin`)",
            "",
            "> **Caveat:** Confidence scores are reported transparently with per-bin sample "
            "counts. Do NOT interpret sparse bins (`n_bin < 10`) or rule-based mock scores as "
            "calibrated probability estimates.",
            "",
            "| Bin | `n_bin` | Avg Confidence | Empirical Accuracy | `|Conf - Acc|` |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for b in m.ece_bins:
        lines.append(
            f"| `[{b.bin_low:.1f}, {b.bin_high:.1f}]` | {b.count} | "
            f"`{b.avg_confidence:.4f}` | `{b.avg_accuracy:.4f}` | `{b.gap:.4f}` |"
        )
    if m.post_hoc_calibration is not None:
        ph = m.post_hoc_calibration
        lines.extend(
            [
                "",
                "## Out-of-Sample Post-Hoc Temperature Scaling "
                f"(T=`{ph.temperature:.4f}`, fitted strictly on `{ph.fitted_on_split}` "
                f"N={ph.fitted_train_n})",
                "",
                f"- **Verdict:** {ph.verdict}",
                "",
                "| Metric | Raw | Post-Hoc Calibrated | Delta |",
                "| :--- | ---: | ---: | ---: |",
                f"| `brier_score` | `{ph.raw_brier:.4f}` | `{ph.calibrated_brier:.4f}` | "
                f"`{ph.calibrated_brier - ph.raw_brier:+.4f}` |",
                f"| `ece_10bin` | `{ph.raw_ece_10bin:.4f}` | `{ph.calibrated_ece_10bin:.4f}` | "
                f"`{ph.calibrated_ece_10bin - ph.raw_ece_10bin:+.4f}` |",
                "",
                "| Calibrated Bin | `n_bin` | Avg Calibrated Conf | Empirical Acc | "
                "`|Conf - Acc|` |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for b in ph.calibrated_bins:
            lines.append(
                f"| `[{b.bin_low:.1f}, {b.bin_high:.1f}]` | {b.count} | "
                f"`{b.avg_confidence:.4f}` | `{b.avg_accuracy:.4f}` | `{b.gap:.4f}` |"
            )
    if m.failures:
        lines.extend(["", f"## Case Mismatches ({len(m.failures)})", ""])
        for item in m.failures[:30]:
            lines.append(
                f"- `{item['case_id']}` ({item['split']}, {item['lang']}): "
                f"{'; '.join(item['reasons'])}"
            )
        if len(m.failures) > 30:
            lines.append(f"- ... ({len(m.failures) - 30} additional mismatches omitted)")
    return "\n".join(lines) + "\n"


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
        "## 2. Policy Retrieval Stage (34 KZ Compliance Clauses + 6 Negative Queries)",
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
        "--suite",
        choices=("classic", "v2", "both"),
        default="classic",
        help="Evaluation suite: classic (default), v2 (120-case benchmark_v2), or both.",
    )
    parser.add_argument(
        "--split",
        choices=("all", "dev", "calibration", "holdout", "cal_holdout"),
        default="all",
        help="Split for --suite v2 (default: all).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of cases for --suite v2.",
    )
    parser.add_argument(
        "--checkpoint-file",
        type=Path,
        default=None,
        help="Optional JSONL checkpoint file for resumable --suite v2 runs.",
    )
    parser.add_argument(
        "--save-calibration-params",
        type=Path,
        default=None,
        help="Fit temperature T on this split (ONLY use with --split calibration) and save JSON.",
    )
    parser.add_argument(
        "--calibration-params",
        type=Path,
        default=None,
        help="Load fitted temperature T JSON (from calibration split) to evaluate out-of-sample.",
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
    cal_fit: CalibrationFit | None = None
    cal_source_split = "calibration"
    if args.calibration_params is not None:
        raw_cal = json.loads(args.calibration_params.read_text(encoding="utf-8"))
        cal_source_split = str(raw_cal.get("fitted_on_split", "calibration"))
        cal_fit = CalibrationFit(
            temperature=float(raw_cal["temperature"]),
            objective=raw_cal.get("objective", "nll"),
            train_n=int(raw_cal.get("train_n", 0)),
            raw_brier=float(raw_cal.get("raw_brier", 0.0)),
            fitted_brier=float(raw_cal.get("fitted_brier", 0.0)),
            raw_nll=float(raw_cal.get("raw_nll", 0.0)),
            fitted_nll=float(raw_cal.get("fitted_nll", 0.0)),
        )

    if args.suite == "v2":
        v2_metrics = asyncio.run(
            evaluate_benchmark_v2(
                provider=args.provider,
                split=args.split,
                limit=args.limit,
                checkpoint_file=args.checkpoint_file,
                calibration_fit=cal_fit,
                calibration_source_split=cal_source_split,
            )
        )
        if args.save_calibration_params is not None:
            if args.split != "calibration":
                raise SystemExit(
                    "Refusing to fit calibration on non-calibration split "
                    f"'{args.split}' (leak-free rule requires --split calibration)."
                )
            fitted = fit_temperature(
                v2_metrics.raw_confidences,
                v2_metrics.raw_outcomes,
                objective="nll",
            )
            args.save_calibration_params.parent.mkdir(parents=True, exist_ok=True)
            args.save_calibration_params.write_text(
                json.dumps(
                    {**asdict(fitted), "fitted_on_split": args.split},
                    indent=2,
                ),
                encoding="utf-8",
            )
        v2_md = format_benchmark_v2_markdown(v2_metrics)
        print(v2_md)
        if args.output_md is not None:
            args.output_md.parent.mkdir(parents=True, exist_ok=True)
            args.output_md.write_text(v2_md, encoding="utf-8")
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(asdict(v2_metrics), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return 0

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
    v2_metrics_extra: BenchmarkV2Metrics | None = None
    if args.suite == "both":
        v2_metrics_extra = asyncio.run(
            evaluate_benchmark_v2(
                provider=args.provider,
                split=args.split,
                limit=args.limit,
                checkpoint_file=args.checkpoint_file,
            )
        )
        report_md = report_md + "\n---\n\n" + format_benchmark_v2_markdown(v2_metrics_extra)

    print(report_md)

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(report_md, encoding="utf-8")
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(bundle)
        if v2_metrics_extra is not None:
            payload["benchmark_v2"] = asdict(v2_metrics_extra)
        args.output_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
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
    "BenchmarkV2Metrics",
    "CalibrationBin",
    "ClassificationMetrics",
    "EvalMetrics",
    "FullEvalBundle",
    "NuancedEvalMetrics",
    "PostHocCalibrationReport",
    "ReconciliationEvalMetrics",
    "SubgroupF1Metrics",
    "bootstrap_f1_ci",
    "check_ci_gates",
    "check_full_ci_gates",
    "compute_brier_score",
    "compute_citation_precision_recall",
    "compute_classification_metrics",
    "compute_ece",
    "compute_subgroup_f1",
    "evaluate_benchmark_v2",
    "evaluate_benign_clauses",
    "evaluate_fixtures",
    "evaluate_nuanced_contracts",
    "evaluate_reconciliation_pairs",
    "format_benchmark_v2_markdown",
    "format_full_eval_markdown",
    "format_markdown_report",
    "run_full_eval",
    "wilson_ci",
]


if __name__ == "__main__":
    raise SystemExit(main())
