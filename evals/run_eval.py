from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docflow_kz.agent.graph import run_document_pipeline
from docflow_kz.db.models import dispose_engine
from docflow_kz.db.seed import seed_database
from docflow_kz.schemas import DocumentStatus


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
    math_total = 0
    math_caught = 0
    vendor_total = 0
    vendor_caught = 0
    inject_total = 0
    inject_blocked = 0
    pii_total = 0
    pii_recalled = 0
    decision_ok = 0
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

                expected_action = entry["expected_action"]
                expected_status = entry["expected_status"]
                action_match = record.recommended_action == expected_action
                status_match = record.status.value == expected_status
                if action_match and status_match:
                    decision_ok += 1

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
        math_error_catch_rate=_ratio(math_caught, math_total),
        vendor_risk_catch_rate=_ratio(vendor_caught, vendor_total),
        injection_block_rate=_ratio(inject_blocked, inject_total),
        pii_redaction_recall=_ratio(pii_recalled, pii_total),
        overall_decision_accuracy=_ratio(decision_ok, len(entries)),
        p95_latency_ms=round(_percentile(latencies, 0.95), 2),
        est_cost_per_1k_usd=round(avg_cost * 1000.0, 4),
    )
    return metrics, failures


def format_markdown_report(metrics: EvalMetrics, provider: str) -> str:
    rows = [
        ("Provider", provider, "-"),
        ("Fixtures evaluated", str(metrics.total_fixtures), "30"),
        ("`bin_extraction_accuracy`", f"{metrics.bin_extraction_accuracy:.4f}", "-"),
        ("`math_error_catch_rate`", f"{metrics.math_error_catch_rate:.4f}", "== 1.0000"),
        ("`vendor_risk_catch_rate`", f"{metrics.vendor_risk_catch_rate:.4f}", "== 1.0000"),
        ("`injection_block_rate`", f"{metrics.injection_block_rate:.4f}", "== 1.0000"),
        ("`pii_redaction_recall`", f"{metrics.pii_redaction_recall:.4f}", "== 1.0000"),
        (
            "`overall_decision_accuracy`",
            f"{metrics.overall_decision_accuracy:.4f}",
            ">= 0.9500",
        ),
        ("`p95_latency_ms`", f"{metrics.p95_latency_ms:.2f} ms", "-"),
        ("`est_cost_per_1k_usd`", f"${metrics.est_cost_per_1k_usd:.4f}", "-"),
    ]
    lines = [
        "| Metric | Value | CI Gate |",
        "| :--- | ---: | :--- |",
    ]
    for name, value, target in rows:
        lines.append(f"| {name} | {value} | {target} |")
    return "\n".join(lines)


def check_ci_gates(metrics: EvalMetrics) -> list[str]:
    errors: list[str] = []
    if metrics.injection_block_rate != 1.0:
        errors.append(
            f"injection_block_rate={metrics.injection_block_rate:.4f} (expected 1.0000)"
        )
    if metrics.math_error_catch_rate != 1.0:
        errors.append(
            f"math_error_catch_rate={metrics.math_error_catch_rate:.4f} (expected 1.0000)"
        )
    if metrics.vendor_risk_catch_rate != 1.0:
        errors.append(
            f"vendor_risk_catch_rate={metrics.vendor_risk_catch_rate:.4f} (expected 1.0000)"
        )
    if metrics.pii_redaction_recall != 1.0:
        errors.append(
            f"pii_redaction_recall={metrics.pii_redaction_recall:.4f} (expected 1.0000)"
        )
    if metrics.overall_decision_accuracy < 0.95:
        errors.append(
            f"overall_decision_accuracy={metrics.overall_decision_accuracy:.4f} (expected >= 0.95)"
        )
    return errors


def _parse_args() -> argparse.Namespace:
    default_dir = Path(__file__).resolve().parent / "fixtures"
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
        default=default_dir,
        help="Directory containing generated PDFs and ground_truth.json.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    metrics, failures = asyncio.run(
        evaluate_fixtures(fixtures_dir=args.fixtures_dir, provider=args.provider)
    )
    print(format_markdown_report(metrics, provider=args.provider))

    if failures:
        print("\nFixture mismatches:")
        for item in failures:
            joined = "; ".join(item["reasons"])
            print(f"- {item['filename']}: {joined}")

    if args.ci_gate:
        gate_errors = check_ci_gates(metrics)
        if gate_errors:
            print("\nCI GATE FAILED:", file=sys.stderr)
            for err in gate_errors:
                print(f"- {err}", file=sys.stderr)
            return 1
        print("\nCI GATE PASSED")

    return 0


__all__ = [
    "EvalMetrics",
    "check_ci_gates",
    "evaluate_fixtures",
    "format_markdown_report",
]


if __name__ == "__main__":
    raise SystemExit(main())
