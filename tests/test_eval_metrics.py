from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.generate_benchmark_v2 import MANIFEST_PATH  # noqa: E402
from evals.run_eval import (  # noqa: E402
    bootstrap_f1_ci,
    check_full_ci_gates,
    compute_brier_score,
    compute_citation_precision_recall,
    compute_classification_metrics,
    compute_ece,
    compute_subgroup_f1,
    evaluate_benchmark_v2,
    evaluate_nuanced_contracts,
    evaluate_reconciliation_pairs,
    format_benchmark_v2_markdown,
    format_full_eval_markdown,
    run_full_eval,
    wilson_ci,
)


def test_compute_classification_metrics_math() -> None:
    m = compute_classification_metrics(
        y_true=[True, True, True, False, False],
        y_pred=[True, True, False, True, False],
    )
    assert (m.tp, m.fp, m.tn, m.fn) == (2, 1, 1, 1)
    assert m.precision == round(2 / 3, 4)
    assert m.recall == round(2 / 3, 4)
    assert m.f1 == round(2 / 3, 4)
    assert m.false_positive_rate == 0.5


@pytest.mark.asyncio
async def test_reconciliation_pairs_and_nuanced_eval_suites() -> None:
    reconcile_dir = REPO_ROOT / "evals" / "reconciliation"
    rec_metrics, rec_failures = await evaluate_reconciliation_pairs(
        reconcile_dir, provider="mock"
    )
    assert rec_metrics.total_pairs == 6
    assert rec_failures == []
    assert rec_metrics.discrepancy_f1 == 1.0
    assert rec_metrics.dual_citation_rate == 1.0
    assert rec_metrics.abstention_accuracy == 1.0

    # Mock baseline honestly misses nuanced semantic risks (0% FPR on hard negatives, <1.0 recall)
    nuanced_metrics, nuanced_failures = await evaluate_nuanced_contracts(
        reconcile_dir, provider="mock"
    )
    assert nuanced_metrics.classification.total == 6
    assert nuanced_metrics.classification.false_positive_rate == 0.0
    assert nuanced_metrics.classification.recall == 0.0
    assert len(nuanced_failures) == 4


@pytest.mark.asyncio
async def test_full_eval_bundle_and_markdown_output() -> None:
    bundle = await run_full_eval(
        fixtures_dir=REPO_ROOT / "evals" / "fixtures",
        heldout_dir=REPO_ROOT / "evals" / "heldout",
        reconcile_dir=REPO_ROOT / "evals" / "reconciliation",
        benign_clauses=REPO_ROOT / "evals" / "fixtures" / "benign_clauses.txt",
        provider="mock",
    )
    assert check_full_ci_gates(bundle) == []
    md = format_full_eval_markdown(bundle)
    assert "Policy Retrieval Stage" in md
    assert "Single-Doc Risk Classification" in md
    assert "Cross-Document Reconciliation" in md
    assert "Nuanced Semantic Misses" in md


def test_statistical_calibration_and_ci_helpers() -> None:
    lo, hi = wilson_ci(85, 100)
    assert 0.76 <= lo <= 0.78
    assert 0.90 <= hi <= 0.92
    assert wilson_ci(0, 0) == (0.0, 0.0)

    f1_lo, f1_hi = bootstrap_f1_ci([(1, 0, 0)] * 8 + [(0, 1, 1)] * 2)
    assert 0.0 <= f1_lo <= f1_hi <= 1.0

    brier = compute_brier_score([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert brier == 0.025

    ece, bins = compute_ece([0.95, 0.95, 0.15, 0.15], [1, 0, 0, 0], n_bins=10)
    assert len(bins) == 10
    assert sum(b.count for b in bins) == 4
    assert bins[9].count == 2
    assert bins[1].count == 2
    assert ece > 0.0

    cit_p, cit_r = compute_citation_precision_recall(
        [(True, True), (True, True), (False, True), (True, False)],
        total_expected=4,
    )
    assert cit_p == round(2 / 3, 4)
    assert cit_r == 0.5


def test_benchmark_v2_manifest_has_120_cases_and_disjoint_templates() -> None:
    import json

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    assert len(cases) == 120

    by_split: dict[str, set[str]] = {"dev": set(), "calibration": set(), "holdout": set()}
    split_counts = {"dev": 0, "calibration": 0, "holdout": 0}
    for c in cases:
        s = c["split"]
        split_counts[s] += 1
        by_split[s].add(c["template_family"])

    assert split_counts == {"dev": 20, "calibration": 30, "holdout": 70}
    # Strictly disjoint template families across dev, calibration, and holdout
    assert by_split["dev"].isdisjoint(by_split["calibration"])
    assert by_split["dev"].isdisjoint(by_split["holdout"])
    assert by_split["calibration"].isdisjoint(by_split["holdout"])


@pytest.mark.asyncio
async def test_benchmark_v2_dev_split_runs_cleanly_with_mock(tmp_path: Path) -> None:
    ckpt = tmp_path / "v2_dev_ckpt.jsonl"
    metrics = await evaluate_benchmark_v2(
        provider="mock",
        split="dev",
        checkpoint_file=ckpt,
    )
    assert metrics.total_cases == 20
    assert metrics.discrepancy_f1 >= 0.90
    assert metrics.false_positive_rate == 0.0
    assert metrics.abstention_accuracy == 1.0
    assert metrics.deterministic_accounting.f1 == 1.0
    assert metrics.semantic_only.tp == 0
    assert metrics.semantic_only.fn == 1
    assert metrics.semantic_only.f1 == 0.0
    assert metrics.overall_discrepancy.f1 == metrics.discrepancy_f1
    assert ckpt.exists()
    assert len(ckpt.read_text(encoding="utf-8").splitlines()) == 20
    md = format_benchmark_v2_markdown(metrics)
    assert "Separated F1 Breakdown" in md
    assert "`deterministic_accounting`" in md
    assert "`semantic_only`" in md
    assert "10-Bin Confidence Calibration Breakdown" in md
    assert "`n_bin`" in md


def test_compute_subgroup_f1_separates_deterministic_and_semantic() -> None:
    det = compute_subgroup_f1("deterministic_accounting", [(1, 0, 0), (1, 0, 0), (0, 0, 0)])
    assert (det.tp, det.fp, det.fn) == (2, 0, 0)
    assert det.f1 == 1.0

    sem = compute_subgroup_f1("semantic_only", [(1, 0, 0), (0, 1, 0), (0, 0, 1)])
    assert (sem.tp, sem.fp, sem.fn) == (1, 1, 1)
    assert sem.precision == 0.5
    assert sem.recall == 0.5
    assert sem.f1 == 0.5


def test_leak_free_temperature_scaling_reduces_out_of_sample_brier_and_ece() -> None:
    from docflow_kz.calibration import apply_temperature, fit_temperature

    # Synthetic overconfident predictions: model outputs ~0.95 when true accuracy is 0.75
    cal_confs = [0.95] * 24 + [0.85] * 6
    cal_outcomes = [1] * 18 + [0] * 6 + [1] * 4 + [0] * 2

    fit = fit_temperature(cal_confs, cal_outcomes, objective="nll")
    assert fit.train_n == 30
    assert fit.temperature > 1.0  # T > 1 softens overconfident log-odds
    assert fit.fitted_brier < fit.raw_brier
    assert fit.fitted_nll < fit.raw_nll

    # Evaluate strictly out-of-sample on an unseen holdout set with same overconfidence profile
    holdout_confs = [0.96] * 50 + [0.85] * 20
    holdout_outcomes = [1] * 38 + [0] * 12 + [1] * 14 + [0] * 6

    raw_brier = compute_brier_score(holdout_confs, holdout_outcomes)
    raw_ece, _ = compute_ece(holdout_confs, holdout_outcomes)

    scaled_holdout = apply_temperature(holdout_confs, fit.temperature)
    cal_brier = compute_brier_score(scaled_holdout, holdout_outcomes)
    cal_ece, _ = compute_ece(scaled_holdout, holdout_outcomes)

    assert cal_brier < raw_brier
    assert cal_ece < raw_ece
