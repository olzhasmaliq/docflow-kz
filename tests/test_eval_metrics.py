from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.run_eval import (  # noqa: E402
    check_full_ci_gates,
    compute_classification_metrics,
    evaluate_nuanced_contracts,
    evaluate_reconciliation_pairs,
    format_full_eval_markdown,
    run_full_eval,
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
