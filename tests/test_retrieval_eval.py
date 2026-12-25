from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from docflow_kz.db.seed import SYNTHETIC_POLICIES  # noqa: E402
from evals.eval_retrieval import (  # noqa: E402
    DEFAULT_BENCHMARK_PATH,
    format_retrieval_markdown,
    run_retrieval_eval,
)


def test_expanded_policy_corpus_preserves_original_six_and_has_34_clauses() -> None:
    assert len(SYNTHETIC_POLICIES) == 34
    ids = [p["id"] for p in SYNTHETIC_POLICIES]
    assert len(set(ids)) == 34
    assert ids[:6] == ["POL-001", "POL-002", "POL-003", "POL-004", "POL-005", "POL-006"]


def test_retrieval_benchmark_meets_recall_and_mrr_gates() -> None:
    results = run_retrieval_eval(DEFAULT_BENCHMARK_PATH)
    by_name = {r.strategy: r for r in results}
    assert {"lexical_only", "char_3gram_only", "fusion_rrf"}.issubset(by_name.keys())

    fusion = by_name["fusion_rrf"]
    assert fusion.queries == 34
    assert fusion.negative_queries == 6
    assert fusion.recall_at_3 == 1.0
    assert fusion.mrr_at_3 >= 0.95
    assert fusion.negative_fp_rate == 0.0
    assert not any(m["id"] == "Q-16" for m in fusion.misses)

    report = format_retrieval_markdown(results, corpus_size=len(SYNTHETIC_POLICIES))
    assert "Recall@3" in report
    assert "MRR@3" in report
    assert "Neg-Query FPR" in report
