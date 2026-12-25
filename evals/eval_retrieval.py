"""Evaluate offline & optional embedding policy retrieval strategies (Recall@1, Recall@3, MRR@3)."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from docflow_kz.db.seed import SYNTHETIC_POLICIES  # noqa: E402
from docflow_kz.mcp_server.server import (  # noqa: E402
    FUSION_K,
    _char_ngrams,
    _cosine_similarity,
    _tokenize,
)

DEFAULT_BENCHMARK_PATH = Path(__file__).resolve().parent / "retrieval_benchmark.json"


@dataclass(frozen=True)
class RetrievalEvalResult:
    strategy: str
    queries: int
    recall_at_1: float
    recall_at_3: float
    mrr_at_3: float
    avg_latency_ms: float
    p95_latency_ms: float
    misses: list[dict[str, Any]]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def _corpus_text(policy: dict[str, str]) -> str:
    return f"{policy['title']} {policy['body']} {policy['keywords']}"


def _rank_lexical_bm25(
    query: str,
    policies: list[dict[str, str]],
    doc_tf: dict[str, Counter[str]],
    doc_len: dict[str, int],
    avg_dl: float,
    idf: dict[str, float],
) -> list[str]:
    q_tokens = _tokenize(query)
    k1 = 1.5
    b = 0.75
    scored: list[tuple[float, str]] = []
    for p in policies:
        pid = p["id"]
        tf = doc_tf[pid]
        dl = doc_len[pid]
        score = 0.0
        for tok in q_tokens:
            freq = tf.get(tok, 0)
            if freq <= 0:
                continue
            tok_idf = idf.get(tok, 0.0)
            denom = freq + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
            score += tok_idf * ((freq * (k1 + 1.0)) / denom)
        scored.append((score, pid))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [pid for _, pid in scored]


def _rank_char_3gram(
    query: str,
    policies: list[dict[str, str]],
    doc_ngrams: dict[str, Counter[str]],
) -> list[str]:
    q_vec = _char_ngrams(query, n=3)
    scored = [
        (_cosine_similarity(q_vec, doc_ngrams[p["id"]]), p["id"])
        for p in policies
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [pid for _, pid in scored]


def _rank_fusion_rrf(
    query: str,
    policies: list[dict[str, str]],
    doc_tokens_map: dict[str, set[str]],
    doc_ngrams: dict[str, Counter[str]],
) -> list[str]:
    """Matches docflow_kz.mcp_server.server.search_policy_clauses exactly."""
    q_tokens = set(_tokenize(query))
    q_vec = _char_ngrams(query, n=3)
    lexical_scores: list[tuple[float, str]] = []
    ngram_scores: list[tuple[float, str]] = []

    for p in policies:
        pid = p["id"]
        lex = float(len(q_tokens & doc_tokens_map[pid]))
        cos = _cosine_similarity(q_vec, doc_ngrams[pid])
        lexical_scores.append((lex, pid))
        ngram_scores.append((cos, pid))

    lexical_scores.sort(key=lambda item: (-item[0], item[1]))
    ngram_scores.sort(key=lambda item: (-item[0], item[1]))

    fusion: dict[str, float] = {p["id"]: 0.0 for p in policies}
    for rank, (score, pid) in enumerate(lexical_scores, start=1):
        if score > 0:
            fusion[pid] += 1.0 / (FUSION_K + rank)
    for rank, (score, pid) in enumerate(ngram_scores, start=1):
        if score > 0:
            fusion[pid] += 1.0 / (FUSION_K + rank)

    return sorted(fusion.keys(), key=lambda pid: (-fusion[pid], pid))


def _evaluate_ranker(
    strategy: str,
    queries: list[dict[str, Any]],
    rank_fn,
) -> RetrievalEvalResult:
    r1_hits = 0
    r3_hits = 0
    mrr_sum = 0.0
    latencies: list[float] = []
    misses: list[dict[str, Any]] = []

    for entry in queries:
        expected = set(entry["expected_policy_ids"])
        t0 = time.perf_counter()
        ranked = rank_fn(entry["query"])
        latencies.append((time.perf_counter() - t0) * 1000.0)

        top3 = ranked[:3]
        if top3 and top3[0] in expected:
            r1_hits += 1
        rr = 0.0
        for rank_idx, pid in enumerate(top3, start=1):
            if pid in expected:
                rr = 1.0 / rank_idx
                break
        if rr > 0:
            r3_hits += 1
            mrr_sum += rr
        else:
            misses.append(
                {
                    "id": entry["id"],
                    "lang": entry.get("lang", ""),
                    "expected": sorted(expected),
                    "got_top3": top3,
                    "query": entry["query"],
                }
            )

    n = len(queries) or 1
    return RetrievalEvalResult(
        strategy=strategy,
        queries=len(queries),
        recall_at_1=round(r1_hits / n, 4),
        recall_at_3=round(r3_hits / n, 4),
        mrr_at_3=round(mrr_sum / n, 4),
        avg_latency_ms=round(statistics.mean(latencies), 3) if latencies else 0.0,
        p95_latency_ms=round(_percentile(latencies, 0.95), 3),
        misses=misses,
    )


def _try_embedding_eval(
    queries: list[dict[str, Any]],
    policies: list[dict[str, str]],
) -> RetrievalEvalResult | None:
    """Optional dense semantic retrieval using local sentence-transformers when installed."""
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
    except ImportError:
        return None

    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    doc_texts = [_corpus_text(p) for p in policies]
    doc_embs = model.encode(doc_texts, normalize_embeddings=True)

    def _rank(query: str) -> list[str]:
        q_emb = model.encode([query], normalize_embeddings=True)[0]
        scored = [
            (float(sum(a * b for a, b in zip(q_emb, emb, strict=True))), p["id"])
            for p, emb in zip(policies, doc_embs, strict=True)
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [pid for _, pid in scored]

    return _evaluate_ranker("dense_embeddings_minilm", queries, _rank)


def run_retrieval_eval(
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    *,
    with_embeddings: bool = False,
) -> list[RetrievalEvalResult]:
    payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
    queries: list[dict[str, Any]] = payload["queries"]
    policies = list(SYNTHETIC_POLICIES)

    doc_tf: dict[str, Counter[str]] = {}
    doc_tokens_map: dict[str, set[str]] = {}
    doc_len: dict[str, int] = {}
    doc_ngrams: dict[str, Counter[str]] = {}
    df: Counter[str] = Counter()

    for p in policies:
        pid = p["id"]
        text = _corpus_text(p)
        toks = _tokenize(text)
        doc_tf[pid] = Counter(toks)
        tok_set = set(toks)
        doc_tokens_map[pid] = tok_set
        doc_len[pid] = len(toks)
        doc_ngrams[pid] = _char_ngrams(text, n=3)
        for tok in tok_set:
            df[tok] += 1

    num_docs = len(policies)
    avg_dl = sum(doc_len.values()) / max(num_docs, 1)
    idf = {
        tok: math.log(1.0 + (num_docs - freq + 0.5) / (freq + 0.5))
        for tok, freq in df.items()
    }

    results = [
        _evaluate_ranker(
            "lexical_only",
            queries,
            lambda q: _rank_lexical_bm25(q, policies, doc_tf, doc_len, avg_dl, idf),
        ),
        _evaluate_ranker(
            "char_3gram_only",
            queries,
            lambda q: _rank_char_3gram(q, policies, doc_ngrams),
        ),
        _evaluate_ranker(
            "fusion_rrf",
            queries,
            lambda q: _rank_fusion_rrf(q, policies, doc_tokens_map, doc_ngrams),
        ),
    ]

    if with_embeddings:
        emb_result = _try_embedding_eval(queries, policies)
        if emb_result is not None:
            results.append(emb_result)

    return results


def format_retrieval_markdown(results: list[RetrievalEvalResult], corpus_size: int) -> str:
    lines = [
        "# Policy Retrieval Benchmark (`evals/retrieval_benchmark.json`)",
        "",
        f"- **Corpus:** {corpus_size} KZ compliance policies (`POL-001`..`POL-{corpus_size:03d}`)",
        f"- **Queries:** {results[0].queries if results else 0} paraphrased RU / KZ / EN queries",
        "",
        "| Strategy | Recall@1 | Recall@3 | MRR@3 | Avg Latency | p95 Latency | Misses@3 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r.strategy}` | `{r.recall_at_1:.4f}` | `{r.recall_at_3:.4f}` | "
            f"`{r.mrr_at_3:.4f}` | {r.avg_latency_ms:.3f} ms | "
            f"{r.p95_latency_ms:.3f} ms | {len(r.misses)} |"
        )

    fusion = next((r for r in results if r.strategy == "fusion_rrf"), None)
    if fusion and fusion.misses:
        lines.extend(["", "## `fusion_rrf` Top-3 Misses", ""])
        for m in fusion.misses:
            lines.append(
                f"- **{m['id']} ({m['lang']})**: expected `{m['expected']}`, "
                f"got `{m['got_top3']}` — \"{m['query']}\""
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark DocFlow-KZ policy retrieval.")
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK_PATH,
        help="Path to retrieval_benchmark.json.",
    )
    parser.add_argument(
        "--with-embeddings",
        action="store_true",
        help="Also benchmark optional sentence-transformers dense retrieval if installed.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional path to write the Markdown report.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write JSON metrics.",
    )
    args = parser.parse_args()

    results = run_retrieval_eval(args.benchmark, with_embeddings=args.with_embeddings)
    md = format_retrieval_markdown(results, corpus_size=len(SYNTHETIC_POLICIES))
    print(md)

    if args.with_embeddings and not any(r.strategy.startswith("dense_") for r in results):
        print(
            "Note: --with-embeddings requested, but optional `sentence-transformers` "
            "is not installed in this environment."
        )

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
