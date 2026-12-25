"""Side-by-side multi-model comparison harness across mock, Ollama, and OpenAI providers."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from docflow_kz.config import settings  # noqa: E402
from evals.run_eval import FullEvalBundle, run_full_eval  # noqa: E402


def _parse_target(spec: str) -> tuple[str, str | None]:
    provider, sep, model = spec.partition(":")
    provider = provider.strip().lower()
    if provider not in {"mock", "ollama", "openai"}:
        raise ValueError(f"Unsupported target provider in {spec!r}; use mock, ollama, or openai.")
    return provider, (model.strip() if sep and model.strip() else None)


async def run_comparison(
    targets: list[str],
    *,
    fixtures_dir: Path,
    heldout_dir: Path,
    reconcile_dir: Path,
    benign_clauses: Path,
) -> list[tuple[str, FullEvalBundle]]:
    orig_ollama_model = settings.ollama_model
    orig_llm_model = settings.llm_model
    rows: list[tuple[str, FullEvalBundle]] = []

    try:
        for spec in targets:
            provider, model = _parse_target(spec)
            if provider == "ollama" and model:
                settings.ollama_model = model
            elif provider == "openai" and model:
                settings.llm_model = model

            bundle = await run_full_eval(
                fixtures_dir=fixtures_dir,
                heldout_dir=heldout_dir,
                reconcile_dir=reconcile_dir,
                benign_clauses=benign_clauses,
                provider=provider,
            )
            label = f"{provider}:{model}" if model else provider
            rows.append((label, bundle))
    finally:
        settings.ollama_model = orig_ollama_model
        settings.llm_model = orig_llm_model

    return rows


def format_comparison_markdown(rows: list[tuple[str, FullEvalBundle]]) -> str:
    lines = [
        "# Multi-Model Evaluation Comparison",
        "",
        (
            "| Target | Extraction (BIN/Items) | Retrieval MRR@3 | Nuanced Risk F1 | "
            "Reconciliation F1 | Dual-Citation % | Benign FPR | p95 ms | $/1k docs |"
        ),
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, b in rows:
        ext = (
            f"{b.synthetic.bin_extraction_accuracy:.2f}/{b.synthetic.line_item_exact_rate:.2f}"
        )
        mrr = f"{b.retrieval_mrr_at_3:.4f}"
        nuanced_f1 = f"{b.nuanced.classification.f1:.4f}" if b.nuanced else "n/a"
        rec_f1 = f"{b.reconciliation.discrepancy_f1:.4f}" if b.reconciliation else "n/a"
        dual_pct = (
            f"{b.reconciliation.dual_citation_rate * 100:.1f}%" if b.reconciliation else "n/a"
        )
        benign_fpr = f"{b.benign_summary[2]:.4f}" if b.benign_summary else "n/a"
        p95 = f"{b.synthetic.p95_latency_ms:.1f}"
        cost = f"${b.synthetic.est_cost_per_1k_usd:.4f}"
        lines.append(
            f"| `{label}` | {ext} | `{mrr}` | `{nuanced_f1}` | `{rec_f1}` | "
            f"`{dual_pct}` | `{benign_fpr}` | {p95} | {cost} |"
        )

    lines.extend(["", "## Per-Target Error Summary", ""])
    for label, b in rows:
        lines.append(f"### `{label}`")
        lines.append(
            f"- Synthetic misses: {len(b.synthetic_failures)} | "
            f"Held-out misses: {len(b.heldout_failures)} | "
            f"Reconciliation misses: {len(b.reconciliation_failures)} | "
            f"Nuanced semantic misses: {len(b.nuanced_failures)}"
        )
        for item in b.nuanced_failures:
            lines.append(
                f"  - Nuanced miss `{item['filename']}` ({item['risk_type']}): "
                f"expected_risky=`{item['expected_risky']}`, "
                f"predicted=`{item['predicted_action']}`"
            )
        for item in b.reconciliation_failures:
            lines.append(
                f"  - Reconciliation miss `{item['pair_id']}`: {'; '.join(item['reasons'])}"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    evals_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Compare DocFlow-KZ evaluation metrics across multiple providers/models."
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["mock"],
        help="Target specs like `mock`, `ollama:qwen2.5:7b-instruct`, `openai:gpt-4o-mini`.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional path to save the comparison Markdown table.",
    )
    args = parser.parse_args()

    rows = asyncio.run(
        run_comparison(
            args.targets,
            fixtures_dir=evals_root / "fixtures",
            heldout_dir=evals_root / "heldout",
            reconcile_dir=evals_root / "reconciliation",
            benign_clauses=evals_root / "fixtures" / "benign_clauses.txt",
        )
    )
    md = format_comparison_markdown(rows)
    print(md)
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
