# Policy Retrieval Benchmark (`evals/retrieval_benchmark.json`)

- **Corpus:** 28 KZ compliance policies (`POL-001`..`POL-028`)
- **Queries:** 28 paraphrased RU / KZ / EN queries

| Strategy | Recall@1 | Recall@3 | MRR@3 | Avg Latency | p95 Latency | Misses@3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical_only` | `0.9286` | `0.9643` | `0.9464` | 0.025 ms | 0.032 ms | 1 |
| `char_3gram_only` | `0.9643` | `1.0000` | `0.9821` | 0.511 ms | 0.573 ms | 0 |
| `fusion_rrf` | `0.9286` | `0.9643` | `0.9464` | 0.542 ms | 0.615 ms | 1 |

## `fusion_rrf` Top-3 Misses

- **Q-16 (ru)**: expected `['POL-016']`, got `['POL-001', 'POL-005', 'POL-013']` — "Цена в тенге автоматически индексируется при росте курса доллара США более чем на 2%"
