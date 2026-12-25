# Policy Retrieval Benchmark (`evals/retrieval_benchmark.json`)

- **Corpus:** 34 KZ compliance policies (`POL-001`..`POL-034`)
- **Queries:** 34 paraphrased RU / KZ / EN positive queries + 6 out-of-scope negative queries

| Strategy | Recall@1 | Recall@3 | MRR@3 | Neg-Query FPR | Avg Latency | p95 Latency | Misses@3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical_only` | `0.9412` | `0.9706` | `0.9559` | `0.1667` (1/6) | 0.020 ms | 0.032 ms | 1 |
| `char_3gram_only` | `0.9412` | `0.9706` | `0.9559` | `0.3333` (2/6) | 0.625 ms | 0.715 ms | 1 |
| `fusion_rrf` | `1.0000` | `1.0000` | `1.0000` | `0.0000` (0/6) | 3.349 ms | 3.545 ms | 0 |
