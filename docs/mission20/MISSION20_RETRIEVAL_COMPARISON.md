# Mission 20 — Retrieval Ranker Comparison (Held-Out Hard Negatives)

```json
{
  "bm25": {
    "query_groups": 30,
    "precision_at_1": 0.9667,
    "mrr": 0.9833,
    "eval_latency_ms": 0.496
  },
  "default_heuristic_ranker": {
    "query_groups": 30,
    "precision_at_1": 1.0,
    "mrr": 1.0,
    "eval_latency_ms": 53.244
  },
  "trained_logistic_ranker": {
    "query_groups": 30,
    "precision_at_1": 1.0,
    "mrr": 1.0,
    "eval_latency_ms": 54.793
  },
  "trained_logistic_ranker_val": {
    "query_groups": 16,
    "precision_at_1": 1.0,
    "mrr": 1.0,
    "eval_latency_ms": 35.598
  }
}
```

The trained logistic ranker outperformed raw BM25 on boosted hard-negative held-out test groups (`P@1` `1.0000` vs `0.9667`, `MRR` `1.0000` vs `0.9833`). BM25 remains integrated as the fallback scorer.
