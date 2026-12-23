# Mission 20 — Performance Report

```json
{
  "dataset_load_ms": 118.71,
  "intent_train_ms": 186.05,
  "domain_train_ms": 170.13,
  "ranker_train_ms": 1482.9,
  "confidence_train_ms": 1330.77,
  "intent_inf_ms_per_query": 0.2276,
  "domain_inf_ms_per_query": 0.2251,
  "peak_memory_mb": 8.02
}
```

All training and evaluation scripts execute in pure Python stdlib on CPU within seconds and `8.02 MB` peak traced memory.
