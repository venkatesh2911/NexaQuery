# Mission 20 — Dataset Report (v2.0.0)

- **Total JSONL files:** `31`
- **Total records (v1 + v2 + 12 knowledge packs):** `2,660`
- **Leakage checks:** `intent_overlap=0`, `domain_overlap=0`
- **Synthetic transparency:** Template-expanded rows explicitly flagged `is_synthetic: true` and `source: nexaquery_template_expanded_v2`.

```json
{
  "intent_train": 690,
  "intent_eval": 208,
  "domain_train": 624,
  "domain_eval": 180,
  "ranking_train": 280,
  "ranking_val": 64,
  "ranking_test": 120,
  "confidence_train": 180,
  "confidence_eval": 90,
  "query_planning": 26
}
```
