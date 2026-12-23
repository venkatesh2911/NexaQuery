# Mission 20 — Model Evaluation (Held-Out Only)

## Intent Classifier (Model A): Multinomial NB vs Centroid

- **Multinomial NB:** accuracy `0.6587`, macro-F1 `0.6431`, unsupported rejection `0.8889`
- **Centroid Baseline:** accuracy `0.6106`, macro-F1 `0.5622`

### Per-Class Metrics (NB)
```json
{
  "DOCUMENT": {
    "precision": 0.625,
    "recall": 0.8333,
    "f1": 0.7143,
    "support": 36
  },
  "DATABASE": {
    "precision": 0.6316,
    "recall": 0.3333,
    "f1": 0.4364,
    "support": 36
  },
  "HYBRID": {
    "precision": 0.5254,
    "recall": 0.8611,
    "f1": 0.6526,
    "support": 36
  },
  "GENERAL": {
    "precision": 0.7778,
    "recall": 0.3889,
    "f1": 0.5185,
    "support": 36
  },
  "CLARIFICATION": {
    "precision": 0.7826,
    "recall": 0.6429,
    "f1": 0.7059,
    "support": 28
  },
  "UNSUPPORTED": {
    "precision": 0.7805,
    "recall": 0.8889,
    "f1": 0.8312,
    "support": 36
  }
}
```

## Domain Classifier (Model B)

```json
{
  "total": 180,
  "primary_accuracy": 0.3333,
  "topk_recall": 0.3333,
  "per_domain_recall": {
    "aws": 0.7333,
    "business": 0.4,
    "computer_science": 0.2667,
    "cybersecurity": 0.4667,
    "databases": 0.2667,
    "engineering": 0.2667,
    "machine_learning": 0.2,
    "mathematics": 0.2667,
    "networking": 0.5333,
    "programming": 0.1333,
    "python": 0.0667,
    "science": 0.4
  }
}
```
