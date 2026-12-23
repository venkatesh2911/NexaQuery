# NexaQuery Project-Owned Datasets

Version: `1.0.0` (seed collection date: `2026-12-23`)

All datasets in this directory are repository-owned, lightweight, pure-text educational seed datasets created specifically for NexaCore offline training, held-out evaluation, and multi-domain retrieval. No copyrighted bulk corpora or fabricated pricing claims are included.

## Structure
- `training/`: `intent_classification/`, `domain_classification/`, `question_understanding/`, `query_planning/`, `retrieval_ranking/`, `answer_validation/`
- `evaluation/`: `held_out_questions/`, `domain_benchmarks/`, `hybrid_benchmarks/` (strictly disjoint from training splits)
- `knowledge/`: 12 extensible domain packs (`aws`, `python`, `programming`, `mathematics`, `computer_science`, `databases`, `machine_learning`, `networking`, `cybersecurity`, `science`, `business`, `engineering`)

## Adding a New Domain Pack
Create `datasets/knowledge/<new_domain>/manifest.json` and `entries.jsonl`. `KnowledgeRegistry` discovers it automatically without modifying application code.

## Reproduction
```powershell
.\.venv\Scripts\python.exe scripts/build_seed_datasets.py
.\.venv\Scripts\python.exe scripts/validate_datasets.py
.\.venv\Scripts\python.exe scripts/train_nexacore.py
```
