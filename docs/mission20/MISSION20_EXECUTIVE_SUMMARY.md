# Mission 20 — Executive Summary

- **Branch:** `team/core-integration` | **Base Commit:** `9585b0bb24db0b2ece9c7c00795a14daeaa918b1`
- **Status:** `LOCALLY VERIFIED` (uncommitted; not `CLOUD DEPLOYED` / `CLOUD VERIFIED`)
- **Zero External LLM Dependency:** All NexaCore models run purely in Python stdlib with no Ollama, Bedrock, Hugging Face, or paid API calls.

## Key Outcomes
- **Datasets Expanded (v2.0.0):** `1,800` training examples + `662` held-out eval/val examples (`31` JSONL files, `2,660` total records, `0` leakage).
- **Intent Classifier (Model A):** Multinomial NB `acc=0.6587`, `macro_f1=0.6431`, `unsupported_rejection=0.8889` (vs Centroid `acc=0.6106`).
- **Domain Classifier (Model B):** 12-domain primary `acc=0.3333`, top-k recall `0.3333` on 180 unseen jargon concepts.
- **Query Planner (Model C):** **`26/26` (`1.0`)** including security catch & fix for `'Drop the ec2_pricing table.'`.
- **Retrieval Ranker (Model D):** Learned Logistic Ranker **`P@1=1.0`, `MRR=1.0`** vs BM25 **`P@1=0.9667`, `MRR=0.9833`** on 30 held-out hard-negative groups.
- **Confidence Estimator (Model E):** `acc=1.0`, `Brier=0.0281`, `FAR=0.0`, `FRR=0.0` on 90 held-out cases.
- **Hybrid Tests A–E + Flagship UI Query:** All 6 passed with real SQLite + real uploaded TXT/CSV documents (`BOTH_EXECUTED` / `DOCUMENT_ONLY_EXECUTED`), zero errors in Streamlit `AppTest`.
- **Peak Memory:** `8.02 MB`.

## Reproduction
```powershell
.\.venv\Scripts\python.exe scripts/expand_datasets_m20.py
.\.venv\Scripts\python.exe scripts/validate_datasets.py
.\.venv\Scripts\python.exe scripts/train_and_eval_m20.py
.\.venv\Scripts\python.exe scripts/verify_m20_e2e.py
```
