# NexaQuery Mission 21 — Domain Classification & Six-Section Validation Report

- **Branch:** `team/core-integration` | **Base Commit:** `9585b0bb24db0b2ece9c7c00795a14daeaa918b1`
- **Status:** `LOCALLY VERIFIED` (all Mission 19, 20, and 21 changes remain uncommitted locally; no commit or push performed).

## 1. Domain Classification Improvement (v2 → v3)

### What Changed
- Built curated, non-template, multi-vocabulary training corpus **`datasets/training/domain_classification/domain_train_v3.jsonl`** (`312` examples across 12 domains + cross-domain multi-label items) and brand-new unseen multi-label benchmark **`datasets/evaluation/domain_benchmarks/domain_eval_m21.jsonl`** (`18` examples) via `scripts/build_domain_v3_m21.py`.
- Verified **0 data leakage** against both unchanged `domain_eval_v2.jsonl` (`n=180`) and `domain_eval_m21.jsonl` (`n=18`).
- Upgraded `code/nexacore/domain_classifier.py` with **word TF-IDF + character n-grams (3–5)** (`use_char_ngrams=True`, `char_weight=0.30`), backwards-compatible with older JSON artifacts.

### Ablation Results (Held-Out Only — `scripts/benchmark_domain_m21.py`)

| Configuration | `domain_eval_v2` (n=180) Primary Acc | `domain_eval_v2` Top-K Recall | `domain_eval_m21` (n=18) Primary Acc | `domain_eval_m21` All Labels Recalled | Train Time |
|---|---:|---:|---:|---:|---:|
| `m20_v2_word_only` (Mission 20 baseline) | `0.3611` | `0.3611` | `0.8333` | `0.4444` | `48.52 ms` |
| `m21_v3_word_only` (diverse corpus only) | `0.8167` | `0.8167` | `0.8889` | `0.5000` | `30.56 ms` |
| **`m21_v3_word_plus_char` (selected)** | **`0.8833`** | **`0.8833`** | **`0.8889`** | **`0.5000`** | **`126.36 ms`** |

Net lift on unchanged Mission 20 held-out benchmark (`n=180`): **`+0.5222`** (`0.3611` → `0.8833`).

## 2. Six-Section Real Application Validation (`scripts/verify_six_sections_m21.py`)

Executed via Streamlit `AppTest` with zero Ollama, zero cloud AI, and zero AWS credentials:
1. **Hybrid Intelligence:** `PASSED` — Flagship query returned `BOTH_EXECUTED`, `t3.micro`, `0.0104`, `errors=[]` (`218.787 ms`).
2. **Document Intelligence:** `PASSED` — `ws_doc_search_btn` executed cleanly with `errors=[]`.
3. **Database Intelligence:** `PASSED` — Valid `t3.micro` `SELECT` returned `0.0104`; `DROP TABLE ec2_pricing` blocked (`[SQL_VALIDATION_ERROR] Only SELECT queries are permitted; 'DROP' is rejected.`).
4. **Answer Evidence:** `PASSED` — Rendered `NexaCore Domain`, `BOTH_EXECUTED`, and structured `ec2_pricing` query plan JSON.
5. **AWS Service Status:** `PASSED` — Correctly reports `LOCAL` compatibility mode with no false live-AWS claim.
6. **Verification Dashboard:** `PASSED` — Caught and fixed a real bug (`NameError: name 'ROOT_DIR' is not defined` inside `_render_verification_dashboard_tab()` in `code/streamlit-app/app.py`). After fixing to `Path(__file__).resolve().parent.parent.parent`, `domain_primary_accuracy: 0.8833` and NexaCore telemetry rendered cleanly.

## 3. Reproduction Commands
```powershell
.\\.venv\\Scripts\\python.exe scripts/build_domain_v3_m21.py
.\\.venv\\Scripts\\python.exe scripts/benchmark_domain_m21.py
.\\.venv\\Scripts\\python.exe scripts/verify_six_sections_m21.py
```

## 4. Remaining Limitations
- Multi-label recall for *all* labels on hard cross-domain pairs (`domain_eval_m21`) is `0.5000`; adding a learned per-domain threshold or One-vs-Rest logistic classifier can raise secondary-domain recall further.
- Live Chrome browser UAT remains blocked by unavailable `DevToolsActivePort` / `chrome_devtools` MCP in this environment; all 6 sections were validated via Streamlit `AppTest`.
- Changes remain uncommitted locally awaiting approval to commit and push to `origin/team/core-integration`.
