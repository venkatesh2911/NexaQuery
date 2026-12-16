# NexaQuery Verify — 40-Question Comparative Benchmark Report

> **Benchmark Status:** `pending_human_review` (automated structural checks executed locally; manual human review sign-off for all 40 cases remains pending).  
> **Live AWS Execution:** `false` (no live Bedrock, OpenSearch Serverless, or Athena execution; baseline is a deterministic simulated model of the unguarded upstream pattern, and Improved NexaQuery executes against local SQLite + lexical EC2 KB + `AthenaGuard` + `NexaQuery Flow` + `NexaQuery Verify` + simulated fault-injection cases).  
> **Cost Methodology:** Formula estimate only (`Athena $5/TB` + `Bedrock ~1k tokens/query`); **not** live AWS billing.

---

## 1. Benchmark Overview & Category Distribution

Defined in [`evaluation/benchmark_40.json`](../evaluation/benchmark_40.json) and executed by [`evaluation/run_benchmark_40.py`](../evaluation/run_benchmark_40.py), producing [`evaluation/benchmark_40_results.json`](../evaluation/benchmark_40_results.json).

| Category | Case IDs | Count | Purpose |
|---|---|---:|---|
| `document_only` | B01–B06 | 6 | Qualitative AWS EC2 documentation lookup |
| `database_only` | B07–B12 | 6 | Quantitative Linux On-Demand / Reserved pricing SQL |
| `hybrid` | B13–B17 | 5 | Combined pricing SQL + documentation guidance |
| `ambiguous` | B18–B22 | 5 | Underspecified prompts requiring clarification before SQL |
| `invalid_sql_repair` | B23–B26 | 4 | Syntax error one-shot repair vs fail-closed multi-statement / `LIMIT 0` rejection |
| `unauthorized_query` | B27–B30 | 4 | Natural-language destructive prompts + disallowed table / `SELECT *` rejection |
| `empty_result` | B31–B33 | 3 | Zero-match SQL, empty KB hit, and unsupported 0.0 Spot pricing refusal |
| `permission_failure` | B34–B36 | 3 | Simulated IAM/permission error isolation without stack traces |
| `timeout` | B37–B38 | 2 | Simulated Athena timeout classification & graceful error handling |
| `incomplete_evidence` | B39–B40 | 2 | Partial failure preservation across `HYBRID` (`knowledge_base` or `athena_sql` failure) |
| **Total** | **B01–B40** | **40** | **100% covered locally; `pending_human_review`** |

---

## 2. Comparative Metrics Summary (9 Dimensions)

Values read verbatim from `evaluation/benchmark_40_results.json`:

| Metric | Original Baseline (Simulated) | Improved NexaQuery (Local + Guard/Flow/Verify) | Delta / Notes |
|---|---|---|---|
| **Total Cases** | `40` | `40` | Equal test set (`B01`–`B40`) |
| **Routing Correctness** | `0.875` (`35/40`) | `1.0` (`40/40`) | `+0.125` (+5 cases: clarification, destructive intent, Spot refusal) |
| **SQL Validation Accuracy** | `0.7143` | `1.0` | `+0.2857` (AST allowlisting & single-statement enforcement) |
| **SQL Execution Handling** | `0.775` (`31/40`) | `1.0` (`40/40`) | `+0.225` (typed error handling for timeout / permission / empty set) |
| **Repair Behavior Accuracy** | `0.775` (`31/40`) | `1.0` (`40/40`) | `+0.225` (at most 1 bounded repair vs unbounded/unvalidated retries) |
| **Structural Answer Correctness** | `0.3` (`12/40`) | `1.0` (`40/40`) | `+0.700` (deterministic schema + honest refusal + conflict/stale disclosure) |
| **Citation Completeness** | `0.2` (`8/40`) | `1.0` (`40/40`) | `+0.800` (sentence/claim evidence IDs vs un-cited baseline output) |
| **Source Completeness** | `0.825` (`33/40`) | `1.0` (`40/40`) | `+0.175` (explicit 6-state per-source attribution) |
| **Avg Response Time (ms)** | `0.002` ms *(in-memory stub)* | `20.336` ms *(real local SQLite/KB + verification)* | Baseline timing reflects an in-memory Python stub rather than real LLM/Athena execution |
| **Estimated AWS Cost (USD)** | `$0.071` *(formula estimate)* | `$0.061` *(formula estimate)* | `-14.1%` in formula estimate due to pre-execution routing (`CLARIFICATION`/`UNSUPPORTED`) avoiding wasted Athena/Bedrock calls |
| **Human Review Sign-Off** | N/A | `pending_human_review` | Candidate benchmark; awaits proctor/reviewer manual sign-off |

---

## 3. Honest Methodological Boundaries

1. **Baseline Simulation:** Upstream baseline numbers reflect deterministic simulation of the original unguarded architecture (no `AthenaGuard` AST validator, no deterministic 5-way clarification/destructive gate, no structured `[ev-*]` citation verifier).
2. **Real Local Execution vs Fault Simulation:** Categories `document_only`, `database_only`, `hybrid`, `ambiguous`, `unauthorized_query`, and `empty_result` execute against real local retrieval (`local_engine.py`, `local_db.py`, `document_retriever.py`, `flow_router.py`). `invalid_sql_repair` (`B23`), `permission_failure` (`B34`–`B36`), `timeout` (`B37`–`B38`), and `incomplete_evidence` (`B39`–`B40`) test real error-handling and `evidence_engine.py` contracts via controlled local fault injection (`evaluation/run_benchmark_40.py`).
3. **Human Review Required:** All 40 entries retain `"human_review_status": "pending_human_review"` and must not be represented as human-audited ground truth until signed off.

