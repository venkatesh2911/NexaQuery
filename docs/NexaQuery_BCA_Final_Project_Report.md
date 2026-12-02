# NexaQuery: Guarded, Evidence-Grounded Hybrid Cloud Assistant for EC2 Documentation and Pricing

**A Major Project Report**  
*Submitted in partial fulfillment of the requirements for the award of the degree of*  
**BACHELOR OF COMPUTER APPLICATIONS (BCA)**

| Field | Placeholder |
|---|---|
| **Student Name** | `[STUDENT NAME]` |
| **Register / Roll Number** | `[REGISTER NUMBER]` |
| **Department** | `[DEPARTMENT OF COMPUTER APPLICATIONS]` |
| **Institution** | `[COLLEGE / UNIVERSITY NAME]` |
| **Project Guide** | `[GUIDE NAME & DESIGNATION]` |
| **Academic Year** | `[ACADEMIC YEAR, e.g., 2025–2026]` |

---

## Certificate (Placeholder)

This is to certify that the project entitled **"NexaQuery: Guarded, Evidence-Grounded Hybrid Cloud Assistant for EC2 Documentation and Pricing"** is a bonafide record of work carried out by **`[STUDENT NAME]`** (`[REGISTER NUMBER]`) under the guidance of **`[GUIDE NAME]`**, in partial fulfillment of the requirements for the award of the degree of **Bachelor of Computer Applications (BCA)** at **`[COLLEGE / UNIVERSITY NAME]`** during **`[ACADEMIC YEAR]`**.

| | |
|---|---|
| **Signature of Project Guide** | **Signature of Head of Department** |
| `[GUIDE NAME]` | `[HOD NAME]` |
| Date: `[DATE]` | Date: `[DATE]` |

**External Examiners:**
1. `[EXAMINER 1 SIGNATURE & DATE]`
2. `[EXAMINER 2 SIGNATURE & DATE]`

---

## Declaration (Placeholder)

I, **`[STUDENT NAME]`** (`[REGISTER NUMBER]`), hereby declare that this project report entitled **"NexaQuery: Guarded, Evidence-Grounded Hybrid Cloud Assistant for EC2 Documentation and Pricing"** is my original work carried out under the supervision of **`[GUIDE NAME]`**, and has not been submitted elsewhere for any degree or diploma.

**Signature of Student:** `[SIGNATURE]`  
**Date:** `[DATE]`

---

## Table of Contents

| Section | Title | Page |
|---|---|---|
| — | Certificate, Declaration, Acknowledgement & Abstract | `[Page i–iv]` |
| 1–4 | Introduction, Problem Statement, Existing & Proposed System | `[Page 1]` |
| 5–10 | Objectives, Scope, Requirements, Architecture & Tech Stack | `[Page 4]` |
| 11–13 | AthenaGuard, NexaQuery Flow & NexaQuery Verify | `[Page 8]` |
| 14–16 | Database/Evidence Handling, Security/Privacy & Evaluation | `[Page 13]` |
| 17–18 | Testing Strategy, Actual Results & Demonstration Screenshots | `[Page 16]` |
| 19–22 | Known Limitations, Future Scope, Conclusion & References | `[Page 19]` |

---

## Acknowledgement (Placeholder)

I express my sincere gratitude to **`[PRINCIPAL / DIRECTOR NAME]`**, **`[HOD NAME]`**, and my project guide **`[GUIDE NAME]`** for their guidance and support throughout this BCA major project. I also thank the faculty members, my family, and friends for their encouragement.

---

## Abstract

Enterprise cloud assistants that combine unstructured documentation retrieval with structured SQL generation often suffer from unsafe SQL execution, ambiguous query routing, silent partial failures in multi-source answers, and unverified outputs lacking provenance. **NexaQuery** addresses these challenges on top of an AWS-architected EC2 Information and Pricing Chatbot through three cohesive engineering enhancements:

1. **AthenaGuard** — AST-based SQL validation (`sqlglot`), table/column allow-listing, alias-scoping checks, automatic `LIMIT` clamping, per-invocation execution-record reset, and single-attempt controlled repair.
2. **NexaQuery Flow** — Deterministic 5-way query routing (`DOCUMENT`, `DATABASE`, `HYBRID`, `CLARIFICATION`, `UNSUPPORTED`), stateless client-carried clarification persistence, 6-state hybrid execution-contract tracking, multi-source evidence fusion, freshness classification, and claim-level reference verification.
3. **NexaQuery Verify** — Static dataset quality and provenance validation, automated evaluation reporting precision/recall/specificity and confusion matrices, and privacy-safe, multi-process-locked JSONL user-feedback and human-review persistence integrated into the Streamlit frontend.

Local verification achieved **250/250** passing unit, mocked integration, and real Streamlit `AppTest` checks, **102/102** `eval_dataset.json` (`v1.5.0`) cases + **12/12** `answer_verification_suite` cases passing locally, and healthy local Streamlit server startup (`HTTP 200`). Live AWS deployment and runtime execution remain **`BLOCKED – AWS account unavailable`** (and local CDK `PythonLayerVersion` synthesis requires a running Docker daemon), and live LLM semantic answer accuracy is **`NOT VERIFIED`**.

---

## 1. Introduction

Organizations increasingly use conversational AI assistants to answer both qualitative questions (from technical manuals) and quantitative questions (from pricing tables). While Amazon Bedrock Agents, Knowledge Bases, and Amazon Athena provide the cloud building blocks for such assistants, relying solely on prompt instructions to control SQL safety, routing, and citation integrity introduces operational and academic risks. NexaQuery introduces deterministic guardrails, explicit routing, evidence fusion, and reproducible local verification around this architecture.

## 2. Problem Statement

The baseline chatbot architecture exhibited four key weaknesses:
1. **Unconstrained Text-to-SQL Execution:** LLM-generated SQL could include `DROP`, `DELETE`, `SELECT *`, unauthorized tables/columns, SQL comments, or unbounded scans without deterministic pre-execution validation.
2. **Implicit Prompt-Only Routing & Fragile State:** Relying purely on agent prompts for routing and in-memory dictionaries for clarification fails across Lambda cold starts and cannot reliably detect when one source in a hybrid query fails or is skipped.
3. **Unverified Evidence & Missing Provenance:** Contradictory, stale, or failed observations were not surfaced explicitly to users, and static snapshot limitations (such as unpopulated `0.0` Spot prices) could be misinterpreted.
4. **Absence of Evaluation & Feedback Safety:** There was no automated evaluation suite, no dataset integrity validator, and no privacy-redacted, concurrency-safe feedback review mechanism.

## 3. Existing System and Limitations

The existing baseline repository (`GenAI ChatBot with Amazon Bedrock Agent`) defines an AWS CDK stack (`chatbot-stack`) connecting a Streamlit UI on ECS Fargate to an Invoke Lambda, a Bedrock Agent, a Bedrock Knowledge Base (OpenSearch Serverless), and an Action Lambda using LlamaIndex and Amazon Athena. Its limitations included:
- No AST-level SQL allow-list or `LIMIT` enforcement prior to Athena execution.
- No deterministic router or stateless clarification persistence.
- No evidence fusion, conflict detection, or claim-to-evidence reference checks.
- No automated local evaluation or user feedback/review persistence.

## 4. Proposed System

NexaQuery preserves the existing AWS/CDK architecture and adds three integrated local reliability layers:
1. **AthenaGuard** (`code/lambdas/action-lambda/athena_guard.py`, `build_query_engine.py`, `index.py`)
2. **NexaQuery Flow** (`code/lambdas/invoke-lambda/flow_router.py`, `evidence.py`, `evidence_engine.py`, `index.py`)
3. **NexaQuery Verify** (`evaluation/dataset_validator.py`, `evaluation/eval_dataset.json`, `evaluation/run_eval.py`, `code/streamlit-app/feedback.py`, `code/streamlit-app/app.py`)

## 5. Project Objectives

1. Enforce strict read-only, allow-listed, `LIMIT`-bounded SQL validation before any database execution.
2. Route user queries deterministically across five explicit outcomes with stateless clarification support.
3. Track per-source execution status, evidence fusion, freshness, and claim-level citations transparently.
4. Validate bundled static datasets and evaluate Guard, Flow, and Evidence subsystems reproducibly.
5. Capture user feedback locally with secret/PII redaction, multi-process locking, and human-review tracking.

## 6. Scope

- **In Scope (Implemented & Verified Locally):** AthenaGuard SQL validation and repair control; Flow deterministic routing, stateless clarification, 6-state execution tracking, fusion, and claim grounding; Verify dataset validation, adversarial evaluation runner, privacy-safe multi-process feedback storage, and local Streamlit UI (`AppTest` + headless server).
- **Out of Scope / Blocked:** Live AWS deployment, live Bedrock Agent/Knowledge Base inference, live Athena queries (`BLOCKED – AWS account unavailable`), browser-level Selenium/Playwright automation, and live LLM semantic accuracy evaluation (`NOT VERIFIED`).

## 7. Functional Requirements

1. **FR-1:** Validate all generated SQL as single-statement `SELECT` queries over approved table (`ec2_pricing`) and columns, enforcing `0 < LIMIT <= 100`.
2. **FR-2:** Allow at most one controlled repair attempt on repairable execution errors, re-validating repaired SQL through AthenaGuard.
3. **FR-3:** Classify every query into `DOCUMENT`, `DATABASE`, `HYBRID`, `CLARIFICATION`, or `UNSUPPORTED`.
4. **FR-4:** Persist clarification context statelessly via client-carried `clarification_state` with schema/size validation.
5. **FR-5:** Record 6-state per-source execution details and surface partial/total failures, conflicts, and freshness in the UI.
6. **FR-6:** Validate bundled CSV/ZIP/evaluation datasets and output precision, recall, specificity, and confusion matrices.
7. **FR-7:** Store user ratings/comments in locked JSONL with secret/PII redaction and human-review status transitions.

## 8. Non-Functional Requirements

1. **Security:** Prevent SQL injection, privilege escalation in feedback APIs, and credential/PII leakage in feedback logs.
2. **Reliability:** Ensure multi-process concurrency safety via OS-level file locking and atomic file replacement; recover cleanly from corrupt/truncated JSONL lines.
3. **Transparency:** Never misrepresent static snapshots, mocked traces, or zero-valued Spot prices as live or free data.
4. **Maintainability:** Modular Python 3.13 codebase with zero external paid dependencies for local verification.

## 9. System Architecture

*(See [NexaQuery_Architecture_Diagrams.md](file:///C:/venky/NexaQuery/docs/NexaQuery_Architecture_Diagrams.md) for all five editable Mermaid diagrams: Overall Architecture, AthenaGuard Flow, NexaQuery Flow & Fusion, NexaQuery Verify Lifecycle, and End-to-End Query Sequence.)*

- **Implemented & Verified Locally:** Streamlit UI (`app.py`), `feedback.py`, `flow_router.py`, `evidence.py`, `evidence_engine.py`, `athena_guard.py`, `dataset_validator.py`, `run_eval.py`.
- **Verified with Mocked External Boundaries:** `invoke-lambda/index.py` (mocked Bedrock/S3), `GuardedSQLDatabase` (mocked LlamaIndex/Athena).
- **AWS-Dependent (Not Executed Locally):** Amazon Bedrock Agent, Bedrock Knowledge Base (OpenSearch Serverless), AWS Glue Catalog, Amazon Athena, ECS Fargate deployment.

## 10. Technology Stack

| Layer | Technology | Verification Status |
|---|---|---|
| Language & Runtime | Python 3.13 | Verified locally |
| Frontend UI | Streamlit `1.54.0` | Verified locally (`AppTest` + headless server) |
| SQL Parser / Guard | `sqlglot` `30.35.0` | Verified locally |
| Infrastructure as Code | AWS CDK (`aws-cdk-lib` `2.277.0`, `cdk-nag`) | Preserved; not deployed |
| Cloud AI & Data (Target) | Amazon Bedrock, OpenSearch Serverless, Glue, Athena, Lambda, S3, ECS | `BLOCKED – AWS account unavailable` |
| Local Persistence & Eval | Stdlib `json`, `csv`, `zipfile`, `msvcrt`/`fcntl`, `unittest` | Verified locally |

## 11. Detailed Explanation of AthenaGuard

Implemented in `code/lambdas/action-lambda/athena_guard.py`, `build_query_engine.py`, and `index.py`:
- Parses SQL using `sqlglot` (`dialect="athena"`).
- Rejects multiple statements, SQL line/block comments, `SELECT *`, `UNION`, DDL (`DROP`, `ALTER`, `CREATE`), DML (`INSERT`, `UPDATE`, `DELETE`), unauthorized tables/schemas, unauthorized columns (including alias-scoping bypasses in nested subqueries and CTEs), and invalid `LIMIT <= 0`.
- Injects `LIMIT 100` if omitted and clamps `LIMIT > 100` to `100`.
- Resets `last_record = None` at the start of `get_response()` and `GuardedSQLDatabase.run_sql()` to prevent stale record reuse.
- Classifies execution errors (`ErrorCategory`) and permits at most `max_repair_attempts=1` for repairable errors (never for permission or timeout errors), re-validating repaired SQL before execution.

## 12. Detailed Explanation of NexaQuery Flow

Implemented in `code/lambdas/invoke-lambda/flow_router.py`, `evidence.py`, `evidence_engine.py`, and `index.py`:
- **Deterministic Router:** `classify_query()` routes queries into `DOCUMENT`, `DATABASE`, `HYBRID`, `CLARIFICATION`, or `UNSUPPORTED` (rejecting out-of-domain queries and live Spot pricing requests).
- **Stateless Clarification:** `build_clarification_state()` and `validate_clarification_state()` carry context through the client payload, surviving Lambda cold starts and rejecting oversized/malformed state.
- **6-State Hybrid Execution Contract:** `extract_trace_observations()` and `_build_execution_summary()` track `requested`, `invocation_attempted`, `executed_successfully`, `returned_usable_evidence`, `failed`, and `returned_empty_result` for both `knowledge_base` and `athena_sql`.
- **Evidence Fusion & Grounding:** `fuse_evidence()` classifies multi-source observations into `CORROBORATED`, `CONFLICTING`, `INCOMPARABLE`, `SINGLE_SOURCE`, or `INSUFFICIENT`. `build_grounded_answer()` and `verify_claim_references()` ensure every claim cites valid observed evidence IDs.

## 13. Detailed Explanation of NexaQuery Verify

Implemented in `evaluation/dataset_validator.py`, `evaluation/eval_dataset.json`, `evaluation/run_eval.py`, and `code/streamlit-app/feedback.py`:
- **Dataset Validator:** Validates schema, types, duplicates, and anomalies in `ec2_pricing_762.csv` (`1,056` rows, `UNKNOWN` license/capture date), `ec2_dg.zip` (`761` JSON docs, `651` unique AWS EC2 User Guide URLs, `1` skipped `.ipynb_checkpoints` artifact, `'Concent'` key typo warning, `UNKNOWN` license/capture date), and `eval_dataset.json` (`102` cases across 6 suites, `v1.5.0`).
- **Evaluation Runner:** Reports per-route precision, recall, specificity, and `5×5` confusion matrix (`30/30`), SQL validation TP/TN/FP/FN (`22/22`), evidence/grounding completeness (`9/9`), local document retrieval (`24/24`), local SQL execution (`15/15`), local hybrid execution (`2/2`), and answer verification (`12/12`), while explicitly setting `live_aws_executed: false` and `semantic_answer_accuracy_verified: false`.
- **Feedback & Review Persistence:** Stores ratings (`helpful`, `not_helpful`) and human-review statuses (`pending_review`, `reviewed_approved`, `reviewed_flagged`) in JSONL with secret/PII redaction, duplicate suppression, and cross-process `.lock` synchronization.

## 14. Database and Evidence Handling

- Structured pricing data (`ec2_pricing_762.csv`) is a static snapshot (`1,056` rows, `9` columns). All `1,056` rows contain `0.0` in `Linux_Spot_Minimum_Cost_Hourly`, which is explicitly flagged as **unpopulated/unverified**—never free.
- Documentation (`ec2_dg.zip`) contains `761` valid JSON files using key `'Concent'` instead of `'Content'`, with `651` unique AWS documentation URLs.
- Freshness is classified as `current`, `historical`, `stale`, or `unknown` without inventing missing publication dates.

## 15. Security and Privacy Measures

- **SQL Security:** AST allow-list enforcement and `LIMIT` clamping prevent destructive or unbounded queries.
- **Feedback Privacy:** `redact_sensitive_text()` redacts AWS `AKIA`/`ASIA` access keys, `aws_secret_access_key`, `aws_session_token`, `x-amz-security-token`, `password`/`secret`/`api_key`/`token`, `Bearer` tokens, 12-digit ARN account IDs, SSNs, and email addresses across all persisted fields, while capping lengths (`500`/`1000`/`1000` chars).
- **Privilege Safety:** `save_feedback()` does not accept `review_status` or `reviewer_notes` parameters, enforcing `review_status="pending_review"`.
- **Concurrency & Recovery:** `_locked_feedback_file()` uses `threading.Lock` + OS `.lock` (`msvcrt.locking`/`fcntl.flock`), `os.fsync()`, and `_atomic_replace()`, while `load_feedback_with_diagnostics()` skips corrupt/truncated JSONL lines safely.

## 16. Evaluation Methodology

Evaluation is strictly deterministic and local (`evaluation_scope: "structural_and_deterministic_local_only"`). Metrics include per-class precision, recall, specificity, confusion matrices, and zero-support class handling. Structural claim-to-evidence reference checking is explicitly distinguished from live LLM semantic answer accuracy (`NOT VERIFIED`).

## 17. Testing Strategy and Actual Test Results

| Test Suite / Check | Scope | Result |
|---|---|---|
| `unittest discover -s tests -v` | Unit, AthenaGuard adversarial, Flow/clarification, Evidence fusion, Verify dataset/eval/feedback (multi-process `.lock`), Auth/RBAC, Observability/recovery, Approved examples & Lambda isolation, Mocked Lambda integration, Real Streamlit `AppTest` | **250 / 250 passed** in `63.970s` (`OK`, exit code `0`) |
| `evaluation/run_eval.py` | Dataset validation + `102` `eval_dataset.json` (`v1.5.0`) cases (`30` routing, `22` SQL, `9` evidence, `24` doc retrieval, `15` local SQL, `2` hybrid) + `12` answer verification cases | `1.0` across all 7 suites (`live_aws_executed: false`, `semantic_verification_performed: false`, exit code `0`) |
| `streamlit run ... --server.headless true --server.port 8632` | Real local Streamlit `1.54.0` server startup (`NEXAQUERY_MODE=LOCAL`) | `HTTP 200 ok` on `/_stcore/health` (exit code `0`) |
| Python AST & JSON Validation | `53` `.py` files + `cdk.json`, `artifacts_schema.json`, `eval_dataset.json` | `0` syntax errors, all JSON valid (exit code `0`) |

## 18. Screenshots and Demonstration Placeholders

1. **`[SCREENSHOT 1: Local Streamlit UI Startup & Static Snapshot Disclosure Banner]`**  
   *Required State:* Browser view of `http://localhost:8501` showing the header `"EC2 Developer Guide & Pricing Chatbot Demo"`, the static-snapshot caption (`dataset license/capture date: UNKNOWN`, `Zero Spot prices (0.0) are unpopulated/unverified, not free`), empty question input box, and `"New Conversation"` button.
2. **`[SCREENSHOT 2: Clarification Prompt & Follow-Up Resolution]`**  
   *Required State:* Chat history showing an ambiguous question (`"What is the price of an EC2 instance?"`), the system's clarification prompt, and the follow-up (`"t3.micro"`) resolving to `Route: DATABASE` with SQL citation.
3. **`[SCREENSHOT 3: Hybrid Response with Verification Metadata]`**  
   *Required State:* Chat response showing `Verification Metadata` with `Route: HYBRID`, `Sources: ...`, `Failed Sources` (on partial failure), `Fusion: CONFLICTING`, `Conflicts: DETECTED`, and `Freshness: stale`.
4. **`[SCREENSHOT 4: Feedback Submission & Human Review Summary JSON]`**  
   *Required State:* `"Helpful"` / `"Not Helpful"` buttons with `"Feedback recorded (pending human review)."` confirmation banner and expanded `"NexaQuery Verify – Human Review Summary"` JSON counts.
5. **`[SCREENSHOT 5: Terminal Output of evaluation/run_eval.py and 250/250 Test Suite]`**  
   *Required State:* PowerShell terminal showing `Ran 250 tests` (`OK`) and `evaluation/run_eval.py` JSON output with `live_aws_executed: false`, `semantic_verification_performed: false`, and `1.0` scores across all suites.

## 19. Known Limitations

1. **Live AWS Unavailable:** `BLOCKED – AWS account unavailable` (Bedrock Agent, Knowledge Base, Glue, Athena, and ECS runtime unverified).
2. **Semantic Accuracy:** `NOT VERIFIED` (`semantic_answer_accuracy_verified: false`).
3. **Static Snapshot Constraints:** `ec2_pricing_762.csv` and `ec2_dg.zip` have `UNKNOWN` license and capture dates; all `1,056` Spot prices are `0.0` (unpopulated/unverified).
4. **Browser Testing:** Real Streamlit `AppTest` and headless server health check were executed; interactive browser automation was not performed.

## 20. Future Scope

1. Deploy and execute end-to-end integration tests against a live AWS account.
2. Perform human-annotated semantic answer accuracy evaluation on live Bedrock responses.
3. Add automated Playwright/Selenium browser UI tests and live AWS Pricing API Spot-price integration.

## 21. Conclusion

NexaQuery demonstrates a rigorous, security-conscious architecture for hybrid RAG + Text-to-SQL assistants. Through **AthenaGuard**, **NexaQuery Flow**, and **NexaQuery Verify**, all local safety, routing, evidence-fusion, evaluation, privacy, and multi-process persistence guarantees are implemented and verified (`250/250` tests passing), with honest documentation of all AWS, Docker-bundling, and semantic-evaluation boundaries.

## 22. References

1. Amazon Web Services, *Amazon Bedrock User Guide & Agents Documentation* (target architecture reference).
2. Amazon Web Services, *Amazon Athena SQL Reference* (target SQL dialect).
3. `sqlglot` Python SQL Parser and Transpiler Documentation.
4. Streamlit Documentation, *AppTest (`streamlit.testing.v1.AppTest`)* (`1.54.0`).
5. Repository source files in `C:\venky\NexaQuery` (`athena_guard.py`, `flow_router.py`, `evidence.py`, `evidence_engine.py`, `feedback.py`, `dataset_validator.py`, `run_eval.py`, `app.py`).

