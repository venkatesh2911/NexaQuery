# NexaQuery: A Reliable AI-Powered Enterprise Chatbot for Hybrid Document Retrieval and Secure Database Querying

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

This is to certify that the project entitled **"NexaQuery: A Reliable AI-Powered Enterprise Chatbot for Hybrid Document Retrieval and Secure Database Querying"** is a bonafide record of work carried out by **`[STUDENT NAME]`** (`[REGISTER NUMBER]`) under the guidance of **`[GUIDE NAME]`**, in partial fulfillment of the requirements for the award of the degree of **Bachelor of Computer Applications (BCA)** at **`[COLLEGE / UNIVERSITY NAME]`** during **`[ACADEMIC YEAR]`**.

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

I, **`[STUDENT NAME]`** (`[REGISTER NUMBER]`), hereby declare that this project report entitled **"NexaQuery: A Reliable AI-Powered Enterprise Chatbot for Hybrid Document Retrieval and Secure Database Querying"** is my original work carried out under the supervision of **`[GUIDE NAME]`**, and has not been submitted elsewhere for any degree or diploma.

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

1. **AthenaGuard** — AST-based SQL validation (`sqlglot`), table/column allow-listing, alias-scoping checks, automatic `LIMIT` clamping (`0 < LIMIT <= 100`), per-invocation execution-record reset, and single-attempt controlled repair.
2. **NexaQuery Flow** — Deterministic multi-way routing (`GENERAL_CHAT`, `DOCUMENT`, `DATABASE`, `HYBRID`, `CLARIFICATION`, `UNSUPPORTED`), stateless client-carried clarification persistence, 6-state hybrid execution-contract tracking, multi-source evidence fusion, freshness classification, claim-level reference verification, and AWS Direct Bedrock Orchestration (`bedrock-agent-runtime.retrieve` + `/uc2` Action Lambda + `Converse`, avoiding the Bedrock Agents Classic onboarding cutoff).
3. **NexaQuery Verify** — Static dataset quality and provenance validation, automated evaluation (`102` + `12` cases) + 40-question comparative benchmark (`pending_human_review`), privacy-safe multi-process-locked JSONL/PostgreSQL feedback & approved-example learning, and optional local ONNX NLI (`cross-encoder/nli-deberta-v3-small`).

Local verification achieved **333/333 executed passing** checks (`335` total discovered with `2` opt-in live model tests skipped cleanly via `@unittest.skipUnless`), live `LocalOllamaModelProvider` (`qwen3.5:0.8b`) inference, **102/102** `eval_dataset.json` (`v1.5.0`) + **12/12** `answer_verification_suite` cases passing locally, **40/40** automated benchmark checks with full SQL/evidence/citation/security capture (`overall_human_review_status: pending_human_review` across auditable `review_history` + JSON/CSV/Markdown exports), verified Neon PostgreSQL preview schema migrations (`v1` + `v2`, `13` tables on `nexaquery-preview`), clean no-Docker CDK synthesis (`CDK_SYNTH_EXIT=0`, `120` CloudFormation resources, `cdk_nag` 0 errors), and healthy protected local Streamlit server startup (`HTTP 200 ok` on port `8502`). Live AWS execution and `cdk deploy` remain deferred (`InvalidClientTokenId` in AWS CLI preflight, Docker Engine offline, and estimated ~\$258–\$433+/month AWS baseline idle charges unapproved).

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
| Frontend UI | Streamlit `1.68.0`, Pillow `13.0.0`, Authlib `>=1.3.2` | Verified locally (`AppTest` + protected local server on port `8502`) |
| SQL Parser / Guard | `sqlglot` AST validation + stdlib fail-closed fallback | Verified locally & in isolated Lambda package |
| Local AI & Semantic NLI | Ollama `qwen3.5:0.8b` + optional ONNX `nli-deberta-v3-small` | Loopback Ollama & ONNX NLI verified (2 opt-in E2E tests skipped by default) |
| Workspaces & Cloud Persistence | SQLite + Neon PostgreSQL (`psycopg`), AES-256-GCM encrypted external DB QA | SQLite verified locally; Neon/Auth0 cloud runtime separated |
| Infrastructure as Code | AWS CDK (`aws-cdk-lib`, `cdk-nag`) + least-privilege IAM | Synthesized locally (`NEXAQUERY_CDK_NO_BUNDLING=1`); not deployed |
| Cloud AI & Data (Target) | Direct Bedrock KB (`retrieve`) + `Converse` + Action Lambda (`/uc2`), Athena WorkGroup (`100 MB` cutoff), OpenSearch Serverless | Mock-tested (`test_aws_orchestrator.py`); Live AWS `BLOCKED – no AWS account` |

## 11. Detailed Explanation of AthenaGuard

Implemented in `code/lambdas/action-lambda/athena_guard.py`, `build_query_engine.py`, `code/lambdas/action-lambda/index.py`, and `code/local_runtime/local_db.py`:
- Parses SQL using `sqlglot` (`dialect="athena"`).
- Rejects multiple statements, SQL line/block comments, `SELECT *`, `UNION`, DDL (`DROP`, `ALTER`, `CREATE`), DML (`INSERT`, `UPDATE`, `DELETE`), unauthorized tables/schemas, unauthorized columns (including alias-scoping bypasses in nested subqueries and CTEs), and invalid `LIMIT <= 0`.
- Injects `LIMIT 100` if omitted and clamps `LIMIT > 100` to `100`.
- Resets `last_record = None` at the start of `get_response()` and `GuardedSQLDatabase.run_sql()` to prevent stale record reuse.
- Classifies execution errors (`ErrorCategory`) and permits at most `max_repair_attempts=1` for repairable errors (never for permission or timeout errors), re-validating repaired SQL before execution.
- Infrastructure defense-in-depth in `code/code_stack.py`: enforces `NexaQueryAthenaWorkGroup` with `bytes_scanned_cutoff_per_query = 100 MB` and replaces legacy `AmazonAthenaFullAccess`/`AmazonBedrockFullAccess` managed policies on Action Lambda with least-privilege Glue Catalog, scoped Athena WorkGroup, scoped S3 result prefix, and Bedrock `InvokeModel` permissions.

## 12. Detailed Explanation of NexaQuery Flow

Implemented in `code/lambdas/invoke-lambda/flow_router.py`, `bedrock_orchestrator.py`, `evidence.py`, `evidence_engine.py`, `index.py`, and `code/local_runtime/local_engine.py`:
- **Deterministic Router:** `classify_query()` routes queries into `GENERAL_CHAT`, `DOCUMENT`, `DATABASE`, `HYBRID`, `CLARIFICATION`, or `UNSUPPORTED` (rejecting destructive SQL/natural-language intent, out-of-domain queries, and live Spot pricing requests).
- **AWS Direct Bedrock + AgentCore Compatibility:** `bedrock_orchestrator.py` (`ORCHESTRATION_MODE="direct"`) directly calls `bedrock-agent-runtime.retrieve`, invokes the `/uc2` Action Lambda, executes `HYBRID` lookups concurrently via `ThreadPoolExecutor(max_workers=2)`, and synthesizes cited answers via Bedrock `Converse` with deterministic extractive fallback. This avoids reliance on Amazon Bedrock Agents Classic (whose new onboarding cutoff is July 30, 2026) while keeping AWS integration modular for Bedrock AgentCore runtime adoption without introducing paid services.
- **Stateless Clarification:** `build_clarification_state()` and `validate_clarification_state()` carry context through the client payload, surviving Lambda cold starts and rejecting oversized/malformed state.
- **6-State Hybrid Execution Contract:** `extract_trace_observations()` and `_build_execution_summary()` track `requested`, `invocation_attempted`, `executed_successfully`, `returned_usable_evidence`, `failed`, and `returned_empty_result` for both `knowledge_base` and `athena_sql`.
- **Evidence Fusion & Grounding:** `fuse_evidence()` classifies multi-source observations into `CORROBORATED`, `CONFLICTING`, `INCOMPARABLE`, `SINGLE_SOURCE`, or `INSUFFICIENT`. `build_grounded_answer()` and `verify_claim_references()` ensure every claim cites valid observed evidence IDs.

## 13. Detailed Explanation of NexaQuery Verify

Implemented in `evaluation/dataset_validator.py`, `evaluation/eval_dataset.json`, `evaluation/run_eval.py`, `evaluation/benchmark_40.json`, `evaluation/run_benchmark_40.py`, `code/streamlit-app/feedback.py`, `code/lambdas/invoke-lambda/approved_examples.py`, and `code/local_runtime/nli_verifier.py`:
- **Dataset Validator:** Validates schema, types, duplicates, and anomalies in `ec2_pricing_762.csv` (`1,056` rows, `UNKNOWN` license/capture date), `ec2_pricing_refreshed.csv` (`1,288` `us-east-1` rows via `active_manifest.json` refreshed `2026-12-17`, `547` NULL Reserved rows, Spot excluded), `ec2_dg.zip` (`761` JSON docs, `651` unique AWS EC2 User Guide URLs, `1` skipped `.ipynb_checkpoints` artifact, `'Concent'` key typo warning, `UNKNOWN` license/capture date), and `eval_dataset.json` (`102` cases across 6 suites, `v1.5.0`).
- **Evaluation Runner (`run_eval.py`):** Reports per-route precision, recall, specificity, and confusion matrices (`30/30`), SQL validation TP/TN/FP/FN (`22/22`), evidence/grounding completeness (`9/9`), local document retrieval (`24/24`), local SQL execution (`15/15`), local hybrid execution (`2/2`), and answer verification (`12/12`), explicitly setting `live_aws_executed: false`.
- **40-Question Comparative Benchmark (`run_benchmark_40.py`, [NexaQuery_Benchmark_40_Report.md](NexaQuery_Benchmark_40_Report.md)):** Evaluates all 10 synopsis categories across 9 metrics (`routing_correctness`: `0.875 → 1.0`, `sql_validation_accuracy`: `0.7143 → 1.0`, `sql_execution_handling`: `0.775 → 1.0`, `repair_behavior_accuracy`: `0.775 → 1.0`, `structural_answer_correctness`: `0.3 → 1.0`, `citation_completeness`: `0.2 → 1.0`, `source_completeness`: `0.825 → 1.0`, avg local runtime `20.336 ms`, formula AWS cost estimate `$0.071 → $0.061`). All 40 cases currently carry `"human_review_status": "pending_human_review"`.
- **Feedback, Approved Examples & Optional ONNX NLI:** Stores ratings (`helpful`, `not_helpful`) and human-review statuses (`pending_review`, `reviewed_approved`, `reviewed_flagged`) with secret/PII redaction, RBAC approval, fail-closed approved-example persistence, and optional local ONNX NLI (`cross-encoder/nli-deberta-v3-small`).

## 14. Database, Workspaces and Evidence Handling

- **Structured Pricing:** Both the preserved static bundled CSV (`ec2_pricing_762.csv`, `1,056` rows, `0.0` Spot prices flagged unpopulated/unverified) and the activated `us-east-1` AWS Price List Bulk API snapshot (`ec2_pricing_refreshed.csv` / Neon PostgreSQL `ec2_pricing` view, `1,288` rows, `547` NULL Reserved prices rendered as `"Reserved pricing unavailable in source"`, Spot excluded) are validated cleanly.
- **Documentation & Multi-User Workspaces:** Static `ec2_dg.zip` (`761` JSON docs using `'Concent'`, `651` unique URLs) plus per-user `owner_user_id`-isolated Workspaces supporting multi-turn conversations, uploaded PDF/DOCX/TXT/MD/CSV documents (BM25 + SHA-256 dedupe), and encrypted read-only external SQLite/PostgreSQL DB QA.
- **Freshness & Provenance:** Classified as `current`, `historical`, `stale`, or `unknown` without inventing missing publication dates.

## 15. Security and Privacy Measures

- **SQL & DB Security:** `sqlglot` AST allow-listing, single-statement enforcement, alias-scoping checks, `LIMIT` clamping, Athena WorkGroup `100 MB` scan cutoff, and read-only SQLite URI / PostgreSQL session modes (`readonly=True`, `default_transaction_read_only`) with AES-256-GCM credential encryption (`workspace_db.py`).
- **Authentication & RBAC:** Scrypt password hashing, case-insensitive username canonicalization, hot-reloaded JSON/SQLite user stores, per-user workspace isolation, Auth0 OIDC role claim validation (`admin`, `lecturer`, `student`, fail-closed), and fail-closed cloud JWT gate (`_verify_cloud_request_identity()`).
- **Feedback Privacy & Concurrency:** `redact_sensitive_text()` redacts AWS keys, session tokens, passwords/tokens, 12-digit ARN account IDs, SSNs, and emails; `save_feedback()` enforces `review_status="pending_review"`; OS file locks + `os.fsync()` + atomic writes protect persistence.

## 16. Evaluation Methodology

Automated local evaluation combines structural deterministic checks (`run_eval.py`, `114` cases across 7 suites), dataset integrity checks (`dataset_validator.py`), mocked AWS Bedrock/Action Lambda orchestration tests (`tests/test_aws_orchestrator.py`), and a 40-question comparative benchmark (`run_benchmark_40.py`, comparing an unguarded simulated baseline against the implemented NexaQuery pipeline across 9 dimensions). Live AWS deployment cost/latency and manual human review sign-off are separated transparently from automated local metrics.

## 17. Testing Strategy, Results & Acceptance Classification Matrix

| Test Suite / Check | Scope | Result |
|---|---|---|
| `unittest discover -s tests` | AthenaGuard, Flow, Evidence fusion, Verify eval/feedback, Auth/RBAC, Workspaces/Docs/DB QA, Dual Operating Profiles, `LlamaCppLocalProvider` interface, Benchmark audit/export, `botocore.stub.Stubber` AWS checks, Streamlit `AppTest` | **335 tests discovered: 333 executed passing + 2 skipped** (`test_answer_generator.py:523` & `test_nli_verifier.py:408` opt-in live tests) |
| `LocalOllamaModelProvider.generate` | Real local Qwen (`qwen3.5:0.8b`) via `127.0.0.1:11434` (`is_live_aws=False`) | Executed & verified (`real_model_executed: True`) |
| `evaluation/run_eval.py` | Dataset validation + `102` `eval_dataset.json` (`v1.5.0`) + `12` answer verification cases | `1.0` across all 7 suites (`114/114`, `overall_passed: true`, exit code `0`) |
| `evaluation/dataset_validator.py` | Static EC2 CSV, refreshed CSV, `ec2_dg.zip`, `eval_dataset.json` | Passed (`exit code 0`, `ec2_pricing`: `VALID_WITH_WARNINGS`) |
| `evaluation/run_benchmark_40.py` & `benchmark_review.py` | 40-case comparative benchmark (`10` categories, `9` metrics) + manual review sheet | `40/40` improved checks passed locally (`overall_human_review_status: pending_human_review`, exit code `0`) |
| `cdk synth` (`NEXAQUERY_CDK_NO_BUNDLING=1`) | Full CloudFormation stack synthesis + `cdk_nag` `AwsSolutionsChecks` | `CDK_SYNTH_EXIT=0` (`0` `cdk_nag` errors) |
| Protected Local Server (`port 8502`) | `start_protected_local.ps1 -Port 8502` (`127.0.0.1`) | `HTTP 200 ok` on `/_stcore/health` |
| Static & Package Checks | `pip check`, `compileall -q code evaluation tests`, `git diff --check` | All exit code `0` |

### AWS Preflight & Target Cost Inventory (Before Any `cdk deploy`)

- **AWS CLI & Credentials:** `aws-cli/2.41.0` present; `aws sts get-caller-identity` returned `InvalidClientTokenId` (no active AWS account credentials). Docker Desktop daemon is not running (`dockerDesktopLinuxEngine` pipe unavailable).
- **Synthesized Infrastructure (`chatbot-stack`, `120` resources):** Includes `AWS::OpenSearchServerless::Collection` (~1–2 baseline OCUs at `$0.24/OCU-hr` ≈ `$175–$350.40/mo` idle classic floor unless scale-to-zero active), `2 × AWS::EC2::NatGateway` (`2 × $0.045/hr` ≈ `$65.70/mo` idle), `1 × AWS::ElasticLoadBalancingV2::LoadBalancer` (`$0.0225/hr` ≈ `$16.43/mo` idle), `AWS::ECS::Service` (Fargate continuous vCPU/RAM), `AWS::KMS::Key`, and usage-billed Bedrock (`Converse`/`Retrieve`) + Athena (`$5.00/TB` scanned, capped at `100 MB`/query ≈ `$0.0005` max per query via `NexaQueryAthenaWorkGroup`). **This target stack is NOT zero-cost in AWS** and requires explicit user budget approval before any `cdk deploy`.

#### Cost-Reduced AWS Architecture Assessment (Original CDK Stack vs Cost-Reduced Target)

| Component | Original CDK (`code_stack.py`) | Est. Idle Cost / Month | Cost-Reduced Alternative | Reduced Idle Cost / Month | Trade-Off |
|---|---|---|---|---|---|
| Vector Search / Knowledge Base | `OpenSearchServerless::Collection` (`1–2` OCUs min) | `~$175–$350.40/mo` | Scale-to-zero vector tier / S3-backed vector store + local/lambda BM25 | `~$0` idle (S3 GB-month pennies) | Slightly higher cold-query latency (`100–400 ms`) vs sub-50 ms warm OCU SLA |
| VPC Egress Routing | `2 × AWS::EC2::NatGateway` (2 AZs) | `~$65.70/mo` | S3/DynamoDB Gateway Endpoints (`$0`) + Lambda outside VPC or public Fargate subnet w/ tight SG | `$0.00/mo` | Requires strict IAM + security group egress instead of private NAT routing |
| Public Load Balancer | `ElasticLoadBalancingV2::LoadBalancer` | `~$16.43/mo` | Lambda Function URL (TLS included) or Streamlit Community Cloud UI (`$0`) | `$0.00/mo` | Fewer ALB WAF/sticky routing knobs; ideal for MVP/academic scale |
| UI Compute | `ECS::Service` (Fargate continuous vCPU/RAM) | `~$15–$40+/mo` | On-demand AWS Lambda or Streamlit Community Cloud + Neon PostgreSQL | `$0.00/mo` | Cold start / container sleep after idle period |
| Structured Pricing SQL | `Glue Catalog` + `AthenaWorkGroup` (`100 MB` scan cap) | `$0` idle (`~$0.0005`/query) | Keep Athena (`$5/TB` w/ `100 MB` cap) or read-only PostgreSQL (`ec2_pricing` view synced from AWS Bulk API) | `$0` idle (`Neon Free` / Athena per-query) | PostgreSQL snapshot requires scheduled Bulk API refresh (`refresh_ec2_pricing.py`) |
| LLM & Audit Storage | `Bedrock` + `S3` + `KMS` | `~$0–$1/mo` idle | Keep on-demand `Bedrock Converse` / or Cloudflare Workers AI Free (`10k neurons/day`) | `$0` idle (usage-billed only) | External free LLM capped at daily quota vs pay-per-token Bedrock SLA |

- **Summary:** Replacing always-on OpenSearch Serverless OCUs, dual NAT Gateways, ALB, and continuous Fargate tasks reduces baseline idle burn from **`~$258–$433+/mo`** down to **`~$0–$1/mo` idle** (paying strictly for S3 storage and on-demand Bedrock/Athena queries) while preserving `AthenaGuard`, `NexaQuery Flow`, `NexaQuery Verify`, and full CDK IaC in `code/code_stack.py`.

### Cloud Inference Architecture (Cloudflare Workers AI Free Tier vs Local Ollama/llama.cpp)

- **Cloudflare Workers AI Free Tier (`@cf/meta/llama-3.2-3b-instruct`):** Adapted `CloudOpenAICompatibleProvider` (`code/local_runtime/answer_generator.py`) to call `https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/v1/chat/completions` using Bearer authentication (`CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `NEXAQUERY_CLOUD_LLM_PROVIDER=cloudflare_workers_ai`). Enforces bounded context (`12,000` chars), bounded output (`384` tokens), request timeout, transient 5xx retry (`max_retries=1`), strict HTTP `429` / error `3036` quota stop (`"Cloud AI daily free quota reached. Retry after the daily reset or use the separately labelled local compatibility profile."`), and zero Bedrock mislabeling.
- **On-Host CPU Alternative (`LlamaCppLocalProvider`):** Tested via mocked `llama_cpp` (`code/local_runtime/answer_generator.py`), intentionally excluded from `code/streamlit-app/requirements.txt` because `llama-cpp-python 0.3.38` on PyPI ships `.tar.gz` only (zero Python 3.13 `manylinux` wheels) and exceeds ~1 GB Streamlit Cloud free RAM.

### Project Acceptance Classification Matrix & Dual-Profile Architecture

| Requirement / Capability | Classification | Evidence / Exact Boundary |
|---|---|---|
| Dual Profiles (`LOCAL_AWS_COMPATIBLE` vs `AWS`) + 6 Shared Interfaces | **Locally verified** | `code/local_runtime/service_interfaces.py`, `object_storage.py`, `tests/test_profiles_and_aws_stubber.py` |
| AthenaGuard AST validation, `LIMIT` clamping, 1-shot repair | **Locally verified** | Unit/adversarial tests + `22/22` eval + `benchmark_40` |
| NexaQuery Flow routing (`DOCUMENT`, `DATABASE`, `HYBRID`, `CLARIFICATION`, `GENERAL_CHAT`, `UNSUPPORTED`) | **Locally verified** | Unit tests + `30/30` eval + `AppTest` + `40/40` benchmark |
| 6-state source tracking, fusion & claim verification | **Locally verified** | `9/9` evidence + `12/12` answer verification suites |
| Protected Local Auth & RBAC (`admin`, `lecturer`, `student`) | **Locally verified** | `tests/test_auth_isolation.py` + `port 8502` server |
| Multi-user Workspaces, Local Object Store, Docs BM25 & Read-Only DB QA | **Locally verified** | `tests/test_master_platform.py`, `tests/test_profiles_and_aws_stubber.py` |
| Live Local Ollama (`qwen3.5:0.8b`) Inference | **Locally verified** | Direct loopback execution (`real_model_executed: True`, `is_live_aws: False`) |
| AWS API Serialization & Direct Bedrock Orchestrator | **Stubber / Mock-tested** | `botocore.stub.Stubber` + mocks (`bedrock-agent-runtime`, `bedrock-runtime`, `s3`, `glue`, `athena`, `lambda`) |
| Least-privilege IAM + Athena WorkGroup (`100 MB` cutoff) CDK | **Locally verified (synth)** | `CDK_SYNTH_EXIT=0` (`NEXAQUERY_CDK_NO_BUNDLING=1`); no `cdk deploy` |
| Non-AWS Cloud Sharing (Streamlit Cloud + Neon Postgres + Auth0 OIDC) | **Prepared (offline-verified)** | `cloud_profile.py`, `deploy/streamlit_cloud/README.md`; degrades to extractive locally because local Ollama is unreachable in cloud |
| 40-question comparative benchmark manual sign-off | **Pending human review** | `docs/NexaQuery_Benchmark_40_Manual_Review_Sheet.md` & Settings UI panel (`40/40` pending) |
| Live AWS Deployment (`cdk deploy`) & Bedrock/Athena runtime | **Deferred / Blocked** | Deferred AWS registration; AWS profile shows `NOT CONFIGURED` fail-closed |

## 18. Screenshots and Demonstration Artifacts

Representative screenshots and local UI verification guides are stored in the project walkthrough artifacts (covering Login & Workspace UI, Database pricing query, Hybrid query & verification panel, Clarification/Honest Rejection, and Feedback/Review diagnostics), matching the protected Streamlit server running on `http://127.0.0.1:8502`.

## 19. Known Limitations

1. **Live AWS Unavailable:** `Blocked` — no AWS account/credentials configured (`cdk deploy`, live Bedrock `Converse`/KB, live Glue/Athena, and OpenSearch runtime not executed externally).
2. **Docker Bundling Offline During Synth:** `NEXAQUERY_CDK_NO_BUNDLING=1` synthesizes the full template cleanly, whereas Docker image bundling for `PythonLayerVersion` and container Lambdas requires a running Docker daemon.
3. **Comparative Benchmark Review:** `benchmark_40.json` automated metrics pass `40/40`, while `"overall_human_review_status"` remains `"pending_human_review"`, and baseline/cost figures are simulated/formula-estimated rather than live AWS telemetry.
4. **Static Dataset Constraints:** `ec2_pricing_762.csv` and `ec2_dg.zip` have `UNKNOWN` license and capture dates; `0.0` Spot prices are unpopulated/unverified (`ec2_pricing_refreshed.csv` excludes Spot and leaves `547` unpopulated Reserved values as SQL `NULL`).

## 20. Future Scope

1. Deploy `chatbot-stack` via `cdk deploy` with Docker Desktop active in a provisioned AWS account (`us-east-1`) and configure ACM HTTPS + Cognito/OIDC JWT verification on the public ALB.
2. Complete manual proctor/reviewer sign-off on all 40 cases in `evaluation/benchmark_40.json` and evaluate optional Amazon Bedrock AgentCore Runtime adoption prior to the July 30, 2026 Agents Classic onboarding cutoff.
3. Add S3/DynamoDB/PostgreSQL shared approved-example persistence for production AWS Lambda containers.

## 21. Conclusion

NexaQuery achieves its authoritative synopsis goal—*"A Reliable AI-Powered Enterprise Chatbot for Hybrid Document Retrieval and Secure Database Querying"*—with dual operating profiles (`LOCAL_AWS_COMPATIBLE` and `AWS`) built around six clean shared interfaces, full offline execution via local Ollama/SQLite/BM25/ObjectStorage adapters, **333/333 executed passing tests (`335` total)**, **114/114 deterministic evaluation cases**, a **40-question comparative benchmark** (`pending_human_review` with auditable `review_history` and JSON/CSV/Markdown exports), verified Neon preview Postgres migrations (`13` tables), `botocore.stub.Stubber` AWS contract checks, and **clean no-Docker CDK synthesis (`120` resources, least-privilege IAM, explicit AWS preflight & cost inventory)**.

## 22. References

1. Amazon Web Services, *Amazon Bedrock User Guide, Knowledge Bases & Converse API Documentation*.
2. Amazon Web Services, *Amazon Athena SQL Reference & WorkGroup Cost Controls*.
3. `sqlglot` Python SQL Parser and Transpiler Documentation.
4. Streamlit Documentation (`1.68.0`), `AppTest` & Native OIDC (`st.login`).
5. Repository source files in `C:\venky\NexaQuery` (`athena_guard.py`, `flow_router.py`, `bedrock_orchestrator.py`, `evidence.py`, `evidence_engine.py`, `feedback.py`, `dataset_validator.py`, `run_eval.py`, `run_benchmark_40.py`, `code_stack.py`, `app.py`).

