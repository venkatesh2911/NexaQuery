# NexaQuery: A Reliable AI-Powered Enterprise Chatbot for Hybrid Document Retrieval and Secure Database Querying

> Extended from the AWS sample **GenAI ChatBot with Amazon Bedrock Agent** into a multi-user, workspace-isolated enterprise chatbot platform combining **AthenaGuard**, **NexaQuery Flow**, **NexaQuery Verify**, multi-format Knowledge Base ingestion, read-only external Database QA, local Ollama LLM (`qwen3.5:0.8b`) + ONNX NLI verification, and Neon PostgreSQL + Auth0 OIDC cloud readiness.

## Table of Contents

- [NexaQuery — Guarded, Evidence-Grounded Hybrid Cloud Assistant (EC2 Documentation & Pricing)](#nexaquery--guarded-evidence-grounded-hybrid-cloud-assistant-ec2-documentation--pricing)
  - [Table of Contents](#table-of-contents)
  - [NexaQuery Enhancements & Local Mode](#nexaquery-enhancements--local-mode)
  - [Running Locally & Evaluation Suite](#running-locally--evaluation-suite)
  - [Datasets, Provenance & Limitations](#datasets-provenance--limitations)
  - [Verification Status & Cloud Deployment Blockers](#verification-status--cloud-deployment-blockers)
  - [Prerequisites (AWS Deployment)](#prerequisites)
  - [Target technology stack](#target-technology-stack)
  - [Architecture](#architecture)
  - [Deployment](#deployment)
    - [Local development setup](#local-development-setup)
    - [Deploy to AWS](#deploy-to-aws)
    - [Cleanup](#cleanup)
  - [Useful CDK commands](#useful-cdk-commands)
  - [High-level Code Structure](#high-level-code-structure)
  - [Models](#models)
  - [Customize the chatbot with your own data](#customize-the-chatbot-with-your-own-data)

## Dual Operating Profiles & Local AWS-Compatible Architecture

NexaQuery preserves the full AWS CDK implementation while cleanly separating execution via shared Python interfaces ([`code/local_runtime/service_interfaces.py`](code/local_runtime/service_interfaces.py), [`code/local_runtime/object_storage.py`](code/local_runtime/object_storage.py), [`code/local_runtime/security.py`](code/local_runtime/security.py)) into two explicit profiles:

- **Profile A — `LOCAL_AWS_COMPATIBLE` (Default):** Runs completely offline without an AWS account, AWS credentials, or paid APIs. Displays `LOCAL COMPATIBILITY MODE — AWS services are represented by local adapters.`
- **Profile B — `AWS`:** Uses real AWS services (`Bedrock`, `S3`, `Glue`, `Athena`, `Lambda`) via direct Bedrock KB + `Converse` + Action Lambda orchestration (`bedrock_orchestrator.py`). Displays `AWS MODE — Real AWS services are used only when configured and verified.` When credentials or region configuration are absent, the UI displays **`AWS NOT CONFIGURED`** and fails closed rather than silently substituting local adapters.

| Shared Interface | Profile A (`LOCAL_AWS_COMPATIBLE`) | Profile B (`AWS`) | Key Difference / Boundary |
|---|---|---|---|
| `ModelProvider` | `LocalOllamaModelProvider` (Ollama `qwen3.5:0.8b` loopback + extractive fallback) | `BedrockModelProvider` (Bedrock `Converse`) | Local model runs offline on `127.0.0.1:11434`; never labeled as Bedrock |
| `ObjectStorageProvider` | `LocalObjectStorageProvider` (`data/local_object_store/`, SHA-256 + `.meta.json`) | `S3ObjectStorageProvider` (`boto3` S3) | Controlled local filesystem with path containment vs S3 buckets |
| `KnowledgeRetrievalProvider` | `LocalKnowledgeRetrievalProvider` (`ec2_dg.zip` lexical + Workspace BM25) | `BedrockKnowledgeRetrievalProvider` (Bedrock KB `retrieve`) | Lexical/BM25 over local snapshots & uploads vs OpenSearch Serverless embeddings |
| `SchemaCatalogProvider` | `LocalSchemaCatalogProvider` (SQLite `PRAGMA` + Workspace DB discovery) | `GlueSchemaCatalogProvider` (`boto3` Glue Catalog) | Local SQLite/Postgres metadata discovery vs AWS Glue Data Catalog |
| `SQLExecutionProvider` | `LocalSQLExecutionProvider` (Read-only SQLite/Postgres + `AthenaGuard`) | `AthenaSQLExecutionProvider` (Action Lambda `/uc2` + Athena) | Same `AthenaGuard` AST rules & 1-repair bound executed locally without billing |
| `OrchestrationProvider` | `LocalOrchestrationProvider` (`flow_router` + `local_engine`) | `AWSOrchestrationProvider` (`bedrock_orchestrator` direct parallel flow) | Same deterministic 5-way router & verify engine across both profiles |

## NexaQuery Enhancements & Local Mode

NexaQuery preserves the upstream AWS CDK architecture and adds three local reliability layers:

1. **AthenaGuard** (`code/lambdas/action-lambda/athena_guard.py`, `build_query_engine.py`, `code/local_runtime/local_db.py`) — `sqlglot` AST-based single-statement `SELECT`/`CTE` validation, `ec2_pricing` table and column allow-listing, alias-scoping checks, `0 < LIMIT <= 100` enforcement, and at most one controlled repair attempt.
2. **NexaQuery Flow** (`code/lambdas/invoke-lambda/flow_router.py`, `evidence.py`, `evidence_engine.py`, `bedrock_orchestrator.py`, `code/local_runtime/local_engine.py`) — Deterministic routing (`GENERAL_CHAT`, `DOCUMENT`, `DATABASE`, `HYBRID`, `CLARIFICATION`, `UNSUPPORTED`), stateless client-carried `clarification_state`, 6-state per-source tracking, multi-source evidence fusion, freshness classification, deterministic rule/lexical claim-grounding verification, and AWS direct parallel orchestration (`bedrock-agent-runtime.retrieve` + Action Lambda + Bedrock `Converse`, avoiding the Bedrock Agents Classic onboarding cutoff).
3. **NexaQuery Verify** (`evaluation/dataset_validator.py`, `evaluation/eval_dataset.json`, `evaluation/run_eval.py`, `evaluation/run_benchmark_40.py`, `code/streamlit-app/feedback.py`, `code/lambdas/invoke-lambda/approved_examples.py`, `code/local_runtime/auth.py`, `code/local_runtime/nli_verifier.py`) — Static dataset quality/provenance checks, automated evaluation suites + 40-question comparative benchmark, privacy-redacted multi-process-locked JSONL/PostgreSQL feedback, RBAC human-review workflow, fail-closed approved-example learning, and optional local ONNX NLI (`cross-encoder/nli-deberta-v3-small`) claim entailment.
4. **Multi-User Workspaces, Knowledge Base & External DB QA** (`code/local_runtime/workspace_store.py`, `code/local_runtime/workspace_docs.py`, `code/local_runtime/workspace_db.py`) — Server-side `owner_user_id`-isolated workspaces and persistent multi-turn conversations (SQLite + Neon PostgreSQL v2 schema), PDF/DOCX/TXT/MD/CSV upload with SHA-256 deduplication and BM25 search, and AES-256-GCM encrypted read-only SQLite/PostgreSQL connections with schema allowlisting.

See also:
- [Architecture & ER Diagrams](docs/NexaQuery_Architecture_Diagrams.md)
- [User & Administrator Guide](docs/NexaQuery_User_And_Admin_Guide.md)
- [40-Question Comparative Benchmark Report](docs/NexaQuery_Benchmark_40_Report.md)
- [40-Question Manual Review Sheet](docs/NexaQuery_Benchmark_40_Manual_Review_Sheet.md)
- [Final BCA Project Report](docs/NexaQuery_BCA_Final_Project_Report.md)
- [Streamlit Community Cloud Guide](deploy/streamlit_cloud/README.md)

By default, protected local compatibility mode runs offline via `.\code\local_runtime\start_protected_local.ps1 -Port 8502` using `LOCAL_SQLITE` (active `1,288`-row `us-east-1` pricing snapshot derived from AWS Bulk Price List, or the preserved `1,056`-row bundled CSV, excluding Spot pricing), `LocalObjectStorageProvider` + workspace BM25 retrieval, `LocalSchemaCatalogProvider`, and live local Ollama (`qwen3.5:0.8b`) with deterministic extractive fallback.

## Running Locally & Evaluation Suite

```powershell
# 1. Run full unit & integration test suite (334 tests: 332 executed + 2 opt-in live model skips)
.\.venv\Scripts\python.exe -m unittest discover -s tests

# 2. Run dataset validation + 114-case deterministic evaluation suites
.\.venv\Scripts\python.exe evaluation\run_eval.py

# 3. Run 40-question baseline-vs-improved benchmark + generate manual sign-off sheet
.\.venv\Scripts\python.exe evaluation\run_benchmark_40.py
.\.venv\Scripts\python.exe evaluation\benchmark_review.py

# 4. Run CDK template synthesis without Docker bundling
$env:NEXAQUERY_CDK_NO_BUNDLING = "1"
cdk synth --app ".\.venv\Scripts\python.exe app.py" --quiet

# 5. Start protected local Streamlit UI on loopback port 8502
powershell -ExecutionPolicy Bypass -File .\code\local_runtime\start_protected_local.ps1 -Port 8502
```

**Evaluation Suite Breakdown:**
- **`eval_dataset.json` (`v1.5.0`) — `102` cases across 6 suites:**
  - `61` core Guard/Flow/Evidence cases validated by `validate_eval_dataset()`: `30` `routing_accuracy` + `22` `sql_validation_accuracy` + `9` `evidence_grounding_completeness`.
  - `41` local end-to-end cases: `24` `local_document_retrieval` + `15` `local_sql_execution` + `2` `local_hybrid_execution`.
- **`answer_verification_suite` — `12` programmatic cases** (`citation_validity`, `claim_grounding`, `contradiction_detection`).
- **`benchmark_40.json` (`v1.0.0`) — `40` comparative benchmark cases across `10` categories** (evaluated locally + simulated baseline/fault-injection comparison; `overall_human_review_status: pending_human_review`; see [NexaQuery_Benchmark_40_Report.md](docs/NexaQuery_Benchmark_40_Report.md)).

## Datasets, Provenance & Limitations

| Dataset | Source & Type | License & Capture Date | Known Limitations |
|---|---|---|---|
| `assets/data_query_data_source/ec2_pricing/ec2_pricing_refreshed.csv` (active via `active_manifest.json` & synced to Neon PostgreSQL `ec2_pricing`) | AWS Price List Bulk API (`us-east-1`, `1,288` Linux On-Demand / 1-yr No-Upfront Reserved rows) | AWS Price List Bulk API public index / `2026-12-17` (synced snapshot) | Spot pricing excluded without AWS credentials; `547` rows have `NULL` Reserved price (displayed as unavailable). |
| `assets/data_query_data_source/ec2_pricing/ec2_pricing_762.csv` (preserved original bundled CSV) | Static snapshot (`1,056` rows × `9` cols) | `UNKNOWN` / `UNKNOWN` (repo code is MIT-0) | All `1,056` rows have `Linux_Spot_Minimum_Cost_Hourly == 0.0` (unpopulated/unverified, **not** free Spot pricing). |
| `assets/knowledgebase_data_source/ec2_dg.zip` | Static snapshot of AWS EC2 User Guide excerpts (`761` JSON docs, `651` unique `docs.aws.amazon.com` URLs) | `UNKNOWN` / `UNKNOWN` (AWS docs copyright AWS) | `1` `.ipynb_checkpoints` artifact skipped; all `761` docs use typo key `'Concent'` instead of `'Content'`. |
| `code/lambdas/action-lambda/dynamic_examples.csv` | Static seed CSV (`3` rows incl. header) | MIT-0 / `UNKNOWN` | Minimal static few-shot seed only. |

## Verification Status & Cloud Deployment Blockers

- **Locally Verified:** `333` executed passing unit/integration tests (`2` opt-in skips; `335` total, incl. dual-profile interface tests, `LlamaCppLocalProvider` interface tests, local S3/Glue adapters, `benchmark_review` audit/export, and UI `AppTest`), live Ollama `qwen3.5:0.8b` inference via `LocalOllamaModelProvider`, `114/114` `run_eval.py`, `40/40` `run_benchmark_40.py` (`pending_human_review`), `dataset_validator.py`, isolated `invoke-lambda` package tests, `pip check`, `compileall`, `git diff --check`, and protected local Streamlit server (`http://127.0.0.1:8502/_stcore/health` `HTTP 200 ok`).
- **Mock & Stubber Verified AWS Integration:** `botocore.stub.Stubber` wire-level serialization and error-handling tests for `bedrock-agent-runtime` `retrieve`, `bedrock-runtime` `converse`, `s3`, `glue`, `athena`, and `lambda` (`tests/test_profiles_and_aws_stubber.py`) plus parallel `HYBRID` orchestrator mocks (`tests/test_aws_orchestrator.py`). AWS CLI preflight (`aws sts get-caller-identity`) confirmed `InvalidClientTokenId` (no active AWS account credentials).
- **Infrastructure Template & AWS Cost Preflight:** `CodeStack` synthesizes `120` CloudFormation resources cleanly with `NEXAQUERY_CDK_NO_BUNDLING=1 cdk synth --app ".\.venv\Scripts\python.exe app.py" --quiet` (`CDK_SYNTH_EXIT=0`, `cdk_nag` `0` errors), using least-privilege Glue/Athena/Bedrock IAM and a `100 MB` Athena WorkGroup scan cutoff. Note: deploying `chatbot-stack` in AWS incurs baseline idle charges (`OpenSearch Serverless` ~\$175–\$350.40/mo OCUs, `2 × NAT Gateway` ~\$65.70/mo, `ALB` ~\$16.43/mo, `ECS Fargate`, `KMS`, plus Bedrock/Athena usage) and is **not approved/executed**.
  - **Cost-Reduced AWS Alternative (`~$0–$1/mo` idle vs `~$258–$433+/mo`):** Swap always-on OpenSearch Serverless OCUs (`~$175–$350.40/mo`) for S3-backed vector search/BM25, eliminate dual NAT Gateways (`~$65.70/mo`) via S3 VPC Gateway Endpoints (`$0`), replace ALB + continuous ECS Fargate (`~$31+/mo`) with Lambda Function URL / Streamlit Community Cloud (`$0/mo`), and keep on-demand `Athena` (`$5/TB`, `100 MB` cap ≈ `$0.0005/query` max) + pay-per-token `Bedrock Converse` (or Neon PostgreSQL `ec2_pricing` + Cloudflare Workers AI Free Tier in non-AWS mode). See `docs/NexaQuery_BCA_Final_Project_Report.md` Section 17 for the full resource-by-resource breakdown.
- **Cloud-Sharing Readiness & Cloudflare Workers AI:** Non-AWS Streamlit Community Cloud + Neon PostgreSQL preview schema (`13` tables verified via `nexaquery-preview`, `sslmode=require`) + Auth0 OIDC (`https://nexaquery-heitkpggbushmk9ezpypq4.streamlit.app/oauth2callback`, `app_metadata.nexaquery_role`) + **Cloudflare Workers AI Free Tier** (`@cf/meta/llama-3.2-3b-instruct` via `CloudOpenAICompatibleProvider`, `10,000 neurons/day` hard-stop without paid upgrade; tested via mocked HTTP 200/503/429 paths). Live browser login & live remote token inference await Secrets configuration & dashboard reboot on Streamlit Cloud.
- **Packaging / Live AWS Deployment / Human Benchmark Sign-Off:** **NOT EXECUTED / PENDING** (AWS account deferred; Docker Desktop daemon not running; manual review of the 40 benchmark cases in `docs/NexaQuery_Benchmark_40_Manual_Review_Sheet.md` remains `pending_human_review`).

**Explicit Cloud Deployment Prerequisites (Before `cdk deploy`):**
1. **Docker-Based Asset Bundling:** Start a Docker daemon for `PythonLayerVersion` (`boto3_layer`, `opensearch_layer`) and `DockerImageCode` (`action-lambda`, `streamlit-app`).
2. **HTTPS & ACM Certificate for Public ALB:** `ChatBotService` (`ApplicationLoadBalancedFargateService` in `code/code_stack.py`) currently uses `public_load_balancer=True` without TLS; configure `protocol=ApplicationProtocol.HTTPS` and an ACM certificate (or deploy behind the Caddy TLS proxy / Streamlit Cloud HTTPS termination) before production exposure.
3. **Cognito / OIDC Identity Verification:** `_verify_cloud_request_identity()` in `code/lambdas/invoke-lambda/index.py` intentionally fails closed until Cognito/OIDC JWT verification is active with `NEXAQUERY_AUTH_REQUIRED=true` + `NEXAQUERY_CLOUD_IDP_CONFIGURED=true`.
4. **Lambda Approved-Example Shared Persistence:** `invoke-lambda` is packaged only from `code/lambdas/invoke-lambda/`; configure shared persistence (e.g., S3/EFS sync and `NEXAQUERY_APPROVED_EXAMPLES_PATH`) so Lambda does not report `storage_unavailable`.

## Prerequisites

- Docker
- AWS CDK Toolkit 2.253.0+, installed and configured. For more information, see [Getting started with the AWS CDK](https://docs.aws.amazon.com/cdk/v2/guide/getting_started.html).
- Python 3.13+, installed and configured. For more information, see [Python Downloads](https://www.python.org/downloads/).
- An active AWS account
- An AWS account bootstrapped by using AWS CDK in `us-east-1` or `us-west-2`
- Enable the following model access in Amazon Bedrock:
  - **Claude Opus 4.8** (Agent foundation model and text-to-SQL)
  - **Claude Fable 5** (available as alternative; also requires setting the account's data retention mode to `provider_data_share` via the Data Retention API)
  - **Claude Sonnet 4.6** (available as alternative)
  - **Claude Sonnet 4.5** (available as alternative)
  - **Claude Haiku 4.5** (available as alternative)
  - **Titan Text Embeddings V2** (KnowledgeBase embeddings)

## Target technology stack

- Amazon Bedrock (Agent, KnowledgeBase)
- Amazon OpenSearch Serverless
- Amazon ECS (Fargate)
- AWS Glue
- AWS Lambda (Python 3.13)
- Amazon S3
- Amazon Athena
- Elastic Load Balancer

## Architecture

The chatbot uses two data paths:

1. **Qualitative questions** (e.g., "What is Amazon EC2?") → Bedrock Agent routes to KnowledgeBase → RAG over EC2 User Guide documentation stored in OpenSearch Serverless
2. **Quantitative questions** (e.g., "What is the cheapest EC2 instance?") → Bedrock Agent routes to Action Group → Lambda converts natural language to SQL via LlamaIndex → Athena queries EC2 pricing data

The Streamlit frontend runs on ECS Fargate behind an Application Load Balancer and invokes the Bedrock Agent through a Lambda function.

## Deployment

### Local development setup

Add a `.env` file to `code/streamlit-app/` folder:

```.env
ACCOUNT_ID = <Your account ID>
AWS_REGION = <Your region>
LAMBDA_FUNCTION_NAME = invokeAgentLambda
```

### Deploy to AWS

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Bootstrap (first time only):

```bash
cdk bootstrap
```

Synthesize and deploy:

```bash
cdk synth
cdk deploy
```

The first deployment takes approximately 30-45 minutes to build Docker images. Subsequent deployments take about 5-8 minutes.

Once deployed, access the chatbot via the Streamlit app URL in the CloudFormation stack outputs.

### Cleanup

```bash
cdk destroy
```

You may also need to manually delete the S3 buckets generated by the CDK.

## Useful CDK commands

- `cdk ls` — list all stacks in the app
- `cdk synth` — emit the synthesized CloudFormation template
- `cdk deploy` — deploy this stack to your default AWS account/region
- `cdk diff` — compare deployed stack with current state
- `cdk docs` — open CDK documentation
- `cdk destroy` — destroy one or more specified stacks

## High-level Code Structure

```text
.
├── app.py                            # CDK app entry point
├── cdk.json                          # CDK configuration and context (incl. model IDs)
├── requirements.txt                  # CDK Python dependencies
├── .github/
│   └── dependabot.yml                # Dependabot version updates (pip, docker, actions)
├── assets/
│   ├── agent_api_schema/             # Bedrock Agent OpenAPI schema
│   ├── agent_prompts/                # Agent prompt templates
│   ├── data_query_data_source/       # EC2 pricing CSV data for Athena
│   ├── knowledgebase_data_source/    # EC2 User Guide docs for RAG
│   └── diagrams/                     # Architecture diagrams
└── code/
    ├── code_stack.py                 # CDK stack definition (all AWS resources)
    ├── lambdas/
    │   ├── action-lambda/            # Text-to-SQL via LlamaIndex (Docker, Python 3.13)
    │   ├── create-index-lambda/      # Creates/updates the OpenSearch vector index
    │   ├── invoke-lambda/            # Invokes Bedrock Agent (called by Streamlit)
    │   └── update-lambda/            # Post-deployment: Glue crawler, KB sync, agent alias
    ├── layers/
    │   ├── boto3_layer/              # Shared boto3 layer (v1.42.56)
    │   └── opensearch_layer/         # OpenSearch client layer (v3.1.0+)
    └── streamlit-app/                # Streamlit frontend (Docker, Python 3.13-slim)
```

## Models

The application uses the following Amazon Bedrock models:

| Component                   | Model                   | Model ID / Inference Profile     |
| --------------------------- | ----------------------- | -------------------------------- |
| Bedrock Agent               | Claude Opus 4.8         | `us.anthropic.claude-opus-4-8`   |
| Text-to-SQL (Action Lambda) | Claude Opus 4.8         | `us.anthropic.claude-opus-4-8`   |
| KnowledgeBase Embeddings    | Titan Text Embeddings V2 | `amazon.titan-embed-text-v2:0`  |

Claude Opus 4.8, Fable 5, Sonnet 4.5 and 4.6 are cross-region inference only — they require inference profile IDs (prefixed with `us.`) rather than raw model IDs.

Claude Opus 4.8 notes:

- **1M token context window**, 128K max output tokens.
- **`temperature` must be 1.0 or unset.** Passing `temperature=0` is rejected with "`temperature` is deprecated for this model". Since llama-index's Bedrock class requires the field, `connections.py` pins it to 1.0 for this model while older models keep `temperature=0`.
- No data retention opt-in required (unlike Claude Fable 5, which requires `provider_data_share`).

Available model alternatives in `code/lambdas/action-lambda/connections.py`:

- `Opus48` — Claude Opus 4.8 (default, 1M context)
- `Fable5` — Claude Fable 5 (1M context; **requires** account data retention set to `provider_data_share`)
- `Sonnet46` — Claude Sonnet 4.6
- `Sonnet45` — Claude Sonnet 4.5
- `Haiku45` — Claude Haiku 4.5

### Changing the embedding model

The embedding model and its vector dimension are both set in `cdk.json` under `context/config/models`:

```json
"bedrock_embedding_model": "amazon.titan-embed-text-v2:0",
"bedrock_embedding_dimension": 1024
```

They must stay consistent — the OpenSearch k-NN index dimension has to match the embedding model's output vector size (Titan V2 emits 1024 by default; Titan G1 emitted 1536). Changing them triggers the create-index custom resource, which detects the dimension change and recreates the index. Because a KnowledgeBase's embedding model is immutable, changing the model also replaces the KnowledgeBase and requires re-ingesting the data source.

## Customize the chatbot with your own data

### For Knowledgebase Data Integration

#### 1. Data Preparation

- Place your dataset in the `assets/knowledgebase_data_source/` directory.

#### 2. Configuration Adjustments

- Update `cdk.json` → `context/config/paths/knowledgebase_file_name` with your filename.
- Update `cdk.json` → `context/config/bedrock_instructions/knowledgebase_instruction` to reflect your dataset.

### For Structural Data Integration

#### 1. Data Organization

- Create a subdirectory in `assets/data_query_data_source/` (e.g., `tabular_data`).
- Place your structured dataset (CSV, JSON, ORC, or Parquet) in the subdirectory.
- To connect to an existing database, update `create_sql_engine()` in `code/lambdas/action-lambda/build_query_engine.py`.

#### 2. Configuration and Code Updates

- Update `cdk.json` → `context/config/paths/athena_table_data_prefix` to match your data path.
- Update `code/lambdas/action-lambda/dynamic_examples.csv` with text-to-SQL examples for your dataset.
- Update `code/lambdas/action-lambda/prompt_templates.py` to reflect your table schema.
- Update `cdk.json` → `context/config/bedrock_instructions/action_group_description` for your action lambda.
- Update `assets/agent_api_schema/artifacts_schema.json` to reflect your action lambda's API.

### General Update

- Update `cdk.json` → `context/config/bedrock_instructions/agent_instruction` with a description of the agent's purpose for your use case.
