# NexaQuery — Guarded, Evidence-Grounded Hybrid Cloud Assistant (EC2 Documentation & Pricing)

> Based on the AWS sample **GenAI ChatBot with Amazon Bedrock Agent**, extended with NexaQuery's three deterministic reliability layers: **AthenaGuard**, **NexaQuery Flow**, and **NexaQuery Verify**.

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

## NexaQuery Enhancements & Local Mode

NexaQuery preserves the upstream AWS CDK architecture and adds three local reliability layers:

1. **AthenaGuard** (`code/lambdas/action-lambda/athena_guard.py`, `build_query_engine.py`, `code/local_runtime/local_db.py`) — `sqlglot` AST-based single-statement `SELECT`/`CTE` validation, `ec2_pricing` table and column allow-listing, alias-scoping checks, `0 < LIMIT <= 100` enforcement, and at most one controlled repair attempt.
2. **NexaQuery Flow** (`code/lambdas/invoke-lambda/flow_router.py`, `evidence.py`, `evidence_engine.py`, `code/local_runtime/local_engine.py`) — Deterministic 5-way routing (`DOCUMENT`, `DATABASE`, `HYBRID`, `CLARIFICATION`, `UNSUPPORTED`), stateless client-carried `clarification_state`, 6-state per-source tracking, multi-source evidence fusion, freshness classification, and deterministic rule/lexical claim-grounding verification (`semantic_verification_performed: false`; semantic NLI is **not** implemented).
3. **NexaQuery Verify** (`evaluation/dataset_validator.py`, `evaluation/eval_dataset.json`, `evaluation/run_eval.py`, `code/streamlit-app/feedback.py`, `code/lambdas/invoke-lambda/approved_examples.py`, `code/local_runtime/auth.py`) — Static dataset quality/provenance checks, automated evaluation suites, privacy-redacted multi-process-locked JSONL feedback, RBAC human-review workflow, and fail-closed approved-example learning.

By default, `NEXAQUERY_MODE=LOCAL` runs entirely offline without AWS credentials or paid LLM calls using `LOCAL_SQLITE` (`ec2_pricing_762.csv`, excluding the unpopulated Spot column) and lexical retrieval over `ec2_dg.zip`.

## Running Locally & Evaluation Suite

```powershell
# 1. Run full unit & integration test suite
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 2. Run dataset validation + deterministic evaluation suites
.\.venv\Scripts\python.exe evaluation\run_eval.py

# 3. Start local Streamlit UI (LOCAL mode)
$env:NEXAQUERY_MODE = "LOCAL"
.\.venv\Scripts\python.exe -m streamlit run code\streamlit-app\app.py
```

**Evaluation Suite Breakdown (`evaluation/run_eval.py`):**
- **`eval_dataset.json` (`v1.5.0`) — `102` cases across 6 suites:**
  - `61` core Guard/Flow/Evidence cases validated by `validate_eval_dataset()`: `30` `routing_accuracy` + `22` `sql_validation_accuracy` + `9` `evidence_grounding_completeness`.
  - `41` local end-to-end cases: `24` `local_document_retrieval` + `15` `local_sql_execution` + `2` `local_hybrid_execution`.
- **`answer_verification_suite` — `12` programmatic cases** (`citation_validity`, `claim_grounding`, `contradiction_detection`).

## Datasets, Provenance & Limitations

| Dataset | Source & Type | License & Capture Date | Known Limitations |
|---|---|---|---|
| `assets/data_query_data_source/ec2_pricing/ec2_pricing_762.csv` | Static snapshot (`1,056` rows × `9` cols) | `UNKNOWN` / `UNKNOWN` (repo code is MIT-0) | All `1,056` rows have `Linux_Spot_Minimum_Cost_Hourly == 0.0` (unpopulated/unverified, **not** free Spot pricing). |
| `assets/knowledgebase_data_source/ec2_dg.zip` | Static snapshot of AWS EC2 User Guide excerpts (`761` JSON docs, `651` unique `docs.aws.amazon.com` URLs) | `UNKNOWN` / `UNKNOWN` (AWS docs copyright AWS) | `1` `.ipynb_checkpoints` artifact skipped; all `761` docs use typo key `'Concent'` instead of `'Content'`. |
| `code/lambdas/action-lambda/dynamic_examples.csv` | Static seed CSV (`3` rows incl. header) | MIT-0 / `UNKNOWN` | Minimal static few-shot seed only. |

## Verification Status & Cloud Deployment Blockers

- **Locally Verified:** Unit tests, deterministic evaluations, dataset validation, isolated `invoke-lambda` package import/fallback tests, and local Streamlit `AppTest` + headless server (`/ _stcore/health` `HTTP 200 ok`).
- **Infrastructure Template Synthesized:** `CodeStack` synthesizes `119` CloudFormation resources locally when `aws:cdk:bundling-stacks = []` (no-bundling mode).
- **Packaging / Cloud Deployment / Cloud Runtime:** **NOT VERIFIED / BLOCKED** (no AWS account/credentials, no live Bedrock/Athena/OpenSearch execution, and Docker Desktop is not running for asset bundling).

**Explicit Cloud Deployment Prerequisites (Before `cdk deploy`):**
1. **Docker-Based Asset Bundling:** Start a Docker daemon for `PythonLayerVersion` (`boto3_layer`, `opensearch_layer`) and `DockerImageCode` (`action-lambda`, `streamlit-app`).
2. **HTTPS & ACM Certificate for Public ALB:** `ChatBotService` (`ApplicationLoadBalancedFargateService` in `code/code_stack.py`) currently uses `public_load_balancer=True` without TLS; configure `protocol=ApplicationProtocol.HTTPS` and an ACM certificate before production exposure.
3. **Cognito / OIDC Identity Verification:** `_verify_cloud_request_identity()` in `code/lambdas/invoke-lambda/index.py` intentionally fails closed until a real Cognito/OIDC JWT verifier is implemented and `NEXAQUERY_AUTH_REQUIRED=true` + `NEXAQUERY_CLOUD_IDP_CONFIGURED=true` are set.
4. **Lambda Approved-Example Shared Persistence:** `invoke-lambda` is packaged only from `code/lambdas/invoke-lambda/`; configure shared persistence (e.g., S3 sync/mount and `NEXAQUERY_APPROVED_EXAMPLES_PATH`) so Lambda does not report `storage_unavailable`.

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
