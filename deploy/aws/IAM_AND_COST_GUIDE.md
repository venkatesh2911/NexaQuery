# NexaQuery AWS Architecture, Least-Privilege IAM, CDK & Cost Guide

> **Cost & Deployment Safety Notice:** No AWS resources have been provisioned or modified. Do **not** run `cdk deploy` until an AWS account, budget alerts, and explicit deployment approval are ready.

---

## 1. Three Operating Modes

| Mode | Environment Configuration | Storage / DB | AI / SQL Runtime |
| --- | --- | --- | --- |
| **LOCAL_DEVELOPMENT** | `NEXAQUERY_EXECUTION_MODE=LOCAL` | Controlled local object dir (`data/local_object_store`) + SQLite (`ec2_pricing`) | Local Ollama / Extractive fallback + AthenaGuard |
| **CURRENT_CLOUD_HOSTING** | `NEXAQUERY_DEPLOYMENT_PROFILE=streamlit_cloud`, `NEXAQUERY_EXECUTION_MODE=LOCAL` | Neon PostgreSQL (`sslmode=require`) + Workspace BM25 | Cloudflare Workers AI / Extractive fallback + AthenaGuard |
| **AWS_PRODUCTION** | `NEXAQUERY_EXECUTION_MODE=AWS`, `AWS_REGION`, IAM creds/role, `BEDROCK_MODEL_ID` | Amazon S3 (`BlockPublicAccess.BLOCK_ALL`, KMS/SSE) + Neon/RDS + AWS Glue | Direct Amazon Bedrock (`Converse`, `Retrieve`), Amazon Athena (`AthenaGuard`), or Action Lambda |

---

## 2. Least-Privilege IAM Design

Use `deploy/aws/nexaquery_least_privilege_policy.json` (replace `${AWS_REGION}`, `${AWS_ACCOUNT_ID}`, `${NEXAQUERY_S3_BUCKET}`, `${ATHENA_BUCKET_NAME}`, `${GLUE_DATABASE_NAME}`, `${ATHENA_WORKGROUP}`, and `${KNOWLEDGEBASE_ID}` with deployed outputs).

Security guardrails enforced across IAM, CDK (`code/code_stack.py`), and Python runtime:
- **No static access keys committed to Git**; inject runtime credentials via IAM Role / Task Role / Environment secrets.
- **No `AmazonAthenaFullAccess` or `AmazonBedrockFullAccess`**; scoped to specific database, table prefix, workgroup, and KB ARN.
- **No public S3 buckets**: `s3.BlockPublicAccess.BLOCK_ALL` + `enforce_ssl=True` + KMS encryption.
- **AthenaGuard read-only SQL enforcement**: `SELECT` only, allowlisted databases/tables/columns, mandatory `LIMIT <= 100`, bounded polling timeout, `BytesScannedCutoffPerQuery = 104,857,600` (100 MB cap in CDK WorkGroup).
- **No automatic AWS resource creation** inside app runtime.

---

## 3. Reproducible CDK Deployment (Prepared — NOT Executed)

Stack entrypoint: `app.py` -> `code/code_stack.py` (`chatbot-stack`), configured by `cdk.json`.

When ready to deploy on an approved AWS account:
```bash
# 1. Inspect differences only (read-only CloudFormation/local synth)
cdk synth --strict
cdk diff

# 2. Deploy only when explicitly approved (incurs AWS charges below)
# cdk bootstrap aws://<ACCOUNT_ID>/<REGION>
# cdk deploy
```

---

## 4. Estimated AWS Costs & Charge-Incurring Services

| Service | Pricing Model | Monthly Cost Risk | Notes |
| --- | --- | --- | --- |
| **Amazon OpenSearch Serverless** (CDK Vector Store for Bedrock KB) | **Minimum ~2 OCUs active 24/7** (`$0.24`/OCU-hour typical us-east-1) | **HIGH (~$345–$700/month minimum)** | Primary cost driver in the full CDK stack even with low traffic; consider deleting/destroying stack after demos or substituting S3/workspace BM25 + Bedrock Converse directly. |
| **AWS ECS Fargate + Application Load Balancer** (`code_stack.py` optional UI) | vCPU/RAM per hour + ALB hourly LCU | **MEDIUM (~$25–$60/month)** | Skip deploying Fargate if hosting Streamlit UI on Community Cloud ($0/mo). |
| **Amazon Bedrock** (`Converse` + Titan Embeddings) | Pay per 1,000 input/output tokens | **LOW-MEDIUM (usage-based, ~$0–$20/mo for light testing)** | Charged only when model calls succeed; never called in `LOCAL_DEVELOPMENT`. |
| **Amazon Athena** | `$5.00` per TB scanned (10 MB minimum per query) | **LOW (<$1–$5/mo with WorkGroup 100 MB scan cutoff)** | `BytesScannedCutoffPerQuery` prevents runaway scans. |
| **Amazon S3 + AWS KMS** | GB-month storage + PUT/GET requests + `$1/key/month` CMK | **LOW (~$1–$3/mo)** | Small PDF/DOCX/CSV uploads stay pennies per month; custom KMS key costs `$1/mo`. |
| **AWS Glue Data Catalog & Crawler** | First 1M catalog objects free; Crawler DPU-hours when run | **LOW (<$1/mo)** | Crawler runs once at setup/refresh; schema reads via `GetDatabase`/`GetTables` stay within free tier. |
| **AWS Lambda + CloudWatch Logs** | Free tier 1M requests / 400k GB-sec per month | **LOW ($0–$2/mo)** | Well within AWS Lambda Free Tier for demo/normal query volumes. |

**Lowest-cost hybrid path ($0 infra baseline + pay-per-query AWS APIs):** Keep Streamlit UI on Streamlit Community Cloud + Neon Free Tier (`$0/mo`), skip ECS Fargate and OpenSearch Serverless, and enable direct S3 + Glue + Athena + Bedrock Converse using environment secrets (`<$5/month` under light usage).
