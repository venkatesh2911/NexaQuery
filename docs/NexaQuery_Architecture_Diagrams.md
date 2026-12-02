# NexaQuery – System Architecture & Lifecycle Diagrams

All diagrams below reflect the actual implemented codebase in `C:\venky\NexaQuery`. Components marked **[AWS - Not Executed Locally]** represent CDK-defined cloud resources that remain unverified against a live AWS account (`BLOCKED - AWS account unavailable`). Components marked **[Verified Locally]** have been executed and tested locally.

---

## 1. Overall NexaQuery Architecture

```mermaid
flowchart TB
    User["End User / Evaluator"] --> UI["Streamlit Frontend (code/streamlit-app/app.py) - Verified Locally: AppTest + Server"]

    subgraph LocalVerify["NexaQuery Verify (Local)"]
        FB["Feedback and Review Storage (feedback.py + .lock + JSONL) - Verified Locally"]
        EVAL["Evaluation Runner and Validator (evaluation/run_eval.py) - Verified Locally"]
    end

    UI -->|"Save / Summarize Feedback"| FB
    UI -->|"Invoke Request: query, session_id, clarification_state"| InvokeLambda["Invoke Lambda (code/lambdas/invoke-lambda/index.py) - Verified with Mocked AWS"]

    subgraph Flow["NexaQuery Flow (invoke-lambda)"]
        Router["Deterministic Flow Router (flow_router.py) - Verified Locally"]
        EvExt["Trace and Evidence Extractor (evidence.py) - Verified Locally"]
        EvEng["Evidence Fusion and Claim Grounding (evidence_engine.py) - Verified Locally"]
    end

    InvokeLambda --> Router
    Router -->|"CLARIFICATION / UNSUPPORTED"| InvokeLambda
    Router -->|"DOCUMENT / DATABASE / HYBRID"| BedrockAgent["Amazon Bedrock Agent - AWS Not Executed Locally"]

    BedrockAgent -->|"RAG Lookup"| KB["Bedrock Knowledge Base (OpenSearch Serverless + ec2_dg.zip) - AWS Not Executed Locally"]
    BedrockAgent -->|"Action Group SQL"| ActionLambda["Action Lambda (code/lambdas/action-lambda/index.py) - Verified with Mocked DB/LLM"]

    subgraph Guard["AthenaGuard (action-lambda)"]
        AG["AthenaGuard AST and Allow-List (athena_guard.py) - Verified Locally"]
        GDB["GuardedSQLDatabase (build_query_engine.py) - Verified with Mocked DB"]
    end

    ActionLambda --> GDB
    GDB --> AG
    AG -->|"Validated SELECT + LIMIT"| Athena["Amazon Athena + Glue Catalog (ec2_pricing_762.csv) - AWS Not Executed Locally"]

    BedrockAgent -->|"Traces and Observations"| EvExt
    EvExt --> EvEng
    EvEng -->|"Answer + Citations + Fusion + Metadata"| UI
```

---

## 2. AthenaGuard SQL Validation and Execution Flow

```mermaid
flowchart TD
    Start["Incoming SQL String"] --> Reset["Reset last_record = None (index.py / GuardedSQLDatabase.run_sql)"]
    Reset --> Parse["sqlglot AST Parse (dialect='athena')"]
    Parse -->|"Syntax / Token Error"| Reject["Reject: SQL_VALIDATION_ERROR (DB Never Called)"]
    Parse -->|"Valid AST"| Checks{"Security Checks: Single SELECT, No Comments, No SELECT *, Approved Table/9 Columns, 0 < LIMIT <= 100"}
    Checks -->|"Fails Any Check"| Reject
    Checks -->|"Passes All Checks"| Exec["Execute Normalized SQL on Athena (AWS - Mocked in Local Tests)"]
    Exec -->|"Success"| Success["Return Structured Result: execution_status='success', sql_query, returned_information"]
    Exec -->|"Execution Error"| Retryable{"Is Error Repairable? (Syntax/Resource/Execution, NOT Permission/Timeout)"}
    Retryable -->|"No or Retry Used"| Fail["Return Structured Failure: execution_status='error'"]
    Retryable -->|"Yes (Max 1 Retry)"| Repair["repair_fn(sql, classified_error)"]
    Repair --> ReValidate["Re-run Full AthenaGuard Validation on Repaired SQL"]
    ReValidate -->|"Invalid / Unsafe"| Reject
    ReValidate -->|"Valid"| Exec2["Single Retry Execution"]
    Exec2 -->|"Success"| Success
    Exec2 -->|"Error"| Fail
```

---

## 3. NexaQuery Flow Routing and Evidence-Fusion Flow

```mermaid
flowchart TD
    Q["User Query + Optional clarification_state"] --> ValState["validate_clarification_state() - Reject oversized or malformed state"]
    ValState --> Classify["classify_query(query, session_context)"]

    Classify -->|"Missing instance/region/OS or prompt injection"| Clar["CLARIFICATION - Build client-carried clarification_state"]
    Classify -->|"Out-of-domain or live Spot price request"| Unsup["UNSUPPORTED - Honest capability refusal"]
    Classify -->|"Qualitative / How-to"| Doc["DOCUMENT - Requested: knowledge_base"]
    Classify -->|"Pricing / vCPU / Memory"| DB["DATABASE - Requested: athena_sql"]
    Classify -->|"Both Qualitative + Quantitative"| Hyb["HYBRID - Requested: knowledge_base + athena_sql"]

    Doc & DB & Hyb --> Invoke["Invoke Bedrock Agent (AWS - Mocked in Local Tests)"]
    Invoke --> Extract["extract_trace_observations() - Record 6-state source_execution_details"]
    Extract --> Fuse["fuse_evidence(items, observations)"]
    Fuse --> Status{"Fusion Outcome"}
    Status -->|"No valid items"| Insuff["INSUFFICIENT"]
    Status -->|"1 valid source"| Single["SINGLE_SOURCE"]
    Status -->|"Consistent multi-source"| Corrob["CORROBORATED"]
    Status -->|"Different dimensions"| Incomp["INCOMPARABLE"]
    Status -->|"Contradictory values"| Conflict["CONFLICTING (conflicts_detected=True)"]
    Insuff & Single & Corrob & Incomp & Conflict --> Ground["build_grounded_answer() + verify_claim_references() + Partial Hybrid Warnings"]
```

---

## 4. NexaQuery Verify Evaluation and Feedback Lifecycle

```mermaid
flowchart LR
    subgraph StaticData["Bundled Static Snapshots (License and Capture Date: UNKNOWN)"]
        CSV["ec2_pricing_762.csv - 1,056 rows, 1,056 Spot=0.0 unverified"]
        ZIP["ec2_dg.zip - 761 JSON docs, 651 URLs, 1 skipped checkpoint"]
    end

    subgraph EvalPipeline["Automated Evaluation (evaluation/run_eval.py)"]
        DV["dataset_validator.py - Validate CSV, ZIP and eval_dataset.json"]
        RE["run_eval.py (v1.5.0: 30 Routing, 22 SQL, 9 Evidence, 24 Retrieval, 15 Local SQL, 2 Hybrid, 12 Verification) - semantic_verification_performed=false"]
    end

    CSV --> DV
    ZIP --> DV
    DV --> RE

    subgraph FeedbackPipeline["Feedback and Review (code/streamlit-app/feedback.py)"]
        UserFB["User Clicks Helpful / Not Helpful"] --> Redact["redact_sensitive_text() + Length Caps + Duplicate Check"]
        Redact --> Lock["Acquire _THREAD_LOCK + OS .lock File (msvcrt.locking / fcntl.flock)"]
        Lock --> Append["Append JSONL + flush + fsync; review_status='pending_review'"]
        Reviewer["Human Reviewer: update_review_status()"] --> Lock2["Acquire Same .lock File"]
        Lock2 --> Atomic["Write Temp File + fsync + _atomic_replace()"]
        Atomic --> Summary["summarize_feedback() - Skips corrupt/truncated lines safely"]
    end
```

---

## 5. End-to-End User Query Lifecycle

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI (app.py) - Verified Locally
    participant Inv as Invoke Lambda (index.py) - Mocked AWS
    participant Router as Flow Router and Evidence - Verified Locally
    participant Agent as Bedrock Agent and KB - AWS Not Executed
    participant Guard as Action Lambda and AthenaGuard - Mocked DB
    participant FB as Feedback Store (feedback.py) - Verified Locally

    User->>UI: Enter question
    UI->>Inv: Send query, session_id, clarification_state
    Inv->>Router: validate_clarification_state() and classify_query()
    alt CLARIFICATION or UNSUPPORTED
        Router-->>Inv: Route decision and optional clarification_state
        Inv-->>UI: Clarification prompt or refusal
    else DOCUMENT or DATABASE or HYBRID
        Inv->>Agent: invoke_agent(input, session_id)
        opt DOCUMENT or HYBRID
            Agent->>Agent: Query Knowledge Base [AWS]
        end
        opt DATABASE or HYBRID
            Agent->>Guard: Natural-language SQL request
            Guard->>Guard: AthenaGuard AST, allow-list and LIMIT <= 100
            Guard-->>Agent: Structured result or blocked/error status
        end
        Agent-->>Inv: Completion stream and traces
        Inv->>Router: extract_trace_observations(), fuse_evidence(), build_grounded_answer()
        Router-->>Inv: Grounded answer, citations, fusion, execution_summary
        Inv-->>UI: JSON response
    end
    UI-->>User: Display Answer, Source, Verification Metadata
    User->>UI: Click Helpful / Not Helpful
    UI->>FB: save_feedback() [redacted, locked JSONL]
    FB-->>UI: Confirmation and Review Summary counts
```
