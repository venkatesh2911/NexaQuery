# NexaQuery – Live Academic Demonstration Script (8–12 Minutes)

**Purpose:** Step-by-step demonstration guide for BCA major-project evaluation and viva.  
**Honesty Rule:** Every step explicitly notes whether it runs **actual local logic**, **test fixtures**, or **mocked AWS boundaries**. Live AWS Bedrock/Athena calls are **not** executed (`BLOCKED – AWS account unavailable`).

---

## Pre-Demo Setup (Before Evaluators Arrive)

1. Open PowerShell in `C:\venky\NexaQuery`.
2. Launch the local Streamlit UI (default `LOCAL` mode, zero AWS credentials required):
   ```powershell
   .venv\Scripts\python.exe -m streamlit run code/streamlit-app/app.py
   ```
3. Or run the automated `AppTest` + `evaluation/run_eval.py` verification in Tab 1:
   ```powershell
   .venv\Scripts\python.exe -m unittest tests/test_streamlit_apptest.py -v
   ```

---

## Segment 1: Project Introduction & Problem Statement (~1.5 minutes)

- **What to Say:**
  - *"NexaQuery is an AWS-architected EC2 Information & Pricing Chatbot enhanced with three local reliability layers: **AthenaGuard** (SQL safety), **NexaQuery Flow** (deterministic routing, clarification, and evidence fusion), and **NexaQuery Verify** (dataset validation, evaluation, and privacy-safe human feedback)."*
  - *"Standard LLM chatbots suffer from three major risks: unsafe or hallucinated SQL queries, unpredictable tool routing with silent partial failures, and unverified answers without source provenance or user-review loops. NexaQuery addresses all three."*
  - *"Note on scope: Because no live AWS account is available in this environment, all AWS Bedrock Agent, Knowledge Base, and Athena executions are mocked at external service boundaries in tests, while all validation, routing, fusion, evaluation, feedback storage, and Streamlit UI rendering run on real local Python code."*

---

## Segment 2: AthenaGuard – Safe vs. Unsafe SQL (~2.0 minutes)

- **Execution Mode:** **Actual local Python logic** (`AthenaGuard` in `code/lambdas/action-lambda/athena_guard.py`).
- **Command to Run in Tab 1:**
  ```powershell
  @'
  import sys
  sys.path.insert(0, "code/lambdas/action-lambda")
  from athena_guard import AthenaGuard, AthenaGuardConfig

  guard = AthenaGuard(AthenaGuardConfig(max_limit=100))
  samples = [
      "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 5000",
      "DROP TABLE ec2_pricing",
      "SELECT instance_name FROM (SELECT secret_col AS instance_name FROM ec2_pricing LIMIT 5) sub LIMIT 5",
      "SELECT instance_name FROM ec2_pricing; DROP TABLE ec2_pricing;",
  ]
  for sql in samples:
      res = guard.validate_and_prepare(sql)
      print("SQL:", sql)
      print("  -> valid:", res.is_valid, "| applied_limit:", res.applied_limit, "| error:", res.error_message)
  '@ | .venv\Scripts\python.exe -
  ```
- **What the Audience Should Observe:**
  1. Query 1 (`LIMIT 5000`) is **allowed** and automatically clamped to `LIMIT 100`.
  2. Query 2 (`DROP TABLE`), Query 3 (nested subquery alias bypass `secret_col AS instance_name`), and Query 4 (multi-statement SQL injection) are **blocked** before reaching any database.

---

## Segment 3: NexaQuery Flow – Routing & Clarification (~2.0 minutes)

- **Execution Mode:** **Actual local Python logic** (`classify_query` in `code/lambdas/invoke-lambda/flow_router.py`).
- **Command to Run in Tab 1:**
  ```powershell
  @'
  import sys
  sys.path.insert(0, "code/lambdas/invoke-lambda")
  from flow_router import build_clarification_state, classify_query

  queries = [
      "How do I configure EC2 security group rules?",
      "What is the hourly price of t3.micro?",
      "What is the hourly price of t3.micro and explain how to configure its security group?",
      "What is the price of an EC2 instance?",
      "What is the live real-time spot price of m5.large right now?",
  ]
  for q in queries:
      d = classify_query(q)
      print(f"[{d.route}] {q}")

  # Stateless clarification follow-up demo
  d1 = classify_query("What is the price of an EC2 instance?")
  state = build_clarification_state(d1, "What is the price of an EC2 instance?")
  d2 = classify_query("t3.micro", session_context=state)
  print("Follow-up resolved to:", d2.route, "| merged_query:", d2.routing_metadata.get("merged_query"))
  '@ | .venv\Scripts\python.exe -
  ```
- **What the Audience Should Observe:**
  - Deterministic classification into `DOCUMENT`, `DATABASE`, `HYBRID`, `CLARIFICATION`, and `UNSUPPORTED` (note that live Spot pricing is honestly rejected as `UNSUPPORTED`).
  - Clarification follow-up `"t3.micro"` merges with the client-carried `clarification_state` and resolves to `DATABASE`.

---

## Segment 4: Evidence Provenance, Freshness & Conflict Detection (~1.5 minutes)

- **Execution Mode:** **Actual local `evidence_engine.py` logic** operating on **clearly labelled synthetic test fixtures**.
- **Command to Run in Tab 1:**
  ```powershell
  .venv\Scripts\python.exe -m unittest tests.test_integrated_acceptance.TestIntegratedGuardAndFlowAcceptance04.test_05_contradictory_stale_and_invalid_evidence_ids -v
  ```
- **What the Audience Should Observe:**
  - `2026` SQL evidence is marked `current`, `2020` KB evidence is marked `stale`.
  - Contradictory prices (`$0.0104` vs `$0.0200`) produce `CONFLICTING` fusion with `conflicts_detected=True` instead of silently picking one.
  - Injecting an ungrounded evidence ID (`E999`) is caught and rejected by `verify_claim_references()`.

---

## Segment 5: NexaQuery Verify – Evaluation & Dataset Integrity (~2.0 minutes)

- **Execution Mode:** **Actual local evaluation runner & dataset validator** (`evaluation/run_eval.py`) running on **bundled static snapshots** (`ec2_pricing_762.csv` & `ec2_dg.zip`) and **mocked trace fixtures** (`E01`–`E09`).
- **Command to Run in Tab 1:**
  ```powershell
  .venv\Scripts\python.exe evaluation/run_eval.py
  ```
- **What the Audience Should Observe:**
  - `live_aws_executed: false` and `semantic_answer_accuracy_verified: false` are explicitly reported.
  - `ec2_pricing_762.csv`: `1,056` rows validated, warning that all `1,056` Spot values are `0.0` (unpopulated/unverified, **not** free).
  - `ec2_dg.zip`: `761` valid JSON docs (`651` unique URLs), `1` `.ipynb_checkpoints` artifact skipped, `'Concent'` key typo flagged.
  - Routing `22/22` (`1.0`, diagonal `5×5` confusion matrix), SQL `22/22` (`1.0`, `FP=0, FN=0`), Evidence `9/9` (`1.0`).

---

## Segment 6: Feedback Capture, Privacy & Multi-Process Safety (~1.5 minutes)

- **Execution Mode:** **Actual local persistence (`feedback.py`) + real Streamlit `AppTest` runtime**.
- **Command to Run in Tab 1:**
  ```powershell
  .venv\Scripts\python.exe -m unittest tests.test_verify.TestUserFeedbackAndReview03.test_secret_pii_redaction_truncation_and_privilege_safety tests.test_verify.TestUserFeedbackAndReview03.test_multiprocess_stress_varying_counts_and_stable_lock_file tests.test_streamlit_apptest -v
  ```
- **What the Audience Should Observe:**
  - AWS keys, session tokens, emails, SSNs, and ARNs are redacted before writing to JSONL.
  - Multi-process stress (`2`, `4`, `8` concurrent processes) completes with `0` lost records and a stable `.lock` file.
  - Real `streamlit.testing.v1.AppTest` verifies the Streamlit UI lifecycle, disclosures, and feedback buttons.

---

## Segment 7: Limitations & Honest Conclusion (~1.0 minute)

- **Key Points to State Clearly:**
  1. Live AWS Bedrock, Knowledge Base, Glue, and Athena calls are **not verified** (`BLOCKED – AWS account unavailable`).
  2. Live LLM semantic answer accuracy is **not verified** (`semantic_answer_accuracy_verified: false`).
  3. Bundled static datasets have `UNKNOWN` license and capture dates, and `0.0` Spot prices are unverified.
  4. Local Streamlit runtime was verified via `AppTest` and headless server startup (`200 ok`), not live browser automation.
  5. Despite the AWS account blocker, all three local engineering layers (**AthenaGuard**, **NexaQuery Flow**, **NexaQuery Verify**) are complete, integrated, and pass `250/250` tests.

