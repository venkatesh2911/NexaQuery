# NexaQuery – Viva Voce Questions & Answers (46 Questions)

## A. Project Objectives & Motivation

**Q1. What is NexaQuery and what problem does it solve?**  
NexaQuery is an EC2 documentation and pricing chatbot enhanced with three local reliability layers: **AthenaGuard** (SQL safety), **NexaQuery Flow** (deterministic routing, clarification, and evidence fusion), and **NexaQuery Verify** (dataset validation, evaluation, and privacy-safe feedback). It prevents unsafe SQL, unpredictable routing, silent partial failures, and ungrounded answers.

**Q2. Why are three separate modules used instead of relying only on LLM prompts?**  
LLM prompts are probabilistic and can be bypassed or ignored. Deterministic Python code (AST parsing, keyword/constraint routing, fusion rules, and locked JSONL persistence) provides repeatable, testable guarantees.

**Q3. What are the exact three enhancements in NexaQuery?**  
1. **AthenaGuard** (SQL Safety and Validation)  
2. **NexaQuery Flow** (Intelligent Document, Database, and Hybrid Query Routing)  
3. **NexaQuery Verify** (Evaluation, Evidence Verification, and Feedback)

---

## B. System Architecture & Technology Stack

**Q4. Describe the end-to-end architecture of NexaQuery.**  
A Streamlit frontend (`app.py`) sends `{query, session_id, clarification_state}` to `invoke-lambda`, which runs `flow_router.py` and either returns a clarification/refusal or invokes the Amazon Bedrock Agent. The Agent queries the Knowledge Base (OpenSearch Serverless) and/or `action-lambda` (LlamaIndex + `AthenaGuard` + Amazon Athena). `invoke-lambda` extracts traces, fuses evidence, grounds claims, and returns the response with metadata to Streamlit, where users can submit feedback to `feedback.py`.

**Q5. Which parts are verified locally versus blocked on AWS?**  
All Python logic (`AthenaGuard`, `Flow`, `Verify`, `feedback.py`), mocked Lambda/DB integration, `evaluation/run_eval.py`, and local Streamlit `1.54.0` (`AppTest` + headless server) are verified locally. Live AWS Bedrock, Knowledge Base, Glue, and Athena execution is `BLOCKED – AWS account unavailable`.

**Q6. Why is `streamlit==1.54.0` used, and how was it tested locally?**  
`code/streamlit-app/requirements.txt` pins `streamlit==1.54.0`. It was installed in `.venv` and verified both via `streamlit.testing.v1.AppTest` (`test_streamlit_apptest.py`) and by starting the headless Streamlit server in `NEXAQUERY_MODE=LOCAL` on port `8632` (`HTTP 200 ok` on `/_stcore/health`). Browser-level UI automation was not performed.

**Q7. What is the role of `cdk.json` and `code/code_stack.py`?**  
They define the AWS CDK infrastructure (`chatbot-stack`, Bedrock Agent, Knowledge Base, OpenSearch Serverless, Glue, Athena WorkGroup, Lambdas, ECS Fargate). They are preserved intact and were not deployed.

---

## C. AthenaGuard & SQL Validation

**Q8. Why is AthenaGuard necessary if LlamaIndex generates the SQL?**  
LLMs can hallucinate table/column names, emit `SELECT *`, omit `LIMIT`, or be tricked via prompt injection into generating `DROP`/`DELETE`/`UNION` statements. AthenaGuard enforces deterministic safety before any query reaches Athena.

**Q9. How is unsafe SQL blocked in `athena_guard.py`?**  
`AthenaGuard` parses SQL with `sqlglot` (`dialect="athena"`) and rejects multi-statement queries, `--` and `/* */` comments, non-`SELECT` statements (DDL/DML/`UNION`), `SELECT *`, unapproved tables/schemas, unapproved columns, and `LIMIT <= 0`.

**Q10. How does AthenaGuard handle `SELECT secret_col AS instance_name` or nested subqueries?**  
It performs alias-scoped column validation across the AST (including nested subqueries and CTEs), checking the underlying source column (`secret_col`) against the 9-column `ec2_pricing` allow-list rather than being fooled by the alias (`instance_name`).

**Q11. How does `LIMIT` enforcement work?**  
If a valid `SELECT` omits `LIMIT`, AthenaGuard injects `LIMIT 100`. If `LIMIT > 100` (e.g., `LIMIT 5000`), it clamps it to `100`. If `LIMIT <= 0`, it rejects the query.

**Q12. How does single-attempt controlled repair work, and can it bypass validation?**  
On repairable execution errors (syntax/resource/execution), `GuardedSQLDatabase` calls `repair_fn` at most once (`max_repair_attempts=1`). Permission and timeout errors never retry. Any repaired SQL is re-validated by `AthenaGuard`, so unsafe repaired SQL is blocked before execution.

**Q13. Why is `last_record` reset at the start of `get_response()` and `run_sql()`?**  
To prevent an earlier successful SQL `ExecutionRecord` from being reused if a subsequent invocation fails before reaching `run_sql()`.

**Q14. What is a known limitation of AthenaGuard?**  
It enforces syntactic/AST/allow-list rules, not semantic tautology detection—for example, `WHERE instance_name = 't3.micro' OR '1'='1'` is syntactically valid read-only SQL over approved columns.

---

## D. NexaQuery Flow, Routing & Clarification

**Q15. How does NexaQuery decide between `DOCUMENT`, `DATABASE`, `HYBRID`, `CLARIFICATION`, and `UNSUPPORTED`?**  
`flow_router.py` (`classify_query`) uses deterministic rule/keyword/constraint checks over the query and `session_context`. Out-of-domain queries and live Spot pricing requests route to `UNSUPPORTED`; missing instance/region/OS or prompt-injection inputs route to `CLARIFICATION`; qualitative questions route to `DOCUMENT`; pricing/vCPU/memory questions route to `DATABASE`; combined questions route to `HYBRID`.

**Q16. Why is clarification state carried by the client instead of Lambda memory?**  
AWS Lambda containers are stateless and can scale across containers or cold-start at any time. Carrying `clarification_state` in the client payload (Streamlit `st.session_state`) ensures clarification survives cold starts and container switches.

**Q17. How do you prevent malformed or oversized `clarification_state` attacks?**  
`validate_clarification_state()` validates structure, types, and size limits, safely rejecting malformed or oversized payloads without crashing.

**Q18. How do you know whether both sources in a `HYBRID` query actually executed?**  
A `HYBRID` route decision only expresses *intent*. `extract_trace_observations()` and `_build_execution_summary()` inspect actual Bedrock trace events (`invocationInput` and `observation`) to record `source_execution_details` with 6 distinct states: `requested`, `invocation_attempted`, `executed_successfully`, `returned_usable_evidence`, `failed`, and `returned_empty_result`.

**Q19. How are partial hybrid failures handled?**  
If one source succeeds and the other fails or is skipped, `execution_summary` records `failed_sources`, `_append_hybrid_partial_warning()` appends an honest warning to the answer, and Streamlit displays `Failed Sources` in `Verification Metadata`.

**Q20. How are empty successful SQL results distinguished from failed SQL queries?**  
A failed SQL query has `execution_status="error"` or `"blocked"`, producing `failed=True` and `executed_successfully=False`. An empty successful SQL query has `execution_status="success"` and `returned_information=""`, producing `executed_successfully=True`, `returned_empty_result=True`, and `returned_usable_evidence=False`.

---

## E. Evidence Fusion, Freshness & Provenance

**Q21. What are the five evidence fusion outcomes in `evidence_engine.py`?**  
`CORROBORATED`, `CONFLICTING`, `INCOMPARABLE`, `SINGLE_SOURCE`, and `INSUFFICIENT`.

**Q22. How do you detect conflicting evidence?**  
When `fuse_evidence(items, observations)` receives comparable numeric `ComparableObservation` records for the same metric, instance, region, OS, and pricing model with differing values (e.g., `$0.0104` vs `$0.0250`), it sets `overall_status="CONFLICTING"` and `conflicts_detected=True` instead of silently picking one.

**Q23. How does `INCOMPARABLE` differ from `CONFLICTING`?**  
`INCOMPARABLE` occurs when observations differ on a comparison dimension (such as `us-east-1` vs `eu-west-1` or `Linux` vs `Windows`), whereas `CONFLICTING` occurs when all dimensions match but the values disagree.

**Q24. How is evidence freshness classified?**  
`evaluate_freshness()` classifies timestamps into `current`, `stale`, `historical` (for `static_snapshot` sources), or `unknown` (when publication date is missing—never inventing a date).

**Q25. How does claim-level grounding prevent hallucinated citations?**  
`build_grounded_answer()` links claims to observed evidence IDs, and `verify_claim_references()` checks that every `supporting_evidence_id` exists in the validated `evidence_items` list.

---

## F. Datasets, Evaluation Metrics & Limitations

**Q26. What datasets are bundled in the repository and what are their anomalies?**  
1. `ec2_pricing_762.csv`: `1,056` rows, `9` columns, `0` duplicates; all `1,056` rows have `Linux_Spot_Minimum_Cost_Hourly == 0.0`.  
2. `ec2_dg.zip`: `761` valid JSON docs (`651` unique URLs), `1` skipped `.ipynb_checkpoints` artifact, and `761/761` files use typo key `'Concent'` instead of `'Content'`.

**Q27. Why are the zero-valued Spot prices not treated as free?**  
In `ec2_pricing_762.csv`, every single row (`1,056/1,056`) has `0.0` for Spot price, indicating the column is unpopulated/unverified in this static snapshot—not that EC2 Spot instances cost `$0.00`.

**Q28. What are the licensing and capture dates of the bundled datasets?**  
Both are `UNKNOWN` (while the repository's `LICENSE` file is MIT-0 for software code).

**Q29. What does `1.0` (`100%`) evaluation score in `run_eval.py` actually mean?**  
It means all deterministic local suites passed: `61` core cases (`30/30` routing, `22/22` SQL AST/allow-list, `9/9` structural evidence/grounding) plus `41` local end-to-end cases (`24/24` document retrieval, `15/15` local SQL execution, `2/2` local hybrid execution) = `102` cases in `eval_dataset.json` (`v1.5.0`), along with `12/12` programmatic cases in `answer_verification_suite`. It does **not** mean live LLM semantic NLI accuracy is verified (`semantic_verification_performed: false`).

**Q30. What is the difference between unit/structural tests and semantic evaluation?**  
Unit and structural tests verify code invariants (routing rules, SQL AST blocking, reference IDs, fusion states). Semantic evaluation measures whether a live LLM generates factually accurate, fluent natural-language answers—which is `NOT VERIFIED` here (`semantic_answer_accuracy_verified: false`).

**Q31. Which metrics does `run_eval.py` compute, and how does it handle zero-support classes?**  
It computes `tp`, `fp`, `fn`, `tn`, `support`, `precision`, `recall`, `specificity`, and a `5×5` routing confusion matrix. Zero-support classes (`support == 0`) guard against division by zero by returning `recall = 0.0` and `precision = 0.0` (when `tp + fp == 0`).

---

## G. Feedback Storage, Privacy & Multi-Process Locking

**Q32. Why wasn't `threading.Lock()` alone sufficient for `feedback.py`?**  
`threading.Lock()` only synchronizes threads within one Python process. Multiple processes (e.g., concurrent workers or review scripts) could race on writes or lose appends during `os.replace()`.

**Q33. Explain the stable `.lock` file protocol in `feedback.py`.**  
`_locked_feedback_file()` resolves `target.resolve()` and acquires an OS-level exclusive lock on a separate sidecar `<resolved_target>.lock` file (`msvcrt.locking` with `LK_NBLCK` retry on Windows; `fcntl.flock` on POSIX) inside `_THREAD_LOCK`. Because `os.replace()` only swaps the data file, the `.lock` file inode remains stable across all processes.

**Q34. What Windows-specific concurrency issue did stress testing uncover, and how was it fixed?**  
Under 4-process stress, `os.replace(tmp_path, target)` transiently raised `PermissionError (WinError 5)`. Adding `_atomic_replace()` with a bounded `20 × 15ms` retry on `PermissionError` and `try/finally` temp-file cleanup resolved it.

**Q35. How does `feedback.py` protect user privacy and secrets?**  
`redact_sensitive_text()` redacts AWS `AKIA`/`ASIA` keys, `aws_secret_access_key`, `aws_session_token`, `x-amz-security-token`, `password`/`secret`/`api_key`/`token`, `Bearer` tokens, 12-digit ARN account IDs, SSNs, and emails across all fields, and caps field lengths (`500`/`1000`/`1000` chars).

**Q36. Can an ordinary user set `review_status="reviewed_approved"` via `save_feedback()`?**  
No. `save_feedback()` does not accept `review_status` or `reviewer_notes` parameters (raising `TypeError` if passed) and hardcodes `review_status="pending_review"`.

**Q37. How does `feedback.py` handle duplicate submissions and corrupt/truncated JSONL lines?**  
Duplicate `(session_id, question, answer, rating)` submissions return the existing record without appending. `load_feedback_with_diagnostics()` catches `JSONDecodeError`, `TypeError`, and `ValueError`, skips corrupt/truncated lines without crashing, and reports `malformed_lines_skipped`.

---

## H. Testing, Limitations & Future Scope

**Q38. How many automated tests pass, and what do they cover?**  
`250/250` tests pass in `63.970s`, covering AthenaGuard validation/repair, Flow routing/clarification, Evidence integrity/fusion, Verify dataset/eval/feedback (including multi-process `.lock` stress), Auth/RBAC, Observability/recovery, Approved examples & Lambda isolation, integrated Guard+Flow+Verify acceptance, and real Streamlit `AppTest`.

**Q39. Why is live AWS functionality marked `BLOCKED`?**  
No active AWS account/credentials are available (`Task 02.4B: BLOCKED – AWS account unavailable`), and project rules forbid creating accounts or making paid AWS calls.

**Q40. What happens if `AppTest` runs without mocking `boto3.client`?**  
`connections.py` creates a `boto3.client("lambda", ...)` which would attempt a network call to AWS Lambda on `invoke()`. Mocking `boto3.client` isolates the external AWS boundary.

**Q41. How does the Streamlit UI handle storage errors in `feedback.py`?**  
`app.py` wraps `save_feedback()` and `summarize_feedback()` in `try/except (ValueError, OSError)` and displays `st.error(...)` instead of crashing.

**Q42. How does `app.py` prevent stale state when starting a new conversation?**  
Clicking `"New Conversation"` resets `session_id`, `user_input`, `clarification_state = None`, and `last_route = "UNKNOWN"`.

**Q43. Why does `tests/test_verify.py` load `feedback.py` via `importlib.util.spec_from_file_location`?**  
Because both `code/streamlit-app/` and `code/lambdas/action-lambda/` have a `connections.py` file; adding `code/streamlit-app` to `sys.path` globally during `unittest discover` would cause a module name collision.

**Q44. What would be required to move from `PARTIAL PASS` to full production `PASS`?**  
Deploy the CDK stack to an active AWS account, ingest `ec2_dg.zip` and `ec2_pricing_762.csv` into OpenSearch/Glue, run live end-to-end integration tests, perform live semantic answer evaluation, and add browser-level UI tests.

**Q45. Why did `test_04` in `test_integrated_acceptance.py` use a dummy `_FakeSQLDatabase` class instead of `MagicMock`?**  
Because `GuardedSQLDatabase` subclasses `SQLDatabase`; subclassing a `MagicMock` instance overrides normal method inheritance, whereas a plain dummy class lets `GuardedSQLDatabase.run_sql()` execute its real `AthenaGuard` validation logic.

**Q46. How does `dataset_validator.py` handle the `.ipynb_checkpoints` file in `ec2_dg.zip`?**  
It explicitly skips entries containing `.ipynb_checkpoints/`, records `skipped_checkpoints: 1` and its filename in metadata, and validates the remaining `761` JSON documents.

