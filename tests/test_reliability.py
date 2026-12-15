"""
Task 13 Production Reliability and Fault Tolerance regression tests.

Covers bounded execution & timeouts, concurrency & lock-timeout recovery,
hybrid partial-failure preservation, data/ZIP/CSV/feedback recovery,
bounded retry & duplicate-feedback idempotency, and observability/health checks.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch
import zipfile

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_RUNTIME_DIR = ROOT_DIR / "code" / "local_runtime"
ACTION_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "action-lambda"
STREAMLIT_DIR = ROOT_DIR / "code" / "streamlit-app"

for p in (str(LOCAL_RUNTIME_DIR), str(ACTION_LAMBDA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from athena_guard import AthenaGuard, AthenaGuardConfig, AthenaGuardError  # noqa: E402
from document_retriever import LocalDocumentRetriever  # noqa: E402
import local_db as local_db_mod  # noqa: E402
from local_db import LocalEC2Database  # noqa: E402
from local_engine import (  # noqa: E402
    get_local_database,
    get_local_health_status,
    get_local_retriever,
    process_local_query,
)

_fb_spec = importlib.util.spec_from_file_location(
    "streamlit_feedback_rel", STREAMLIT_DIR / "feedback.py"
)
feedback = importlib.util.module_from_spec(_fb_spec)
assert _fb_spec and _fb_spec.loader
sys.modules["streamlit_feedback_rel"] = feedback
_fb_spec.loader.exec_module(feedback)  # noqa: E402


class TestTask13TimeoutsAndLockRecovery(unittest.TestCase):
    """Bounded execution, retrieval timeout, and SQLite lock-timeout recovery."""

    def test_document_retriever_timeout_propagates_cleanly(self):
        retriever = get_local_retriever()
        # Simulate monotonic clock advancing past deadline during scoring
        with patch(
            "document_retriever.time.monotonic",
            side_effect=[0.0, 10.0, 10.0],
        ):
            with self.assertRaises(TimeoutError):
                retriever.retrieve("ec2 security groups", timeout_seconds=0.5)

        # In process_local_query, TimeoutError on KB is captured cleanly with metrics
        timeout_retriever = MagicMock()
        timeout_retriever.retrieve.side_effect = TimeoutError("exceeded")
        res = process_local_query(
            "How do EC2 security groups work?",
            retriever=timeout_retriever,
            correlation_id="corr-kb-timeout",
        )
        self.assertEqual(res["correlation_id"], "corr-kb-timeout")
        self.assertEqual(res["diagnostics"]["timeout_count"], 1)
        self.assertEqual(res["diagnostics"]["resource_limit_failures"], 1)
        self.assertEqual(res["execution_summary"]["source_statuses"]["knowledge_base"], "failed")

    def test_sqlite_lock_timeout_and_subsequent_recovery(self):
        db = LocalEC2Database()
        try:
            # Hold lock in background thread longer than patched lock timeout
            held = threading.Event()
            release = threading.Event()

            def _holder():
                db._lock.acquire()
                held.set()
                release.wait(timeout=2.0)
                db._lock.release()

            t = threading.Thread(target=_holder, daemon=True)
            t.start()
            held.wait(timeout=1.0)
            try:
                with patch.object(local_db_mod, "SQLITE_LOCK_TIMEOUT_SECONDS", 0.05):
                    res = db.execute_sql(
                        "SELECT instance_name FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 1"
                    )
                self.assertEqual(res.execution_status, "failed")
                self.assertEqual(res.error_code, "ATHENA_TIMEOUT")
                self.assertIn("timed out", (res.error_message or "").lower())
            finally:
                release.set()
                t.join(timeout=2.0)

            # After lock release, subsequent valid query must succeed
            ok_res = db.execute_sql(
                "SELECT instance_name FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 1"
            )
            self.assertEqual(ok_res.execution_status, "success")
            self.assertEqual(len(ok_res.rows), 1)
        finally:
            db.close()


class TestTask13HybridPartialFailureAndHealth(unittest.TestCase):
    """Partial-failure preservation across HYBRID queries and health checks."""

    def test_hybrid_preserves_db_when_kb_fails_and_vice_versa(self):
        hybrid_q = "What is the hourly price of t3.micro and how do security groups work?"

        # 1. KB fails, DB succeeds -> DB evidence preserved
        broken_ret = MagicMock()
        broken_ret.retrieve.side_effect = RuntimeError("KB archive unreadable")
        res_kb_fail = process_local_query(hybrid_q, retriever=broken_ret)
        self.assertEqual(res_kb_fail["execution_summary"]["source_statuses"]["knowledge_base"], "failed")
        self.assertEqual(res_kb_fail["execution_summary"]["source_statuses"]["athena_sql"], "complete")
        self.assertIn("t3.micro", res_kb_fail["answer"])
        self.assertIn("Incomplete Evidence Warning", res_kb_fail["answer"])

        # 2. DB fails, KB succeeds -> KB evidence preserved
        broken_db = MagicMock()
        broken_db.execute_sql.side_effect = RuntimeError("SQLite unavailable")
        res_db_fail = process_local_query(hybrid_q, local_db=broken_db)
        self.assertEqual(res_db_fail["execution_summary"]["source_statuses"]["knowledge_base"], "complete")
        self.assertEqual(res_db_fail["execution_summary"]["source_statuses"]["athena_sql"], "failed")
        self.assertIn("Document Excerpts", res_db_fail["answer"])
        self.assertIn("Incomplete Evidence Warning", res_db_fail["answer"])

        # 3. Both fail -> neither fabricated
        res_both_fail = process_local_query(hybrid_q, retriever=broken_ret, local_db=broken_db)
        self.assertEqual(
            set(res_both_fail["execution_summary"]["failed_sources"]),
            {"knowledge_base", "athena_sql"},
        )

    def test_local_health_status_distinguishes_ready_degraded_unavailable(self):
        from local_db import DEFAULT_PRICING_CSV_PATH, LocalEC2Database

        healthy = get_local_health_status()
        self.assertEqual(healthy["status"], "ready")
        self.assertTrue(healthy["process_running"])
        self.assertTrue(healthy["can_accept_requests"])
        self.assertGreater(healthy["sources"]["knowledge_base"]["document_count"], 700)
        self.assertEqual(healthy["sources"]["local_database"]["row_count"], 1288)

        # Preserve explicit 1,056-row bundled snapshot check
        bundled_db = LocalEC2Database(csv_path=DEFAULT_PRICING_CSV_PATH)
        try:
            bundled_health = get_local_health_status(
                retriever=get_local_retriever(),
                local_db=bundled_db,
            )
            self.assertEqual(bundled_health["sources"]["local_database"]["row_count"], 1056)
        finally:
            bundled_db.close()

        degraded = get_local_health_status(
            retriever=get_local_retriever(),
            local_db=MagicMock(row_count=0, _conn=None),
        )
        self.assertEqual(degraded["status"], "degraded")
        self.assertTrue(degraded["can_accept_requests"])

        unavailable = get_local_health_status(
            retriever=MagicMock(documents=[]),
            local_db=MagicMock(row_count=0, _conn=None),
        )
        self.assertEqual(unavailable["status"], "unavailable")
        self.assertFalse(unavailable["can_accept_requests"])


class TestTask13DataFeedbackAndRetryRecovery(unittest.TestCase):
    """Dataset corruption recovery, feedback atomic/idempotent writes, and bounded retries."""

    def test_csv_missing_empty_schema_mismatch_and_bad_types(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with self.assertRaises(FileNotFoundError):
                LocalEC2Database(csv_path=tmp / "missing.csv")

            empty_csv = tmp / "empty.csv"
            empty_csv.write_text(
                "Instance_Name_Alias,Instance_Name,Instance_Memory_GiB,Number_vCPUs,"
                "Instance_Storage_Type_and_Capacity,Network_Performance,"
                "On_Demand_hourly_price,Linux_Reserved_Cost_1_Year_Hourly\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                LocalEC2Database(csv_path=empty_csv)

            bad_schema = tmp / "bad_schema.csv"
            bad_schema.write_text("Instance_Name,On_Demand_hourly_price\nt3.micro,0.01\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                LocalEC2Database(csv_path=bad_schema)

            bad_type = tmp / "bad_type.csv"
            bad_type.write_text(
                "Instance_Name_Alias,Instance_Name,Instance_Memory_GiB,Number_vCPUs,"
                "Instance_Storage_Type_and_Capacity,Network_Performance,"
                "On_Demand_hourly_price,Linux_Reserved_Cost_1_Year_Hourly\n"
                "t3.micro,t3.micro,NOT_A_FLOAT,2,EBS only,Up to 5 Gigabit,0.0104,0.006\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                LocalEC2Database(csv_path=bad_type)

    def test_zip_corrupted_empty_and_malformed_json_recovery(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bad_zip = tmp / "corrupt.zip"
            bad_zip.write_bytes(b"not a zip archive")
            with self.assertRaises(ValueError):
                LocalDocumentRetriever(zip_path=bad_zip)

            empty_zip = tmp / "empty.zip"
            with zipfile.ZipFile(empty_zip, "w") as zf:
                zf.writestr("bad.json", "{broken json")
            with self.assertRaises(ValueError):
                LocalDocumentRetriever(zip_path=empty_zip)

            mixed_zip = tmp / "mixed.zip"
            with zipfile.ZipFile(mixed_zip, "w") as zf:
                zf.writestr("bad.json", "{broken json")
                zf.writestr(
                    "good.json",
                    '{"Topic": "EC2 Security Groups", "Url": "https://example.com/sg", "Content": "Security groups act as virtual firewalls."}',
                )
            ret = LocalDocumentRetriever(zip_path=mixed_zip)
            self.assertEqual(ret.malformed_count, 1)
            self.assertEqual(len(ret.documents), 1)

    def test_feedback_duplicate_suppression_and_atomic_replace_failure_recovery(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "fb.jsonl"
            r1 = feedback.save_feedback(
                session_id="s1",
                question="What is t3.micro price?",
                answer="0.0104",
                route="DATABASE",
                rating="helpful",
                log_path=log_path,
            )
            # Duplicate retry returns original record without duplicating
            r2 = feedback.save_feedback(
                session_id="s1",
                question="What is t3.micro price?",
                answer="0.0104",
                route="DATABASE",
                rating="helpful",
                log_path=log_path,
            )
            self.assertEqual(r1.feedback_id, r2.feedback_id)
            self.assertEqual(feedback.summarize_feedback(log_path)["total"], 1)

            # Simulate failed atomic replacement during review update
            with patch.object(feedback.os, "replace", side_effect=PermissionError("disk locked")):
                with self.assertRaises(PermissionError):
                    feedback.update_review_status(
                        r1.feedback_id, "reviewed_approved", log_path=log_path
                    )
            # Original record remains intact and no .tmp files left behind
            records = feedback.load_feedback(log_path)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].review_status, "pending_review")
            self.assertEqual(list(Path(tmpdir).glob("*.tmp.*")), [])

    def test_athena_guard_bounded_retry_and_no_retry_on_validation_error(self):
        guard = AthenaGuard(AthenaGuardConfig(max_repair_attempts=1))
        calls = []

        def _execute_fn(sql: str):
            calls.append(sql)
            raise RuntimeError("SYNTAX_ERROR: bad token")

        def _repair_fn(sql: str, classified):
            return "SELECT instance_name FROM ec2_pricing LIMIT 5"

        with self.assertRaises(AthenaGuardError):
            guard.execute_with_repair(
                "SELECT instance_name FROM ec2_pricing LIMIT 5",
                execute_fn=_execute_fn,
                repair_fn=_repair_fn,
            )
        self.assertEqual(len(calls), 2)  # initial + 1 bounded repair

        # Validation error must NEVER trigger execute_fn or repair_fn
        calls.clear()
        repair_mock = MagicMock()
        with self.assertRaises(AthenaGuardError):
            guard.execute_with_repair(
                "DROP TABLE ec2_pricing",
                execute_fn=_execute_fn,
                repair_fn=repair_mock,
            )
        self.assertEqual(len(calls), 0)
        repair_mock.assert_not_called()


class TestTask131AdversarialClosure(unittest.TestCase):
    """Task 13.1: mid-loop retrieval timeout, SQLite lock/context recovery, 6-state hybrid matrix, and feedback write failures."""

    def test_retrieval_midloop_timeout_preserves_index_and_concurrent_reads(self):
        retriever = get_local_retriever()
        doc_count_before = len(retriever.documents)
        idf_count_before = len(retriever._idf)

        # Force timeout mid-loop: deadline=10.0, idx=0 check=10.001 (passes), idx=50 check=20.0 (> deadline -> TimeoutError)
        with patch(
            "document_retriever.time.monotonic",
            side_effect=[10.0, 10.001, 20.0],
        ):
            with self.assertRaises(TimeoutError):
                retriever.retrieve("ec2 security groups rules", timeout_seconds=0.5)

        # Cached token indexes remain intact and subsequent valid query succeeds
        self.assertEqual(len(retriever.documents), doc_count_before)
        self.assertEqual(len(retriever._idf), idf_count_before)
        hits = retriever.retrieve("ec2 security groups")
        self.assertGreater(len(hits), 0)

        # Concurrent retrieval remains safe
        with ThreadPoolExecutor(max_workers=6) as pool:
            batch = list(pool.map(lambda _: retriever.retrieve("ec2 security groups"), range(12)))
        self.assertTrue(all(len(h) > 0 for h in batch))

    def test_sqlite_exception_releases_lock_and_context_manager_closes(self):
        with LocalEC2Database() as db:
            # Force sqlite3.OperationalError on a real connection wrapper
            real_conn = db._conn
            bad_conn = MagicMock(wraps=real_conn)
            bad_conn.execute.side_effect = sqlite3.OperationalError("forced I/O failure")
            db._conn = bad_conn
            try:
                res = db.execute_sql(
                    "SELECT instance_name FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 1"
                )
                self.assertEqual(res.execution_status, "failed")
                self.assertEqual(res.error_code, "ATHENA_EXECUTION_ERROR")
                self.assertNotIn("forced I/O failure", res.error_message or "")
                # Lock MUST be released after exception
                acquired = db._lock.acquire(blocking=False)
                self.assertTrue(acquired, "Lock was left held after sqlite3.OperationalError")
                db._lock.release()
            finally:
                db._conn = real_conn

            # Subsequent valid query succeeds
            ok = db.execute_sql(
                "SELECT instance_name FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 1"
            )
            self.assertEqual(ok.execution_status, "success")
            self.assertEqual(len(ok.rows), 1)

        # Context manager __exit__ closed the connection
        self.assertIsNone(db._conn)

    def test_hybrid_six_state_partial_failure_matrix(self):
        hybrid_q = "What is the hourly price of t3.micro and how do security groups work?"
        real_ret = get_local_retriever()
        real_db = get_local_database()

        empty_ret = MagicMock()
        empty_ret.retrieve.return_value = []
        fail_ret = MagicMock()
        fail_ret.retrieve.side_effect = RuntimeError("KB disk error")

        empty_db = MagicMock()
        empty_db.execute_sql.return_value = local_db_mod.LocalSQLResult(
            execution_status="success",
            sql_query="SELECT instance_name FROM ec2_pricing WHERE 1=0 LIMIT 1",
            rows=[],
            returned_information="",
            truncated=False,
            returned_row_count=0,
        )
        fail_db = MagicMock()
        fail_db.execute_sql.side_effect = RuntimeError("DB disk error")

        # 1. Success + Success
        r_ss = process_local_query(hybrid_q, retriever=real_ret, local_db=real_db)
        self.assertEqual(r_ss["execution_summary"]["source_statuses"], {"knowledge_base": "complete", "athena_sql": "complete"})
        self.assertEqual(r_ss["execution_summary"]["failed_sources"], [])
        self.assertNotIn("Incomplete Evidence Warning", r_ss["answer"])

        # 2. Success + Failure
        r_sf = process_local_query(hybrid_q, retriever=real_ret, local_db=fail_db)
        self.assertEqual(r_sf["execution_summary"]["source_statuses"], {"knowledge_base": "complete", "athena_sql": "failed"})
        self.assertFalse(r_sf["execution_summary"]["source_execution_details"]["athena_sql"]["returned_empty_result"])
        self.assertEqual(r_sf["execution_summary"]["failed_sources"], ["athena_sql"])
        self.assertNotEqual(r_sf["fusion"]["overall_status"], "CORROBORATED")
        self.assertIn("Incomplete Evidence Warning", r_sf["answer"])

        # 3. Failure + Success
        r_fs = process_local_query(hybrid_q, retriever=fail_ret, local_db=real_db)
        self.assertEqual(r_fs["execution_summary"]["source_statuses"], {"knowledge_base": "failed", "athena_sql": "complete"})
        self.assertFalse(r_fs["execution_summary"]["source_execution_details"]["knowledge_base"]["returned_empty_result"])
        self.assertEqual(r_fs["execution_summary"]["failed_sources"], ["knowledge_base"])
        self.assertNotEqual(r_fs["fusion"]["overall_status"], "CORROBORATED")
        self.assertIn("Incomplete Evidence Warning", r_fs["answer"])

        # 4. Failure + Failure
        r_ff = process_local_query(hybrid_q, retriever=fail_ret, local_db=fail_db)
        self.assertEqual(set(r_ff["execution_summary"]["failed_sources"]), {"knowledge_base", "athena_sql"})
        self.assertNotEqual(r_ff["fusion"]["overall_status"], "CORROBORATED")
        self.assertIn("Incomplete Evidence Warning", r_ff["answer"])

        # 5. Empty + Success
        r_es = process_local_query(hybrid_q, retriever=empty_ret, local_db=real_db)
        self.assertEqual(r_es["execution_summary"]["source_statuses"], {"knowledge_base": "complete", "athena_sql": "complete"})
        self.assertTrue(r_es["execution_summary"]["source_execution_details"]["knowledge_base"]["returned_empty_result"])
        self.assertFalse(r_es["execution_summary"]["source_execution_details"]["knowledge_base"]["failed"])
        self.assertNotEqual(r_es["fusion"]["overall_status"], "CORROBORATED")

        # 6. Success + Empty
        r_se = process_local_query(hybrid_q, retriever=real_ret, local_db=empty_db)
        self.assertEqual(r_se["execution_summary"]["source_statuses"], {"knowledge_base": "complete", "athena_sql": "complete"})
        self.assertTrue(r_se["execution_summary"]["source_execution_details"]["athena_sql"]["returned_empty_result"])
        self.assertFalse(r_se["execution_summary"]["source_execution_details"]["athena_sql"]["failed"])
        self.assertNotEqual(r_se["fusion"]["overall_status"], "CORROBORATED")

    def test_health_status_handles_missing_and_corrupted_sources(self):
        with patch("local_engine.get_local_retriever", side_effect=FileNotFoundError("missing zip")):
            with patch("local_engine.get_local_database", side_effect=ValueError("corrupt csv")):
                status = get_local_health_status()
                self.assertTrue(status["process_running"])
                self.assertFalse(status["can_accept_requests"])
                self.assertEqual(status["status"], "unavailable")
                self.assertFalse(status["sources"]["knowledge_base"]["available"])
                self.assertFalse(status["sources"]["local_database"]["available"])

    def test_feedback_disk_write_failure_releases_lock_and_recovers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "fb_disk_err.jsonl"
            # Corrupt existing JSONL line + 1 valid line
            valid = feedback.save_feedback("s0", "q0", "a0", "DOCUMENT", "helpful", log_path=log_path)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write("{corrupted_json_line\n")

            records, malformed = feedback.load_feedback_with_diagnostics(log_path)
            self.assertEqual(len(records), 1)
            self.assertEqual(malformed, 1)

            # Force OSError during append write, then verify lock is released and next write succeeds
            orig_open = Path.open

            def _failing_open(self_path, mode="r", *args, **kwargs):
                if self_path == log_path and "a" in mode:
                    raise OSError("Simulated disk full")
                return orig_open(self_path, mode, *args, **kwargs)

            with patch.object(Path, "open", _failing_open):
                with self.assertRaises(OSError):
                    feedback.save_feedback("s1", "q1", "a1", "DATABASE", "helpful", log_path=log_path)

            # Next write must succeed (lock released)
            r2 = feedback.save_feedback("s1", "q1", "a1", "DATABASE", "helpful", log_path=log_path)
            self.assertNotEqual(r2.feedback_id, valid.feedback_id)
            records2, malformed2 = feedback.load_feedback_with_diagnostics(log_path)
            self.assertEqual(len(records2), 2)
            self.assertEqual(malformed2, 1)


if __name__ == "__main__":
    unittest.main()
