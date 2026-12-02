"""
Tests for NexaQuery Verify (Task 03 / 03.1):
  - Dataset quality & provenance validation against actual bundled datasets
  - Automated evaluation runner across Flow Router, AthenaGuard, and Evidence/Grounding
  - User feedback & human-review persistence, redaction, concurrency, and recovery
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT_DIR / "evaluation"
STREAMLIT_DIR = ROOT_DIR / "code" / "streamlit-app"

if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from dataset_validator import (  # noqa: E402
    validate_ec2_pricing_csv,
    validate_eval_dataset,
    validate_kb_zip,
)
from run_eval import _compute_multiclass_metrics, run_evaluation  # noqa: E402

_fb_spec = importlib.util.spec_from_file_location(
    "streamlit_feedback", STREAMLIT_DIR / "feedback.py"
)
_fb_mod = importlib.util.module_from_spec(_fb_spec)
assert _fb_spec.loader is not None
sys.modules["streamlit_feedback"] = _fb_mod
_fb_spec.loader.exec_module(_fb_mod)

load_feedback = _fb_mod.load_feedback
load_feedback_with_diagnostics = _fb_mod.load_feedback_with_diagnostics
save_feedback = _fb_mod.save_feedback
summarize_feedback = _fb_mod.summarize_feedback
update_review_status = _fb_mod.update_review_status


class TestDatasetValidation03(unittest.TestCase):
    """Validate actual bundled static snapshots in assets/ and eval_dataset.json."""

    def test_ec2_pricing_csv_valid_with_spot_anomaly_warning(self) -> None:
        res = validate_ec2_pricing_csv(
            ROOT_DIR / "assets" / "data_query_data_source" / "ec2_pricing" / "ec2_pricing_762.csv"
        )
        self.assertTrue(res.is_valid, res.errors)
        self.assertEqual(res.record_count, 1056)
        self.assertEqual(res.source_type, "static_snapshot")
        self.assertEqual(res.metadata["zero_spot_rows"], 1056)
        self.assertFalse(res.metadata["provenance"]["is_live_data"])
        self.assertIn("NOT free", res.metadata["provenance"]["spot_price_semantics"])
        self.assertTrue(any("Spot pricing" in w for w in res.warnings))

    def test_ec2_dg_zip_valid_with_761_docs(self) -> None:
        res = validate_kb_zip(
            ROOT_DIR / "assets" / "knowledgebase_data_source" / "ec2_dg.zip"
        )
        self.assertTrue(res.is_valid, res.errors)
        self.assertEqual(res.record_count, 761)
        self.assertEqual(res.source_type, "static_snapshot")
        self.assertEqual(res.metadata["typo_concent_key_count"], 761)
        self.assertEqual(res.metadata["skipped_checkpoints"], 1)
        self.assertEqual(res.metadata["unique_url_count"], 651)
        self.assertFalse(res.metadata["provenance"]["is_live_data"])

    def test_eval_dataset_validation_and_negative_rejection(self) -> None:
        res = validate_eval_dataset(EVAL_DIR / "eval_dataset.json")
        self.assertTrue(res.is_valid, res.errors)
        self.assertEqual(res.record_count, 61)

        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "bad_eval.json"
            bad_path.write_text(
                json.dumps(
                    {
                        "dataset_version": "0.0.1",
                        "provenance": {"live_aws_verified": True},
                        "routing_cases": [{"id": "X1"}, {"id": "X1"}],
                        "sql_validation_cases": [],
                        "evidence_grounding_cases": [],
                    }
                ),
                encoding="utf-8",
            )
            bad_res = validate_eval_dataset(bad_path)
            self.assertFalse(bad_res.is_valid)
            self.assertTrue(any("live_aws_verified" in e for e in bad_res.errors))
            self.assertTrue(any("duplicate case id" in e for e in bad_res.errors))


class TestEvaluationRunner03(unittest.TestCase):
    """Verify automated evaluation across Flow, AthenaGuard, and Evidence Grounding."""

    def test_run_evaluation_all_metrics_pass(self) -> None:
        report = run_evaluation()
        self.assertFalse(report["live_aws_executed"])
        self.assertFalse(report["semantic_answer_accuracy_verified"])
        self.assertEqual(
            report["evaluation_scope"], "structural_and_deterministic_local_only"
        )
        self.assertTrue(report["overall_passed"])
        self.assertTrue(report["dataset_validation"]["ec2_pricing_csv"]["is_valid"])
        self.assertTrue(report["dataset_validation"]["ec2_dg_zip"]["is_valid"])
        self.assertTrue(report["dataset_validation"]["eval_dataset"]["is_valid"])

        self.assertEqual(report["routing_accuracy"]["score"], 1.0)
        self.assertEqual(report["routing_accuracy"]["total"], 30)
        self.assertIn("DATABASE", report["routing_accuracy"]["per_route"])
        self.assertEqual(
            report["routing_accuracy"]["per_route"]["DATABASE"]["precision"], 1.0
        )
        self.assertEqual(
            report["routing_accuracy"]["per_route"]["DATABASE"]["specificity"], 1.0
        )
        self.assertIn("confusion_matrix", report["routing_accuracy"])

        self.assertEqual(report["sql_validation_accuracy"]["score"], 1.0)
        self.assertEqual(report["sql_validation_accuracy"]["total"], 22)
        cm = report["sql_validation_accuracy"]["confusion_matrix"]
        self.assertEqual(cm["fp"], 0)
        self.assertEqual(cm["fn"], 0)
        self.assertEqual(cm["precision"], 1.0)
        self.assertEqual(cm["recall"], 1.0)
        self.assertEqual(cm["specificity"], 1.0)

        self.assertEqual(report["evidence_grounding_completeness"]["score"], 1.0)
        self.assertEqual(report["evidence_grounding_completeness"]["total"], 9)

        self.assertGreaterEqual(report["local_document_retrieval"]["precision_at_1"], 0.7)
        self.assertGreaterEqual(report["local_document_retrieval"]["recall_at_3"], 0.85)
        self.assertGreaterEqual(report["local_document_retrieval"]["hit_rate_at_3"], 0.9)
        self.assertEqual(report["local_document_retrieval"]["no_result_accuracy"], 1.0)
        self.assertEqual(report["local_sql_execution"]["score"], 1.0)
        self.assertEqual(report["local_sql_execution"]["total"], 15)
        self.assertEqual(report["local_hybrid_execution"]["score"], 1.0)
        self.assertEqual(report["local_hybrid_execution"]["total"], 2)

    def test_zero_support_class_metrics_handled_without_zero_division(self) -> None:
        metrics = _compute_multiclass_metrics(
            [("DATABASE", "DATABASE"), ("DOCUMENT", "DOCUMENT")],
            ["DATABASE", "DOCUMENT", "HYBRID"],
        )
        self.assertEqual(metrics["HYBRID"]["support"], 0)
        self.assertEqual(metrics["HYBRID"]["precision"], 0.0)
        self.assertEqual(metrics["HYBRID"]["recall"], 0.0)
        self.assertEqual(metrics["HYBRID"]["specificity"], 1.0)

    def test_evaluation_runner_surfaces_failures_without_hiding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_ds = Path(tmp) / "failing_eval.json"
            bad_ds.write_text(
                json.dumps(
                    {
                        "dataset_version": "1.1.0",
                        "provenance": {"live_aws_verified": False},
                        "routing_cases": [
                            {
                                "id": "FAIL_R1",
                                "query": "What is Amazon EC2?",
                                "expected_route": "DATABASE",
                                "case_origin": "test",
                                "provenance": {"source_dataset": "test"},
                            }
                        ],
                        "sql_validation_cases": [
                            {
                                "id": "FAIL_S1",
                                "sql": "DROP TABLE ec2_pricing",
                                "expected_valid": True,
                                "case_origin": "test",
                                "provenance": {"source_dataset": "test"},
                            }
                        ],
                        "evidence_grounding_cases": [
                            {
                                "id": "FAIL_E1",
                                "mode": "bad",
                                "expected_answer_substring": "missing_text",
                                "expected_source_substring": "",
                                "expected_fusion_status": "CORROBORATED",
                                "expected_refs_ok": True,
                                "sql_query": None,
                                "returned_information": "hello",
                                "execution_status": "blocked",
                                "kb_refs": [],
                                "case_origin": "test",
                                "provenance": {"source_dataset": "test"},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            report = run_evaluation(bad_ds)
            self.assertFalse(report["overall_passed"])
            self.assertEqual(len(report["routing_accuracy"]["failures"]), 1)
            self.assertEqual(len(report["sql_validation_accuracy"]["failures"]), 1)
            self.assertEqual(
                report["sql_validation_accuracy"]["confusion_matrix"]["fn"], 1
            )
            self.assertEqual(
                len(report["evidence_grounding_completeness"]["failures"]), 1
            )


class TestUserFeedbackAndReview03(unittest.TestCase):
    """Verify local JSONL feedback capture, redaction, recovery, and concurrency."""

    def test_save_load_review_and_summarize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "feedback_log.jsonl"
            rec1 = save_feedback(
                session_id="s1",
                question="What is the hourly price of t3.micro?",
                answer="$0.0104/hr",
                route="DATABASE",
                rating="helpful",
                comment="Exact price and SQL citation.",
                log_path=log_file,
            )
            rec2 = save_feedback(
                session_id="s2",
                question="What is the spot price?",
                answer="Unavailable in static CSV.",
                route="UNSUPPORTED",
                rating="not_helpful",
                comment="Need live spot price.",
                log_path=log_file,
            )

            loaded = load_feedback(log_file)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0].review_status, "pending_review")

            ok = update_review_status(
                rec1.feedback_id,
                "reviewed_approved",
                reviewer_notes="Verified against ec2_pricing_762.csv",
                log_path=log_file,
            )
            self.assertTrue(ok)
            update_review_status(
                rec2.feedback_id,
                "reviewed_flagged",
                reviewer_notes="Expected static snapshot limitation.",
                log_path=log_file,
            )

            summary = summarize_feedback(log_file)
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["helpful"], 1)
            self.assertEqual(summary["not_helpful"], 1)
            self.assertEqual(summary["reviewed_approved"], 1)
            self.assertEqual(summary["reviewed_flagged"], 1)
            self.assertEqual(summary["pending_review"], 0)
            self.assertEqual(summary["malformed_lines_skipped"], 0)

    def test_invalid_rating_and_review_status_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "feedback_log.jsonl"
            with self.assertRaises(ValueError):
                save_feedback("s1", "q", "a", "DOCUMENT", "invalid_rating", log_path=log_file)
            with self.assertRaises(ValueError):
                update_review_status("fb-1", "bad_status", log_path=log_file)

    def test_secret_pii_redaction_truncation_and_privilege_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "feedback_log.jsonl"
            long_answer = "A" * 1500
            rec = save_feedback(
                session_id="s-sec",
                question="My key AKIAIOSFODNN7EXAMPLE and email alice@example.com",
                answer=long_answer,
                route="DATABASE",
                rating="helpful",
                comment="aws_secret_access_key=SuperSecret123 Bearer tok_abc123",
                log_path=log_file,
            )
            self.assertNotIn("AKIAIOSFODNN7EXAMPLE", rec.question)
            self.assertIn("[REDACTED_AWS_KEY]", rec.question)
            self.assertNotIn("alice@example.com", rec.question)
            self.assertIn("[REDACTED_EMAIL]", rec.question)
            self.assertNotIn("SuperSecret123", rec.comment)
            self.assertIn("[REDACTED_SECRET]", rec.comment)
            self.assertNotIn("tok_abc123", rec.comment)
            self.assertIn("[REDACTED_TOKEN]", rec.comment)
            self.assertEqual(len(rec.answer), 1000)
            self.assertEqual(rec.review_status, "pending_review")

            with self.assertRaises(TypeError):
                save_feedback(
                    "s-sec",
                    "q",
                    "a",
                    "DATABASE",
                    "helpful",
                    review_status="reviewed_approved",  # type: ignore[call-arg]
                    log_path=log_file,
                )

    def test_duplicate_suppression_and_malformed_jsonl_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "feedback_log.jsonl"
            r1 = save_feedback(
                "s1", "What is EC2?", "Virtual server.", "DOCUMENT", "helpful", log_path=log_file
            )
            r2 = save_feedback(
                "s1", "What is EC2?", "Virtual server.", "DOCUMENT", "helpful", log_path=log_file
            )
            self.assertEqual(r1.feedback_id, r2.feedback_id)
            self.assertEqual(len(load_feedback(log_file)), 1)

            with log_file.open("a", encoding="utf-8") as fh:
                fh.write("{corrupt json line\n")
                fh.write(json.dumps({"unexpected": "schema"}) + "\n")

            records, malformed = load_feedback_with_diagnostics(log_file)
            self.assertEqual(len(records), 1)
            self.assertEqual(malformed, 2)
            summary = summarize_feedback(log_file)
            self.assertEqual(summary["total"], 1)
            self.assertEqual(summary["malformed_lines_skipped"], 2)

    def test_concurrent_feedback_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "feedback_log.jsonl"
            errors: list[Exception] = []

            def worker(idx: int) -> None:
                try:
                    save_feedback(
                        session_id=f"s-{idx}",
                        question=f"Question {idx}",
                        answer=f"Answer {idx}",
                        route="DOCUMENT",
                        rating="helpful",
                        log_path=log_file,
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            records, malformed = load_feedback_with_diagnostics(log_file)
            self.assertEqual(len(records), 10)
            self.assertEqual(malformed, 0)

    def test_multiprocess_submissions_and_simultaneous_review_updates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "mp_feedback.jsonl"
            seed = save_feedback(
                session_id="seed-s",
                question="Seed question?",
                answer="Seed answer.",
                route="DATABASE",
                rating="helpful",
                log_path=log_file,
            )

            worker_script = (
                "import sys; from pathlib import Path; "
                "sys.path.insert(0, sys.argv[1]); "
                "import feedback; "
                "idx = sys.argv[2]; log_p = Path(sys.argv[3]); seed_id = sys.argv[4]; "
                "feedback.save_feedback(f'mp-{idx}', f'MP Question {idx}', f'MP Answer {idx}', 'DOCUMENT', 'helpful', log_path=log_p); "
                "feedback.update_review_status(seed_id, 'reviewed_approved', reviewer_notes=f'ok-{idx}', log_path=log_p)"
            )
            procs = [
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        worker_script,
                        str(STREAMLIT_DIR),
                        str(i),
                        str(log_file),
                        seed.feedback_id,
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                for i in range(6)
            ]
            for p in procs:
                out, err = p.communicate(timeout=20)
                self.assertEqual(p.returncode, 0, err.decode("utf-8", errors="replace"))

            records, malformed = load_feedback_with_diagnostics(log_file)
            self.assertEqual(malformed, 0)
            self.assertEqual(len(records), 7)
            seed_loaded = [r for r in records if r.feedback_id == seed.feedback_id][0]
            self.assertEqual(seed_loaded.review_status, "reviewed_approved")

    def test_multiprocess_stress_varying_counts_and_stable_lock_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for proc_count in (2, 4, 8):
                log_file = Path(tmp) / f"stress_{proc_count}.jsonl"
                lock_file = Path(f"{log_file.resolve()}.lock")
                seed_records = [
                    save_feedback(
                        session_id=f"seed-{i}",
                        question=f"Seed Q {i}",
                        answer=f"Seed A {i}",
                        route="DATABASE",
                        rating="helpful",
                        log_path=log_file,
                    )
                    for i in range(proc_count)
                ]
                self.assertTrue(lock_file.exists())
                lock_inode_before = lock_file.stat().st_ino

                worker_script = (
                    "import sys; from pathlib import Path; "
                    "sys.path.insert(0, sys.argv[1]); "
                    "import feedback; "
                    "idx = int(sys.argv[2]); log_p = Path(sys.argv[3]); target_id = sys.argv[4]; "
                    "feedback.save_feedback(f's-{idx}', f'Stress Q {idx}', f'Stress A {idx}', 'HYBRID', 'helpful', log_path=log_p); "
                    "ok = feedback.update_review_status(target_id, 'reviewed_approved', reviewer_notes=f'rev-{idx}', log_path=log_p); "
                    "assert ok, f'update failed for {target_id}'"
                )
                procs = [
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-c",
                            worker_script,
                            str(STREAMLIT_DIR),
                            str(i),
                            str(log_file),
                            seed_records[i].feedback_id,
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                    )
                    for i in range(proc_count)
                ]
                results = [p.communicate(timeout=30) for p in procs]
                for p, (_, err) in zip(procs, results):
                    self.assertEqual(p.returncode, 0, err.decode("utf-8", errors="replace"))

                # Lock file must remain stable across atomic os.replace() calls
                self.assertTrue(lock_file.exists())
                self.assertEqual(lock_file.stat().st_ino, lock_inode_before)
                # No leftover temp files
                leftover_tmps = list(Path(tmp).glob(f"stress_{proc_count}.tmp.*"))
                self.assertEqual(leftover_tmps, [])

                records, malformed = load_feedback_with_diagnostics(log_file)
                self.assertEqual(malformed, 0)
                self.assertEqual(len(records), proc_count * 2)
                for sr in seed_records:
                    matched = [r for r in records if r.feedback_id == sr.feedback_id]
                    self.assertEqual(len(matched), 1)
                    self.assertEqual(matched[0].review_status, "reviewed_approved")

    def test_extended_privacy_redaction_across_fields_and_truncated_write_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "priv_feedback.jsonl"
            rec = save_feedback(
                session_id="sess-arn:aws:iam::123456789012:user/bob",
                question="Check aws_session_token=FwoGZXIvYXdzE123 and SSN 123-45-6789",
                answer="password=MySecretPass99 X-Amz-Security-Token=TokXYZ",
                route="DATABASE-alice@example.com",
                rating="not_helpful",
                comment="arn:aws:sts::123456789012:assumed-role/Admin",
                log_path=log_file,
            )
            self.assertNotIn("123456789012", rec.session_id)
            self.assertIn("[REDACTED_ACCOUNT]", rec.session_id)
            self.assertNotIn("FwoGZXIvYXdzE123", rec.question)
            self.assertNotIn("123-45-6789", rec.question)
            self.assertIn("[REDACTED_SSN]", rec.question)
            self.assertNotIn("MySecretPass99", rec.answer)
            self.assertNotIn("TokXYZ", rec.answer)
            self.assertNotIn("alice@example.com", rec.route)
            self.assertNotIn("123456789012", rec.comment)

            # Simulate interrupted write (truncated JSON line)
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write('{"feedback_id": "fb-partial", "question": "trunc')
            records, malformed = load_feedback_with_diagnostics(log_file)
            self.assertEqual(len(records), 1)
            self.assertEqual(malformed, 1)

    def test_streamlit_feedback_error_states_handled_gracefully(self) -> None:
        class _SessionState(dict):
            def __getattr__(self, k: str):
                return self.get(k)

            def __setattr__(self, k: str, v) -> None:
                self[k] = v

        st_mod = types.ModuleType("streamlit")
        st_mod.session_state = _SessionState(
            session_id="st-err",
            questions=["What is EC2?"],
            answers=["EC2 is compute."],
            last_route="DOCUMENT",
        )
        st_mod.text_input = MagicMock(side_effect=["", "Nice answer"])
        st_mod.button = MagicMock(side_effect=[False, True, False])
        st_mod.columns = MagicMock(return_value=[MagicMock(), MagicMock()])
        st_mod.expander = MagicMock(return_value=MagicMock())
        st_mod.chat_message = MagicMock(return_value=MagicMock())
        st_mod.error = MagicMock()
        st_mod.success = MagicMock()
        st_mod.info = MagicMock()
        st_mod.json = MagicMock()
        st_mod.markdown = MagicMock()

        conn_mod = types.ModuleType("connections")
        conn_mod.Connections = MagicMock(
            lambda_client=MagicMock(), lambda_function_name="invokeAgentLambda"
        )
        utils_mod = types.ModuleType("utils")
        utils_mod.clear_input = MagicMock()
        utils_mod.show_empty_container = MagicMock(return_value=MagicMock())
        utils_mod.show_footer = MagicMock()

        fb_mod = types.ModuleType("feedback")
        fb_mod.save_feedback = MagicMock(side_effect=OSError("disk full"))
        fb_mod.summarize_feedback = MagicMock(side_effect=OSError("read error"))

        with patch.dict(
            sys.modules,
            {
                "streamlit": st_mod,
                "connections": conn_mod,
                "utils": utils_mod,
                "feedback": fb_mod,
            },
        ):
            spec = importlib.util.spec_from_file_location(
                "streamlit_app_err_test", STREAMLIT_DIR / "app.py"
            )
            app_mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(app_mod)
            app_mod.show_message()

        self.assertEqual(st_mod.error.call_count, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
