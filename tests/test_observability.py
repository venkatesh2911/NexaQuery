"""
Task 16 Production Observability, Security Audit Trails, and Operational Diagnostics tests.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import io
import json
import logging
import os
from pathlib import Path
import secrets
import socket
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_RUNTIME_DIR = ROOT_DIR / "code" / "local_runtime"
STREAMLIT_DIR = ROOT_DIR / "code" / "streamlit-app"
EVAL_DIR = ROOT_DIR / "evaluation"

for p in (str(LOCAL_RUNTIME_DIR), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from auth import AuthService, Role  # noqa: E402
from local_engine import get_local_health_status, process_local_query  # noqa: E402
from observability import (  # noqa: E402
    AuditWriteError,
    BoundedMetricsRegistry,
    SecurityAuditTrail,
    StructuredJsonFormatter,
    correlation_scope,
    get_metrics_registry,
    get_structured_logger,
)
from run_eval import run_evaluation  # noqa: E402

_fb_spec = importlib.util.spec_from_file_location(
    "streamlit_feedback_obs_test", STREAMLIT_DIR / "feedback.py"
)
feedback = importlib.util.module_from_spec(_fb_spec)
assert _fb_spec and _fb_spec.loader
sys.modules["streamlit_feedback_obs_test"] = feedback
_fb_spec.loader.exec_module(feedback)  # noqa: E402

OBS_SECRET = secrets.token_urlsafe(36).encode("utf-8")


class TestTask16ObservabilityAndAudit(unittest.TestCase):
    """Structured JSON logging, audit trails, bounded metrics, and health states."""

    def test_structured_json_logger_schema_no_duplicate_handlers_and_redaction(self):
        l1 = get_structured_logger("obs_unit_test")
        l2 = get_structured_logger("obs_unit_test")
        self.assertIs(l1, l2)
        self.assertEqual(len(l1.handlers), 1)

        buf = io.StringIO()
        stream_handler = logging.StreamHandler(buf)
        stream_handler.setFormatter(StructuredJsonFormatter("obs_unit_test"))
        test_logger = logging.getLogger("nexaquery.obs_capture_test")
        test_logger.handlers.clear()
        test_logger.addHandler(stream_handler)
        test_logger.setLevel(logging.INFO)
        test_logger.propagate = False

        with correlation_scope("corr-json-01"):
            test_logger.info(
                "test_event",
                extra={
                    "event": "obs.test",
                    "password": "PlaintextPassword123!",
                    "path_info": "C:\\Users\\SecretUser\\keys.json",
                    "aws_key": "AKIAIOSFODNN7EXAMPLE",
                },
            )

        parsed = json.loads(buf.getvalue().strip())
        for key in ("timestamp", "severity", "event", "component", "correlation_id", "message"):
            self.assertIn(key, parsed)
        self.assertEqual(parsed["correlation_id"], "corr-json-01")
        self.assertEqual(parsed["password"], "[REDACTED]")
        self.assertNotIn("SecretUser", parsed["path_info"])
        self.assertNotIn("AKIAIOSFODNN7EXAMPLE", parsed["aws_key"])

    def test_concurrent_logging_and_audit_chain_integrity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "audit.jsonl"
            trail = SecurityAuditTrail()

            def _emit(i: int):
                return trail.record_event(
                    "auth.login",
                    "success",
                    actor=f"user_{i}",
                    role="student",
                    correlation_id=f"corr-{i}",
                    details={"token": f"tok-{i}", "note": f"ok-{i}"},
                    audit_path=audit_path,
                )

            with ThreadPoolExecutor(max_workers=6) as pool:
                recs = list(pool.map(_emit, range(12)))

            self.assertEqual(len(recs), 12)
            for rec in recs:
                self.assertEqual(rec["details"]["token"], "[REDACTED]")

            ok, count, errs = trail.verify_chain(audit_path)
            self.assertTrue(ok, msg=f"Audit chain errors: {errs}")
            self.assertEqual(count, 12)

            # Tampering with audit file is detected
            lines = audit_path.read_text(encoding="utf-8").splitlines()
            tampered = json.loads(lines[0])
            tampered["outcome"] = "tampered"
            lines[0] = json.dumps(tampered)
            audit_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            ok_after, _, errs_after = trail.verify_chain(audit_path)
            self.assertFalse(ok_after)
            self.assertTrue(len(errs_after) > 0)

    def test_audit_write_failure_raises_explicit_error(self):
        trail = SecurityAuditTrail()
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = Path(tmpdir) / "audit.jsonl"
            with patch.object(Path, "open", side_effect=PermissionError("disk read-only")):
                with self.assertRaises(AuditWriteError):
                    trail.record_event("auth.login", "success", audit_path=bad_path)

    def test_auth_feedback_and_eval_emit_audit_events_without_secrets(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "sec_audit.jsonl"
            fb_path = Path(tmpdir) / "fb.jsonl"
            with patch.dict(os.environ, {"NEXAQUERY_AUDIT_LOG_PATH": str(audit_path)}):
                svc = AuthService(session_secret=OBS_SECRET)
                svc.register_user("aud_adm", "AdmPass!123", Role.ADMIN, bootstrap=True)
                adm_tok = svc.authenticate("aud_adm", "AdmPass!123")
                svc.register_user("aud_stu", "StuPass!123", Role.STUDENT, actor_token=adm_tok)
                stu_tok = svc.authenticate("aud_stu", "StuPass!123")
                svc.update_user_role("aud_stu", Role.LECTURER, actor_token=adm_tok)
                lec_tok = svc.authenticate("aud_stu", "StuPass!123")

                rec = feedback.save_feedback(
                    "s", "q", "a", "DATABASE", "helpful", log_path=fb_path, auth_token=lec_tok, auth_service=svc
                )
                feedback.update_review_status(
                    rec.feedback_id, "reviewed_approved", log_path=fb_path, auth_token=lec_tok, auth_service=svc
                )
                run_evaluation(auth_token=lec_tok, auth_service=svc)
                svc.logout(lec_tok)

            raw_audit = audit_path.read_text(encoding="utf-8")
            self.assertIn("auth.user_registered", raw_audit)
            self.assertIn("auth.login", raw_audit)
            self.assertIn("auth.role_updated", raw_audit)
            self.assertIn("feedback.submitted", raw_audit)
            self.assertIn("feedback.reviewed", raw_audit)
            self.assertIn("evaluation.accessed", raw_audit)
            self.assertIn("auth.logout", raw_audit)
            self.assertNotIn("AdmPass!123", raw_audit)
            self.assertNotIn("StuPass!123", raw_audit)
            self.assertNotIn("scrypt$", raw_audit)

    def test_bounded_metrics_registry_and_local_engine_metrics(self):
        bounded = BoundedMetricsRegistry(max_samples=10)
        for i in range(25):
            bounded.record_timing("op_ms", float(i))
        snap = bounded.snapshot()
        self.assertEqual(snap["timings"]["op_ms"]["count"], 10)
        self.assertEqual(snap["max_samples_per_metric"], 10)

        reg = get_metrics_registry()
        reg.reset()
        with patch.object(
            socket.socket,
            "connect",
            side_effect=AssertionError("Network forbidden in LOCAL mode"),
        ), patch.dict(sys.modules, {"boto3": None}):
            res = process_local_query(
                "What is the hourly price of t3.micro and how do security groups work?",
                correlation_id="corr-obs-hyb",
            )
        self.assertEqual(res["correlation_id"], "corr-obs-hyb")
        self.assertIn("stage_timings_ms", res["diagnostics"])
        live_snap = reg.snapshot()
        self.assertGreaterEqual(live_snap["counters"]["requests_total"], 1)
        self.assertIn("routing_duration_ms", live_snap["timings"])
        self.assertIn("hybrid_duration_ms", live_snap["timings"])

        # Partial hybrid failure increments partial_response_count and failed_source_count
        broken_db = MagicMock()
        broken_db.execute_sql.side_effect = RuntimeError("db down")
        res_part = process_local_query(
            "What is the hourly price of t3.micro and how do security groups work?",
            local_db=broken_db,
        )
        self.assertEqual(res_part["execution_summary"]["failed_sources"], ["athena_sql"])
        part_snap = reg.snapshot()
        self.assertGreaterEqual(part_snap["counters"]["partial_response_count"], 1)
        self.assertGreaterEqual(part_snap["counters"]["failed_source_count"], 1)

    def test_health_state_classification_healthy_degraded_unavailable(self):
        healthy = get_local_health_status()
        self.assertEqual(healthy["health_state"], "HEALTHY")
        self.assertEqual(healthy["status"], "ready")
        for key in ("knowledge_base", "local_database", "feedback_storage", "audit_storage", "authentication"):
            self.assertIn(key, healthy["checks"])
        # Never expose raw local filesystem paths in health response
        self.assertNotIn("C:\\", json.dumps(healthy))

        degraded = get_local_health_status(local_db=MagicMock(row_count=0, _conn=None))
        self.assertEqual(degraded["health_state"], "DEGRADED")
        self.assertEqual(degraded["status"], "degraded")

        unavailable = get_local_health_status(
            retriever=MagicMock(documents=[]),
            local_db=MagicMock(row_count=0, _conn=None),
        )
        self.assertEqual(unavailable["health_state"], "UNAVAILABLE")
        self.assertEqual(unavailable["status"], "unavailable")

    def test_audit_16_1_hardening_redaction_correlation_health_and_audit_recovery(self):
        # 1. Nested dict/list, email, bearer token, unserializable object, and correlation_id injection
        buf = io.StringIO()
        handler = logging.StreamHandler(buf)
        handler.setFormatter(StructuredJsonFormatter("audit_probe"))
        probe_logger = logging.getLogger("nexaquery.audit_16_1_probe")
        probe_logger.handlers.clear()
        probe_logger.addHandler(handler)
        probe_logger.setLevel(logging.INFO)
        probe_logger.propagate = False

        class _BrokenStr:
            def __str__(self):
                raise RuntimeError("boom")

        with correlation_scope('attacker\n{"injected":true}') as safe_cid:
            self.assertTrue(safe_cid.startswith("req-"))
            probe_logger.info(
                "user alice@example.com Authorization: Bearer secret.jwt.token",
                extra={
                    "nested": {"authorization": "Bearer abc", "emails": ["bob@corp.org"]},
                    "broken_obj": _BrokenStr(),
                },
            )
        log_obj = json.loads(buf.getvalue().strip())
        self.assertEqual(log_obj["correlation_id"], safe_cid)
        self.assertNotIn("alice@example.com", log_obj["message"])
        self.assertNotIn("secret.jwt.token", log_obj["message"])
        self.assertEqual(log_obj["nested"]["authorization"], "[REDACTED]")
        self.assertNotIn("bob@corp.org", json.dumps(log_obj["nested"]))
        self.assertIn("unserializable", log_obj["broken_obj"])

        # 2. Early-return correlation_id and concurrent isolation
        early = process_local_query("", correlation_id="early-1")
        self.assertEqual(early["correlation_id"], "early-1")
        self.assertIn("diagnostics", early)

        def _run_cid(idx: int) -> tuple[str, str]:
            cid = f"conc-{idx}"
            out = process_local_query("", correlation_id=cid)
            return cid, out["correlation_id"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            pairs = list(pool.map(_run_cid, range(8)))
        self.assertTrue(all(a == b for a, b in pairs))

        # 3. Audit trail incomplete final line does not corrupt subsequent appends; deletion/reorder detected
        with tempfile.TemporaryDirectory() as tmpdir:
            ap = Path(tmpdir) / "audit.jsonl"
            trail = SecurityAuditTrail()
            trail.record_event("auth.login", "success", actor="u1", audit_path=ap)
            trail.record_event("auth.login", "success", actor="u2", audit_path=ap)
            # Reorder lines -> detected
            lines = ap.read_text(encoding="utf-8").splitlines()
            ap.write_text("\n".join([lines[1], lines[0]]) + "\n", encoding="utf-8")
            ok_reord, _, _ = trail.verify_chain(ap)
            self.assertFalse(ok_reord)

            # Incomplete final line -> next append starts on a new line rather than corrupting itself
            ap.write_text(lines[0] + "\n" + '{"partial": true', encoding="utf-8")
            rec3 = trail.record_event("auth.login", "success", actor="u3", audit_path=ap)
            self.assertEqual(rec3["actor"], "u3")
            all_lines = ap.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(all_lines), 3)
            self.assertEqual(json.loads(all_lines[2])["actor"], "u3")

        # 4. Admin actor attribution on non-bootstrap register_user
        with tempfile.TemporaryDirectory() as tmpdir:
            ap = Path(tmpdir) / "actor_audit.jsonl"
            with patch.dict(os.environ, {"NEXAQUERY_AUDIT_LOG_PATH": str(ap)}):
                svc = AuthService(session_secret=OBS_SECRET)
                svc.register_user("adm1", "AdmPass!123", Role.ADMIN, bootstrap=True)
                tok = svc.authenticate("adm1", "AdmPass!123")
                svc.register_user("stu1", "StuPass!123", Role.STUDENT, actor_token=tok)
            events = [json.loads(line) for line in ap.read_text(encoding="utf-8").splitlines()]
            reg_stu = [e for e in events if e["event_type"] == "auth.user_registered" and e["details"].get("target_user") == "stu1"]
            self.assertEqual(reg_stu[0]["actor"], "adm1")

        # 5. KB_TIMEOUT increments timeout_count and resource_limit_violations
        reg = get_metrics_registry()
        reg.reset()
        timeout_ret = MagicMock()
        timeout_ret.retrieve.side_effect = TimeoutError("kb timed out")
        res_to = process_local_query("How do EC2 security groups work?", retriever=timeout_ret)
        self.assertEqual(res_to["diagnostics"]["timeout_count"], 1)
        snap = reg.snapshot()
        self.assertEqual(snap["counters"]["timeout_count"], 1)
        self.assertEqual(snap["counters"]["resource_limit_violations"], 1)

        # 6. Unwritable audit storage downgrades health_state to DEGRADED
        with patch.dict(os.environ, {"NEXAQUERY_AUDIT_LOG_PATH": str(Path(tmpdir_missing := "Z:\\nonexistent_dir_xyz\\audit.jsonl"))}):
            _ = tmpdir_missing
            deg = get_local_health_status()
            self.assertFalse(deg["checks"]["audit_storage"]["healthy"])
            self.assertEqual(deg["health_state"], "DEGRADED")
            self.assertEqual(deg["status"], "degraded")

    def test_task_16_2_transactional_consistency_and_health_probes(self):
        from observability import get_audit_trail

        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "tx_audit.jsonl"
            fb_path = Path(tmpdir) / "tx_fb.jsonl"
            with patch.dict(
                os.environ,
                {
                    "NEXAQUERY_AUDIT_LOG_PATH": str(audit_path),
                    "NEXAQUERY_FEEDBACK_PATH": str(fb_path),
                },
            ):
                svc = AuthService(session_secret=OBS_SECRET)
                svc.register_user("tx_adm", "AdmPass!123", Role.ADMIN, bootstrap=True)
                adm_tok = svc.authenticate("tx_adm", "AdmPass!123")
                svc.register_user("tx_stu", "StuPass!123", Role.STUDENT, actor_token=adm_tok)
                stu_tok = svc.authenticate("tx_stu", "StuPass!123")

                trail = get_audit_trail()

                # 1. Fail audit during register_user -> user not created, recovery succeeds
                with patch.object(trail, "record_event", side_effect=AuditWriteError("disk full")):
                    with self.assertRaises(AuditWriteError):
                        svc.register_user("tx_ghost", "GhostPass!123", Role.STUDENT, actor_token=adm_tok)
                self.assertNotIn("tx_ghost", svc._users)
                svc.register_user("tx_ghost", "GhostPass!123", Role.STUDENT, actor_token=adm_tok)
                self.assertIn("tx_ghost", svc._users)

                # 2. Fail audit during update_user_role -> role & session preserved, recovery succeeds
                with patch.object(trail, "record_event", side_effect=AuditWriteError("disk full")):
                    with self.assertRaises(AuditWriteError):
                        svc.update_user_role("tx_stu", Role.LECTURER, actor_token=adm_tok)
                self.assertEqual(svc._users["tx_stu"].role, Role.STUDENT)
                self.assertEqual(svc.validate_session(stu_tok).role, Role.STUDENT)
                svc.update_user_role("tx_stu", Role.LECTURER, actor_token=adm_tok)
                self.assertEqual(svc._users["tx_stu"].role, Role.LECTURER)
                lec_tok = svc.authenticate("tx_stu", "StuPass!123")

                # 3. Fail audit during authenticate -> no orphaned session, recovery succeeds
                pre_sessions = set(svc._sessions.keys())
                with patch.object(trail, "record_event", side_effect=AuditWriteError("disk full")):
                    with self.assertRaises(AuditWriteError):
                        svc.authenticate("tx_ghost", "GhostPass!123")
                self.assertEqual(set(svc._sessions.keys()), pre_sessions)

                # 4. Fail audit during logout -> session MUST stay revoked, returns LogoutResult(revoked=True, audited=False)
                with patch.object(trail, "record_event", side_effect=AuditWriteError("disk full")):
                    logout_res = svc.logout(adm_tok)
                self.assertTrue(logout_res.revoked)
                self.assertFalse(logout_res.audited)
                self.assertIsNotNone(logout_res.pending_audit_id)
                from auth import AuthenticationError
                with self.assertRaises(AuthenticationError):
                    svc.validate_session(adm_tok)
                # Pending event flushes cleanly once audit recovers (and never duplicates)
                self.assertEqual(trail.flush_pending_events(audit_path), 1)
                self.assertEqual(trail.flush_pending_events(audit_path), 0)
                adm_tok = svc.authenticate("tx_adm", "AdmPass!123")

                # 5. Fail audit during save_feedback -> fb_path rolled back, no temp files, recovery succeeds
                rec1 = feedback.save_feedback(
                    "s1", "q1", "a1", "DATABASE", "helpful", log_path=fb_path, auth_token=lec_tok, auth_service=svc
                )
                before_fb_bytes = fb_path.read_bytes()
                with patch.object(trail, "record_event", side_effect=AuditWriteError("disk full")):
                    with self.assertRaises(AuditWriteError):
                        feedback.save_feedback(
                            "s2", "q2", "a2", "DATABASE", "not_helpful", log_path=fb_path, auth_token=lec_tok, auth_service=svc
                        )
                self.assertEqual(fb_path.read_bytes(), before_fb_bytes)
                rec2 = feedback.save_feedback(
                    "s2", "q2", "a2", "DATABASE", "not_helpful", log_path=fb_path, auth_token=lec_tok, auth_service=svc
                )
                self.assertEqual(len(feedback.load_feedback(fb_path, auth_token=lec_tok, auth_service=svc)), 2)

                # 6. Fail audit during update_review_status -> fb_path rolled back, no temp files, recovery succeeds
                before_rev_bytes = fb_path.read_bytes()
                with patch.object(trail, "record_event", side_effect=AuditWriteError("disk full")):
                    with self.assertRaises(AuditWriteError):
                        feedback.update_review_status(
                            rec1.feedback_id, "reviewed_approved", log_path=fb_path, auth_token=lec_tok, auth_service=svc
                        )
                self.assertEqual(fb_path.read_bytes(), before_rev_bytes)
                leftover_tmps = [p for p in Path(tmpdir).iterdir() if ".tmp." in p.name or ".rb." in p.name or "probe" in p.name]
                self.assertEqual(leftover_tmps, [])
                self.assertTrue(
                    feedback.update_review_status(
                        rec2.feedback_id, "reviewed_approved", log_path=fb_path, auth_token=lec_tok, auth_service=svc
                    )
                )

                # 7. State persistence failure during update_review_status -> no false audit record
                pre_audit_count = len(audit_path.read_text(encoding="utf-8").splitlines())
                with patch.object(feedback, "_atomic_replace", side_effect=OSError("io failure")):
                    with self.assertRaises(OSError):
                        feedback.update_review_status(
                            rec1.feedback_id, "reviewed_flagged", log_path=fb_path, auth_token=lec_tok, auth_service=svc
                        )
                post_audit_count = len(audit_path.read_text(encoding="utf-8").splitlines())
                self.assertEqual(post_audit_count, pre_audit_count)

                # 8. Concurrent feedback submissions + health probe preserves data byte-for-byte
                def _sub(i: int):
                    return feedback.save_feedback(
                        f"cs-{i}", f"cq-{i}", f"ca-{i}", "DATABASE", "helpful",
                        log_path=fb_path, auth_token=lec_tok, auth_service=svc,
                    )

                with ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(_sub, range(6)))
                fb_snapshot = fb_path.read_bytes()
                audit_snapshot = audit_path.read_bytes()
                health = get_local_health_status()
                self.assertEqual(health["health_state"], "HEALTHY")
                self.assertEqual(fb_path.read_bytes(), fb_snapshot)
                self.assertEqual(audit_path.read_bytes(), audit_snapshot)
                ok_chain, _, errs = trail.verify_chain(audit_path)
                self.assertTrue(ok_chain, msg=f"Audit chain errors: {errs}")

    def test_task_16_3_revocation_rollback_failure_and_concurrency(self):
        from auth import AuthenticationError
        from observability import ConsistencyRecoveryError, get_audit_trail

        # A. Session expiry under audit failure keeps session revoked and queues pending audit
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "exp_audit.jsonl"
            with patch.dict(os.environ, {"NEXAQUERY_AUDIT_LOG_PATH": str(audit_path)}):
                svc = AuthService(session_secret=OBS_SECRET, session_ttl_seconds=1)
                svc.register_user("exp_adm", "AdmPass!123", Role.ADMIN, bootstrap=True)
                tok = svc.authenticate("exp_adm", "AdmPass!123")
                # Force expiry
                sid = tok.split(".", 1)[0]
                svc._sessions[sid] = type(svc._sessions[sid])(
                    session_id=sid,
                    username="exp_adm",
                    role=Role.ADMIN,
                    issued_at=0.0,
                    expires_at=1.0,
                )
                trail = get_audit_trail()
                with patch.object(trail, "record_event", side_effect=AuditWriteError("disk full")):
                    with self.assertRaises(AuthenticationError):
                        svc.validate_session(tok)
                # Session must stay removed & rejected
                self.assertNotIn(sid, svc._sessions)
                self.assertEqual(trail.pending_audit_count(audit_path), 1)
                deg = get_local_health_status()
                self.assertEqual(deg["health_state"], "DEGRADED")
                self.assertEqual(deg["recovery"]["pending_audit_count"], 1)
                # Flush on recovery -> no duplicates, health returns to HEALTHY
                self.assertEqual(trail.flush_pending_events(audit_path), 1)
                self.assertEqual(trail.flush_pending_events(audit_path), 0)
                self.assertEqual(get_local_health_status()["health_state"], "HEALTHY")

        # B. Rollback failures raise ConsistencyRecoveryError and surface in health diagnostics
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "rb_audit.jsonl"
            fb_path = Path(tmpdir) / "rb_fb.jsonl"
            with patch.dict(
                os.environ,
                {
                    "NEXAQUERY_AUDIT_LOG_PATH": str(audit_path),
                    "NEXAQUERY_FEEDBACK_PATH": str(fb_path),
                },
            ):
                svc = AuthService(session_secret=OBS_SECRET)
                svc.register_user("rb_adm", "AdmPass!123", Role.ADMIN, bootstrap=True)
                adm_tok = svc.authenticate("rb_adm", "AdmPass!123")
                rec = feedback.save_feedback(
                    "s", "q", "a", "DATABASE", "helpful", log_path=fb_path, auth_token=adm_tok, auth_service=svc
                )
                trail = get_audit_trail()

                # 1. Feedback append rollback failure
                orig_open = Path.open

                def _fail_rb_open(self_p, mode="r", *args, **kwargs):
                    if self_p == fb_path and "r+b" in mode:
                        raise OSError("truncate failed")
                    return orig_open(self_p, mode, *args, **kwargs)

                with patch.object(trail, "record_event", side_effect=AuditWriteError("audit down")), patch.object(
                    Path, "open", _fail_rb_open
                ):
                    with self.assertRaises(ConsistencyRecoveryError) as ctx:
                        feedback.save_feedback(
                            "s2", "q2", "a2", "DATABASE", "not_helpful",
                            log_path=fb_path, auth_token=adm_tok, auth_service=svc,
                        )
                    self.assertEqual(ctx.exception.operation, "feedback.save")

                # 2. Feedback review rollback failure (atomic replace fails during rollback)
                with patch.object(trail, "record_event", side_effect=AuditWriteError("audit down")), patch.object(
                    feedback, "_atomic_replace", side_effect=[None, OSError("restore replace failed")]
                ):
                    with self.assertRaises(ConsistencyRecoveryError) as ctx2:
                        feedback.update_review_status(
                            rec.feedback_id, "reviewed_approved",
                            log_path=fb_path, auth_token=adm_tok, auth_service=svc,
                        )
                    self.assertEqual(ctx2.exception.operation, "feedback.review")

                # Health diagnostics must report unresolved recovery without exposing paths
                h = get_local_health_status()
                self.assertEqual(h["health_state"], "DEGRADED")
                self.assertGreaterEqual(h["recovery"]["unresolved_recovery_count"], 2)
                self.assertNotIn("C:\\", json.dumps(h))

        # C. Concurrent same-username registration, role updates, logout, and feedback
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "conc_audit.jsonl"
            fb_path = Path(tmpdir) / "conc_fb.jsonl"
            with patch.dict(
                os.environ,
                {
                    "NEXAQUERY_AUDIT_LOG_PATH": str(audit_path),
                    "NEXAQUERY_FEEDBACK_PATH": str(fb_path),
                },
            ):
                svc = AuthService(session_secret=OBS_SECRET)
                svc.register_user("c_adm", "AdmPass!123", Role.ADMIN, bootstrap=True)
                adm_tok = svc.authenticate("c_adm", "AdmPass!123")

                def _try_reg(_i: int) -> bool:
                    try:
                        svc.register_user("same_user", "StuPass!123", Role.STUDENT, actor_token=adm_tok)
                        return True
                    except ValueError:
                        return False

                with ThreadPoolExecutor(max_workers=6) as pool:
                    outcomes = list(pool.map(_try_reg, range(6)))
                self.assertEqual(sum(1 for o in outcomes if o), 1)

                stu_tok = svc.authenticate("same_user", "StuPass!123")

                def _mixed_op(i: int):
                    if i % 3 == 0:
                        return feedback.save_feedback(
                            f"cs-{i}", f"cq-{i}", f"ca-{i}", "DATABASE", "helpful",
                            log_path=fb_path, auth_token=adm_tok, auth_service=svc,
                        )
                    if i % 3 == 1:
                        try:
                            svc.validate_session(stu_tok)
                        except AuthenticationError:
                            pass
                        return "validated"
                    return svc.logout(stu_tok)

                with ThreadPoolExecutor(max_workers=6) as pool:
                    list(pool.map(_mixed_op, range(9)))

                ok_chain, cnt, errs = get_audit_trail().verify_chain(audit_path)
                self.assertTrue(ok_chain, msg=f"Audit chain errors: {errs}")
                self.assertGreaterEqual(cnt, 5)

    def test_task_16_4_pending_durability_restart_and_ui_logout(self):
        from auth import reset_auth_service_for_tests
        from observability import ConsistencyRecoveryError, get_audit_trail

        # A1-A3: Pending durability when primary fails, pending fails, and recovery-disk fails
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "dur_audit.jsonl"
            with patch.dict(os.environ, {"NEXAQUERY_AUDIT_LOG_PATH": str(audit_path)}):
                svc = AuthService(session_secret=OBS_SECRET)
                svc.register_user("d_adm", "AdmPass!123", Role.ADMIN, bootstrap=True)
                t1 = svc.authenticate("d_adm", "AdmPass!123")
                t2 = svc.authenticate("d_adm", "AdmPass!123")
                trail = get_audit_trail()

                # A1: Primary fails, pending succeeds -> pending_durable=True
                with patch.object(trail, "record_event", side_effect=AuditWriteError("primary down")):
                    r1 = svc.logout(t1)
                self.assertTrue(r1.revoked)
                self.assertFalse(r1.audited)
                self.assertTrue(r1.pending_durable)
                self.assertTrue(trail._pending_path(audit_path).exists())

                # A2 & A3: Primary fails, pending fails, AND recovery disk write fails
                with patch.object(trail, "record_event", side_effect=AuditWriteError("primary down")), patch.object(
                    trail, "enqueue_pending_event", return_value=("aud-memonly1", False)
                ):
                    orig_rec_inc = trail.record_recovery_incident
                    with patch.object(
                        trail,
                        "record_recovery_incident",
                        side_effect=lambda *a, **kw: orig_rec_inc(*a, **kw),
                    ):
                        r2 = svc.logout(t2)
                self.assertTrue(r2.revoked)
                self.assertFalse(r2.audited)
                self.assertFalse(r2.pending_durable)
                h_undurable = get_local_health_status()
                self.assertEqual(h_undurable["health_state"], "DEGRADED")
                self.assertGreaterEqual(h_undurable["recovery"]["unresolved_recovery_count"], 1)

                # Explicit recovery incident when disk is unwritable still marks persisted_to_disk=False
                inc = trail.record_recovery_incident(
                    "test.op", "AuditWriteError", "OSError", audit_path=Path("Z:\\nonexistent_xyz\\a.jsonl")
                )
                self.assertFalse(inc["persisted_to_disk"])

        # A4-A7 & B: Process restart simulation, duplicate event_id suppression, rewrite failure, and explicit resolution
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "restart_audit.jsonl"
            with patch.dict(os.environ, {"NEXAQUERY_AUDIT_LOG_PATH": str(audit_path)}):
                trail1 = SecurityAuditTrail()
                trail1.record_event("auth.login", "success", actor="u1", audit_path=audit_path)
                eid1, ok_p = trail1.enqueue_pending_event("auth.logout", "revoked", actor="u1", audit_path=audit_path)
                self.assertTrue(ok_p)
                trail1.record_recovery_incident("feedback.save.rollback", "AuditWriteError", "OSError", audit_path=audit_path)

                # Simulate process restart with a brand new SecurityAuditTrail instance
                trail2 = SecurityAuditTrail()
                self.assertEqual(trail2.pending_audit_count(audit_path), 1)
                self.assertEqual(trail2.unresolved_recovery_count(audit_path), 1)

                # A5: Audit append succeeds, pending rewrite fails -> incident recorded, duplicate suppressed on next flush
                with patch.object(trail2, "_rewrite_pending_unlocked", side_effect=OSError("rewrite failed")):
                    flushed = trail2.flush_pending_events(audit_path)
                self.assertEqual(flushed, 1)
                self.assertGreaterEqual(trail2.unresolved_recovery_count(audit_path), 2)
                # Next flush sees eid1 already in audit_log.jsonl -> 0 duplicates, cleans up pending
                self.assertEqual(trail2.flush_pending_events(audit_path), 0)
                self.assertEqual(trail2.pending_audit_count(audit_path), 0)

                # B: Health stays DEGRADED while unresolved recovery incidents exist;
                # feedback_rollback is NOT cleared merely by valid audit chain
                with patch("observability.get_audit_trail", return_value=trail2):
                    self.assertEqual(get_local_health_status()["health_state"], "DEGRADED")
                    res_audit_only = trail2.resolve_recovery_incidents(audit_path)
                    self.assertEqual(res_audit_only["remaining_unresolved"], 1)
                    self.assertEqual(get_local_health_status()["health_state"], "DEGRADED")
                    res_with_fb = trail2.resolve_recovery_incidents(
                        audit_path, feedback_verifier=lambda _inc: True
                    )
                    self.assertEqual(res_with_fb["remaining_unresolved"], 0)
                    self.assertEqual(get_local_health_status()["health_state"], "HEALTHY")

                # A7: Concurrent record_event and flush_pending_events
                def _conc_worker(i: int):
                    if i % 2 == 0:
                        trail2.record_event("auth.login", "success", actor=f"cu-{i}", audit_path=audit_path)
                    else:
                        trail2.enqueue_pending_event("auth.logout", "revoked", actor=f"cu-{i}", audit_path=audit_path)
                        trail2.flush_pending_events(audit_path)

                with ThreadPoolExecutor(max_workers=6) as pool:
                    list(pool.map(_conc_worker, range(10)))
                trail2.flush_pending_events(audit_path)
                ok_c, _, errs_c = trail2.verify_chain(audit_path)
                self.assertTrue(ok_c, msg=f"Concurrent chain errors: {errs_c}")

        # C: Auth rollback failure raises ConsistencyRecoveryError & UI logout surfaces audit failure warning
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "ui_audit.jsonl"
            with patch.dict(
                os.environ,
                {
                    "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                    "NEXAQUERY_AUTH_REQUIRED": "true",
                    "NEXAQUERY_SESSION_SECRET": secrets.token_urlsafe(36),
                    "NEXAQUERY_AUDIT_LOG_PATH": str(audit_path),
                },
            ):
                reset_auth_service_for_tests()
                from auth import get_auth_service
                from streamlit.testing.v1 import AppTest

                svc = get_auth_service()
                svc.register_user("ui_adm", "AdmPass!123", Role.ADMIN, bootstrap=True)
                tok = svc.authenticate("ui_adm", "AdmPass!123")

                # Role-update rollback failure raises ConsistencyRecoveryError
                class _FailingSessionsDict(dict):
                    def update(self, *args, **kwargs):
                        raise RuntimeError("rb fail")

                svc._sessions = _FailingSessionsDict(svc._sessions)
                with patch.object(get_audit_trail(), "record_event", side_effect=AuditWriteError("down")):
                    with self.assertRaises(ConsistencyRecoveryError):
                        svc.update_user_role("ui_adm", Role.LECTURER, actor_token=tok)
                svc._sessions = dict(svc._sessions)

                # UI logout path when audit fails -> warning shown, session revoked
                added_st_path = str(STREAMLIT_DIR) not in sys.path
                if added_st_path:
                    sys.path.insert(0, str(STREAMLIT_DIR))
                try:
                    at = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=15)
                    at.run()
                    at.text_input("login_username").set_value("ui_adm").run()
                    at.text_input("login_password").set_value("AdmPass!123").run()
                    [b for b in at.button if b.key == "btn_signin"][0].click().run()
                    with patch.object(get_audit_trail(), "record_event", side_effect=AuditWriteError("audit offline")):
                        logout_btns = [b for b in at.button if b.key == "btn_logout"]
                        self.assertEqual(len(logout_btns), 1)
                        logout_btns[0].click().run()
                finally:
                    if added_st_path and str(STREAMLIT_DIR) in sys.path:
                        sys.path.remove(str(STREAMLIT_DIR))
                warn_texts = [w.value for w in at.warning]
                self.assertTrue(
                    any("audit persistence failed" in msg.lower() for msg in warn_texts),
                    msg=f"Expected logout audit warning, got: {warn_texts}",
                )
                reset_auth_service_for_tests()

    def test_task_16_5_incident_specific_recovery_resolution(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "inc_audit.jsonl"
            with patch.dict(os.environ, {"NEXAQUERY_AUDIT_LOG_PATH": str(audit_path)}):
                trail = SecurityAuditTrail()
                trail.record_event("auth.login", "success", actor="u1", audit_path=audit_path)

                fb_inc = trail.record_recovery_incident(
                    "feedback.save.rollback",
                    "AuditWriteError",
                    "OSError",
                    audit_path=audit_path,
                    incident_type="feedback_rollback",
                    target_ref="fb-12345",
                )
                auth_inc = trail.record_recovery_incident(
                    "auth.update_user_role.rollback",
                    "AuditWriteError",
                    "RuntimeError",
                    audit_path=audit_path,
                    incident_type="auth_consistency",
                    target_ref="target_user_1",
                )
                aud_inc = trail.record_recovery_incident(
                    "audit.pending_rewrite",
                    "PendingRewriteFailed",
                    "OSError",
                    audit_path=audit_path,
                    incident_type="audit_persistence",
                )

                # 1 & 2. Valid audit chain + empty pending queue resolves ONLY audit_persistence,
                # NOT feedback_rollback or auth_consistency
                with patch("observability.get_audit_trail", return_value=trail):
                    res1 = trail.resolve_recovery_incidents(audit_path)
                    self.assertEqual(res1["resolved_ids"], [aud_inc["incident_id"]])
                    self.assertEqual(
                        set(res1["unresolved_ids"]),
                        {fb_inc["incident_id"], auth_inc["incident_id"]},
                    )
                    self.assertEqual(get_local_health_status()["health_state"], "DEGRADED")

                    # Passing a failing verifier for feedback_rollback must NOT resolve it
                    ok_fb_fail, _ = trail.resolve_recovery_incident(
                        fb_inc["incident_id"], audit_path=audit_path, verifier=lambda _i: False
                    )
                    self.assertFalse(ok_fb_fail)

                    # 3 & 4. Resolve only the feedback incident; auth incident remains unresolved -> still DEGRADED
                    ok_fb_pass, _ = trail.resolve_recovery_incident(
                        fb_inc["incident_id"],
                        audit_path=audit_path,
                        verifier=lambda i: i["target_ref"] == "fb-12345",
                    )
                    self.assertTrue(ok_fb_pass)
                    self.assertEqual(trail.unresolved_recovery_count(audit_path), 1)
                    self.assertEqual(get_local_health_status()["health_state"], "DEGRADED")

                # 5. Simulate process restart -> unresolved auth incident survives, resolved ones stay resolved
                trail_restarted = SecurityAuditTrail()
                self.assertEqual(trail_restarted.unresolved_recovery_count(audit_path), 1)
                remaining = trail_restarted.list_recovery_incidents(audit_path, unresolved_only=True)
                self.assertEqual([i["incident_id"] for i in remaining], [auth_inc["incident_id"]])

                # 6. Failed incident-resolution persistence raises AuditWriteError and does NOT resolve in memory
                with patch.object(trail_restarted, "_rewrite_incidents_unlocked", side_effect=OSError("disk readonly")):
                    with self.assertRaises(AuditWriteError):
                        trail_restarted.resolve_recovery_incident(
                            auth_inc["incident_id"],
                            audit_path=audit_path,
                            verifier=lambda i: i["target_ref"] == "target_user_1",
                        )
                self.assertEqual(trail_restarted.unresolved_recovery_count(audit_path), 1)

                # 7. Successful auth resolution restores HEALTHY
                with patch("observability.get_audit_trail", return_value=trail_restarted):
                    self.assertEqual(get_local_health_status()["health_state"], "DEGRADED")
                    ok_auth_pass, _ = trail_restarted.resolve_recovery_incident(
                        auth_inc["incident_id"],
                        audit_path=audit_path,
                        verifier=lambda i: i["target_ref"] == "target_user_1",
                    )
                    self.assertTrue(ok_auth_pass)
                    self.assertEqual(trail_restarted.unresolved_recovery_count(audit_path), 0)
                    self.assertEqual(get_local_health_status()["health_state"], "HEALTHY")

    def test_task_16_6_application_level_recovery_verification(self):
        from local_engine import reconcile_local_recovery
        from observability import ConsistencyRecoveryError, get_audit_trail

        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "app_rec_audit.jsonl"
            fb_path = Path(tmpdir) / "app_rec_fb.jsonl"
            with patch.dict(
                os.environ,
                {
                    "NEXAQUERY_AUDIT_LOG_PATH": str(audit_path),
                    "NEXAQUERY_FEEDBACK_PATH": str(fb_path),
                },
            ):
                svc = AuthService(session_secret=OBS_SECRET)
                svc.register_user("rec_adm", "AdmPass!123", Role.ADMIN, bootstrap=True)
                adm_tok = svc.authenticate("rec_adm", "AdmPass!123")
                svc.register_user("rec_stu", "StuPass!123", Role.STUDENT, actor_token=adm_tok)
                r1 = feedback.save_feedback(
                    "s1", "q1", "a1", "DATABASE", "helpful", log_path=fb_path, auth_token=adm_tok, auth_service=svc
                )
                trail = get_audit_trail()

                # 1. Feedback save rollback fails -> uncommitted record stays in fb_path!
                orig_open = Path.open

                def _fail_rb_open(self_p, mode="r", *args, **kwargs):
                    if self_p == fb_path and "r+b" in mode:
                        raise OSError("truncate failed")
                    return orig_open(self_p, mode, *args, **kwargs)

                with patch.object(trail, "record_event", side_effect=AuditWriteError("audit down")), patch.object(
                    Path, "open", _fail_rb_open
                ):
                    with self.assertRaises(ConsistencyRecoveryError):
                        feedback.save_feedback(
                            "s2", "q2", "a2", "DATABASE", "not_helpful",
                            log_path=fb_path, auth_token=adm_tok, auth_service=svc,
                        )

                # Inconsistent fb_path (2 records instead of 1) -> reconcile_local_recovery MUST reject
                rec_res_bad = reconcile_local_recovery(audit_path, fb_path, auth_token=adm_tok, auth_service=svc)
                self.assertEqual(rec_res_bad["remaining_unresolved"], 1)
                self.assertEqual(rec_res_bad["health_state"], "DEGRADED")
                self.assertEqual(get_local_health_status()["health_state"], "DEGRADED")

                # Restore fb_path to only r1 -> reconcile_local_recovery verifies & resolves
                fb_path.write_text(json.dumps(r1.to_dict()) + "\n", encoding="utf-8")
                rec_res_good = reconcile_local_recovery(audit_path, fb_path, auth_token=adm_tok, auth_service=svc)
                self.assertEqual(rec_res_good["remaining_unresolved"], 0)
                self.assertEqual(rec_res_good["health_state"], "HEALTHY")
                self.assertEqual(get_local_health_status()["health_state"], "HEALTHY")

                # 2. Auth role-update rollback failure -> wrong role left in svc._users
                class _FailingSessionsDict(dict):
                    def update(self, *args, **kwargs):
                        raise RuntimeError("rb fail")

                svc._sessions = _FailingSessionsDict(svc._sessions)
                with patch.object(trail, "record_event", side_effect=AuditWriteError("audit down")):
                    with self.assertRaises(ConsistencyRecoveryError):
                        svc.update_user_role("rec_stu", Role.LECTURER, actor_token=adm_tok)
                svc._sessions = dict(svc._sessions)

                # Simulate user role rollback failing so rec_stu remains LECTURER
                from auth import UserRecord
                svc._users["rec_stu"] = UserRecord(
                    username="rec_stu",
                    password_hash=svc._users["rec_stu"].password_hash,
                    role=Role.LECTURER,
                )

                # Incorrect auth state (rec_stu still LECTURER instead of STUDENT) -> rejected!
                auth_bad = reconcile_local_recovery(audit_path, fb_path, auth_token=adm_tok, auth_service=svc)
                self.assertEqual(auth_bad["remaining_unresolved"], 1)
                self.assertEqual(get_local_health_status()["health_state"], "DEGRADED")

                # Reconcile rec_stu back to STUDENT -> verified & resolved!
                svc.update_user_role("rec_stu", Role.STUDENT, actor_token=adm_tok)
                auth_good = reconcile_local_recovery(audit_path, fb_path, auth_token=adm_tok, auth_service=svc)
                self.assertEqual(auth_good["remaining_unresolved"], 0)
                self.assertEqual(auth_good["health_state"], "HEALTHY")
                self.assertEqual(get_local_health_status()["health_state"], "HEALTHY")

    def test_task_16_6_1_operator_recovery_integration_and_persisted_auth(self):
        from auth import (
            AuthenticationError,
            AuthorizationError,
            get_auth_service,
            provision_user_to_file,
            reset_auth_service_for_tests,
        )
        from local_engine import reconcile_local_recovery
        from observability import get_audit_trail

        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "op_audit.jsonl"
            fb_path = Path(tmpdir) / "op_fb.jsonl"
            users_path = Path(tmpdir) / "op_users.json"

            provision_user_to_file(users_path, "op_adm", "AdmPass!123", Role.ADMIN)
            provision_user_to_file(users_path, "op_stu", "StuPass!123", Role.STUDENT)

            with patch.dict(
                os.environ,
                {
                    "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                    "NEXAQUERY_AUTH_REQUIRED": "true",
                    "NEXAQUERY_SESSION_SECRET": secrets.token_urlsafe(36),
                    "NEXAQUERY_AUDIT_LOG_PATH": str(audit_path),
                    "NEXAQUERY_FEEDBACK_PATH": str(fb_path),
                    "NEXAQUERY_AUTH_USERS_FILE": str(users_path),
                },
            ):
                reset_auth_service_for_tests()
                svc = get_auth_service()
                adm_tok = svc.authenticate("op_adm", "AdmPass!123")
                stu_tok = svc.authenticate("op_stu", "StuPass!123")
                trail = get_audit_trail()

                # 1. Unauthorized callers rejected
                with self.assertRaises(AuthenticationError):
                    reconcile_local_recovery(audit_path, fb_path, auth_token=None, auth_service=svc)
                with self.assertRaises(AuthorizationError):
                    reconcile_local_recovery(audit_path, fb_path, auth_token=stu_tok, auth_service=svc)

                # 2. Persisted users_file disagrees with in-memory role -> resolution rejected
                trail.record_recovery_incident(
                    "auth.update_user_role.rollback",
                    "AuditWriteError",
                    "RuntimeError",
                    audit_path=audit_path,
                    incident_type="auth_consistency",
                    target_ref="op_stu",
                    expected_state={
                        "action": "role_restored",
                        "username": "op_stu",
                        "expected_role": "student",
                    },
                )
                # Mutate persisted users_path to disagree with in-memory 'student'
                persisted = json.loads(users_path.read_text(encoding="utf-8"))
                for row in persisted:
                    if row["username"] == "op_stu":
                        row["role"] = "lecturer"
                users_path.write_text(json.dumps(persisted), encoding="utf-8")

                disagree_res = reconcile_local_recovery(audit_path, fb_path, auth_token=adm_tok, auth_service=svc)
                self.assertEqual(disagree_res["remaining_unresolved"], 1)
                self.assertEqual(get_local_health_status(auth_token=adm_tok, auth_service=svc)["health_state"], "DEGRADED")

                # Reconcile persisted users_path back to 'student' -> accepted via real UI button!
                for row in persisted:
                    if row["username"] == "op_stu":
                        row["role"] = "student"
                users_path.write_text(json.dumps(persisted), encoding="utf-8")

                added_st_path = str(STREAMLIT_DIR) not in sys.path
                if added_st_path:
                    sys.path.insert(0, str(STREAMLIT_DIR))
                try:
                    from streamlit.testing.v1 import AppTest

                    # Student UI does NOT expose btn_run_recovery
                    at_stu = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=15)
                    at_stu.run()
                    at_stu.text_input("login_username").set_value("op_stu").run()
                    at_stu.text_input("login_password").set_value("StuPass!123").run()
                    [b for b in at_stu.button if b.key == "btn_signin"][0].click().run()
                    self.assertEqual([b for b in at_stu.button if b.key == "btn_run_recovery"], [])

                    # Admin UI DOES expose btn_run_recovery, does NOT auto-resolve on startup, and resolves on click
                    at_adm = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=15)
                    at_adm.run()
                    at_adm.text_input("login_username").set_value("op_adm").run()
                    at_adm.text_input("login_password").set_value("AdmPass!123").run()
                    [b for b in at_adm.button if b.key == "btn_signin"][0].click().run()
                    self.assertEqual(trail.unresolved_recovery_count(audit_path), 1)
                    rec_btns = [b for b in at_adm.button if b.key == "btn_run_recovery"]
                    self.assertEqual(len(rec_btns), 1)
                    rec_btns[0].click().run()
                    self.assertEqual(trail.unresolved_recovery_count(audit_path), 0)
                    self.assertEqual(
                        get_local_health_status(auth_token=adm_tok, auth_service=svc)["health_state"],
                        "HEALTHY",
                    )
                finally:
                    if added_st_path and str(STREAMLIT_DIR) in sys.path:
                        sys.path.remove(str(STREAMLIT_DIR))
                    reset_auth_service_for_tests()


if __name__ == "__main__":
    unittest.main()

