"""Comprehensive tests for NexaQuery multi-user workspaces, KB ingestion, DB QA, and multi-turn chat."""

from __future__ import annotations

import io
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from docx import Document as DocxDocument

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_RUNTIME_DIR = PROJECT_ROOT / "code" / "local_runtime"
INVOKE_LAMBDA_DIR = PROJECT_ROOT / "code" / "lambdas" / "invoke-lambda"
for _p in (str(LOCAL_RUNTIME_DIR), str(INVOKE_LAMBDA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from answer_generator import (  # noqa: E402
    GenerationResult,
    LocalLLMProvider,
    list_installed_ollama_models,
)
from flow_router import RouteOutcome, classify_query  # noqa: E402
from local_engine import process_local_query  # noqa: E402
from workspace_db import WorkspaceDatabaseError, WorkspaceDatabaseManager  # noqa: E402
from workspace_docs import DocumentIngestionError, WorkspaceDocumentManager  # noqa: E402
from workspace_store import (  # noqa: E402
    WorkspaceAccessError,
    WorkspaceStore,
    decrypt_dsn,
    encrypt_dsn,
)


def _make_sample_docx_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    doc = DocxDocument()
    doc.add_paragraph(text)
    doc.save(buf)
    return buf.getvalue()


def _make_sample_pdf_bytes() -> bytes:
    # Minimal valid PDF with extractable text stream
    pdf_bytes = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length 59 >> stream\n"
        b"BT /F1 12 Tf 10 100 Td (NexaQuery PDF Knowledge Base Test) Tj ET\n"
        b"endstream endobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"xref\n0 6\n0000000000 65535 f \n"
        b"0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n"
        b"0000000241 00000 n \n0000000350 00000 n \n"
        b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n420\n%%EOF\n"
    )
    return pdf_bytes


class TestMasterPlatform(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)
        self.store = WorkspaceStore(db_path=self.tmp_dir / "ws.db")

    def tearDown(self) -> None:
        close = getattr(self.store, "close", None)
        if callable(close):
            close()
        self.tmp.cleanup()

    def test_workspace_conversation_isolation_and_search(self) -> None:
        ws_a = self.store.create_workspace("alice", "Alice Research")
        ws_b = self.store.create_workspace("bob", "Bob Private")

        with self.assertRaises(WorkspaceAccessError):
            self.store.get_workspace("bob", ws_a["workspace_id"])
        with self.assertRaises(WorkspaceAccessError):
            self.store.delete_workspace("alice", ws_b["workspace_id"])

        conv_a = self.store.create_conversation("alice", ws_a["workspace_id"], title="EC2 Notes")
        self.store.append_message("alice", conv_a["conversation_id"], "user", "What is t3.micro?")
        self.store.append_message(
            "alice", conv_a["conversation_id"], "assistant", "t3.micro costs $0.0104/hr.", route="DATABASE"
        )

        with self.assertRaises(WorkspaceAccessError):
            self.store.list_messages("bob", conv_a["conversation_id"])
        with self.assertRaises(WorkspaceAccessError):
            self.store.rename_conversation("bob", conv_a["conversation_id"], "Hacked")

        found = self.store.list_conversations("alice", ws_a["workspace_id"], search_query="t3.micro")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["conversation_id"], conv_a["conversation_id"])

        self.store.rename_conversation("alice", conv_a["conversation_id"], "Renamed EC2")
        self.assertEqual(self.store.get_conversation("alice", conv_a["conversation_id"])["title"], "Renamed EC2")
        self.assertTrue(self.store.delete_conversation("alice", conv_a["conversation_id"]))
        self.assertEqual(self.store.list_conversations("alice", ws_a["workspace_id"]), [])

    def test_user_settings_and_encrypted_dsn(self) -> None:
        token = encrypt_dsn("postgresql://user:supersecret@db.example.com/prod", secret="secret-A")
        self.assertNotIn("supersecret", token)
        self.assertEqual(
            decrypt_dsn(token, secret="secret-A"),
            "postgresql://user:supersecret@db.example.com/prod",
        )
        with self.assertRaises(WorkspaceAccessError):
            decrypt_dsn(token, secret="wrong-secret")

        updated = self.store.update_user_settings(
            "alice", {"preferred_provider": "extractive", "max_history_turns": 4, "enable_nli": False}
        )
        self.assertEqual(updated["preferred_provider"], "extractive")
        self.assertEqual(updated["max_history_turns"], 4)
        self.assertFalse(updated["enable_nli"])

    def test_multiformat_document_ingestion_dedup_reindex_delete_and_search(self) -> None:
        ws = self.store.create_workspace("alice", "Docs WS")
        from object_storage import LocalObjectStorageProvider

        object_store = LocalObjectStorageProvider(root_dir=str(self.tmp_dir / "document_store"))
        mgr = WorkspaceDocumentManager(self.store, object_store=object_store)

        # TXT
        r_txt = mgr.ingest_document(
            "alice", ws["workspace_id"], "policy.txt", b"Enterprise retention policy is 90 days for audit logs."
        )
        self.assertFalse(r_txt["duplicate"])
        self.assertEqual(r_txt["object_storage_provider"], "local_object_storage")
        persisted_txt = self.store.get_document_with_text(
            "alice", ws["workspace_id"], r_txt["doc_id"]
        )
        self.assertEqual(persisted_txt["storage_backend"], "local_object_storage")
        self.assertTrue(persisted_txt["storage_object_key"])
        stored_object = object_store.get_object(persisted_txt["storage_object_key"])
        self.assertEqual(stored_object["sha256"], persisted_txt["sha256"])
        # Duplicate TXT rejected cleanly
        r_dup = mgr.ingest_document(
            "alice", ws["workspace_id"], "policy_copy.txt", b"Enterprise retention policy is 90 days for audit logs."
        )
        self.assertTrue(r_dup["duplicate"])

        # Markdown
        r_md = mgr.ingest_document(
            "alice", ws["workspace_id"], "guide.md", b"# Deployment\nUse TLS 1.3 and read-only DB roles."
        )
        self.assertFalse(r_md["duplicate"])

        # CSV
        r_csv = mgr.ingest_document(
            "alice", ws["workspace_id"], "services.csv", b"service,tier\nBillingAPI,Tier1\nSearchAPI,Tier2\n"
        )
        self.assertFalse(r_csv["duplicate"])

        # DOCX
        r_docx = mgr.ingest_document(
            "alice", ws["workspace_id"], "handbook.docx", _make_sample_docx_bytes("NexaQuery DOCX handbook covers RBAC.")
        )
        self.assertFalse(r_docx["duplicate"])

        # PDF
        r_pdf = mgr.ingest_document(
            "alice", ws["workspace_id"], "spec.pdf", _make_sample_pdf_bytes()
        )
        self.assertFalse(r_pdf["duplicate"])

        # Invalid extension / spoofed magic bytes
        with self.assertRaises(DocumentIngestionError):
            mgr.ingest_document("alice", ws["workspace_id"], "malware.exe", b"MZ...")
        with self.assertRaises(DocumentIngestionError):
            mgr.ingest_document("alice", ws["workspace_id"], "fake.pdf", b"not a pdf")

        # Search scoped to workspace
        hits = mgr.search_workspace_documents("alice", ws["workspace_id"], "retention policy 90 days")
        self.assertTrue(hits)
        self.assertEqual(hits[0]["filename"], "policy.txt")
        self.assertTrue(hits[0]["id"].startswith("ws-doc-"))

        # Re-index & delete
        reindexed = mgr.reindex_document("alice", ws["workspace_id"], r_txt["doc_id"])
        self.assertTrue(reindexed["reindexed"])
        restarted_store = WorkspaceStore(db_path=self.store.db_path)
        restarted_docs = restarted_store.list_documents("alice", ws["workspace_id"])
        self.assertTrue(any(d["doc_id"] == r_txt["doc_id"] for d in restarted_docs))
        self.assertTrue(mgr.delete_document("alice", ws["workspace_id"], r_txt["doc_id"]))

    def test_workspace_database_discovery_allowlist_and_sql_safety(self) -> None:
        ext_db = self.tmp_dir / "sales.db"
        conn = sqlite3.connect(str(ext_db))
        conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, region TEXT, amount REAL)")
        conn.execute("CREATE TABLE secrets (id INTEGER PRIMARY KEY, api_key TEXT)")
        conn.execute("INSERT INTO orders VALUES (1, 'us-east-1', 120.50), (2, 'eu-west-1', 80.00)")
        conn.execute("INSERT INTO secrets VALUES (1, 'sk-live-secret')")
        conn.commit()
        conn.close()

        ws = self.store.create_workspace("alice", "DB WS")
        with WorkspaceDatabaseManager(self.store) as db_mgr:
            reg = db_mgr.register_connection(
                "alice",
                ws["workspace_id"],
                name="Sales SQLite",
                db_type="sqlite",
                dsn=str(ext_db),
                allowed_tables=["orders"],
            )
            self.assertEqual(reg["allowed_tables"], ["orders"])

            # Safe repeated NL-to-SQL queries reuse one read-only connection.
            import workspace_db as workspace_db_module

            with patch.object(
                workspace_db_module,
                "_open_readonly_sqlite",
                wraps=workspace_db_module._open_readonly_sqlite,
            ) as open_readonly:
                q_res = db_mgr.query_connection(
                    "alice", ws["workspace_id"], reg["conn_id"], question="How many rows in orders?"
                )
                self.assertTrue(q_res["ok"])
                self.assertEqual(q_res["rows"][0]["total_count"], 2)

                q_res2 = db_mgr.query_connection(
                    "alice", ws["workspace_id"], reg["conn_id"], question="List orders"
                )
                self.assertTrue(q_res2["ok"])
                self.assertEqual(open_readonly.call_count, 1)

            # Disallowed table blocked by AthenaGuard
            bad_tbl = db_mgr.query_connection(
                "alice",
                ws["workspace_id"],
                reg["conn_id"],
                question="show secrets",
                explicit_sql="SELECT api_key FROM secrets LIMIT 5",
            )
            self.assertFalse(bad_tbl["ok"])
            self.assertTrue(bad_tbl["blocked"])

            # Destructive SQL blocked
            bad_dml = db_mgr.query_connection(
                "alice",
                ws["workspace_id"],
                reg["conn_id"],
                question="Delete all rows from orders",
            )
            self.assertFalse(bad_dml["ok"])
            self.assertTrue(bad_dml["blocked"])

    def test_engine_workspace_docs_db_multiturn_and_provider_fallback(self) -> None:
        ws = self.store.create_workspace("alice", "Integrated WS")
        doc_mgr = WorkspaceDocumentManager(self.store)
        doc_mgr.ingest_document(
            "alice",
            ws["workspace_id"],
            "runbook.txt",
            b"Blue-green deployment checklist requires healthcheck /_stcore/health returning HTTP 200.",
        )

        # Workspace document retrieval when question is outside EC2 domain
        res_doc = process_local_query(
            "What does the blue-green deployment checklist require?",
            workspace_id=ws["workspace_id"],
            user_id="alice",
            workspace_store=self.store,
            provider_override="extractive",
        )
        self.assertEqual(res_doc["route"]["route"], "DOCUMENT")
        self.assertIn("_stcore/health", res_doc["answer"])

        # Multi-turn follow-up resolution for EC2 instance pricing
        res_follow = process_local_query(
            "What is its reserved price?",
            conversation_history=[
                {"role": "user", "content": "What is the hourly price of t3.micro?"},
                {"role": "assistant", "content": "t3.micro on-demand hourly price is $0.0104."},
            ],
            provider_override="extractive",
        )
        self.assertEqual(res_follow["route"]["route"], "DATABASE")
        self.assertIn("t3.micro", res_follow["answer"].lower())

        # Graceful fallback when unreachable Ollama is selected
        res_fb = process_local_query(
            "How do EC2 security groups work?",
            provider_override="ollama",
            model_override="nonexistent-model-xyz",
        )
        self.assertEqual(res_fb["route"]["route"], "DOCUMENT")
        self.assertTrue(res_fb["answer"])

    def test_streamlit_apptest_workspace_and_tabs(self) -> None:
        from streamlit.testing.v1 import AppTest

        ws_db_path = self.tmp_dir / "apptest_ws.db"
        prev_ws_db = os.environ.get("NEXAQUERY_WORKSPACE_DB_PATH")
        prev_auth = os.environ.get("NEXAQUERY_AUTH_REQUIRED")
        prev_mode = os.environ.get("NEXAQUERY_EXECUTION_MODE")
        os.environ["NEXAQUERY_WORKSPACE_DB_PATH"] = str(ws_db_path)
        os.environ["NEXAQUERY_AUTH_REQUIRED"] = "false"
        os.environ["NEXAQUERY_EXECUTION_MODE"] = "LOCAL"
        try:
            at = AppTest.from_file(str(PROJECT_ROOT / "code" / "streamlit-app" / "app.py"))
            at.run(timeout=20)
            self.assertFalse(at.exception)
            # Create a new workspace via sidebar
            at.text_input(key="new_ws_name_input").set_value("Project Alpha")
            at.button(key="create_ws_btn").click().run(timeout=20)
            self.assertFalse(at.exception)

            # Submit a question in the new workspace
            at.text_input(key="input").set_value("What is the hourly price of t3.micro?").run(timeout=20)
            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state["answers"]), 1)
            self.assertIn("0.0104", at.session_state["answers"][0])

            # Verify workspace & conversation persisted in SQLite
            ws_check = WorkspaceStore(db_path=ws_db_path)
            ws_id = at.session_state["active_workspace_id"]
            conv_id = at.session_state["active_conversation_id"]
            # Find owner_user_id from active workspace
            with ws_check._sqlite_conn() as conn:  # noqa: SLF001
                row = conn.execute(
                    "SELECT owner_user_id, name FROM workspaces WHERE workspace_id = ?",
                    (ws_id,),
                ).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row["name"], "Project Alpha")
            msgs = ws_check.list_messages(row["owner_user_id"], conv_id)
            self.assertEqual(len(msgs), 2)
            self.assertEqual(msgs[0]["role"], "user")
            self.assertEqual(msgs[1]["role"], "assistant")
        finally:
            if prev_ws_db is None:
                os.environ.pop("NEXAQUERY_WORKSPACE_DB_PATH", None)
            else:
                os.environ["NEXAQUERY_WORKSPACE_DB_PATH"] = prev_ws_db
            if prev_auth is None:
                os.environ.pop("NEXAQUERY_AUTH_REQUIRED", None)
            else:
                os.environ["NEXAQUERY_AUTH_REQUIRED"] = prev_auth
            if prev_mode is None:
                os.environ.pop("NEXAQUERY_EXECUTION_MODE", None)
            else:
                os.environ["NEXAQUERY_EXECUTION_MODE"] = prev_mode


class _MockChatProvider(LocalLLMProvider):
    provider_name = "ollama"
    model_name = "mock-qwen"

    def __init__(self, reply: str = "A Python decorator wraps a function to extend its behavior.") -> None:
        self._reply = reply
        self.messages_seen = []

    def is_available(self):
        return True, "Ready"

    def generate(self, prompt: str, timeout_seconds=None, response_format=None) -> GenerationResult:
        return GenerationResult(success=True, text=self._reply, provider_name=self.provider_name, model_name=self.model_name)

    def generate_chat(self, messages, timeout_seconds=None, temperature: float = 0.3) -> GenerationResult:
        self.messages_seen.append(messages)
        return GenerationResult(
            success=True,
            text=self._reply,
            provider_name=self.provider_name,
            model_name=self.model_name,
            eval_count=24,
            prompt_eval_count=40,
            done=True,
            latency_ms=12.5,
        )


class TestGeneralChatAndLiveAI(unittest.TestCase):
    def test_01_general_chat_routing_and_no_aws_leak(self) -> None:
        for q in (
            "Explain Python decorators with a simple example.",
            "hii",
            "Compare Python lists vs tuples.",
        ):
            d = classify_query(q)
            self.assertEqual(d.route, RouteOutcome.GENERAL_CHAT.value, msg=q)
            self.assertEqual(d.requested_sources, [])

        stub = _MockChatProvider(
            "Decorators wrap functions cleanly:\n```python\ndef log(fn):\n    def wrapper(): return fn()\n    return wrapper\n```"
        )
        res = process_local_query(
            "Explain Python decorators with a simple example.",
            llm_provider=stub,
        )
        self.assertEqual(res["route"]["route"], "GENERAL_CHAT")
        self.assertEqual(res["evidence"], [])
        self.assertNotIn("docs.aws.amazon.com", res["answer"])
        self.assertIn("decorator", res["answer"].lower())
        self.assertTrue(res["ai_provider"]["inference_executed"])
        self.assertTrue(res["ai_provider"]["real_model_executed"])
        self.assertEqual(res["ai_provider"]["final_answer_source"], "llm_general_chat")

    def test_02_followup_retains_conversation_context(self) -> None:
        stub = _MockChatProvider("Sure, with @functools.wraps you preserve metadata.")
        history = [
            {"role": "user", "content": "Explain Python decorators with a simple example."},
            {"role": "assistant", "content": "A decorator wraps another function using wrapper functions."},
        ]
        res = process_local_query(
            "How do I preserve function metadata in that example?",
            conversation_history=history,
            llm_provider=stub,
        )
        self.assertEqual(res["route"]["route"], "GENERAL_CHAT")
        self.assertTrue(stub.messages_seen)
        sent_roles = [m["role"] for m in stub.messages_seen[0]]
        self.assertEqual(sent_roles, ["system", "user", "assistant", "user"])
        self.assertIn("Python decorators", stub.messages_seen[0][1]["content"])

    def test_03_hybrid_doc_and_database_guard_still_work(self) -> None:
        res_hyb = process_local_query(
            "What is the hourly price of t3.micro and how do EC2 security groups work?"
        )
        self.assertEqual(res_hyb["route"]["route"], "HYBRID")
        self.assertFalse(res_hyb["ai_provider"]["inference_executed"])
        self.assertTrue(any(e.get("evidence_type") == "database" for e in res_hyb["evidence"]))
        self.assertTrue(any(e.get("evidence_type") == "document" for e in res_hyb["evidence"]))

        res_bad = process_local_query("Delete all records from the EC2 pricing database")
        self.assertEqual(res_bad["route"]["route"], "UNSUPPORTED")

    def test_04_model_unavailable_produces_honest_error_never_fabricated(self) -> None:
        with patch.dict(
            os.environ,
            {
                "NEXAQUERY_LOCAL_LLM_PROVIDER": "ollama",
                "NEXAQUERY_LOCAL_LLM_MODEL": "missing-model-not-installed",
                "NEXAQUERY_LOCAL_LLM_TIMEOUT_SECONDS": "2",
            },
        ):
            res = process_local_query("Explain Python decorators with a simple example.")
        self.assertEqual(res["route"]["route"], "GENERAL_CHAT")
        self.assertEqual(res["answer_mode"], "model_unavailable")
        self.assertFalse(res["ai_provider"]["inference_executed"])
        self.assertFalse(res["ai_provider"]["llm_answer_accepted"])
        self.assertFalse(res["ai_provider"]["real_model_executed"])
        self.assertIn("unavailable", res["answer"].lower())
        self.assertNotIn("docs.aws.amazon.com", res["answer"])

    def test_05_real_ollama_general_chat_live_when_installed(self) -> None:
        models = list_installed_ollama_models()
        if not models:
            self.skipTest("No local Ollama models running at 127.0.0.1:11434.")
        chosen = "qwen3.5:0.8b" if any("qwen3.5:0.8b" in m for m in models) else models[0]
        res = process_local_query(
            "Explain Python decorators with a simple example.",
            provider_override="ollama",
            model_override=chosen,
        )
        self.assertEqual(res["route"]["route"], "GENERAL_CHAT")
        self.assertTrue(res["ai_provider"]["inference_executed"])
        self.assertTrue(res["ai_provider"]["real_model_executed"])
        self.assertEqual(res["ai_provider"]["active_provider"], "ollama")
        self.assertEqual(res["ai_provider"]["model"], chosen)
        self.assertGreater(res["ai_provider"]["eval_count"] or 0, 0)
        self.assertEqual(res["evidence"], [])
        self.assertIn("def ", res["answer"])

