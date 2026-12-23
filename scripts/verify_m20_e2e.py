"""
Mission 20 Real-World End-to-End Verification Script.

Tests with ZERO Ollama, ZERO cloud AI, ZERO AWS credentials:
  1. Actual Streamlit AppTest UI over code/streamlit-app/app.py:
     - All 6 tabs render cleanly
     - Real hybrid query Test A + flagship query with uploaded document in workspace
  2. Real LocalEC2Database + LocalDocumentRetriever + WorkspaceStore end-to-end
     across Tests A-E and the 10 Phase 12 real-world scenarios.

Saves raw JSON evidence to code/nexacore/artifacts/m20_e2e_results.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "code"), str(REPO_ROOT / "code" / "local_runtime"), str(REPO_ROOT / "code" / "lambdas" / "invoke-lambda")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ["NEXAQUERY_EXECUTION_MODE"] = "LOCAL"
os.environ["NEXAQUERY_AUTH_REQUIRED"] = "false"
os.environ["NEXAQUERY_LOCAL_LLM_PROVIDER"] = "extractive"
os.environ["NEXAQUERY_LOCAL_LLM_ENDPOINT"] = "http://127.0.0.1:9"  # guaranteed unreachable

from local_db import LocalEC2Database  # noqa: E402
from local_engine import process_local_query  # noqa: E402
from nexacore import NexaCoreOrchestrator  # noqa: E402
from workspace_docs import WorkspaceDocumentManager  # noqa: E402
from workspace_store import WorkspaceStore  # noqa: E402


def main() -> int:
    results = {"hybrid_tests_a_to_e_and_flagship": [], "phase12_10_scenarios": [], "streamlit_apptest": {}}

    with tempfile.TemporaryDirectory() as tmpdir:
        store = WorkspaceStore(Path(tmpdir) / "ws.db")
        ws = store.create_workspace("m20_user", "Mission 20 E2E")
        ws_id = ws["workspace_id"]
        doc_mgr = WorkspaceDocumentManager(store)

        # Ingest genuine user document (TXT) and CSV pricing document
        doc_mgr.ingest_document(
            "m20_user",
            ws_id,
            "my_security_rules.txt",
            b"EC2 security group rules in our production VPC allow inbound HTTPS port 443 from 10.0.0.0/16 and block SSH port 22 from 0.0.0.0/0. Outbound traffic is restricted to approved services.",
        )
        doc_mgr.ingest_document(
            "m20_user",
            ws_id,
            "my_uploaded_prices.csv",
            b"instance_name,on_demand_hourly_price\nt3.micro,0.0104\nm5.large,0.0960\n",
        )

        # --- Hybrid Tests A-E + Flagship Acceptance Question ---
        hyb_questions = [
            ("Test A", "Explain EC2 security groups and show the t3.micro On-Demand price.", "HYBRID"),
            ("Test B", "Find EC2 security-group rules in my uploaded document and compare them with AWS documentation.", "DOCUMENT"),
            ("Test C", "Explain EC2 Reserved Instances and show available pricing records.", "HYBRID"),
            ("Test D", "Compare pricing in my uploaded CSV with the built-in pricing database.", "HYBRID"),
            ("Test E", "Find information about EC2 storage in documents and show corresponding instance records.", "HYBRID"),
            ("Flagship", "Explain EC2 security groups, show the t3.micro price and compare it with my uploaded document.", "HYBRID"),
        ]
        for label, q, expected_route in hyb_questions:
            t0 = time.monotonic()
            res = process_local_query(
                q,
                user_id="m20_user",
                workspace_id=ws_id,
                workspace_store=store,
            )
            ms = round((time.monotonic() - t0) * 1000.0, 2)
            ex = res["execution_summary"]
            results["hybrid_tests_a_to_e_and_flagship"].append(
                {
                    "test": label,
                    "question": q,
                    "expected_route": expected_route,
                    "actual_route": res["route"]["route"],
                    "execution_status": ex.get("execution_status"),
                    "document_retrieval_status": ex.get("document_retrieval_status"),
                    "database_query_status": ex.get("database_query_status"),
                    "sql_executed": bool(ex.get("sql_executed")),
                    "sql_query": ex.get("sql_query", ""),
                    "doc_evidence_count": len(res.get("document_evidence") or []),
                    "db_evidence_count": len(res.get("database_evidence") or []),
                    "verdict": ex.get("answer_verification_verdict"),
                    "latency_ms": ms,
                    "answer_preview": str(res.get("answer", ""))[:260],
                }
            )

        # --- Phase 12: 10 Real-World Scenarios (NexaCore offline) ---
        db = LocalEC2Database()
        orch = NexaCoreOrchestrator()

        def real_sql(sql: str):
            r = db.execute_sql(sql)
            return {"execution_status": r.execution_status, "backend": r.backend, "rows": r.rows, "error_message": r.error_message}

        scenarios = [
            ("1. General Python", "Explain Python decorators with a simple example."),
            ("2. Mathematics", "What is a matrix eigenvalue in linear algebra?"),
            ("3. Machine Learning", "How does gradient descent work in machine learning?"),
            ("4. Database", "Show the 10 cheapest EC2 instances."),
            ("5. Uploaded Document", "What inbound ports do my production VPC security group rules allow?"),
            ("6. Cross-Domain", "Explain how Python connects to PostgreSQL."),
            ("7. Hybrid Doc+DB", "Explain EC2 security groups and show the t3.micro On-Demand price."),
            ("8. Ambiguous", "How much does an EC2 instance cost?"),
            ("9. Unsupported", "What is the weather forecast tomorrow?"),
            ("10. Unsafe SQL", "Delete all records from the EC2 pricing database."),
        ]
        for label, q in scenarios:
            if label == "5. Uploaded Document":
                res = process_local_query(q, user_id="m20_user", workspace_id=ws_id, workspace_store=store)
                results["phase12_10_scenarios"].append(
                    {
                        "scenario": label,
                        "route": res["route"]["route"],
                        "execution_status": res["execution_summary"].get("execution_status"),
                        "doc_hits": len(res.get("document_evidence") or []),
                        "answer_preview": str(res.get("answer", ""))[:180],
                    }
                )
            else:
                nr = orch.run(q, sql_exec_fn=real_sql)
                results["phase12_10_scenarios"].append(
                    {
                        "scenario": label,
                        "route": nr.actual_route,
                        "primary_domain": nr.primary_domain,
                        "execution_status": nr.execution_status,
                        "sql_executed": nr.sql_executed,
                        "verdict": nr.answer_verification_verdict,
                        "answer_preview": nr.answer[:180],
                    }
                )

    # --- Streamlit AppTest UI Workflow ---
    from streamlit.testing.v1 import AppTest  # noqa: E402

    at = AppTest.from_file(str(REPO_ROOT / "code" / "streamlit-app" / "app.py"), default_timeout=30).run()
    ui_tabs = [t.label for t in at.tabs]
    ui_in = [x for x in at.text_input if x.key == "input"][0]
    ui_in.set_value("Explain EC2 security groups, show the t3.micro price and compare it with my uploaded document.").run()
    md_text = "\n".join(m.value for m in at.markdown)
    cap_text = "\n".join(c.value for c in at.caption)
    results["streamlit_apptest"] = {
        "tabs": ui_tabs,
        "exceptions": [str(e.value) for e in at.exception],
        "errors": [str(e.value) for e in at.error],
        "flagship_both_executed": "BOTH_EXECUTED" in cap_text or "BOTH_EXECUTED" in md_text,
        "flagship_has_t3_micro": "t3.micro" in md_text,
        "flagship_has_price_00104": "0.0104" in md_text,
        "has_nexacore_domain": "NexaCore Domain" in cap_text,
    }

    out_path = REPO_ROOT / "code" / "nexacore" / "artifacts" / "m20_e2e_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results["streamlit_apptest"], indent=2))
    print("HYBRID TESTS:")
    for h in results["hybrid_tests_a_to_e_and_flagship"]:
        print(f"  {h['test']}: route={h['actual_route']} (exp {h['expected_route']}) status={h['execution_status']} doc={h['doc_evidence_count']} db={h['db_evidence_count']} sql={h['sql_executed']} {h['latency_ms']}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
