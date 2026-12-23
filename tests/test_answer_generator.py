"""
Mission 11 — Evidence-Grounded Local AI Answer Generation Tests.

All LLM HTTP/generation calls in these tests are explicitly mocked against a
localhost Ollama boundary (`127.0.0.1`). These tests verify the provider
abstraction, prompt grounding, NexaQuery Verify gate, and deterministic
extractive fallback; they do NOT claim live LLM execution when no local model
runtime is installed.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import socket
import sys
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_RUNTIME_DIR = ROOT_DIR / "code" / "local_runtime"
INVOKE_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "invoke-lambda"
STREAMLIT_DIR = ROOT_DIR / "code" / "streamlit-app"

for p in (str(LOCAL_RUNTIME_DIR), str(INVOKE_LAMBDA_DIR), str(STREAMLIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from answer_generator import (  # noqa: E402
    ExtractiveFallbackProvider,
    GenerationResult,
    LocalLLMProvider,
    LocalProviderConfigError,
    OllamaLocalProvider,
    build_grounded_prompt,
    inspect_local_llm_runtime,
    resolve_local_llm_provider,
    validate_localhost_endpoint,
    verify_generated_answer,
)
from local_db import LocalEC2Database  # noqa: E402
from document_retriever import LocalDocumentRetriever  # noqa: E402
from local_engine import process_local_query  # noqa: E402


class _FakeHTTPResponse:
    def __init__(self, payload: dict, status: int = 200) -> None:
        self._bytes = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args) -> None:
        return None


class _StubLocalLLMProvider(LocalLLMProvider):
    def __init__(self, response_text: str, model_name: str = "llama3.2:3b") -> None:
        self.provider_name = "ollama"
        self.model_name = model_name
        self._text = response_text
        self.prompts_seen: list[str] = []

    def is_available(self):
        return True, "Mocked localhost Ollama ready."

    def generate(self, prompt: str, timeout_seconds=None) -> GenerationResult:
        self.prompts_seen.append(prompt)
        return GenerationResult(
            success=True,
            text=self._text,
            provider_name=self.provider_name,
            model_name=self.model_name,
        )


class TestMission11AnswerGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = LocalDocumentRetriever()
        cls.db = LocalEC2Database()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.db.close()

    def test_01_localhost_only_endpoint_validation_and_provider_availability(self) -> None:
        self.assertEqual(
            validate_localhost_endpoint("http://127.0.0.1:11434/"),
            "http://127.0.0.1:11434",
        )
        self.assertEqual(
            validate_localhost_endpoint("http://localhost:11434"),
            "http://localhost:11434",
        )
        for bad in (
            "https://api.openai.com/v1",
            "http://169.254.169.254:80",
            "ftp://127.0.0.1:11434",
            "http://user:pass@127.0.0.1:11434",
        ):
            with self.assertRaises(LocalProviderConfigError):
                validate_localhost_endpoint(bad)

        # Remote endpoint configured in env fails safely to ExtractiveFallbackProvider
        with patch.dict(
            os.environ,
            {
                "NEXAQUERY_LOCAL_LLM_PROVIDER": "ollama",
                "NEXAQUERY_LOCAL_LLM_ENDPOINT": "https://api.example.com",
            },
        ):
            prov, note = resolve_local_llm_provider()
            self.assertIsInstance(prov, ExtractiveFallbackProvider)
            self.assertIn("only localhost", (note or "").lower())

        # Mocked localhost /api/tags availability
        ollama_prov = OllamaLocalProvider(model_name="llama3.2:3b")
        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse({"models": [{"name": "llama3.2:3b"}]}),
        ):
            ok, msg = ollama_prov.is_available()
            self.assertTrue(ok)
            self.assertIn("llama3.2:3b", msg)

        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse({"models": [{"name": "other:latest"}]}),
        ):
            ok_missing, msg_missing = ollama_prov.is_available()
            self.assertFalse(ok_missing)
            self.assertIn("not installed", msg_missing)

        diag = inspect_local_llm_runtime(probe_localhost=False)
        self.assertIn("cloud_provider", diag)
        self.assertIn("aws_bedrock_agent", diag["cloud_provider"])

    def test_01b_ollama_resolution_uses_only_available_model(self) -> None:
        with patch.dict(
            os.environ,
            {
                "NEXAQUERY_LOCAL_LLM_PROVIDER": "ollama",
                "NEXAQUERY_LOCAL_LLM_MODEL": "qwen3.5:0.8b",
                "NEXAQUERY_LOCAL_LLM_ENDPOINT": "http://127.0.0.1:11434",
            },
            clear=False,
        ):
            with patch(
                "urllib.request.urlopen",
                return_value=_FakeHTTPResponse({"models": [{"name": "qwen3.5:0.8b"}]}),
            ):
                prov, note = resolve_local_llm_provider()
                self.assertIsInstance(prov, OllamaLocalProvider)
                self.assertIsNone(note)

            with patch(
                "urllib.request.urlopen",
                return_value=_FakeHTTPResponse({"models": [{"name": "other:latest"}]}),
            ):
                prov_missing, note_missing = resolve_local_llm_provider()
                self.assertIsInstance(prov_missing, ExtractiveFallbackProvider)
                self.assertIn("not installed", note_missing or "")

    def test_chat_output_limit_is_bounded_and_thinking_disabled(self) -> None:
        prov = OllamaLocalProvider(model_name="qwen3.5:0.8b", timeout_seconds=5.0)
        captured = {}

        def _fake_urlopen(request, timeout=None):
            url = str(getattr(request, "full_url", "") or "")
            if url.endswith("/api/tags"):
                return _FakeHTTPResponse({"models": [{"name": "qwen3.5:0.8b"}]})
            data = json.loads(request.data.decode("utf-8"))
            captured.update(data)
            return _FakeHTTPResponse(
                {
                    "model": "qwen3.5:0.8b",
                    "message": {"role": "assistant", "content": "Hello"},
                    "done": True,
                    "eval_count": 2,
                    "prompt_eval_count": 5,
                }
            )

        with patch.dict(
            os.environ,
            {"NEXAQUERY_LOCAL_LLM_CHAT_MAX_TOKENS": "64"},
            clear=False,
        ), patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            result = prov.generate_chat(
                [{"role": "user", "content": "Hello"}],
                temperature=0.2,
            )
        self.assertTrue(result.success)
        self.assertEqual(captured["options"]["num_predict"], 64)
        self.assertFalse(captured["think"])

    def test_02_model_timeout_and_unavailable_fallback_to_extractive(self) -> None:
        prov = OllamaLocalProvider(model_name="llama3.2:3b", timeout_seconds=2.0)

        # Timeout on /api/generate after /api/tags succeeds -> clean extractive fallback
        with patch(
            "urllib.request.urlopen",
            side_effect=[
                _FakeHTTPResponse({"models": [{"name": "llama3.2:3b"}]}),
                socket.timeout("timed out"),
            ],
        ):
            res_to = process_local_query(
                "What is the hourly price of t3.micro?",
                retriever=self.retriever,
                local_db=self.db,
                llm_provider=prov,
            )
        self.assertEqual(res_to["answer_mode"], "extractive_fallback_provider_unavailable")
        self.assertTrue(res_to["ai_provider"]["fallback_used"])
        self.assertFalse(res_to["ai_provider"]["real_model_executed"])
        self.assertEqual(res_to["ai_provider"]["configured_provider"], "ollama")
        self.assertIn("timed out", res_to["ai_provider"]["fallback_reason"].lower())
        self.assertIn("0.0104", res_to["answer"])
        self.assertEqual(res_to["grounding"]["verification"]["verdict"], "SUPPORTED")

        # Unavailable server -> clean extractive fallback
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("Connection refused"),
        ):
            res_unavail = process_local_query(
                "How do EC2 security groups work?",
                retriever=self.retriever,
                local_db=self.db,
                llm_provider=prov,
            )
        self.assertEqual(res_unavail["answer_mode"], "extractive_fallback_provider_unavailable")
        self.assertTrue(res_unavail["ai_provider"]["fallback_used"])
        self.assertIn("security group", res_unavail["answer"].lower())

    def test_03_hybrid_grounded_llm_generation_formatting_and_citations(self) -> None:
        # Query real local DB/retriever and check grounded prompt + verified hybrid output
        import app as st_app

        stub = _StubLocalLLMProvider(
            "Database Facts: `t3.micro` has `number_vcpus` 2, `instance_memory_gib` 1.0, "
            "and `on_demand_hourly_price` $0.0104 (`linux_reserved_cost_1_year_hourly` $0.0065) [local-sql-1].\n"
            "You can assign a security group to an instance when you launch the instance, "
            "and rules control traffic [local-doc-1]."
        )
        res = process_local_query(
            "What is the hourly price of t3.micro and how do security groups work?",
            retriever=self.retriever,
            local_db=self.db,
            llm_provider=stub,
        )
        self.assertEqual(res["route"]["route"], "HYBRID")
        self.assertEqual(res["answer_mode"], "local_llm_ollama")
        self.assertTrue(res["ai_provider"]["real_model_executed"])
        self.assertFalse(res["ai_provider"]["fallback_used"])
        self.assertEqual(res["grounding"]["verification"]["verdict"], "SUPPORTED")
        self.assertTrue(res["grounding"]["verification"]["citation_valid"])
        self.assertFalse(res["grounding"]["verification"]["semantic_verification_performed"])

        # Prompt explicitly separated Authoritative DB facts from Documentation evidence
        self.assertEqual(len(stub.prompts_seen), 1)
        prompt = stub.prompts_seen[0]
        self.assertIn("[AUTHORITATIVE_DATABASE_EVIDENCE]", prompt)
        self.assertIn("[UNTRUSTED_DOCUMENTATION_EVIDENCE]", prompt)
        self.assertIn("0.0104", prompt)

        # Streamlit formatter highlights verified local synthesis cleanly
        formatted, src_md, _details = st_app._format_answer_and_sources(res)
        self.assertIn("Local AI Synthesis (`ollama` / `llama3.2:3b`", formatted)
        self.assertIn("Pricing / Database Facts", formatted)
        self.assertIn("Documentation Summary", formatted)
        self.assertIn("Sources:", src_md)

    def test_04_verification_rejects_fabricated_pricing_urls_spot_and_unsupported_claims(self) -> None:
        base_q = "What is the hourly price of t3.micro and how do security groups work?"
        adversarial_outputs = [
            # Fabricated EC2 price ($9.99 vs actual 0.0104)
            "t3.micro costs $9.99 per hour [local-sql-1]. Security groups control traffic [local-doc-1].",
            # Fabricated Spot pricing numeric claim
            "The spot price for t3.micro is $0.0031 per hour [local-sql-1].",
            # Invented external URL not in evidence
            "t3.micro on_demand_hourly_price is 0.0104 [local-sql-1] per https://evil.example.com/ec2.",
            # Invalid/fabricated citation ID
            "t3.micro on_demand_hourly_price is 0.0104 [fake-citation-99].",
            # Uncited claim
            "t3.micro on_demand_hourly_price is 0.0104 and AWS recommends using encrypted root volumes.",
            # Wrong EC2 entity & wrong region
            "m5.large in eu-west-1 costs 0.0104 [local-sql-1].",
        ]
        for bad_text in adversarial_outputs:
            stub = _StubLocalLLMProvider(bad_text)
            res = process_local_query(
                base_q,
                retriever=self.retriever,
                local_db=self.db,
                llm_provider=stub,
            )
            self.assertEqual(
                res["answer_mode"],
                "extractive_fallback_verification_rejected",
                msg=f"Expected verification rejection for: {bad_text}",
            )
            self.assertTrue(res["ai_provider"]["verification_rejected"])
            self.assertFalse(res["ai_provider"]["real_model_executed"])
            self.assertTrue(res["ai_provider"]["fallback_used"])
            self.assertGreater(len(res["ai_provider"]["rejection_reasons"]), 0)
            # User still only sees verified extractive facts, never hallucinated output
            self.assertNotIn("evil.example.com", res["answer"])
            self.assertNotIn("9.99", res["answer"])
            self.assertIn("0.0104", res["answer"])

    def test_05_extractive_default_abstention_routing_and_security_regression(self) -> None:
        # 1. Default offline mode executes ZERO socket calls & uses extractive mode
        with patch("socket.socket.connect", side_effect=AssertionError("Unexpected socket call")):
            res_default = process_local_query(
                "What is the hourly price of t3.micro?",
                retriever=self.retriever,
                local_db=self.db,
            )
        self.assertEqual(res_default["answer_mode"], "extractive_local_evidence")
        self.assertEqual(res_default["ai_provider"]["active_provider"], "extractive")
        self.assertFalse(res_default["ai_provider"]["real_model_executed"])

        # 2. Insufficient evidence abstains without invoking LLM provider
        class _EmptyRet:
            def retrieve(self, query: str, top_k: int = 3):
                return []

        stub_abstain = _StubLocalLLMProvider("Hallucinated answer [local-doc-1]")
        res_empty = process_local_query(
            "How do EC2 security groups work?",
            retriever=_EmptyRet(),
            local_db=self.db,
            llm_provider=stub_abstain,
        )
        self.assertEqual(len(stub_abstain.prompts_seen), 0)
        self.assertEqual(res_empty["answer_mode"], "extractive_insufficient_evidence")
        self.assertIn("returned 0 matching documents", res_empty["answer"])

        # 3. Clarification and UNSUPPORTED (including destructive SQL) bypass LLM cleanly
        stub_guard = _StubLocalLLMProvider("Should never run")
        res_clar = process_local_query(
            "What is the price of an EC2 instance?",
            retriever=self.retriever,
            local_db=self.db,
            llm_provider=stub_guard,
        )
        self.assertEqual(res_clar["route"]["route"], "CLARIFICATION")
        self.assertEqual(len(stub_guard.prompts_seen), 0)

        res_destr = process_local_query(
            "Can you delete all records from the EC2 pricing database?",
            retriever=self.retriever,
            local_db=self.db,
            llm_provider=stub_guard,
        )
        self.assertEqual(res_destr["route"]["route"], "UNSUPPORTED")
        self.assertEqual(len(stub_guard.prompts_seen), 0)

    def test_06_qwen35_default_malformed_payload_and_document_route_mocked(self) -> None:
        # 1. Default model candidate is qwen3.5:0.8b on loopback 127.0.0.1:11434
        with patch.dict(os.environ, {"NEXAQUERY_LOCAL_LLM_PROVIDER": "ollama"}, clear=False):
            prov, note = resolve_local_llm_provider()
            self.assertIsNone(note)
            self.assertIsInstance(prov, OllamaLocalProvider)
            self.assertEqual(prov.model_name, "qwen3.5:0.8b")
            self.assertEqual(prov.endpoint, "http://127.0.0.1:11434")

        # 2. Malformed Ollama /api/chat JSON payload & invalid structured content fall back cleanly
        prov_qwen = OllamaLocalProvider(model_name="qwen3.5:0.8b")
        self.assertEqual(prov_qwen.timeout_seconds, 45.0)
        with patch(
            "urllib.request.urlopen",
            side_effect=[
                _FakeHTTPResponse({"models": [{"name": "qwen3.5:0.8b"}]}),
                _FakeHTTPResponse({"unexpected": 123}),
            ],
        ):
            res_mal = process_local_query(
                "How do EC2 security groups work?",
                retriever=self.retriever,
                local_db=self.db,
                llm_provider=prov_qwen,
            )
        self.assertEqual(res_mal["answer_mode"], "extractive_fallback_provider_unavailable")
        self.assertFalse(res_mal["ai_provider"]["inference_executed"])
        self.assertFalse(res_mal["ai_provider"]["llm_answer_accepted"])
        self.assertEqual(res_mal["ai_provider"]["final_answer_source"], "extractive_fallback")
        self.assertEqual(res_mal["ai_provider"]["provider_invoked"], "ollama")
        self.assertTrue(res_mal["ai_provider"]["fallback_used"])

        # 2b. Invalid JSON string inside message.content, unknown evidence_id, missing evidence_ids, fabricated price, unsupported claim, contradiction
        bad_structured_payloads = [
            "not json at all",
            json.dumps({"sentences": [{"text": "Security groups work as firewalls.", "evidence_ids": ["fake-99"]}]}),
            json.dumps({"sentences": [{"text": "Security groups work as firewalls.", "evidence_ids": []}]}),
            json.dumps({"sentences": [{"text": "t3.micro on_demand_hourly_price is $9.99 per hour.", "evidence_ids": ["local-sql-1"]}]}),
            json.dumps({"sentences": [{"text": "AWS recommends quantum encryption chips on every volume.", "evidence_ids": ["local-doc-1"]}]}),
            json.dumps({"sentences": [{"text": "Security groups cannot control outbound traffic.", "evidence_ids": ["local-doc-1"]}]}),
        ]
        for bad_json_content in bad_structured_payloads:
            with patch(
                "urllib.request.urlopen",
                side_effect=[
                    _FakeHTTPResponse({"models": [{"name": "qwen3.5:0.8b"}]}),
                    _FakeHTTPResponse(
                        {
                            "model": "qwen3.5:0.8b",
                            "done": True,
                            "eval_count": 12,
                            "prompt_eval_count": 80,
                            "message": {"role": "assistant", "content": bad_json_content},
                        }
                    ),
                ],
            ):
                res_bad = process_local_query(
                    "What is the hourly price of t3.micro and how do security groups work?",
                    retriever=self.retriever,
                    local_db=self.db,
                    llm_provider=prov_qwen,
                )
            self.assertEqual(res_bad["answer_mode"], "extractive_fallback_verification_rejected")
            self.assertTrue(res_bad["ai_provider"]["inference_executed"])
            self.assertFalse(res_bad["ai_provider"]["llm_answer_accepted"])
            self.assertEqual(res_bad["ai_provider"]["final_answer_source"], "extractive_fallback")
            self.assertTrue(res_bad["ai_provider"]["verification_rejected"])
            self.assertIn("0.0104", res_bad["answer"])

        # 3. Mocked /api/tags + /api/chat structured JSON on DOCUMENT route verifies schema, think=false, and metadata
        captured_requests = []

        def _mock_chat_urlopen(req, timeout=None):
            captured_requests.append((req.full_url, json.loads(req.data.decode("utf-8")) if req.data else None))
            if req.full_url.endswith("/api/tags"):
                return _FakeHTTPResponse({"models": [{"name": "qwen3.5:0.8b"}]})
            return _FakeHTTPResponse(
                {
                    "model": "qwen3.5:0.8b",
                    "done": True,
                    "eval_count": 24,
                    "prompt_eval_count": 110,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "sentences": [
                                    {
                                        "text": "A security group acts as a virtual firewall for your EC2 instances to control incoming and outgoing traffic.",
                                        "evidence_ids": ["local-doc-1"],
                                    }
                                ]
                            }
                        ),
                    },
                }
            )

        with patch("urllib.request.urlopen", side_effect=_mock_chat_urlopen):
            res_doc = process_local_query(
                "How do EC2 security groups work?",
                retriever=self.retriever,
                local_db=self.db,
                llm_provider=prov_qwen,
            )
        self.assertEqual(res_doc["route"]["route"], "DOCUMENT")
        self.assertEqual(res_doc["answer_mode"], "local_llm_ollama")
        self.assertTrue(res_doc["ai_provider"]["inference_executed"])
        self.assertTrue(res_doc["ai_provider"]["llm_answer_accepted"])
        self.assertEqual(res_doc["ai_provider"]["final_answer_source"], "llm_verified")
        self.assertTrue(res_doc["ai_provider"]["real_model_executed"])
        self.assertEqual(res_doc["ai_provider"]["provider_invoked"], "ollama")
        self.assertTrue(res_doc["ai_provider"]["verification_passed"])
        self.assertEqual(res_doc["ai_provider"]["model"], "qwen3.5:0.8b")
        self.assertEqual(res_doc["ai_provider"]["eval_count"], 24)
        self.assertEqual(res_doc["ai_provider"]["prompt_eval_count"], 110)
        self.assertTrue(res_doc["ai_provider"]["done"])
        self.assertEqual(res_doc["grounding"]["verification"]["verdict"], "SUPPORTED")
        self.assertIn("[local-doc-1]", res_doc["answer"])

        chat_reqs = [item for item in captured_requests if item[0].endswith("/api/chat")]
        self.assertEqual(len(chat_reqs), 1)
        chat_url, chat_payload = chat_reqs[0]
        self.assertEqual(chat_url, "http://127.0.0.1:11434/api/chat")
        self.assertFalse(chat_payload["stream"])
        self.assertFalse(chat_payload["think"])
        self.assertIn("format", chat_payload)
        self.assertIn("sentences", chat_payload["format"]["properties"])
        self.assertEqual(chat_payload["model"], "qwen3.5:0.8b")

        # 4. DATABASE & HYBRID numerical integrity check with mocked structured /api/chat
        with patch(
            "urllib.request.urlopen",
            side_effect=[
                _FakeHTTPResponse({"models": [{"name": "qwen3.5:0.8b"}]}),
                _FakeHTTPResponse(
                    {
                        "model": "qwen3.5:0.8b",
                        "done": True,
                        "eval_count": 18,
                        "prompt_eval_count": 95,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "sentences": [
                                        {
                                            "text": "t3.micro has number_vcpus 2, instance_memory_gib 1.0, and on_demand_hourly_price 0.0104.",
                                            "evidence_ids": ["local-sql-1"],
                                        }
                                    ]
                                }
                            ),
                        },
                    }
                ),
            ],
        ):
            res_db = process_local_query(
                "What is the hourly price of t3.micro?",
                retriever=self.retriever,
                local_db=self.db,
                llm_provider=prov_qwen,
            )
        self.assertEqual(res_db["route"]["route"], "DATABASE")
        self.assertEqual(res_db["answer_mode"], "local_llm_ollama")
        self.assertIn("0.0104", res_db["answer"])
        self.assertTrue(res_db["ai_provider"]["llm_answer_accepted"])

        with patch(
            "urllib.request.urlopen",
            side_effect=[
                _FakeHTTPResponse({"models": [{"name": "qwen3.5:0.8b"}]}),
                _FakeHTTPResponse(
                    {
                        "model": "qwen3.5:0.8b",
                        "done": True,
                        "eval_count": 28,
                        "prompt_eval_count": 140,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "sentences": [
                                        {
                                            "text": "t3.micro has on_demand_hourly_price 0.0104 and linux_reserved_cost_1_year_hourly 0.0065.",
                                            "evidence_ids": ["local-sql-1"],
                                        },
                                        {
                                            "text": "You can assign a security group to an instance when you launch the instance.",
                                            "evidence_ids": ["local-doc-1"],
                                        },
                                    ]
                                }
                            ),
                        },
                    }
                ),
            ],
        ):
            res_hyb = process_local_query(
                "What is the hourly price of t3.micro and how do security groups work?",
                retriever=self.retriever,
                local_db=self.db,
                llm_provider=prov_qwen,
            )
        self.assertEqual(res_hyb["route"]["route"], "HYBRID")
        self.assertEqual(res_hyb["answer_mode"], "local_llm_ollama")
        self.assertTrue(res_hyb["ai_provider"]["llm_answer_accepted"])
        self.assertIn("0.0104", res_hyb["answer"])
        self.assertIn("[local-sql-1]", res_hyb["answer"])
        self.assertIn("[local-doc-1]", res_hyb["answer"])

    @unittest.skipUnless(
        os.environ.get("NEXAQUERY_RUN_LIVE_OLLAMA_TESTS") == "1",
        "Set NEXAQUERY_RUN_LIVE_OLLAMA_TESTS=1 when local Ollama and qwen3.5:0.8b are installed.",
    )
    def test_07_optional_live_ollama_integration(self) -> None:
        probe = inspect_local_llm_runtime(probe_localhost=True)
        if not probe.get("ollama_api_reachable"):
            self.skipTest("Localhost Ollama API is not reachable.")
        target_model = os.environ.get("NEXAQUERY_LOCAL_LLM_MODEL", "qwen3.5:0.8b")
        prov = OllamaLocalProvider(model_name=target_model, timeout_seconds=45.0)
        ok, reason = prov.is_available()
        if not ok:
            self.skipTest(reason)
        for q, expected_route in (
            ("How do EC2 security groups work?", "DOCUMENT"),
            ("What is the hourly price of t3.micro?", "DATABASE"),
            ("What is the hourly price of t3.micro and how do security groups work?", "HYBRID"),
        ):
            res = process_local_query(
                q,
                retriever=self.retriever,
                local_db=self.db,
                llm_provider=prov,
            )
            self.assertEqual(res["route"]["route"], expected_route)
            self.assertEqual(res["ai_provider"]["provider_invoked"], "ollama")
            self.assertTrue(res["ai_provider"]["inference_executed"])
            self.assertEqual(res["grounding"]["verification"]["verdict"], "SUPPORTED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
