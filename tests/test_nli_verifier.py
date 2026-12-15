"""
Mission 18 — Independent Local Semantic NLI Verification Tests.

All NLI predictions in this module use clearly labelled offline stub/mock
verifiers so deterministic + NLI multi-layer logic can be verified without
installing torch/transformers/onnxruntime or downloading model weights.
These tests do NOT claim genuine cross-encoder/nli-deberta-v3-small execution.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_RUNTIME_DIR = ROOT_DIR / "code" / "local_runtime"
INVOKE_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "invoke-lambda"
STREAMLIT_DIR = ROOT_DIR / "code" / "streamlit-app"

for p in (str(LOCAL_RUNTIME_DIR), str(INVOKE_LAMBDA_DIR), str(STREAMLIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from answer_generator import (  # noqa: E402
    GenerationResult,
    LocalLLMProvider,
    verify_generated_answer,
)
from document_retriever import LocalDocumentRetriever  # noqa: E402
from evidence import EvidenceItem, EvidenceType, FreshnessStatus, ValidationStatus  # noqa: E402
from evidence_engine import FusionReport, FusionStatus  # noqa: E402
from local_db import LocalEC2Database  # noqa: E402
from local_engine import process_local_query  # noqa: E402
from nli_verifier import (  # noqa: E402
    BaseNLIVerifier,
    LocalNLIVerifier,
    NLIResult,
    inspect_nli_runtime,
    resolve_local_nli_verifier,
)


class _StubNLIVerifier(BaseNLIVerifier):
    """Clearly labelled mock NLI verifier returning configured label/confidence."""

    def __init__(self, label: str = "entailment", confidence: float = 0.92, executed: bool = True, error: str | None = None) -> None:
        self.model_name = "cross-encoder/nli-deberta-v3-small (mocked)"
        self.backend_name = "mock"
        self._label = label
        self._confidence = confidence
        self._executed = executed
        self._error = error
        self.calls: list[tuple[str, str]] = []

    def is_available(self):
        return self._executed, "Mock NLI ready" if self._executed else (self._error or "Unavailable")

    def predict(self, premise: str, hypothesis: str, timeout_seconds=None) -> NLIResult:
        self.calls.append((premise, hypothesis))
        if not self._executed:
            return NLIResult(
                label="unavailable",
                confidence=0.0,
                model_name=self.model_name,
                backend="unavailable",
                executed=False,
                error=self._error or "NLI unavailable",
            )
        scores = {"entailment": 0.05, "contradiction": 0.05, "neutral": 0.05}
        scores[self._label] = self._confidence
        return NLIResult(
            label=self._label,
            scores=scores,
            confidence=self._confidence,
            model_name=self.model_name,
            backend=self.backend_name,
            latency_ms=1.2,
            executed=True,
        )


class _RoutingStubNLIVerifier(BaseNLIVerifier):
    """Routes NLI predictions based on premise/hypothesis text for multi-chunk tests."""

    def __init__(self, fn) -> None:
        self.model_name = "cross-encoder/nli-deberta-v3-small (mocked)"
        self.backend_name = "mock"
        self._fn = fn
        self.calls: list[tuple[str, str]] = []

    def is_available(self):
        return True, "Mock NLI ready"

    def predict(self, premise: str, hypothesis: str, timeout_seconds=None) -> NLIResult:
        self.calls.append((premise, hypothesis))
        lbl, conf = self._fn(premise, hypothesis)
        scores = {"entailment": 0.05, "contradiction": 0.05, "neutral": 0.05}
        scores[lbl] = conf
        return NLIResult(
            label=lbl,
            scores=scores,
            confidence=conf,
            model_name=self.model_name,
            backend=self.backend_name,
            latency_ms=1.0,
            executed=True,
        )


class _StubLLM(LocalLLMProvider):
    def __init__(self, text: str) -> None:
        self.provider_name = "ollama"
        self.model_name = "qwen3.5:0.8b"
        self._text = text

    def is_available(self):
        return True, "Stub LLM ready"

    def generate(self, prompt: str, timeout_seconds=None, response_format=None) -> GenerationResult:
        return GenerationResult(
            success=True,
            text=self._text,
            provider_name=self.provider_name,
            model_name=self.model_name,
        )


def _sample_evidence() -> tuple[list[EvidenceItem], FusionReport]:
    ev = [
        EvidenceItem(
            evidence_id="local-doc-1",
            evidence_type=EvidenceType.DOCUMENT.value,
            source_name="Amazon EC2 security groups",
            source_url="https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-security-groups.html",
            document_id="output/Amazon EC2 security groups.txt",
            content="A security group acts as a virtual firewall for your EC2 instances to control incoming and outgoing traffic.",
            freshness_status=FreshnessStatus.UNKNOWN.value,
            validation_status=ValidationStatus.VALID.value,
        ),
        EvidenceItem(
            evidence_id="local-sql-1",
            evidence_type=EvidenceType.DATABASE.value,
            source_name="LOCAL_SQLITE",
            dataset_id="ec2_pricing_762.csv",
            sql_query_reference="SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE LOWER(instance_name) = 't3.micro' LIMIT 5",
            content="t3.micro: number_vcpus=2, instance_memory_gib=1.0, on_demand_hourly_price=0.0104, linux_reserved_cost_1_year_hourly=0.0061 (region=UNKNOWN)",
            freshness_status=FreshnessStatus.UNKNOWN.value,
            validation_status=ValidationStatus.VALID.value,
        ),
    ]
    fusion = FusionReport(overall_status=FusionStatus.CORROBORATED.value, explanation="Evidence aligned.")
    return ev, fusion


class TestMission18NLIVerifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = LocalDocumentRetriever()
        cls.db = LocalEC2Database()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.db.close()

    def test_01_runtime_inspection_and_default_disabled_behavior(self) -> None:
        with patch.dict(os.environ, {"NEXAQUERY_NLI_ENABLED": "false"}, clear=False):
            rt = inspect_nli_runtime()
            self.assertFalse(rt["enabled"])
            self.assertEqual(rt["model"], "cross-encoder/nli-deberta-v3-small")
            self.assertEqual(rt["license"], "Apache-2.0")
            ver, note = resolve_local_nli_verifier()
            self.assertIsNone(ver)
            self.assertIn("disabled", note.lower())

        # Mocked missing runtime packages returns unavailable safely without crashing
        with patch("importlib.util.find_spec", return_value=None):
            local_nli = LocalNLIVerifier()
            res = local_nli.predict("Security groups act as a firewall.", "Security groups control traffic.")
            self.assertEqual(res.label, "unavailable")
            self.assertFalse(res.executed)

    def test_02_entailment_accepted_and_contradiction_neutral_lowconf_rejected(self) -> None:
        ev, fusion = _sample_evidence()
        valid_ans = (
            "A security group acts as a virtual firewall for your EC2 instances "
            "to control incoming and outgoing traffic [local-doc-1]."
        )

        # 1. Strong entailment + deterministic pass -> accepted + UI count fields present
        nli_ent = _StubNLIVerifier(label="entailment", confidence=0.91)
        ok, _ga, ver, reasons = verify_generated_answer(valid_ans, ev, fusion, nli_verifier=nli_ent)
        self.assertTrue(ok, reasons)
        self.assertTrue(ver["semantic_verification_performed"])
        self.assertEqual(ver["nli"]["status"], "verified")
        self.assertEqual(ver["nli"]["checked_claims"], 1)
        self.assertEqual(ver["nli"]["entailment_count"], 1)
        self.assertEqual(ver["nli"]["contradiction_count"], 0)
        self.assertEqual(ver["nli"]["neutral_count"], 0)
        self.assertEqual(ver["nli"]["unavailable_count"], 0)
        self.assertEqual(len(nli_ent.calls), 1)
        self.assertIn("virtual firewall", nli_ent.calls[0][0])

        # 2. Contradiction -> rejected even though lexical overlap is high
        nli_con = _StubNLIVerifier(label="contradiction", confidence=0.88)
        ok_c, _ga_c, ver_c, reasons_c = verify_generated_answer(valid_ans, ev, fusion, nli_verifier=nli_con)
        self.assertFalse(ok_c)
        self.assertTrue(any("contradiction" in r.lower() for r in reasons_c))

        # 3. Neutral -> rejected
        nli_neu = _StubNLIVerifier(label="neutral", confidence=0.77)
        ok_n, _ga_n, _ver_n, reasons_n = verify_generated_answer(valid_ans, ev, fusion, nli_verifier=nli_neu)
        self.assertFalse(ok_n)
        self.assertTrue(any("neutral" in r.lower() for r in reasons_n))

        # 4. Low-confidence entailment -> rejected
        nli_low = _StubNLIVerifier(label="entailment", confidence=0.42)
        ok_l, _ga_l, _ver_l, reasons_l = verify_generated_answer(valid_ans, ev, fusion, nli_verifier=nli_low)
        self.assertFalse(ok_l)
        self.assertTrue(any("below threshold" in r.lower() for r in reasons_l))

    def test_03_nli_never_overrides_pricing_region_negation_or_citation_checks(self) -> None:
        ev, fusion = _sample_evidence()
        # Even if mock NLI returns 0.99 entailment, deterministic rules MUST reject these:
        nli_permissive = _StubNLIVerifier(label="entailment", confidence=0.99)

        adversarial = [
            # Fabricated EC2 price
            "t3.micro on_demand_hourly_price is $9.99 per hour [local-sql-1].",
            # Wrong AWS Region
            "t3.micro on_demand_hourly_price is 0.0104 in eu-west-1 [local-sql-1].",
            # Wrong/missing citation ID
            "A security group acts as a virtual firewall [missing-id-9].",
            # Unsupported negation
            "Security groups cannot control incoming traffic [local-doc-1].",
        ]
        for bad_ans in adversarial:
            ok, _ga, _ver, reasons = verify_generated_answer(
                bad_ans, ev, fusion, nli_verifier=nli_permissive
            )
            self.assertFalse(ok, f"Expected deterministic rejection for: {bad_ans}")
            self.assertGreater(len(reasons), 0)

    def test_04_multi_chunk_matching_unavailable_fallback_and_routes(self) -> None:
        # Multi-chunk HYBRID verification compares each claim ONLY with its cited evidence chunk
        def _route_nli(premise: str, hypothesis: str):
            if "0.0104" in premise and "0.0104" in hypothesis:
                return "entailment", 0.94
            if "security group" in premise.lower() and "security group" in hypothesis.lower():
                return "entailment", 0.90
            return "neutral", 0.80

        from local_db import DEFAULT_PRICING_CSV_PATH, LocalEC2Database

        # Active us-east-1 snapshot uses 0.0065 for t3.micro 1-yr Reserved
        hybrid_llm = _StubLLM(
            "t3.micro has on_demand_hourly_price 0.0104 and linux_reserved_cost_1_year_hourly 0.0065 [local-sql-1].\n"
            "You can assign a security group to an instance when you launch the instance [local-doc-1]."
        )
        res_hyb = process_local_query(
            "What is the hourly price of t3.micro and how do security groups work?",
            retriever=self.retriever,
            local_db=self.db,
            llm_provider=hybrid_llm,
            nli_verifier=_RoutingStubNLIVerifier(_route_nli),
        )
        self.assertEqual(res_hyb["route"]["route"], "HYBRID")
        self.assertTrue(res_hyb["ai_provider"]["llm_answer_accepted"])
        self.assertTrue(res_hyb["grounding"]["verification"]["semantic_verification_performed"])

        # Preserve explicit bundled snapshot verification (0.0061 for t3.micro 1-yr Reserved)
        bundled_db = LocalEC2Database(csv_path=DEFAULT_PRICING_CSV_PATH)
        try:
            bundled_llm = _StubLLM(
                "t3.micro has on_demand_hourly_price 0.0104 and linux_reserved_cost_1_year_hourly 0.0061 [local-sql-1].\n"
                "You can assign a security group to an instance when you launch the instance [local-doc-1]."
            )
            res_bundled = process_local_query(
                "What is the hourly price of t3.micro and how do security groups work?",
                retriever=self.retriever,
                local_db=bundled_db,
                llm_provider=bundled_llm,
                nli_verifier=_RoutingStubNLIVerifier(_route_nli),
            )
            self.assertTrue(res_bundled["ai_provider"]["llm_answer_accepted"])
        finally:
            bundled_db.close()

        # NLI contradiction triggers extractive fallback on DOCUMENT route
        doc_llm = _StubLLM(
            "A security group acts as a virtual firewall for your EC2 instances "
            "to control incoming and outgoing traffic [local-doc-1]."
        )
        res_doc_rej = process_local_query(
            "How do EC2 security groups work?",
            retriever=self.retriever,
            local_db=self.db,
            llm_provider=doc_llm,
            nli_verifier=_StubNLIVerifier(label="contradiction", confidence=0.93),
        )
        self.assertEqual(res_doc_rej["answer_mode"], "extractive_fallback_verification_rejected")
        self.assertEqual(res_doc_rej["ai_provider"]["final_answer_source"], "extractive_fallback")
        self.assertTrue(res_doc_rej["ai_provider"]["verification_rejected"])

        # NLI unavailable/timeout retains deterministic acceptance & marks semantic_verification_performed=False
        db_llm = _StubLLM(
            "t3.micro has number_vcpus 2, instance_memory_gib 1.0, "
            "and on_demand_hourly_price 0.0104 [local-sql-1]."
        )
        res_unavail = process_local_query(
            "What is the hourly price of t3.micro?",
            retriever=self.retriever,
            local_db=self.db,
            llm_provider=db_llm,
            nli_verifier=_StubNLIVerifier(executed=False, error="NLI verification timed out after 5.0s."),
        )
        self.assertEqual(res_unavail["route"]["route"], "DATABASE")
        self.assertTrue(res_unavail["ai_provider"]["llm_answer_accepted"])
        self.assertFalse(res_unavail["grounding"]["verification"]["semantic_verification_performed"])

    def test_05_lightweight_onnx_cache_missing_and_mocked_ort_tokenizers(self) -> None:
        import json as _json
        import tempfile
        import types

        # 1. Missing ONNX model/tokenizer assets in configured cache dir -> clear unavailable status
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(
                os.environ,
                {
                    "NEXAQUERY_NLI_ENABLED": "true",
                    "NEXAQUERY_NLI_MODEL_PATH": td,
                    "NEXAQUERY_NLI_BACKEND": "onnx",
                },
                clear=False,
            ):
                rt = inspect_nli_runtime()
                self.assertEqual(rt["onnx_model_file"], "onnx/model_quint8_avx2.onnx")
                self.assertEqual(rt["default_cache_dir"], ".models/nli-deberta-v3-small")
                self.assertFalse(rt["local_onnx_assets_ready"])

                v = LocalNLIVerifier(local_model_path=td, backend="onnx")
                res = v.predict("Security groups act as a firewall.", "Security groups control traffic.")
                self.assertEqual(res.label, "unavailable")
                self.assertFalse(res.executed)

        # 2. Mocked onnxruntime + tokenizers against local cache dir verifies 0/1/2 label map & inputs
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td)
            (cache_dir / "onnx").mkdir(parents=True, exist_ok=True)
            (cache_dir / "onnx" / "model_quint8_avx2.onnx").write_bytes(b"fake-onnx")
            (cache_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            (cache_dir / "config.json").write_text(
                _json.dumps({"id2label": {"0": "contradiction", "1": "entailment", "2": "neutral"}}),
                encoding="utf-8",
            )

            class _FakeEnc:
                ids = [1, 10, 20, 2]
                attention_mask = [1, 1, 1, 1]
                type_ids = [0, 0, 1, 1]

            class _FakeTok:
                @classmethod
                def from_file(cls, path: str):
                    return cls()

                def enable_truncation(self, max_length: int) -> None:
                    self.max_len = max_length

                def encode(self, p: str, h: str):
                    return _FakeEnc()

            class _FakeInput:
                def __init__(self, name: str) -> None:
                    self.name = name

            class _FakeSession:
                def __init__(self, path: str, providers=None) -> None:
                    self.path = path
                    self.providers = providers

                def get_inputs(self):
                    return [_FakeInput("input_ids"), _FakeInput("attention_mask"), _FakeInput("token_type_ids")]

                def run(self, out, feed):
                    import numpy as np
                    assert set(feed.keys()) == {"input_ids", "attention_mask", "token_type_ids"}
                    # Index 1 = entailment highest logit
                    return [np.asarray([[-2.0, 4.5, -1.5]], dtype=np.float32)]

            fake_ort = types.ModuleType("onnxruntime")
            fake_ort.InferenceSession = _FakeSession  # type: ignore[attr-defined]
            fake_tok = types.ModuleType("tokenizers")
            fake_tok.Tokenizer = _FakeTok  # type: ignore[attr-defined]

            with patch.dict(sys.modules, {"onnxruntime": fake_ort, "tokenizers": fake_tok}):
                with patch("importlib.util.find_spec", side_effect=lambda n: object() if n in ("onnxruntime", "tokenizers") else None):
                    v = LocalNLIVerifier(local_model_path=str(cache_dir), backend="onnx")
                    res = v.predict("Security groups act as a firewall.", "Security groups control traffic.")
                    self.assertTrue(res.executed)
                    self.assertEqual(res.backend, "onnxruntime")
                    self.assertEqual(res.label, "entailment")
                    self.assertGreater(res.confidence, 0.95)

    @unittest.skipUnless(
        os.environ.get("NEXAQUERY_RUN_LIVE_NLI_TESTS") == "1",
        "Set NEXAQUERY_RUN_LIVE_NLI_TESTS=1 to run genuine Qwen3.5 0.8B + ONNX NLI end-to-end integration.",
    )
    def test_06_optional_live_qwen_plus_onnx_nli_e2e(self) -> None:
        from answer_generator import OllamaLocalProvider, inspect_local_llm_runtime

        llm_rt = inspect_local_llm_runtime(probe_localhost=True)
        nli = LocalNLIVerifier()
        nli_ok, nli_msg = nli.is_available()
        if not llm_rt.get("ollama_api_reachable"):
            self.skipTest("Ollama localhost API is not reachable.")
        if not nli_ok:
            self.skipTest(nli_msg)

        llm = OllamaLocalProvider(model_name="qwen3.5:0.8b", timeout_seconds=45.0)
        for q, expected_route in (
            ("How do EC2 security groups work?", "DOCUMENT"),
            ("What is the hourly price of t3.micro?", "DATABASE"),
            ("What is the hourly price of t3.micro and how do security groups work?", "HYBRID"),
        ):
            res = process_local_query(
                q,
                retriever=self.retriever,
                local_db=self.db,
                llm_provider=llm,
                nli_verifier=nli,
            )
            self.assertEqual(res["route"]["route"], expected_route)
            self.assertTrue(res["ai_provider"]["inference_executed"])
            self.assertEqual(res["grounding"]["verification"]["verdict"], "SUPPORTED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
