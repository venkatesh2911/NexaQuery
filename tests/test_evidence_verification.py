"""
Task 17 — Evidence-Grounded Answer Verification & Document Retrieval Improvement tests.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
INVOKE_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "invoke-lambda"
LOCAL_RUNTIME_DIR = ROOT_DIR / "code" / "local_runtime"

for p in (str(INVOKE_LAMBDA_DIR), str(LOCAL_RUNTIME_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from document_retriever import LocalDocumentRetriever, _normalize_token  # noqa: E402
from evidence import EvidenceItem, EvidenceType, FreshnessStatus, ValidationStatus  # noqa: E402
from evidence_engine import (  # noqa: E402
    ComparableObservation,
    FusionStatus,
    GroundedClaim,
    GroundingStatus,
    VerificationVerdict,
    fuse_evidence,
    verify_answer_claims,
)
from local_engine import process_local_query  # noqa: E402


class TestTask17RetrievalAndVerification(unittest.TestCase):
    """Verify LR05 retrieval fix and structured deterministic answer verification."""

    def test_plural_normalization_and_lr05_retrieval(self):
        self.assertEqual(_normalize_token("pairs"), "pair")
        self.assertEqual(_normalize_token("policies"), "policy")
        self.assertEqual(_normalize_token("access"), "access")

        retriever = LocalDocumentRetriever()
        hits = retriever.retrieve("key pair SSH login", top_k=3)
        urls = [h.url for h in hits]
        self.assertIn(
            "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/create-key-pairs.html",
            urls,
        )

    def test_answer_verification_distinguishes_all_verdicts(self):
        sql_item = EvidenceItem(
            evidence_id="ev-1",
            evidence_type=EvidenceType.DATABASE.value,
            source_name="LOCAL_SQLITE",
            content="t3.micro in us-east-1 costs $0.0104 USD hourly with 2 vCPUs and 1 GiB memory.",
            retrieved_at="2025-01-15T00:00:00Z",
            freshness_status=FreshnessStatus.HISTORICAL.value,
            validation_status=ValidationStatus.VALID.value,
            source_type="static_snapshot",
        )
        doc_item = EvidenceItem(
            evidence_id="ev-2",
            evidence_type=EvidenceType.DOCUMENT.value,
            source_name="Security groups",
            content="Security groups act as a virtual firewall for EC2 instances.",
            retrieved_at="2025-01-15T00:00:00Z",
            freshness_status=FreshnessStatus.STALE.value,
            validation_status=ValidationStatus.VALID.value,
            source_type="static_snapshot",
        )

        def _mk(cid: str, txt: str, eids: list[str], conflict: str = FusionStatus.SINGLE_SOURCE.value):
            return GroundedClaim(
                claim_id=cid,
                claim_text=txt,
                supporting_evidence_ids=eids,
                source_types=[],
                references=[],
                grounding_status=GroundingStatus.GROUNDED.value,
                conflict_status=conflict,
                freshness_statuses=[FreshnessStatus.HISTORICAL.value],
            )

        # 1. SUPPORTED
        r_ok = verify_answer_claims(
            [_mk("c1", "t3.micro in us-east-1 costs $0.0104 USD hourly with 2 vCPUs.", ["ev-1"])],
            [sql_item],
        )
        self.assertEqual(r_ok["verdict"], VerificationVerdict.SUPPORTED.value)
        self.assertFalse(r_ok["semantic_verification_performed"])

        # 2. UNSUPPORTED (valid citation ID, unrelated factual assertion)
        r_unsup = verify_answer_claims(
            [_mk("c1", "EC2 instances automatically replicate EBS snapshots globally.", ["ev-2"])],
            [doc_item],
        )
        self.assertEqual(r_unsup["verdict"], VerificationVerdict.UNSUPPORTED.value)

        # 3. CONTRADICTORY (integer vCPU mismatch, currency/unit mismatch, region mismatch, temporal mismatch)
        for bad_txt in (
            "t3.micro has 16 vCPUs and costs $0.0104 USD hourly.",
            "t3.micro costs 0.0104 EUR monthly.",
            "m5.large in eu-west-1 costs $0.0104 USD hourly.",
            "Current live pricing in 2026 for t3.micro is $0.0104 USD hourly.",
        ):
            r_c = verify_answer_claims([_mk("c1", bad_txt, ["ev-1"])], [sql_item])
            self.assertEqual(r_c["verdict"], VerificationVerdict.CONTRADICTORY.value, msg=bad_txt)
            self.assertTrue(r_c["contradiction_detected"])

        # 4. PARTIALLY_SUPPORTED
        r_part = verify_answer_claims(
            [
                _mk("c1", "t3.micro costs $0.0104 USD hourly.", ["ev-1"]),
                _mk("c2", "EC2 instances automatically replicate EBS snapshots globally.", ["ev-2"]),
            ],
            [sql_item, doc_item],
        )
        self.assertEqual(r_part["verdict"], VerificationVerdict.PARTIALLY_SUPPORTED.value)

        # 5. INVALID_CITATIONS & INSUFFICIENT_EVIDENCE
        r_inv = verify_answer_claims([_mk("c1", "t3.micro costs $0.0104 USD hourly.", ["bad-id"])], [sql_item])
        self.assertEqual(r_inv["verdict"], VerificationVerdict.INVALID_CITATIONS.value)
        self.assertFalse(r_inv["citation_valid"])

        r_ins = verify_answer_claims([_mk("c1", "t3.micro costs $0.0104 USD hourly.", [])], [])
        self.assertEqual(r_ins["verdict"], VerificationVerdict.INSUFFICIENT_EVIDENCE.value)

        # 6. Conflicting sources via fuse_evidence
        sql_item_2 = EvidenceItem(
            evidence_id="ev-3",
            evidence_type=EvidenceType.DOCUMENT.value,
            source_name="Other",
            content="t3.micro costs $0.0208 USD hourly.",
            retrieved_at="2025-01-15T00:00:00Z",
            freshness_status=FreshnessStatus.HISTORICAL.value,
            validation_status=ValidationStatus.VALID.value,
            source_type="static_snapshot",
        )
        fus = fuse_evidence(
            [sql_item, sql_item_2],
            [
                ComparableObservation(evidence_id="ev-1", metric="hourly_price", value=0.0104, unit="USD/hour", instance_type="t3.micro"),
                ComparableObservation(evidence_id="ev-3", metric="hourly_price", value=0.0208, unit="USD/hour", instance_type="t3.micro"),
            ],
        )
        r_con = verify_answer_claims(
            [_mk("c1", "t3.micro costs $0.0104 USD hourly.", ["ev-1"], FusionStatus.CONFLICTING.value)],
            [sql_item, sql_item_2],
            fusion_report=fus,
        )
        self.assertEqual(r_con["verdict"], VerificationVerdict.CONTRADICTORY.value)

    def test_local_engine_includes_structured_verification(self):
        res = process_local_query("What is the hourly price of t3.micro?")
        ver = res["grounding"]["verification"]
        self.assertEqual(ver["verdict"], VerificationVerdict.SUPPORTED.value)
        self.assertTrue(ver["citation_valid"])
        self.assertFalse(ver["semantic_verification_performed"])


if __name__ == "__main__":
    unittest.main()
