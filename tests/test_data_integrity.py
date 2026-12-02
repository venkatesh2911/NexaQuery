"""
Task 14 Data Integrity, Provenance, Retrieval Quality & Answer Grounding tests.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_RUNTIME_DIR = ROOT_DIR / "code" / "local_runtime"
INVOKE_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "invoke-lambda"
EVAL_DIR = ROOT_DIR / "evaluation"

for p in (str(LOCAL_RUNTIME_DIR), str(INVOKE_LAMBDA_DIR), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset_validator import build_local_source_provenance, compute_file_sha256  # noqa: E402
from document_retriever import DEFAULT_KB_ZIP_PATH  # noqa: E402
from evidence import EvidenceItem, EvidenceType, FreshnessStatus, ValidationStatus  # noqa: E402
from evidence_engine import GroundedClaim, GroundingStatus, build_grounded_answer, fuse_evidence, verify_claim_grounding  # noqa: E402
from local_db import DEFAULT_PRICING_CSV_PATH  # noqa: E402
from local_engine import get_local_source_provenance, process_local_query  # noqa: E402
from run_eval import run_evaluation  # noqa: E402


class TestTask14DataIntegrityAndProvenance(unittest.TestCase):
    """Provenance contract, unverified-data guards, grounding, and retrieval determinism."""

    def test_source_provenance_contract_preserves_unknowns_and_checksums(self):
        prov = build_local_source_provenance(
            csv_path=DEFAULT_PRICING_CSV_PATH,
            zip_path=DEFAULT_KB_ZIP_PATH,
        )
        csv_p = prov["ec2_pricing_csv"]
        zip_p = prov["ec2_dg_zip"]

        self.assertEqual(csv_p.license_terms, "UNKNOWN")
        self.assertEqual(csv_p.retrieval_timestamp, "UNKNOWN")
        self.assertEqual(csv_p.publication_or_effective_date, "UNKNOWN")
        self.assertEqual(csv_p.original_url, "UNKNOWN")
        self.assertEqual(csv_p.freshness_status, "static_snapshot")
        self.assertTrue(csv_p.dataset_version_or_checksum.startswith("sha256:"))
        self.assertEqual(len(csv_p.dataset_version_or_checksum), 7 + 64)
        self.assertEqual(csv_p.schema_status, "VALID")

        self.assertEqual(zip_p.license_terms, "UNKNOWN")
        self.assertEqual(zip_p.retrieval_timestamp, "UNKNOWN")
        self.assertEqual(zip_p.freshness_status, "static_snapshot")
        self.assertTrue(zip_p.dataset_version_or_checksum.startswith("sha256:"))
        self.assertEqual(zip_p.schema_status, "VALID")

    def test_pricing_answer_discloses_static_snapshot_and_blocks_spot(self):
        res = process_local_query("What is the hourly price of t3.micro?")
        self.assertIn("NOT live/current AWS pricing", res["answer"])
        self.assertIn("source_provenance", res)
        self.assertTrue(res["grounding"]["references_verified"])

        spot_res = process_local_query("What is the spot price of t3.micro?")
        self.assertEqual(spot_res["route"]["route"], "UNSUPPORTED")
        self.assertNotIn("$0.0", spot_res["answer"])

    def test_valid_evidence_id_alone_cannot_pass_fabricated_claim_number(self):
        ev = EvidenceItem(
            evidence_id="local-sql-1",
            evidence_type=EvidenceType.DATABASE.value,
            source_name="LOCAL_SQLITE",
            content="instance_name=t3.micro, on_demand_hourly_price=$0.0104",
            freshness_status=FreshnessStatus.UNKNOWN.value,
            validation_status=ValidationStatus.VALID.value,
        )
        fabricated_claim = GroundedClaim(
            claim_id="c1",
            claim_text="t3.micro costs $999.99 per hour.",
            supporting_evidence_ids=["local-sql-1"],
            source_types=[EvidenceType.DATABASE.value],
            references=["LOCAL_SQLITE"],
            grounding_status=GroundingStatus.GROUNDED.value,
            conflict_status="NONE",
            freshness_statuses=[FreshnessStatus.UNKNOWN.value],
        )
        ok, errs = verify_claim_grounding([fabricated_claim], [ev])
        self.assertFalse(ok)
        self.assertTrue(any("$999.99" in e for e in errs))

    def test_retrieval_determinism_and_adversarial_inputs(self):
        from local_engine import get_local_retriever

        ret = get_local_retriever()
        h1 = ret.retrieve("security group rules")
        h2 = ret.retrieve("security group rules")
        self.assertEqual([h.document_id for h in h1], [h.document_id for h in h2])
        self.assertEqual(ret.retrieve("??!!@@##"), [])
        self.assertEqual(ret.retrieve("xyzzy999qwerty888"), [])


class TestTask141GroundingAndProvenanceClosure(unittest.TestCase):
    """Task 14.1: Level 3 context grounding, provenance failure/checksums, and consistency."""

    def _make_claim(self, text: str, eids=None, conflict="NONE"):
        return GroundedClaim(
            claim_id="c-test",
            claim_text=text,
            supporting_evidence_ids=eids if eids is not None else ["ev-sql-1"],
            source_types=[EvidenceType.DATABASE.value],
            references=["LOCAL_SQLITE"],
            grounding_status=GroundingStatus.GROUNDED.value,
            conflict_status=conflict,
            freshness_statuses=[FreshnessStatus.UNKNOWN.value],
        )

    def test_level3_context_mismatches_rejected(self):
        ev = EvidenceItem(
            evidence_id="ev-sql-1",
            evidence_type=EvidenceType.DATABASE.value,
            source_name="LOCAL_SQLITE",
            content="instance_name=t3.micro, instance_memory_gib=1.0, on_demand_hourly_price=$0.0104, region=us-east-1",
            freshness_status=FreshnessStatus.UNKNOWN.value,
            validation_status=ValidationStatus.VALID.value,
            source_type="static_snapshot",
        )

        # 1. Correct number, incorrect time unit (monthly vs hourly)
        ok, errs = verify_claim_grounding([self._make_claim("t3.micro costs $0.0104 monthly.")], [ev])
        self.assertFalse(ok)
        self.assertTrue(any("time-unit" in e for e in errs))

        # 2. Correct number, incorrect memory unit (MB vs GiB)
        ok, errs = verify_claim_grounding([self._make_claim("t3.micro has 1.0 MB memory.")], [ev])
        self.assertFalse(ok)
        self.assertTrue(any("memory/storage unit" in e for e in errs))

        # 3. Correct number, incorrect currency (EUR vs USD)
        ok, errs = verify_claim_grounding([self._make_claim("t3.micro costs EUR 0.0104 hourly.")], [ev])
        self.assertFalse(ok)
        self.assertTrue(any("currency" in e for e in errs))

        # 4. Correct number, incorrect pricing model (spot vs on_demand)
        ok, errs = verify_claim_grounding([self._make_claim("t3.micro spot price is $0.0104 hourly.")], [ev])
        self.assertFalse(ok)
        self.assertTrue(any("pricing-model" in e for e in errs))

        # 5. Correct number, incorrect region (eu-west-1 vs us-east-1)
        ok, errs = verify_claim_grounding([self._make_claim("t3.micro in eu-west-1 costs $0.0104 hourly.")], [ev])
        self.assertFalse(ok)
        self.assertTrue(any("region" in e for e in errs))

        # 6. Historical/static snapshot represented as live/current
        ok, errs = verify_claim_grounding([self._make_claim("Current live pricing for t3.micro is $0.0104 hourly.")], [ev])
        self.assertFalse(ok)
        self.assertTrue(any("live or current" in e for e in errs))

        # 7. Valid evidence_id paired with unrelated EC2 instance entity (m5.large vs t3.micro)
        ok, errs = verify_claim_grounding([self._make_claim("m5.large costs $0.0104 hourly.")], [ev])
        self.assertFalse(ok)
        self.assertTrue(any("entity mismatch" in e for e in errs))

        # 8. Negation polarity cannot be verified without Level 4 NLI
        ok, errs = verify_claim_grounding([self._make_claim("t3.micro does not cost $0.0104 hourly.")], [ev])
        self.assertFalse(ok)
        self.assertTrue(any("NLI entailment" in e for e in errs))

        # 9. Empty SQL result cannot support a numeric claim
        empty_ev = EvidenceItem(
            evidence_id="ev-empty",
            evidence_type=EvidenceType.DATABASE.value,
            source_name="LOCAL_SQLITE",
            content="",
            freshness_status=FreshnessStatus.UNKNOWN.value,
            validation_status=ValidationStatus.VALID.value,
        )
        ok, _ = verify_claim_grounding([self._make_claim("t3.micro costs $0.00.", eids=["ev-empty"])], [empty_ev])
        self.assertFalse(ok)

    def test_conflicting_evidence_remains_visible_in_fusion(self):
        ev1 = EvidenceItem(
            evidence_id="ev-1",
            evidence_type=EvidenceType.DATABASE.value,
            source_name="LOCAL_SQLITE",
            content="t3.micro on-demand hourly price is $0.0104",
            value={"metric": "price", "value": 0.0104, "unit": "USD/hour", "instance_type": "t3.micro"},
            freshness_status=FreshnessStatus.UNKNOWN.value,
            validation_status=ValidationStatus.VALID.value,
        )
        ev2 = EvidenceItem(
            evidence_id="ev-2",
            evidence_type=EvidenceType.DOCUMENT.value,
            source_name="EC2_Docs",
            content="t3.micro on-demand hourly price is $0.0208",
            value={"metric": "price", "value": 0.0208, "unit": "USD/hour", "instance_type": "t3.micro"},
            freshness_status=FreshnessStatus.UNKNOWN.value,
            validation_status=ValidationStatus.VALID.value,
        )
        fusion = fuse_evidence([ev1, ev2])
        self.assertTrue(fusion.conflicts_detected)
        self.assertEqual(fusion.overall_status, "CONFLICTING")
        grounded = build_grounded_answer("t3.micro prices differ", [ev1, ev2], fusion)
        self.assertTrue(any("CONFLICT" in w.upper() for w in grounded.warnings))

    def test_provenance_missing_corrupt_and_checksum_change(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            missing_csv = tmp / "missing.csv"
            corrupt_zip = tmp / "corrupt.zip"
            corrupt_zip.write_bytes(b"corrupt-bytes-1")

            prov1 = build_local_source_provenance(missing_csv, corrupt_zip)
            self.assertEqual(prov1["ec2_pricing_csv"].dataset_version_or_checksum, "UNAVAILABLE")
            self.assertEqual(prov1["ec2_pricing_csv"].schema_status, "INVALID")
            self.assertEqual(prov1["ec2_pricing_csv"].validation_status, "INVALID")

            self.assertTrue(prov1["ec2_dg_zip"].dataset_version_or_checksum.startswith("sha256:"))
            self.assertEqual(prov1["ec2_dg_zip"].schema_status, "INVALID")
            self.assertEqual(prov1["ec2_dg_zip"].validation_status, "INVALID")

            # Mutating file bytes changes SHA-256 checksum
            sha_before = compute_file_sha256(corrupt_zip)
            corrupt_zip.write_bytes(b"corrupt-bytes-2")
            sha_after = compute_file_sha256(corrupt_zip)
            self.assertNotEqual(sha_before, sha_after)

    def test_provenance_consistent_between_app_and_eval_report(self):
        app_prov = get_local_source_provenance()
        eval_report = run_evaluation()
        eval_prov = eval_report["source_provenance"]
        self.assertEqual(
            app_prov["ec2_pricing_csv"]["dataset_version_or_checksum"],
            eval_prov["ec2_pricing_csv"]["dataset_version_or_checksum"],
        )
        self.assertEqual(
            app_prov["ec2_dg_zip"]["dataset_version_or_checksum"],
            eval_prov["ec2_dg_zip"]["dataset_version_or_checksum"],
        )


if __name__ == "__main__":
    unittest.main()
