import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code" / "local_runtime"))
sys.path.insert(0, str(ROOT / "scripts"))

from auth import AuthConfigError, get_session_secret_from_env  # noqa: E402
from backup_restore_staging import (  # noqa: E402
    create_backup,
    restore_backup,
    verify_backup,
)
from refresh_ec2_pricing import (  # noqa: E402
    PricingRefreshLockError,
    RefreshValidationError,
    _acquire_refresh_lock,
    activate_staged_pricing,
    stage_refreshed_pricing,
)


class TestPhaseS3SecretsAndBackupRestore(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_secret = os.environ.pop("NEXAQUERY_SESSION_SECRET", None)
        self._orig_secret_file = os.environ.pop("NEXAQUERY_SESSION_SECRET_FILE", None)

    def tearDown(self) -> None:
        os.environ.pop("NEXAQUERY_SESSION_SECRET", None)
        os.environ.pop("NEXAQUERY_SESSION_SECRET_FILE", None)
        if self._orig_secret is not None:
            os.environ["NEXAQUERY_SESSION_SECRET"] = self._orig_secret
        if self._orig_secret_file is not None:
            os.environ["NEXAQUERY_SESSION_SECRET_FILE"] = self._orig_secret_file

    def test_session_secret_file_loading_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            sec_file = td_path / "session_secret.secret"
            strong = secrets.token_urlsafe(48)
            sec_file.write_text(strong, encoding="utf-8")
            os.environ["NEXAQUERY_SESSION_SECRET_FILE"] = str(sec_file)
            loaded = get_session_secret_from_env()
            self.assertEqual(loaded, strong.encode("utf-8"))

            missing = td_path / "missing.secret"
            os.environ["NEXAQUERY_SESSION_SECRET_FILE"] = str(missing)
            with self.assertRaises(AuthConfigError) as ctx:
                get_session_secret_from_env()
            self.assertNotIn(str(missing), str(ctx.exception))

            weak_file = td_path / "weak.secret"
            weak_val = "changeme-weak-secret-placeholder-123456"
            weak_file.write_text(weak_val, encoding="utf-8")
            os.environ["NEXAQUERY_SESSION_SECRET_FILE"] = str(weak_file)
            with self.assertRaises(AuthConfigError) as ctx2:
                get_session_secret_from_env()
            self.assertNotIn(weak_val, str(ctx2.exception))

            os.environ["NEXAQUERY_SESSION_SECRET_FILE"] = str(td_path)
            with self.assertRaises(AuthConfigError):
                get_session_secret_from_env()

    def test_backup_excludes_secrets_validates_hashes_and_isolated_restore(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / "src"
            bkp_root = td_path / "backups"
            restore_dst = td_path / "restored"

            (src / "code" / "local_runtime").mkdir(parents=True)
            (src / "code" / "streamlit-app").mkdir(parents=True)
            (src / "assets" / "data_query_data_source" / "ec2_pricing").mkdir(parents=True)

            (src / "code" / "local_runtime" / ".auth_users.json").write_text(
                '[{"username":"adm","password_hash":"scrypt$x$y","role":"admin","active":true}]',
                encoding="utf-8",
            )
            (src / "code" / "local_runtime" / "audit_log.jsonl").write_text(
                '{"event":"ok"}\n', encoding="utf-8"
            )
            (src / "code" / "streamlit-app" / "feedback_log.jsonl").write_text(
                '{"id":"fb-1"}\n', encoding="utf-8"
            )
            (src / "assets" / "data_query_data_source" / "ec2_pricing" / "active_manifest.json").write_text(
                '{"record_count":1288}\n', encoding="utf-8"
            )

            # Secret files that must NEVER be backed up
            (src / "code" / "local_runtime" / ".session_secret").write_text("TOP_SECRET", encoding="utf-8")
            (src / ".env").write_text("API_KEY=123", encoding="utf-8")
            (src / "code" / "local_runtime" / "audit_log.jsonl.lock").write_text("1", encoding="utf-8")

            bkp_dir = create_backup(src, bkp_root, label="unit")
            ok, msg = verify_backup(bkp_dir)
            self.assertTrue(ok, msg)

            manifest = json.loads((bkp_dir / "backup_manifest.json").read_text(encoding="utf-8"))
            rels = {f["relative_path"] for f in manifest["files"]}
            self.assertIn("code/local_runtime/.auth_users.json", rels)
            self.assertIn("code/local_runtime/audit_log.jsonl", rels)
            self.assertNotIn("code/local_runtime/.session_secret", rels)
            self.assertNotIn(".env", rels)
            self.assertFalse((bkp_dir / "files" / "code" / "local_runtime" / ".session_secret").exists())

            # Refuses destructive overwrite of source_root by default
            with self.assertRaises(RuntimeError):
                restore_backup(bkp_dir, src, live_root=src)

            # Isolated restore succeeds
            res = restore_backup(bkp_dir, restore_dst, live_root=src)
            self.assertEqual(res["restored_count"], 4)
            self.assertTrue((restore_dst / "code" / "local_runtime" / "audit_log.jsonl").is_file())

            # Tampered backup must fail verification and NOT overwrite existing restore_dst
            sentinel = restore_dst / "code" / "local_runtime" / "audit_log.jsonl"
            original_content = sentinel.read_text(encoding="utf-8")
            tampered_bkp_file = bkp_dir / "files" / "code" / "local_runtime" / "audit_log.jsonl"
            tampered_bkp_file.write_text('{"event":"tampered"}\n', encoding="utf-8")

            ok2, _ = verify_backup(bkp_dir)
            self.assertFalse(ok2)
            with self.assertRaises(RuntimeError):
                restore_backup(bkp_dir, restore_dst, live_root=src)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), original_content)


class TestPhaseS3ScheduledPricingSafety(unittest.TestCase):
    def _sample_offer_payload(self, price: str = "0.0104") -> dict:
        return {
            "publicationDate": "2026-12-14T21:59:58Z",
            "version": "20261214215958",
            "disclaimer": "Informational only",
            "products": {
                "SKU_T3_MICRO": {
                    "sku": "SKU_T3_MICRO",
                    "productFamily": "Compute Instance",
                    "attributes": {
                        "servicecode": "AmazonEC2",
                        "regionCode": "us-east-1",
                        "location": "US East (N. Virginia)",
                        "instanceType": "t3.micro",
                        "operatingSystem": "Linux",
                        "tenancy": "Shared",
                        "preInstalledSw": "NA",
                        "capacitystatus": "Used",
                        "usagetype": "BoxUsage:t3.micro",
                        "memory": "1 GiB",
                        "vcpu": "2",
                        "storage": "EBS only",
                        "networkPerformance": "Up to 5 Gigabit",
                    },
                }
            },
            "terms": {
                "OnDemand": {
                    "SKU_T3_MICRO": {
                        "SKU_T3_MICRO.JRTCKXETXF": {
                            "priceDimensions": {
                                "SKU_T3_MICRO.JRTCKXETXF.6YS6EN2CT7": {
                                    "unit": "Hrs",
                                    "pricePerUnit": {"USD": price},
                                }
                            }
                        }
                    }
                },
                "Reserved": {},
            },
        }

    def test_concurrent_refresh_blocked_by_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            staging_dir = Path(td) / "staging"
            lock_path = staging_dir / ".refresh.lock"
            with _acquire_refresh_lock(lock_path):
                with self.assertRaises(PricingRefreshLockError):
                    stage_refreshed_pricing(
                        staging_dir=staging_dir,
                        fetch_fn=lambda _u, _t: self._sample_offer_payload(),
                        is_mock_source=True,
                    )
                with self.assertRaises(PricingRefreshLockError):
                    activate_staged_pricing(staging_dir=staging_dir)

    def test_fetch_failure_and_success_never_auto_activate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            staging_dir = td_path / "staging"
            active_csv = td_path / "ec2_pricing_refreshed.csv"
            active_man = td_path / "active_manifest.json"
            backup_dir = td_path / "backups"

            active_csv.write_text("original-active-csv\n", encoding="utf-8")
            active_man.write_text('{"marker":"original"}\n', encoding="utf-8")

            # 1. Fetch failure must not corrupt active pricing
            def failing_fetch(_u: str, _t: float) -> dict:
                raise TimeoutError("Simulated network timeout")

            with self.assertRaises(TimeoutError):
                stage_refreshed_pricing(staging_dir=staging_dir, fetch_fn=failing_fetch)
            self.assertEqual(active_csv.read_text(encoding="utf-8"), "original-active-csv\n")
            self.assertEqual(active_man.read_text(encoding="utf-8"), '{"marker":"original"}\n')

            # 2. Successful fetch-to-staging must NOT activate pricing
            staged = stage_refreshed_pricing(
                staging_dir=staging_dir,
                fetch_fn=lambda _u, _t: self._sample_offer_payload("0.0104"),
                is_mock_source=True,
            )
            self.assertTrue(Path(staged["staged_csv"]).is_file())
            self.assertEqual(active_csv.read_text(encoding="utf-8"), "original-active-csv\n")
            self.assertEqual(active_man.read_text(encoding="utf-8"), '{"marker":"original"}\n')

            # 3. Activation remains a separate explicit operation
            act = activate_staged_pricing(
                staging_dir=staging_dir,
                active_csv_path=active_csv,
                active_manifest_path=active_man,
                backup_dir=backup_dir,
                expected_region="us-east-1",
            )
            self.assertIn("0.0104", active_csv.read_text(encoding="utf-8"))
            self.assertEqual(act["manifest"]["region"], "us-east-1")

    def test_missing_or_invalid_staged_dataset_rejected_and_scheduler_never_activates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            staging_dir = td_path / "staging"
            active_csv = td_path / "ec2_pricing_refreshed.csv"
            active_man = td_path / "active_manifest.json"
            backup_dir = td_path / "backups"

            active_csv.write_text("keep-me\n", encoding="utf-8")
            active_man.write_text('{"keep":true}\n', encoding="utf-8")

            # Missing staged dataset
            with self.assertRaises(RefreshValidationError):
                activate_staged_pricing(
                    staging_dir=staging_dir,
                    active_csv_path=active_csv,
                    active_manifest_path=active_man,
                    backup_dir=backup_dir,
                )
            self.assertEqual(active_csv.read_text(encoding="utf-8"), "keep-me\n")

            # Invalid staged dataset (checksum mismatch)
            staging_dir.mkdir(parents=True, exist_ok=True)
            (staging_dir / "ec2_pricing_staged.csv").write_text("bad,csv\n", encoding="utf-8")
            (staging_dir / "refresh_manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": "1.0.0",
                        "source_publisher": "Amazon Web Services",
                        "region": "us-east-1",
                        "checksum": "sha256:" + ("0" * 64),
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RefreshValidationError):
                activate_staged_pricing(
                    staging_dir=staging_dir,
                    active_csv_path=active_csv,
                    active_manifest_path=active_man,
                    backup_dir=backup_dir,
                )
            self.assertEqual(active_csv.read_text(encoding="utf-8"), "keep-me\n")

        # Verify scheduler script never supplies --activate and disables registered tasks
        ps_text = (ROOT / "deploy" / "staging" / "schedule_pricing_refresh.ps1").read_text(
            encoding="utf-8"
        )
        self.assertIn("--fetch", ps_text)
        self.assertIn("Disable-ScheduledTask", ps_text)
        for line in ps_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            self.assertNotIn("--activate", stripped)


if __name__ == "__main__":
    unittest.main()
