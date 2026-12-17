"""
ACE Mission 13 — Offline Unit Tests for Trusted EC2 Pricing Refresh Pipeline.

All AWS Price List Bulk API responses in this test module are clearly labelled
synthetic/mocked JSON payloads inside temporary directories. No real AWS APIs,
credentials, network fetches, or modifications to assets/ec2_pricing_762.csv occur.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
LOCAL_RUNTIME_DIR = ROOT_DIR / "code" / "local_runtime"
INVOKE_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "invoke-lambda"

for p in (str(SCRIPTS_DIR), str(LOCAL_RUNTIME_DIR), str(INVOKE_LAMBDA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import refresh_ec2_pricing as rp  # noqa: E402
from local_db import LocalEC2Database, resolve_active_pricing_source  # noqa: E402
from local_engine import get_local_data_status, process_local_query  # noqa: E402


def _mock_aws_offer_payload(
    *,
    od_price: str = "0.0104",
    res_price: str = "0.0061",
    pub_date: str = "2026-12-01T00:00:00Z",
    region_code: str = "us-east-1",
    location: str = "US East (N. Virginia)",
) -> dict:
    return {
        "publicationDate": pub_date,
        "version": "20261201000000",
        "products": {
            "SKU_T3_MICRO": {
                "productFamily": "Compute Instance",
                "sku": "SKU_T3_MICRO",
                "attributes": {
                    "instanceType": "t3.micro",
                    "operatingSystem": "Linux",
                    "tenancy": "Shared",
                    "preInstalledSw": "NA",
                    "capacitystatus": "Used",
                    "licenseModel": "No License required",
                    "operation": "RunInstances",
                    "usagetype": "BoxUsage:t3.micro",
                    "regionCode": region_code,
                    "location": location,
                    "memory": "1 GiB",
                    "vcpu": "2",
                    "storage": "EBS only",
                    "networkPerformance": "Up to 5 Gigabit",
                },
            },
            "SKU_M5_LARGE": {
                "productFamily": "Compute Instance",
                "sku": "SKU_M5_LARGE",
                "attributes": {
                    "instanceType": "m5.large",
                    "operatingSystem": "Linux",
                    "tenancy": "Shared",
                    "preInstalledSw": "NA",
                    "capacitystatus": "Used",
                    "licenseModel": "No License required",
                    "operation": "RunInstances",
                    "usagetype": "BoxUsage:m5.large",
                    "regionCode": region_code,
                    "location": location,
                    "memory": "8 GiB",
                    "vcpu": "2",
                    "storage": "EBS only",
                    "networkPerformance": "Up to 10 Gigabit",
                },
            },
        },
        "terms": {
            "OnDemand": {
                "SKU_T3_MICRO": {
                    "SKU_T3_MICRO.JRTCKXETXF": {
                        "priceDimensions": {
                            "D1": {"unit": "Hrs", "pricePerUnit": {"USD": od_price}}
                        }
                    }
                },
                "SKU_M5_LARGE": {
                    "SKU_M5_LARGE.JRTCKXETXF": {
                        "priceDimensions": {
                            "D1": {"unit": "Hrs", "pricePerUnit": {"USD": "0.096"}}
                        }
                    }
                },
            },
            "Reserved": {
                "SKU_T3_MICRO": {
                    "SKU_T3_MICRO.RES1": {
                        "termAttributes": {
                            "LeaseContractLength": "1yr",
                            "OfferingClass": "standard",
                            "PurchaseOption": "No Upfront",
                        },
                        "priceDimensions": {
                            "R1": {"unit": "Hrs", "pricePerUnit": {"USD": res_price}}
                        },
                    }
                },
                "SKU_M5_LARGE": {
                    "SKU_M5_LARGE.RES1": {
                        "termAttributes": {
                            "LeaseContractLength": "1yr",
                            "OfferingClass": "standard",
                            "PurchaseOption": "No Upfront",
                        },
                        "priceDimensions": {
                            "R1": {"unit": "Hrs", "pricePerUnit": {"USD": "0.06"}}
                        },
                    }
                },
            },
        },
    }


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestMission13PricingRefreshPipeline(unittest.TestCase):
    """Verify safe offline/staged AWS Bulk API EC2 pricing refresh and DB integration."""

    def test_01_default_dry_run_makes_zero_network_calls_and_url_allowlist(self) -> None:
        with patch("socket.socket.connect", side_effect=AssertionError("Dry-run must not open sockets")):
            rc = rp.main([])
            self.assertEqual(rc, 0)
            status = rp.dry_run_status(region="us-east-1")
            self.assertEqual(status["mode"], "dry_run_offline")
            self.assertFalse(status["network_calls_executed"])
            self.assertIn("pricing.us-east-1.amazonaws.com", status["official_public_offer_url"])

        # Non-AWS or plain HTTP pricing URLs are rejected fail-closed
        for bad_url in (
            "http://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json",
            "https://evil.example.com/ec2.json",
            "https://user:pass@pricing.us-east-1.amazonaws.com/x.json",
        ):
            with self.assertRaises(rp.RefreshValidationError):
                rp.validate_official_aws_pricing_url(bad_url)

    def test_02_successful_staged_refresh_backup_checksum_and_db_integration(self) -> None:
        bundled_sha_before = _file_sha(rp.BUNDLED_CSV_PATH)
        payload = _mock_aws_offer_payload(od_price="0.0104", res_price="0.0061")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            staging_dir = tmp / "staging"
            backup_dir = tmp / "backups"
            active_csv = tmp / "ec2_pricing_refreshed.csv"
            active_manifest = tmp / "active_manifest.json"

            staged = rp.stage_refreshed_pricing(
                region="us-east-1",
                staging_dir=staging_dir,
                fetch_fn=lambda url, timeout: payload,
                is_mock_source=True,
            )
            man = staged["manifest"]
            self.assertEqual(man["record_count"], 2)
            self.assertEqual(man["validation_status"], "VALID_WITH_WARNINGS")
            self.assertFalse(man["spot_pricing_available"])
            self.assertTrue(man["is_mock_source"])
            self.assertEqual(man["publication_or_effective_date"], "2026-12-01T00:00:00Z")
            self.assertEqual(man["checksum"], rp.compute_sha256_file(Path(staged["staged_csv"])))

            # Verify staged CSV left Spot values empty (""), NEVER "0.0"
            with Path(staged["staged_csv"]).open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertTrue(all(r["Linux_Spot_Minimum_Cost_Hourly"] == "" for r in rows))

            # Activate staged dataset into active_csv + active_manifest
            act1 = rp.activate_staged_pricing(
                staging_dir=staging_dir,
                active_csv_path=active_csv,
                active_manifest_path=active_manifest,
                backup_dir=backup_dir,
            )
            self.assertIsNone(act1["backup_created"])
            self.assertTrue(active_csv.is_file() and active_manifest.is_file())

            # Second activation creates backup in backup_dir
            act2 = rp.activate_staged_pricing(
                staging_dir=staging_dir,
                active_csv_path=active_csv,
                active_manifest_path=active_manifest,
                backup_dir=backup_dir,
            )
            self.assertIsNotNone(act2["backup_created"])
            self.assertTrue(Path(act2["backup_created"]).is_file())

            # LocalEC2Database loads refreshed CSV, rejects Spot SQL, runs read-only queries
            resolved, resolved_man, fb_note = resolve_active_pricing_source(
                active_csv_path=active_csv,
                active_manifest_path=active_manifest,
            )
            self.assertEqual(resolved, active_csv)
            self.assertIsNotNone(resolved_man)
            self.assertIsNone(fb_note)

            db = LocalEC2Database(csv_path=active_csv)
            try:
                self.assertEqual(db.row_count, 2)
                self.assertEqual(db.unpopulated_spot_rows, 2)
                self.assertEqual(db.zero_spot_rows, 0)
                ok_res = db.execute_sql(
                    "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 1"
                )
                self.assertEqual(ok_res.execution_status, "success")
                self.assertEqual(ok_res.rows[0]["on_demand_hourly_price"], 0.0104)

                # Spot column still excluded & blocked by AthenaGuard
                blocked_spot = db.execute_sql(
                    "SELECT instance_name, linux_spot_minimum_cost_hourly FROM ec2_pricing LIMIT 1"
                )
                self.assertEqual(blocked_spot.execution_status, "blocked")

                # Full query flow still works on refreshed database
                q_res = process_local_query("What is the hourly price of t3.micro?", local_db=db)
                self.assertEqual(q_res["route"]["route"], "DATABASE")
                self.assertEqual(q_res["grounding"]["verification"]["verdict"], "SUPPORTED")

                # Data status accurately surfaces active manifest refresh date & Spot exclusion
                ds = get_local_data_status(
                    local_db=db,
                    active_csv_path=active_csv,
                    active_manifest_path=active_manifest,
                )
                self.assertEqual(ds["last_successful_refresh_date"], act2["manifest"]["last_successful_refresh_date"])
                self.assertIn("linux_spot_minimum_cost_hourly", ds["datasets"]["ec2_pricing_csv"]["quality"]["excluded_columns"])
            finally:
                db.close()

            # Checksum tampering falls back cleanly to bundled snapshot
            active_csv.write_text(active_csv.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            fb_path, fb_man, fb_err = resolve_active_pricing_source(
                active_csv_path=active_csv,
                active_manifest_path=active_manifest,
            )
            self.assertEqual(fb_path, rp.BUNDLED_CSV_PATH)
            self.assertIsNone(fb_man)
            self.assertIn("checksum", (fb_err or "").lower())

        # Original bundled dataset was never modified
        self.assertEqual(_file_sha(rp.BUNDLED_CSV_PATH), bundled_sha_before)

    def test_03_rejects_missing_duplicate_invalid_prices_zero_spot_and_bad_schema(self) -> None:
        # 1. Missing On-Demand price in offer payload stays empty ("") and fails validation (never 0.0)
        missing_od_payload = _mock_aws_offer_payload()
        del missing_od_payload["terms"]["OnDemand"]["SKU_T3_MICRO"]
        parsed_rows, _ = rp.parse_aws_ec2_offer_json(missing_od_payload)
        t3_row = next(r for r in parsed_rows if r["Instance_Name"] == "t3.micro")
        self.assertEqual(t3_row["On_Demand_hourly_price"], "")
        val_missing = rp.validate_refreshed_pricing_records(parsed_rows)
        self.assertFalse(val_missing.is_valid)
        self.assertEqual(val_missing.missing_on_demand_count, 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(rp.RefreshValidationError):
                rp.stage_refreshed_pricing(
                    staging_dir=Path(tmpdir) / "st",
                    fetch_fn=lambda url, timeout: missing_od_payload,
                    is_mock_source=True,
                )

        # 2. Duplicate records rejected
        base_row = {
            "Instance_Name_Alias": "T3 micro",
            "Instance_Name": "t3.micro",
            "Instance_Memory_GiB": "1",
            "Number_vCPUs": "2",
            "Instance_Storage_Type_and_Capacity": "EBS only",
            "Network_Performance": "Up to 5 Gigabit",
            "On_Demand_hourly_price": "0.0104",
            "Linux_Reserved_Cost_1_Year_Hourly": "0.0061",
            "Linux_Spot_Minimum_Cost_Hourly": "",
        }
        dup_val = rp.validate_refreshed_pricing_records([base_row, dict(base_row)])
        self.assertFalse(dup_val.is_valid)
        self.assertEqual(dup_val.duplicate_count, 1)

        # 3. Invalid prices (negative, non-numeric, zero Spot) rejected
        for field_name, bad_val in (
            ("On_Demand_hourly_price", "-0.5"),
            ("On_Demand_hourly_price", "not-a-price"),
            ("On_Demand_hourly_price", "0"),
            ("Linux_Reserved_Cost_1_Year_Hourly", "NaN"),
            ("Linux_Spot_Minimum_Cost_Hourly", "0.0"),
        ):
            bad_row = {**base_row, field_name: bad_val}
            res = rp.validate_refreshed_pricing_records([bad_row])
            self.assertFalse(res.is_valid, msg=f"Expected rejection for {field_name}={bad_val}")

        # 4. Invalid CSV column schema & invalid offer JSON schema rejected
        bad_schema = rp.validate_refreshed_pricing_records([base_row], columns=("Wrong_Col",))
        self.assertFalse(bad_schema.is_valid)
        with self.assertRaises(rp.RefreshValidationError):
            rp.parse_aws_ec2_offer_json({"unexpected": 123})

    def test_04_api_timeout_and_unavailable_do_not_corrupt_staging_or_active_data(self) -> None:
        from collections import namedtuple
        bundled_sha_before = _file_sha(rp.BUNDLED_CSV_PATH)
        fake_usage = namedtuple("usage", "total used free")(100_000_000_000, 90_000_000_000, 10_000_000_000)
        with tempfile.TemporaryDirectory() as tmpdir:
            staging_dir = Path(tmpdir) / "staging"
            with patch("shutil.disk_usage", return_value=fake_usage):
                with patch(
                    "urllib.request.urlopen",
                    side_effect=socket.timeout("AWS Bulk API timed out"),
                ):
                    with self.assertRaises(TimeoutError):
                        rp.stage_refreshed_pricing(staging_dir=staging_dir, timeout_seconds=1.0)
                    self.assertFalse((staging_dir / "ec2_pricing_staged.csv").exists())

                with patch(
                    "urllib.request.urlopen",
                    side_effect=urllib.error.URLError("DNS/network unavailable"),
                ):
                    with self.assertRaises(RuntimeError):
                        rp.stage_refreshed_pricing(staging_dir=staging_dir, timeout_seconds=1.0)
                    self.assertFalse((staging_dir / "refresh_manifest.json").exists())

        self.assertEqual(_file_sha(rp.BUNDLED_CSV_PATH), bundled_sha_before)

    def test_05_mission14_product_filtering_dimensions_and_ambiguity_rejection(self) -> None:
        # Payload includes Windows, Dedicated tenancy, NAT Gateway, and non-matching Reserved offers
        # alongside the valid Linux Shared Compute t3.micro SKU
        payload = _mock_aws_offer_payload(od_price="0.0104", res_price="0.0061")
        payload["products"]["SKU_WINDOWS_T3"] = {
            "productFamily": "Compute Instance",
            "sku": "SKU_WINDOWS_T3",
            "attributes": {
                "instanceType": "t3.micro",
                "operatingSystem": "Windows",
                "tenancy": "Shared",
                "preInstalledSw": "NA",
                "capacitystatus": "Used",
                "regionCode": "us-east-1",
                "location": "US East (N. Virginia)",
                "memory": "1 GiB",
                "vcpu": "2",
            },
        }
        payload["terms"]["OnDemand"]["SKU_WINDOWS_T3"] = {
            "WIN": {"priceDimensions": {"D1": {"unit": "Hrs", "pricePerUnit": {"USD": "0.02"}}}}
        }
        payload["products"]["SKU_DEDICATED_T3"] = {
            "productFamily": "Compute Instance",
            "sku": "SKU_DEDICATED_T3",
            "attributes": {
                "instanceType": "t3.micro",
                "operatingSystem": "Linux",
                "tenancy": "Dedicated",
                "preInstalledSw": "NA",
                "capacitystatus": "Used",
                "regionCode": "us-east-1",
                "location": "US East (N. Virginia)",
                "memory": "1 GiB",
                "vcpu": "2",
            },
        }
        payload["terms"]["OnDemand"]["SKU_DEDICATED_T3"] = {
            "DED": {"priceDimensions": {"D1": {"unit": "Hrs", "pricePerUnit": {"USD": "0.09"}}}}
        }
        payload["products"]["SKU_NAT"] = {
            "productFamily": "NAT Gateway",
            "sku": "SKU_NAT",
            "attributes": {
                "instanceType": "t3.micro",
                "operatingSystem": "Linux",
                "tenancy": "Shared",
                "regionCode": "us-east-1",
                "location": "US East (N. Virginia)",
                "memory": "1 GiB",
                "vcpu": "2",
            },
        }
        # Non-matching 3yr / All Upfront reserved offer must be ignored cleanly
        payload["terms"]["Reserved"]["SKU_T3_MICRO"]["SKU_T3_MICRO.RES3YR"] = {
            "termAttributes": {
                "LeaseContractLength": "3yr",
                "OfferingClass": "convertible",
                "PurchaseOption": "All Upfront",
            },
            "priceDimensions": {
                "R3": {"unit": "Quantity", "pricePerUnit": {"USD": "100.0"}}
            },
        }

        rows, meta = rp.parse_aws_ec2_offer_json(payload, expected_region="us-east-1")
        self.assertEqual(meta["region"], "us-east-1")
        self.assertEqual(meta["pricing_location"], "US East (N. Virginia)")
        t3 = next(r for r in rows if r["Instance_Name"] == "t3.micro")
        self.assertEqual(t3["On_Demand_hourly_price"], "0.0104")
        self.assertEqual(t3["Linux_Reserved_Cost_1_Year_Hourly"], "0.0061")

        # Incorrect / non-hourly dimension (`unit: "Quantity"` or empty `unit`) is NOT accepted as hourly price
        bad_dim = _mock_aws_offer_payload()
        bad_dim["terms"]["OnDemand"]["SKU_T3_MICRO"]["SKU_T3_MICRO.JRTCKXETXF"]["priceDimensions"] = {
            "D1": {"unit": "Quantity", "pricePerUnit": {"USD": "50.0"}}
        }
        rows_bad_dim, _ = rp.parse_aws_ec2_offer_json(bad_dim, expected_region="us-east-1")
        self.assertEqual(
            next(r for r in rows_bad_dim if r["Instance_Name"] == "t3.micro")["On_Demand_hourly_price"],
            "",
        )

        # Conflicting multiple matching Linux Shared Compute SKUs for same instance -> fail closed (ambiguity)
        ambig = _mock_aws_offer_payload()
        ambig["products"]["SKU_T3_ALT"] = json.loads(json.dumps(ambig["products"]["SKU_T3_MICRO"]))
        ambig["terms"]["OnDemand"]["SKU_T3_ALT"] = {
            "ALT": {"priceDimensions": {"D1": {"unit": "Hrs", "pricePerUnit": {"USD": "0.0999"}}}}
        }
        ambig["terms"]["Reserved"]["SKU_T3_ALT"] = json.loads(
            json.dumps(ambig["terms"]["Reserved"]["SKU_T3_MICRO"])
        )
        with self.assertRaises(rp.RefreshValidationError):
            rp.parse_aws_ec2_offer_json(ambig, expected_region="us-east-1")

    def test_06_mission14_region_mismatch_unknown_fallback_and_ui_visibility(self) -> None:
        streamlit_dir = str(ROOT_DIR / "code" / "streamlit-app")
        if streamlit_dir not in sys.path:
            sys.path.insert(0, streamlit_dir)
        import app as st_app

        # 1. Original bundled snapshot reports pricing_region=UNKNOWN honestly (never global!)
        bundled_db = LocalEC2Database(csv_path=rp.BUNDLED_CSV_PATH)
        try:
            bundled_res = process_local_query(
                "What is the hourly price of t3.micro?", local_db=bundled_db
            )
            self.assertEqual(bundled_res["pricing_region"], "UNKNOWN")
            self.assertIn("Region: `UNKNOWN`", bundled_res["answer"])
            fmt_ans, _, _ = st_app._format_answer_and_sources(bundled_res)
            self.assertIn("Region: `UNKNOWN`", fmt_ans)
            self.assertIn("not global AWS pricing", fmt_ans)
        finally:
            bundled_db.close()

        # 2. Region mismatch between requested region and payload fails closed
        eu_payload = _mock_aws_offer_payload(region_code="eu-west-1", location="EU (Ireland)")
        with self.assertRaises(rp.RefreshValidationError):
            rp.parse_aws_ec2_offer_json(eu_payload, expected_region="us-east-1")

        # 3. Valid us-east-1 refresh -> activation -> region visible in SQLite result, answer & UI,
        #    while mismatched manifest/region activation is rejected safely
        bundled_sha_before = _file_sha(rp.BUNDLED_CSV_PATH)
        payload = _mock_aws_offer_payload(region_code="us-east-1", location="US East (N. Virginia)")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            staging_dir = tmp / "staging"
            backup_dir = tmp / "backups"
            active_csv = tmp / "ec2_pricing_refreshed.csv"
            active_manifest = tmp / "active_manifest.json"

            staged = rp.stage_refreshed_pricing(
                region="us-east-1",
                staging_dir=staging_dir,
                fetch_fn=lambda url, timeout: payload,
                is_mock_source=True,
            )
            self.assertEqual(staged["manifest"]["region"], "us-east-1")
            self.assertEqual(staged["manifest"]["pricing_location"], "US East (N. Virginia)")

            # Activating with mismatched expected_region must fail closed
            with self.assertRaises(rp.RefreshValidationError):
                rp.activate_staged_pricing(
                    staging_dir=staging_dir,
                    active_csv_path=active_csv,
                    active_manifest_path=active_manifest,
                    backup_dir=backup_dir,
                    expected_region="ap-south-1",
                )
            self.assertFalse(active_csv.exists())

            # Tampering region inside manifest triggers safe fallback in resolve_active_pricing_source
            act = rp.activate_staged_pricing(
                staging_dir=staging_dir,
                active_csv_path=active_csv,
                active_manifest_path=active_manifest,
                backup_dir=backup_dir,
                expected_region="us-east-1",
            )
            self.assertEqual(act["manifest"]["region"], "us-east-1")

            # Construct LocalEC2Database bound to verified active manifest & run query -> UI shows us-east-1
            reg_db = LocalEC2Database(
                active_csv_path=active_csv,
                active_manifest_path=active_manifest,
            )
            try:
                reg_res = process_local_query(
                    "What is the hourly price of t3.micro?", local_db=reg_db
                )
                self.assertEqual(reg_res["pricing_region"], "us-east-1")
                self.assertEqual(reg_res["pricing_location"], "US East (N. Virginia)")
                self.assertIn("us-east-1", reg_res["answer"])
                fmt_ans, _, _ = st_app._format_answer_and_sources(reg_res)
                self.assertIn("Region: `us-east-1` (US East (N. Virginia))", fmt_ans)
                self.assertIn("not global", fmt_ans)
            finally:
                reg_db.close()

            # Mutating manifest region to mismatch offer_json URL triggers fallback to bundled snapshot
            bad_man = dict(act["manifest"])
            bad_man["region"] = "eu-west-1"
            active_manifest.write_text(json.dumps(bad_man), encoding="utf-8")
            resolved_p, resolved_m, fb_msg = resolve_active_pricing_source(
                active_csv_path=active_csv, active_manifest_path=active_manifest
            )
            self.assertEqual(resolved_p, rp.BUNDLED_CSV_PATH)
            self.assertIsNone(resolved_m)
            self.assertIn("region", (fb_msg or "").lower())

        # Original bundled snapshot completely untouched
        self.assertEqual(_file_sha(rp.BUNDLED_CSV_PATH), bundled_sha_before)

    def test_07_mission19_optional_reserved_null_local_zones_and_disclaimer(self) -> None:
        bundled_sha_before = _file_sha(rp.BUNDLED_CSV_PATH)
        payload = _mock_aws_offer_payload(
            region_code="us-east-1", location="US East (N. Virginia)"
        )
        payload["disclaimer"] = "This pricing list is for informational purposes only."
        payload["products"]["SKU_T3_MICRO"]["attributes"]["locationType"] = "AWS Region"
        payload["products"]["SKU_T3_MICRO"]["attributes"]["marketoption"] = "OnDemand"
        # Add SKU_A1_LARGE with no Reserved terms (legitimately absent on AWS)
        payload["products"]["SKU_A1_LARGE"] = {
            "productFamily": "Compute Instance",
            "sku": "SKU_A1_LARGE",
            "attributes": {
                "instanceType": "a1.large",
                "operatingSystem": "Linux",
                "tenancy": "Shared",
                "preInstalledSw": "NA",
                "capacitystatus": "Used",
                "licenseModel": "No License required",
                "operation": "RunInstances",
                "usagetype": "BoxUsage:a1.large",
                "regionCode": "us-east-1",
                "location": "US East (N. Virginia)",
                "locationType": "AWS Region",
                "marketoption": "OnDemand",
                "memory": "4 GiB",
                "vcpu": "2",
                "storage": "EBS only",
                "networkPerformance": "Up to 10 Gigabit",
            },
        }
        payload["terms"]["OnDemand"]["SKU_A1_LARGE"] = {
            "SKU_A1_LARGE.JRTCKXETXF": {
                "priceDimensions": {"D1": {"unit": "Hrs", "pricePerUnit": {"USD": "0.051"}}}
            }
        }
        # Local Zone and CapacityBlock variants that share instanceType/us-east-1 must be filtered out
        payload["products"]["SKU_LOCAL_ZONE"] = {
            "productFamily": "Compute Instance",
            "sku": "SKU_LOCAL_ZONE",
            "attributes": {
                "instanceType": "t3.micro",
                "operatingSystem": "Linux",
                "tenancy": "Shared",
                "preInstalledSw": "NA",
                "capacitystatus": "Used",
                "licenseModel": "No License required",
                "operation": "RunInstances",
                "usagetype": "USW2-LAS1-BoxUsage:t3.micro",
                "regionCode": "us-east-1",
                "location": "US East (Miami)",
                "locationType": "AWS Local Zone",
                "marketoption": "OnDemand",
                "memory": "1 GiB",
                "vcpu": "2",
                "storage": "EBS only",
                "networkPerformance": "Up to 5 Gigabit",
            },
        }
        payload["products"]["SKU_CAP_BLOCK"] = {
            "productFamily": "Compute Instance",
            "sku": "SKU_CAP_BLOCK",
            "attributes": {
                "instanceType": "m5.large",
                "operatingSystem": "Linux",
                "tenancy": "Shared",
                "preInstalledSw": "NA",
                "capacitystatus": "Used",
                "licenseModel": "No License required",
                "operation": "RunInstances",
                "usagetype": "BoxUsage:m5.large",
                "regionCode": "us-east-1",
                "location": "US East (N. Virginia)",
                "locationType": "AWS Region",
                "marketoption": "CapacityBlock",
                "memory": "8 GiB",
                "vcpu": "2",
                "storage": "EBS only",
                "networkPerformance": "Up to 10 Gigabit",
            },
        }

        rows, meta = rp.parse_aws_ec2_offer_json(payload, expected_region="us-east-1")
        row_by_name = {r["Instance_Name"]: r for r in rows}
        self.assertEqual(meta["pricing_location"], "US East (N. Virginia)")
        self.assertIn("a1.large", row_by_name)
        self.assertEqual(row_by_name["a1.large"]["Linux_Reserved_Cost_1_Year_Hourly"], "")
        self.assertEqual(row_by_name["a1.large"]["Linux_Spot_Minimum_Cost_Hourly"], "")

        summary = rp.validate_refreshed_pricing_records(rows)
        self.assertTrue(summary.is_valid)
        self.assertEqual(summary.validation_status, "VALID_WITH_WARNINGS")
        self.assertEqual(summary.missing_on_demand_count, 0)
        self.assertEqual(summary.missing_reserved_count, 1)
        self.assertEqual(summary.unpopulated_spot_count, 3)

        # Invalid negative or NaN Reserved and missing On-Demand must still fail validation
        bad_reserved_rows = [dict(row_by_name["a1.large"], Linux_Reserved_Cost_1_Year_Hourly="-0.01")]
        self.assertFalse(rp.validate_refreshed_pricing_records(bad_reserved_rows).is_valid)
        nan_reserved_rows = [dict(row_by_name["a1.large"], Linux_Reserved_Cost_1_Year_Hourly="NaN")]
        self.assertFalse(rp.validate_refreshed_pricing_records(nan_reserved_rows).is_valid)
        bad_od_rows = [dict(row_by_name["a1.large"], On_Demand_hourly_price="")]
        self.assertFalse(rp.validate_refreshed_pricing_records(bad_od_rows).is_valid)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            staging_dir = tmp / "staging"
            backup_dir = tmp / "backups"
            active_csv = tmp / "ec2_pricing_refreshed.csv"
            active_manifest = tmp / "active_manifest.json"

            # Failed download propagates safely and produces no staged artifacts
            with patch(
                "urllib.request.urlopen",
                side_effect=urllib.error.URLError("simulated offline failure"),
            ):
                with self.assertRaises(RuntimeError):
                    rp.stage_refreshed_pricing(region="us-east-1", staging_dir=staging_dir)
            self.assertFalse((staging_dir / "refresh_manifest.json").exists())

            staged = rp.stage_refreshed_pricing(
                region="us-east-1",
                staging_dir=staging_dir,
                fetch_fn=lambda url, timeout: payload,
                is_mock_source=True,
            )
            self.assertEqual(
                staged["manifest"].get("disclaimer"),
                "This pricing list is for informational purposes only.",
            )
            self.assertEqual(staged["manifest"]["quality"]["missing_reserved_count"], 1)

            rp.activate_staged_pricing(
                staging_dir=staging_dir,
                active_csv_path=active_csv,
                active_manifest_path=active_manifest,
                backup_dir=backup_dir,
                expected_region="us-east-1",
            )
            db = LocalEC2Database(active_csv_path=active_csv, active_manifest_path=active_manifest)
            try:
                q_null = db.execute_sql(
                    "SELECT Instance_Name, On_Demand_hourly_price, Linux_Reserved_Cost_1_Year_Hourly "
                    "FROM ec2_pricing WHERE Instance_Name = 'a1.large'"
                )
                self.assertEqual(q_null.execution_status, "success")
                self.assertEqual(q_null.rows[0]["on_demand_hourly_price"], 0.051)
                self.assertIsNone(q_null.rows[0]["linux_reserved_cost_1_year_hourly"])
            finally:
                db.close()

            # Corrupted checksum falls back safely to bundled snapshot
            bad_man = json.loads(active_manifest.read_text(encoding="utf-8"))
            bad_man["checksum"] = "sha256:" + ("0" * 64)
            active_manifest.write_text(json.dumps(bad_man), encoding="utf-8")
            resolved_p, resolved_m, fb_msg = resolve_active_pricing_source(
                active_csv_path=active_csv, active_manifest_path=active_manifest
            )
            self.assertEqual(resolved_p, rp.BUNDLED_CSV_PATH)
            self.assertIsNone(resolved_m)
            self.assertIsNotNone(fb_msg)

        self.assertEqual(_file_sha(rp.BUNDLED_CSV_PATH), bundled_sha_before)

    def test_08_mission19b_null_reserved_rendering_and_ui_provenance(self) -> None:
        from local_db import format_sql_price_cell
        import local_db as ldb
        import local_engine as le
        from streamlit.testing.v1 import AppTest

        bundled_sha_before = _file_sha(rp.BUNDLED_CSV_PATH)

        # Direct cell-formatting unit checks
        self.assertEqual(
            format_sql_price_cell("linux_reserved_cost_1_year_hourly", None),
            "Reserved pricing unavailable in source",
        )
        self.assertEqual(
            format_sql_price_cell("on_demand_hourly_price", None),
            "Pricing unavailable in source",
        )
        self.assertEqual(
            format_sql_price_cell("linux_reserved_cost_1_year_hourly", 0.0065),
            "$0.0065",
        )
        self.assertEqual(
            format_sql_price_cell("on_demand_hourly_price", 0.051),
            "$0.051",
        )

        payload = _mock_aws_offer_payload(
            od_price="0.0104",
            res_price="0.0065",
            pub_date="2026-12-01T00:00:00Z",
            region_code="us-east-1",
            location="US East (N. Virginia)",
        )
        payload["disclaimer"] = "Informational AWS pricing terms."
        payload["products"]["SKU_A1_LARGE"] = {
            "productFamily": "Compute Instance",
            "sku": "SKU_A1_LARGE",
            "attributes": {
                "instanceType": "a1.large",
                "operatingSystem": "Linux",
                "tenancy": "Shared",
                "preInstalledSw": "NA",
                "capacitystatus": "Used",
                "licenseModel": "No License required",
                "operation": "RunInstances",
                "usagetype": "BoxUsage:a1.large",
                "regionCode": "us-east-1",
                "location": "US East (N. Virginia)",
                "locationType": "AWS Region",
                "marketoption": "OnDemand",
                "memory": "4 GiB",
                "vcpu": "2",
                "storage": "EBS only",
                "networkPerformance": "Up to 10 Gigabit",
            },
        }
        payload["terms"]["OnDemand"]["SKU_A1_LARGE"] = {
            "SKU_A1_LARGE.JRTCKXETXF": {
                "priceDimensions": {"D1": {"unit": "Hrs", "pricePerUnit": {"USD": "0.051"}}}
            }
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            staging_dir = tmp / "staging"
            backup_dir = tmp / "backups"
            active_csv = tmp / "ec2_pricing_refreshed.csv"
            active_manifest = tmp / "active_manifest.json"

            rp.stage_refreshed_pricing(
                region="us-east-1",
                staging_dir=staging_dir,
                fetch_fn=lambda url, timeout: payload,
                is_mock_source=True,
            )
            rp.activate_staged_pricing(
                staging_dir=staging_dir,
                active_csv_path=active_csv,
                active_manifest_path=active_manifest,
                backup_dir=backup_dir,
                expected_region="us-east-1",
            )
            db = LocalEC2Database(active_csv_path=active_csv, active_manifest_path=active_manifest)
            try:
                # 1. Backend query on numeric t3.micro and NULL-Reserved a1.large
                r_t3 = process_local_query("What is the hourly price of t3.micro?", local_db=db)
                self.assertIn("on_demand_hourly_price=$0.0104", r_t3["answer"])
                self.assertIn("linux_reserved_cost_1_year_hourly=$0.0065", r_t3["answer"])
                self.assertEqual(r_t3["grounding"]["verification"]["verdict"], "SUPPORTED")

                q_a1 = db.execute_sql(
                    "SELECT Instance_Name, On_Demand_hourly_price, Linux_Reserved_Cost_1_Year_Hourly "
                    "FROM ec2_pricing WHERE Instance_Name = 'a1.large'"
                )
                self.assertIsNone(q_a1.rows[0]["linux_reserved_cost_1_year_hourly"])
                self.assertIn("Reserved pricing unavailable in source", q_a1.returned_information)
                self.assertNotIn("$None", q_a1.returned_information)

                r_a1 = process_local_query("What is the hourly price of a1.large?", local_db=db)
                self.assertIn("on_demand_hourly_price=$0.051", r_a1["answer"])
                self.assertIn("linux_reserved_cost_1_year_hourly=Reserved pricing unavailable in source", r_a1["answer"])
                self.assertNotIn("$None", r_a1["answer"])
                self.assertEqual(r_a1["pricing_region"], "us-east-1")
                self.assertEqual(r_a1["source_provenance"]["ec2_pricing_csv"]["source_name"], "ec2_pricing_refreshed.csv")
                self.assertEqual(r_a1["source_provenance"]["ec2_pricing_csv"]["publication_or_effective_date"], "2026-12-01T00:00:00Z")
                self.assertEqual(r_a1["grounding"]["verification"]["verdict"], "SUPPORTED")

                # 2. Streamlit UI AppTest on isolated active database
                with patch.dict(
                    os.environ,
                    {"NEXAQUERY_EXECUTION_MODE": "LOCAL", "NEXAQUERY_AUTH_REQUIRED": "false"},
                ), patch.object(ldb, "DEFAULT_ACTIVE_PRICING_CSV_PATH", active_csv), patch.object(
                    ldb, "DEFAULT_ACTIVE_MANIFEST_PATH", active_manifest
                ), patch.object(le, "_LOCAL_DB", db):
                    at = AppTest.from_file(
                        str(ROOT_DIR / "code" / "streamlit-app" / "app.py"),
                        default_timeout=20,
                    )
                    at.run()
                    self.assertFalse(at.exception)

                    at.text_input(key="input").set_value("What is the hourly price of a1.large?").run()
                    self.assertFalse(at.exception)
                    ans_a1 = at.session_state["answers"][-1]
                    self.assertIn("on_demand_hourly_price=$0.051", ans_a1)
                    self.assertIn("Reserved pricing unavailable in source", ans_a1)
                    self.assertNotIn("$None", ans_a1)
                    self.assertIn("Region: `us-east-1` (US East (N. Virginia))", ans_a1)
                    self.assertIn("not global", ans_a1)
                    self.assertIn("ec2_pricing_refreshed.csv", ans_a1)
                    self.assertIn("pub=`2026-12-01T00:00:00Z`", ans_a1)

                    all_captions = "\n".join(c.value for c in at.caption)
                    self.assertIn("missing_reserved_rows=`1`", all_captions)
            finally:
                db.close()

        self.assertEqual(_file_sha(rp.BUNDLED_CSV_PATH), bundled_sha_before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
