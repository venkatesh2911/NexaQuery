"""
Trusted EC2 Pricing Data Refresh Pipeline for NexaQuery (ACE Mission 13).

Official AWS Sources:
1. EC2 On-Demand & Reserved 1-Year Standard Pricing:
   AWS Price List Bulk API (public, no AWS credentials required, zero billing):
   - Index:   https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/region_index.json
   - Offer:   https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/<region>/index.json
2. EC2 Spot Price History:
   Amazon EC2 DescribeSpotPriceHistory API (`ec2:DescribeSpotPriceHistory`).
   REQUIRES AWS IAM credentials and is NOT included in the public Bulk Offer API.
   When unavailable, Spot values remain empty/unknown (""), NEVER zero (0.0).

Safety guarantees:
- Default invocation performs offline dry-run / staging validation only (zero network calls).
- Network retrieval requires explicit `--fetch`.
- Downloaded/parsed data is written ONLY to a separate staging directory first.
- Schema, numeric types, duplicates, required fields, and non-zero Spot checks run before activation.
- Missing prices stay empty/unknown and are rejected when required, never converted to 0.0.
- Original bundled `ec2_pricing_762.csv` is never silently overwritten; explicit activation writes
  a SHA-256 verified backup before updating active runtime artifacts.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent.parent
PRICING_DIR = ROOT_DIR / "assets" / "data_query_data_source" / "ec2_pricing"
BUNDLED_CSV_PATH = PRICING_DIR / "ec2_pricing_762.csv"
DEFAULT_STAGING_DIR = PRICING_DIR / "staging"
DEFAULT_BACKUP_DIR = PRICING_DIR / "backups"
DEFAULT_ACTIVE_CSV_PATH = PRICING_DIR / "ec2_pricing_refreshed.csv"
DEFAULT_ACTIVE_MANIFEST_PATH = PRICING_DIR / "active_manifest.json"

AWS_PRICING_HOST = "pricing.us-east-1.amazonaws.com"
AWS_EC2_REGION_INDEX_URL = (
    f"https://{AWS_PRICING_HOST}/offers/v1.0/aws/AmazonEC2/current/region_index.json"
)
AWS_EC2_OFFER_URL_TEMPLATE = (
    f"https://{AWS_PRICING_HOST}/offers/v1.0/aws/AmazonEC2/current/{{region}}/index.json"
)

SCHEMA_VERSION = "1.0.0"
EXPECTED_CSV_COLUMNS: Tuple[str, ...] = (
    "Instance_Name_Alias",
    "Instance_Name",
    "Instance_Memory_GiB",
    "Number_vCPUs",
    "Instance_Storage_Type_and_Capacity",
    "Network_Performance",
    "On_Demand_hourly_price",
    "Linux_Reserved_Cost_1_Year_Hourly",
    "Linux_Spot_Minimum_Cost_Hourly",
)
REQUIRED_TEXT_COLUMNS: Tuple[str, ...] = (
    "Instance_Name_Alias",
    "Instance_Name",
    "Instance_Storage_Type_and_Capacity",
    "Network_Performance",
)
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_REGION = "us-east-1"


class RefreshValidationError(ValueError):
    """Raised when staged or downloaded EC2 pricing data fails validation."""


class PricingRefreshLockError(RuntimeError):
    """Raised when another EC2 pricing refresh or activation job is already running."""


@contextmanager
def _acquire_refresh_lock(lock_path: Path):
    """Prevent overlapping pricing refresh/activation jobs using a non-blocking OS file lock."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+b")
    locked = False
    try:
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                locked = True
            except OSError as exc:
                raise PricingRefreshLockError(
                    "Another EC2 pricing refresh or activation job is already running."
                ) from exc
        else:
            import fcntl

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except OSError as exc:
                raise PricingRefreshLockError(
                    "Another EC2 pricing refresh or activation job is already running."
                ) from exc
        yield
    finally:
        if locked:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


@dataclass
class RefreshValidationSummary:
    is_valid: bool
    record_count: int
    duplicate_count: int
    missing_on_demand_count: int
    missing_reserved_count: int
    unpopulated_spot_count: int
    spot_pricing_available: bool
    validation_status: str  # "VALID" | "VALID_WITH_WARNINGS" | "INVALID"
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def validate_official_aws_pricing_url(url: str) -> str:
    """Restrict network fetches strictly to HTTPS on official AWS Price List host."""
    raw = str(url or "").strip()
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme != "https" or (parsed.hostname or "").lower() != AWS_PRICING_HOST:
        raise RefreshValidationError(
            f"Rejected untrusted pricing URL '{raw}'; only HTTPS on '{AWS_PRICING_HOST}' is permitted."
        )
    if parsed.username or parsed.password:
        raise RefreshValidationError("Embedded credentials in URL are not allowed.")
    return raw


def fetch_json_from_official_url(
    url: str,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Fetch JSON document from official AWS Price List Bulk API (no AWS credentials needed)."""
    safe_url = validate_official_aws_pricing_url(url)
    timeout = max(1.0, min(float(timeout_seconds), 120.0))
    req = urllib.request.Request(
        safe_url,
        headers={"Accept": "application/json", "User-Agent": "NexaQuery-PricingRefresh/1.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                raise RuntimeError(f"AWS Pricing Bulk API returned HTTP {status}.")
            raw_text = resp.read().decode("utf-8")
            payload = json.loads(raw_text)
    except (TimeoutError, socket.timeout) as exc:
        raise TimeoutError(f"Timed out fetching AWS Pricing Bulk API after {timeout:.1f}s.") from exc
    except (urllib.error.URLError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Failed to retrieve AWS Pricing Bulk API ({type(exc).__name__}): {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise RefreshValidationError("AWS Pricing Bulk API response root must be a JSON object.")
    return payload


def _stream_aws_ec2_offer_to_filtered_payload(
    url: str,
    staging_dir: Path,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Memory-safe streaming downloader + line-oriented extractor for large AWS Price List
    regional JSON files (hundreds of MB). Stores only filtered Linux/Shared/Compute Instance
    products and their OnDemand/Reserved terms in RAM, then deletes the temp download file.
    """
    safe_url = validate_official_aws_pricing_url(url)
    timeout = max(1.0, min(float(timeout_seconds), 300.0))
    staging_dir.mkdir(parents=True, exist_ok=True)

    free_bytes = shutil.disk_usage(staging_dir).free
    if free_bytes < 1_000_000_000:
        raise RuntimeError(
            f"Insufficient free disk space ({free_bytes / (1024**3):.2f} GB) for safe AWS offer staging."
        )

    tmp_path = staging_dir / f".offer_download.{os.getpid()}.tmp"
    t0 = time.monotonic()
    total_bytes = 0
    req = urllib.request.Request(
        safe_url,
        headers={"Accept": "application/json", "User-Agent": "NexaQuery-PricingRefresh/1.0"},
        method="GET",
    )
    try:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status != 200:
                    raise RuntimeError(f"AWS Pricing Bulk API returned HTTP {status}.")
                with tmp_path.open("wb") as out_fh:
                    while True:
                        chunk = resp.read(262144)
                        if not chunk:
                            break
                        out_fh.write(chunk)
                        total_bytes += len(chunk)
        except (TimeoutError, socket.timeout) as exc:
            raise TimeoutError(f"Timed out fetching AWS Pricing Bulk API after {timeout:.1f}s.") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise RuntimeError(
                f"Failed to retrieve AWS Pricing Bulk API ({type(exc).__name__}): {exc}"
            ) from exc

        dl_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if total_bytes < 20 * 1024 * 1024:
            payload = json.loads(tmp_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise RefreshValidationError("AWS Pricing Bulk API response root must be a JSON object.")
            return payload, {"download_size_bytes": total_bytes, "download_duration_ms": dl_ms}

        top_meta: Dict[str, Any] = {}
        matched_products: Dict[str, Any] = {}
        matched_od: Dict[str, Any] = {}
        matched_res: Dict[str, Any] = {}

        section = "root"
        term_sub = ""
        cur_sku: Optional[str] = None
        cur_lines: List[str] = []

        with tmp_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if cur_sku is not None:
                    cur_lines.append(line)
                    stripped_r = line.rstrip("\r\n")
                    close_prefix = "    }" if section == "products" else "      }"
                    if stripped_r == close_prefix or stripped_r == f"{close_prefix},":
                        block_text = "".join(cur_lines).rstrip().rstrip(",")
                        sku_key = cur_sku
                        cur_sku = None
                        cur_lines = []
                        if section == "products":
                            if (
                                '"Compute Instance"' in block_text
                                and '"Linux"' in block_text
                                and '"Shared"' in block_text
                            ):
                                prod_obj = json.loads(block_text)
                                if isinstance(prod_obj, dict):
                                    matched_products[sku_key] = prod_obj
                        elif section == "terms" and sku_key in matched_products:
                            term_obj = json.loads(block_text)
                            if isinstance(term_obj, dict):
                                if term_sub == "OnDemand":
                                    matched_od[sku_key] = term_obj
                                elif term_sub == "Reserved":
                                    matched_res[sku_key] = term_obj
                    continue

                if section == "root":
                    if line.startswith('  "products" : {'):
                        section = "products"
                    elif line.startswith('  "terms" : {'):
                        section = "terms"
                    else:
                        for key in ("formatVersion", "disclaimer", "offerCode", "version", "publicationDate", "regionCode"):
                            prefix = f'  "{key}" : '
                            if line.startswith(prefix):
                                val_raw = line[len(prefix) :].strip().rstrip(",")
                                try:
                                    top_meta[key] = json.loads(val_raw)
                                except json.JSONDecodeError:
                                    pass
                                break
                elif section == "products":
                    if line.startswith("  }"):
                        section = "root"
                    elif line.startswith('    "') and line.rstrip().endswith("{"):
                        q2 = line.find('"', 5)
                        if q2 > 5:
                            cur_sku = line[5:q2]
                            cur_lines = ["{\n"]
                elif section == "terms":
                    if line.startswith("  }"):
                        section = "root"
                        term_sub = ""
                    elif line.startswith('    "OnDemand" : {'):
                        term_sub = "OnDemand"
                    elif line.startswith('    "Reserved" : {'):
                        term_sub = "Reserved"
                    elif line.startswith("    }"):
                        term_sub = ""
                    elif term_sub in ("OnDemand", "Reserved") and line.startswith('      "') and line.rstrip().endswith("{"):
                        q2 = line.find('"', 7)
                        if q2 > 7:
                            cur_sku = line[7:q2]
                            cur_lines = ["{\n"]

        payload = {
            **top_meta,
            "products": matched_products,
            "terms": {"OnDemand": matched_od, "Reserved": matched_res},
        }
        return payload, {"download_size_bytes": total_bytes, "download_duration_ms": dl_ms}
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _extract_usd_hourly_price(price_dimensions: Any) -> Optional[float]:
    """
    Extract an unambiguous USD hourly rate from AWS priceDimensions.
    Rejects non-hourly dimensions (e.g. Quantity upfront fees) and raises
    RefreshValidationError if differing hourly USD dimensions exist.
    """
    if not isinstance(price_dimensions, dict) or not price_dimensions:
        return None
    found_prices: List[float] = []
    for dim in price_dimensions.values():
        if not isinstance(dim, dict):
            continue
        unit = str(dim.get("unit") or "").strip().lower()
        # Require explicit hourly unit; never treat empty or 'Quantity' fees as hourly
        if unit not in ("hrs", "hr", "hour", "hours"):
            continue
        per_unit = dim.get("pricePerUnit")
        if isinstance(per_unit, dict) and per_unit.get("USD") is not None:
            try:
                val = float(str(per_unit["USD"]).strip())
                if math.isfinite(val) and val > 0:
                    found_prices.append(val)
            except ValueError:
                continue
    if not found_prices:
        return None
    distinct = sorted({round(p, 8) for p in found_prices})
    if len(distinct) > 1:
        raise RefreshValidationError(
            f"Ambiguous USD hourly price dimensions in offer: {distinct}"
        )
    return found_prices[0]


def _parse_memory_gib(raw: Any) -> Optional[float]:
    text = str(raw or "").strip()
    if not text:
        return None
    cleaned = text.replace(",", "").split()[0]
    try:
        val = float(cleaned)
        return val if math.isfinite(val) and val > 0 else None
    except ValueError:
        return None


def _parse_vcpus(raw: Any) -> Optional[int]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        val = float(text)
        if math.isfinite(val) and val > 0 and val.is_integer():
            return int(val)
    except ValueError:
        return None
    return None


def _instance_alias(instance_name: str) -> str:
    if "." not in instance_name:
        return instance_name.title()
    fam, size = instance_name.split(".", 1)
    return f"{fam.upper()} {size}"


def parse_aws_ec2_offer_json(
    offer_payload: Dict[str, Any],
    expected_region: Optional[str] = None,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """
    Parse an official AWS AmazonEC2 bulk offer JSON into NexaQuery's canonical
    9-column EC2 pricing rows (Linux Shared Compute On-Demand + 1yr Standard No-Upfront Reserved).

    Enforces strict product/tenancy/usage/region/dimension matching and fails closed
    on ambiguous multi-product/multi-price conflicts.
    Missing prices stay empty ("") rather than zero.
    Spot pricing is not provided by the Bulk API, so `Linux_Spot_Minimum_Cost_Hourly` stays "".
    """
    if not isinstance(offer_payload, dict) or "products" not in offer_payload or "terms" not in offer_payload:
        raise RefreshValidationError(
            "Invalid AWS EC2 offer JSON schema: missing 'products' or 'terms'."
        )
    products = offer_payload.get("products")
    terms = offer_payload.get("terms")
    if not isinstance(products, dict) or not isinstance(terms, dict):
        raise RefreshValidationError("Invalid AWS EC2 offer JSON: 'products' and 'terms' must be objects.")

    ondemand_terms = terms.get("OnDemand") or {}
    reserved_terms = terms.get("Reserved") or {}
    if not isinstance(ondemand_terms, dict) or not isinstance(reserved_terms, dict):
        raise RefreshValidationError("Invalid AWS EC2 offer JSON: invalid OnDemand/Reserved terms.")

    clean_expected_region = expected_region.strip().lower() if expected_region else None
    found_region_codes: set[str] = set()
    found_locations: set[str] = set()
    top_region = str(offer_payload.get("regionCode") or "").strip().lower()
    if top_region:
        found_region_codes.add(top_region)

    rows_by_instance: Dict[str, Dict[str, str]] = {}
    duplicate_skipped = 0

    for sku, prod in products.items():
        if not isinstance(prod, dict):
            continue
        product_family = prod.get("productFamily")
        if product_family is not None and product_family != "Compute Instance":
            continue
        attrs = prod.get("attributes")
        if not isinstance(attrs, dict):
            continue
        if attrs.get("operatingSystem") != "Linux":
            continue
        if attrs.get("tenancy") != "Shared":
            continue
        if attrs.get("preInstalledSw") not in (None, "", "NA"):
            continue
        if attrs.get("capacitystatus") not in (None, "", "Used"):
            continue
        license_model = attrs.get("licenseModel")
        if license_model is not None and license_model not in ("", "No License required"):
            continue
        operation = attrs.get("operation")
        if operation is not None and operation not in ("", "RunInstances"):
            continue
        usagetype = str(attrs.get("usagetype") or "").strip()
        if usagetype and "BoxUsage" not in usagetype:
            continue
        loc_type = attrs.get("locationType")
        if loc_type is not None and loc_type not in ("", "AWS Region"):
            continue
        market_opt = attrs.get("marketoption")
        if market_opt is not None and market_opt not in ("", "OnDemand"):
            continue

        reg_code = str(attrs.get("regionCode") or "").strip().lower()
        loc_name = str(attrs.get("location") or "").strip()
        if reg_code:
            found_region_codes.add(reg_code)
            if clean_expected_region and reg_code != clean_expected_region:
                raise RefreshValidationError(
                    f"Region mismatch in AWS offer product '{sku}': "
                    f"expected '{clean_expected_region}', got '{reg_code}'."
                )
        if loc_name:
            found_locations.add(loc_name)

        inst_name = str(attrs.get("instanceType") or "").strip().lower()
        if not inst_name:
            continue

        mem_val = _parse_memory_gib(attrs.get("memory"))
        vcpu_val = _parse_vcpus(attrs.get("vcpu"))
        storage_str = str(attrs.get("storage") or "EBS only").strip()
        net_str = str(attrs.get("networkPerformance") or "Unknown").strip()
        if mem_val is None or vcpu_val is None:
            continue

        od_candidates: List[float] = []
        for offer in (ondemand_terms.get(sku) or {}).values():
            if isinstance(offer, dict):
                val = _extract_usd_hourly_price(offer.get("priceDimensions"))
                if val is not None:
                    od_candidates.append(val)
        od_distinct = sorted({round(v, 8) for v in od_candidates})
        if len(od_distinct) > 1:
            raise RefreshValidationError(
                f"Ambiguous On-Demand hourly prices for '{inst_name}' (SKU '{sku}'): {od_distinct}"
            )
        od_price = od_candidates[0] if od_candidates else None

        res_candidates: List[float] = []
        for offer in (reserved_terms.get(sku) or {}).values():
            if not isinstance(offer, dict):
                continue
            ta = offer.get("termAttributes") or {}
            if (
                ta.get("LeaseContractLength") == "1yr"
                and ta.get("OfferingClass") == "standard"
                and ta.get("PurchaseOption") == "No Upfront"
            ):
                val = _extract_usd_hourly_price(offer.get("priceDimensions"))
                if val is not None:
                    res_candidates.append(val)
        res_distinct = sorted({round(v, 8) for v in res_candidates})
        if len(res_distinct) > 1:
            raise RefreshValidationError(
                f"Ambiguous 1yr Standard No-Upfront Reserved prices for '{inst_name}' (SKU '{sku}'): {res_distinct}"
            )
        res_price = res_candidates[0] if res_candidates else None

        row_dict = {
            "Instance_Name_Alias": _instance_alias(inst_name),
            "Instance_Name": inst_name,
            "Instance_Memory_GiB": f"{mem_val:g}",
            "Number_vCPUs": str(vcpu_val),
            "Instance_Storage_Type_and_Capacity": storage_str,
            "Network_Performance": net_str,
            "On_Demand_hourly_price": f"{od_price:g}" if od_price is not None else "",
            "Linux_Reserved_Cost_1_Year_Hourly": f"{res_price:g}" if res_price is not None else "",
            # Public Bulk Offer API does not provide real-time Spot pricing -> never emit 0.0
            "Linux_Spot_Minimum_Cost_Hourly": "",
        }
        if inst_name in rows_by_instance:
            if rows_by_instance[inst_name] != row_dict:
                raise RefreshValidationError(
                    f"Ambiguous multiple matching products for EC2 instance '{inst_name}' "
                    "with conflicting specifications or prices."
                )
            duplicate_skipped += 1
            continue
        rows_by_instance[inst_name] = row_dict

    if len(found_region_codes) > 1:
        raise RefreshValidationError(
            f"Mixed AWS regions detected in offer JSON: {sorted(found_region_codes)}"
        )
    if len(found_locations) > 1:
        raise RefreshValidationError(
            f"Ambiguous pricing locations detected in offer JSON: {sorted(found_locations)}"
        )
    resolved_region = next(iter(found_region_codes)) if found_region_codes else (clean_expected_region or "UNKNOWN")
    if clean_expected_region and resolved_region != "UNKNOWN" and resolved_region != clean_expected_region:
        raise RefreshValidationError(
            f"Region mismatch between requested '{clean_expected_region}' and offer payload '{resolved_region}'."
        )

    rows = [rows_by_instance[k] for k in sorted(rows_by_instance)]
    meta = {
        "publication_date": str(offer_payload.get("publicationDate") or "UNKNOWN"),
        "offer_version": str(offer_payload.get("version") or "UNKNOWN"),
        "duplicate_skus_skipped": duplicate_skipped,
        "region": resolved_region,
        "pricing_location": next(iter(found_locations)) if found_locations else "UNKNOWN",
    }
    return rows, meta


def validate_refreshed_pricing_records(
    rows: List[Dict[str, Any]],
    columns: Optional[Tuple[str, ...]] = None,
) -> RefreshValidationSummary:
    """
    Validate staged/refreshed EC2 pricing records strictly before accepting or promoting them.
    - Schema must match EXPECTED_CSV_COLUMNS when `columns` is supplied.
    - Rejects empty datasets, duplicate Instance_Name, negative/NaN/zero On-Demand/Reserved prices,
      and invalid non-numeric values.
    - Missing On-Demand prices cause rejection (never converted to 0.0).
    - Spot pricing empty ("") marks `spot_pricing_available=False` with an honest warning,
      never allowing zero-value Spot prices as valid.
    """
    errors: List[str] = []
    warnings: List[str] = []

    if columns is not None and tuple(columns) != EXPECTED_CSV_COLUMNS:
        return RefreshValidationSummary(
            is_valid=False,
            record_count=0,
            duplicate_count=0,
            missing_on_demand_count=0,
            missing_reserved_count=0,
            unpopulated_spot_count=0,
            spot_pricing_available=False,
            validation_status="INVALID",
            errors=[f"Schema mismatch: expected {EXPECTED_CSV_COLUMNS}, got {tuple(columns)}"],
        )

    if not rows:
        return RefreshValidationSummary(
            is_valid=False,
            record_count=0,
            duplicate_count=0,
            missing_on_demand_count=0,
            missing_reserved_count=0,
            unpopulated_spot_count=0,
            spot_pricing_available=False,
            validation_status="INVALID",
            errors=["Refreshed dataset contains zero EC2 pricing records."],
        )

    names: List[str] = []
    missing_od = 0
    missing_res = 0
    unpopulated_spot = 0
    populated_spot = 0

    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            errors.append(f"Row {idx}: record is not an object.")
            continue
        if set(row.keys()) != set(EXPECTED_CSV_COLUMNS):
            errors.append(f"Row {idx}: unexpected columns {sorted(row.keys())}.")
            continue

        inst = str(row.get("Instance_Name") or "").strip()
        if not inst:
            errors.append(f"Row {idx}: missing Instance_Name.")
        else:
            names.append(inst.lower())

        for col in REQUIRED_TEXT_COLUMNS:
            if not str(row.get(col) or "").strip():
                errors.append(f"Row {idx}: missing required column '{col}'.")

        for spec_col in ("Instance_Memory_GiB", "Number_vCPUs"):
            raw_spec = str(row.get(spec_col) or "").strip()
            try:
                val = float(raw_spec)
                if not math.isfinite(val) or val <= 0:
                    errors.append(f"Row {idx}: invalid non-positive '{spec_col}' value '{raw_spec}'.")
            except ValueError:
                errors.append(f"Row {idx}: non-numeric '{raw_spec}' in '{spec_col}'.")

        raw_od = str(row.get("On_Demand_hourly_price") or "").strip()
        if not raw_od:
            missing_od += 1
            errors.append(f"Row {idx} ({inst or 'unknown'}): missing On_Demand_hourly_price (never substituted with 0).")
        else:
            try:
                od = float(raw_od)
                if not math.isfinite(od) or od <= 0:
                    errors.append(f"Row {idx} ({inst}): invalid On_Demand_hourly_price '{raw_od}'.")
            except ValueError:
                errors.append(f"Row {idx} ({inst}): non-numeric On_Demand_hourly_price '{raw_od}'.")

        raw_res = str(row.get("Linux_Reserved_Cost_1_Year_Hourly") or "").strip()
        if not raw_res:
            missing_res += 1
        else:
            try:
                res_v = float(raw_res)
                if not math.isfinite(res_v) or res_v <= 0:
                    errors.append(f"Row {idx} ({inst}): invalid Linux_Reserved_Cost_1_Year_Hourly '{raw_res}'.")
            except ValueError:
                errors.append(f"Row {idx} ({inst}): non-numeric Linux_Reserved_Cost_1_Year_Hourly '{raw_res}'.")

        raw_spot = str(row.get("Linux_Spot_Minimum_Cost_Hourly") or "").strip()
        if not raw_spot:
            unpopulated_spot += 1
        else:
            try:
                sp_v = float(raw_spot)
                if not math.isfinite(sp_v) or sp_v <= 0:
                    errors.append(
                        f"Row {idx} ({inst}): zero/negative Spot price '{raw_spot}' is invalid; unavailable Spot values must remain empty."
                    )
                else:
                    populated_spot += 1
            except ValueError:
                errors.append(f"Row {idx} ({inst}): non-numeric Linux_Spot_Minimum_Cost_Hourly '{raw_spot}'.")

    dups = [k for k, v in Counter(names).items() if v > 1]
    if dups:
        errors.append(f"Duplicate Instance_Name records detected: {dups[:5]}")

    spot_available = populated_spot == len(rows) and unpopulated_spot == 0 and len(errors) == 0
    if missing_res > 0:
        warnings.append(
            f"1yr Standard No-Upfront Reserved pricing unavailable from AWS for {missing_res}/{len(rows)} rows "
            "(kept empty/NULL, never substituted with 0.0)."
        )
    if unpopulated_spot > 0:
        warnings.append(
            f"Spot pricing unpopulated/unavailable for {unpopulated_spot}/{len(rows)} rows "
            "(AWS Bulk Offer API excludes Spot history; Spot column remains excluded from queries)."
        )

    is_valid = len(errors) == 0
    if not is_valid:
        v_status = "INVALID"
    elif warnings:
        v_status = "VALID_WITH_WARNINGS"
    else:
        v_status = "VALID"

    return RefreshValidationSummary(
        is_valid=is_valid,
        record_count=len(rows),
        duplicate_count=len(dups),
        missing_on_demand_count=missing_od,
        missing_reserved_count=missing_res,
        unpopulated_spot_count=unpopulated_spot,
        spot_pricing_available=spot_available,
        validation_status=v_status,
        errors=errors,
        warnings=warnings,
    )


def _atomic_write_text(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def stage_refreshed_pricing(
    *,
    region: str = DEFAULT_REGION,
    staging_dir: Path = DEFAULT_STAGING_DIR,
    fetch_fn: Optional[Callable[[str, float], Dict[str, Any]]] = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    is_mock_source: bool = False,
) -> Dict[str, Any]:
    """
    Fetch EC2 pricing from official AWS Price List Bulk API (or injected mock fetcher in tests),
    validate strictly, and write CSV + manifest ONLY to `staging_dir`.
    Never modifies the bundled or active dataset.
    """
    clean_region = str(region or DEFAULT_REGION).strip().lower()
    with _acquire_refresh_lock(staging_dir / ".refresh.lock"):
        return _stage_refreshed_pricing_unlocked(
            clean_region=clean_region,
            staging_dir=staging_dir,
            fetch_fn=fetch_fn,
            timeout_seconds=timeout_seconds,
            is_mock_source=is_mock_source,
        )


def _stage_refreshed_pricing_unlocked(
    *,
    clean_region: str,
    staging_dir: Path,
    fetch_fn: Optional[Callable[[str, float], Dict[str, Any]]],
    timeout_seconds: float,
    is_mock_source: bool,
) -> Dict[str, Any]:
    offer_url = AWS_EC2_OFFER_URL_TEMPLATE.format(region=clean_region)
    dl_metrics: Dict[str, Any] = {}
    if fetch_fn is not None:
        payload = fetch_fn(offer_url, timeout_seconds)
    else:
        payload, dl_metrics = _stream_aws_ec2_offer_to_filtered_payload(
            offer_url,
            staging_dir=staging_dir,
            timeout_seconds=timeout_seconds,
        )
    fetch_ts = datetime.now(timezone.utc).isoformat()

    rows, offer_meta = parse_aws_ec2_offer_json(payload, expected_region=clean_region)
    summary = validate_refreshed_pricing_records(rows, columns=EXPECTED_CSV_COLUMNS)
    if not summary.is_valid:
        raise RefreshValidationError(
            "Staged EC2 pricing failed validation: " + "; ".join(summary.errors[:5])
        )

    staging_dir.mkdir(parents=True, exist_ok=True)
    staged_csv = staging_dir / "ec2_pricing_staged.csv"
    staged_manifest = staging_dir / "refresh_manifest.json"

    import io
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(EXPECTED_CSV_COLUMNS), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_text(staged_csv, buf.getvalue())

    checksum = compute_sha256_file(staged_csv)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": "ec2_pricing_refreshed.csv",
        "source_publisher": "Amazon Web Services",
        "source_urls": {
            "region_index": AWS_EC2_REGION_INDEX_URL,
            "offer_json": offer_url,
            "spot_pricing_api": "ec2:DescribeSpotPriceHistory (requires AWS IAM credentials; not invoked)",
        },
        "region": offer_meta.get("region", clean_region),
        "pricing_location": offer_meta.get("pricing_location", "UNKNOWN"),
        "pricing_scope": "single_region",
        "fetch_timestamp": fetch_ts,
        "last_successful_refresh_date": fetch_ts,
        "publication_or_effective_date": offer_meta.get("publication_date", "UNKNOWN"),
        "offer_version": offer_meta.get("offer_version", "UNKNOWN"),
        "disclaimer": str(payload.get("disclaimer") or "UNKNOWN") if isinstance(payload, dict) else "UNKNOWN",
        "download_size_bytes": dl_metrics.get("download_size_bytes"),
        "download_duration_ms": dl_metrics.get("download_duration_ms"),
        "record_count": summary.record_count,
        "checksum": checksum,
        "validation_status": summary.validation_status,
        "spot_pricing_available": summary.spot_pricing_available,
        "is_live_data": False,
        "is_mock_source": bool(is_mock_source),
        "quality": {
            "duplicate_count": summary.duplicate_count,
            "missing_on_demand_count": summary.missing_on_demand_count,
            "missing_reserved_count": summary.missing_reserved_count,
            "unpopulated_spot_count": summary.unpopulated_spot_count,
            "duplicate_skus_skipped": offer_meta.get("duplicate_skus_skipped", 0),
            "warnings": summary.warnings,
            "errors": summary.errors,
        },
        "license_terms": "AWS Price List Bulk API public pricing terms (Amazon Web Services)",
    }
    _atomic_write_text(staged_manifest, json.dumps(manifest, indent=2) + "\n")
    return {
        "staged_csv": str(staged_csv),
        "staged_manifest": str(staged_manifest),
        "manifest": manifest,
    }


def activate_staged_pricing(
    *,
    staging_dir: Path = DEFAULT_STAGING_DIR,
    active_csv_path: Path = DEFAULT_ACTIVE_CSV_PATH,
    active_manifest_path: Path = DEFAULT_ACTIVE_MANIFEST_PATH,
    backup_dir: Path = DEFAULT_BACKUP_DIR,
    expected_region: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Verify staged CSV + manifest integrity, region alignment, pricing source, and checksum,
    back up any previous active refreshed file, and atomically promote the staged dataset.
    Never modifies bundled `ec2_pricing_762.csv`.
    """
    with _acquire_refresh_lock(staging_dir / ".refresh.lock"):
        return _activate_staged_pricing_unlocked(
            staging_dir=staging_dir,
            active_csv_path=active_csv_path,
            active_manifest_path=active_manifest_path,
            backup_dir=backup_dir,
            expected_region=expected_region,
        )


def _activate_staged_pricing_unlocked(
    *,
    staging_dir: Path = DEFAULT_STAGING_DIR,
    active_csv_path: Path = DEFAULT_ACTIVE_CSV_PATH,
    active_manifest_path: Path = DEFAULT_ACTIVE_MANIFEST_PATH,
    backup_dir: Path = DEFAULT_BACKUP_DIR,
    expected_region: Optional[str] = None,
) -> Dict[str, Any]:
    staged_csv = staging_dir / "ec2_pricing_staged.csv"
    staged_manifest_path = staging_dir / "refresh_manifest.json"
    if not staged_csv.is_file() or not staged_manifest_path.is_file():
        raise RefreshValidationError("Staging CSV or manifest is missing; run staged refresh first.")

    manifest = json.loads(staged_manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise RefreshValidationError("Staged manifest must be a JSON object.")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise RefreshValidationError("Staged manifest schema_version mismatch.")
    if manifest.get("source_publisher") != "Amazon Web Services":
        raise RefreshValidationError("Staged manifest source_publisher is not Amazon Web Services.")

    man_region = str(manifest.get("region") or "").strip().lower()
    src_urls = manifest.get("source_urls") if isinstance(manifest.get("source_urls"), dict) else {}
    offer_url = str(src_urls.get("offer_json") or "")
    try:
        validate_official_aws_pricing_url(offer_url)
    except RefreshValidationError as exc:
        raise RefreshValidationError(f"Staged manifest invalid pricing source: {exc}") from exc
    if not man_region or f"/{man_region}/index.json" not in offer_url.lower():
        raise RefreshValidationError(
            f"Staged manifest region '{man_region}' disagrees with source URL '{offer_url}'."
        )
    if expected_region and man_region != expected_region.strip().lower():
        raise RefreshValidationError(
            f"Staged manifest region '{man_region}' mismatches requested region '{expected_region}'."
        )
    if manifest.get("validation_status") not in ("VALID", "VALID_WITH_WARNINGS"):
        raise RefreshValidationError("Staged manifest validation_status is not valid for activation.")

    expected_checksum = manifest.get("checksum")
    actual_checksum = compute_sha256_file(staged_csv)
    if not expected_checksum or actual_checksum != expected_checksum:
        raise RefreshValidationError(
            "Staged CSV checksum mismatch against refresh_manifest.json; aborting activation."
        )

    with staged_csv.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        cols = tuple(reader.fieldnames or ())
        rows = list(reader)
    summary = validate_refreshed_pricing_records(rows, columns=cols)
    if not summary.is_valid:
        raise RefreshValidationError(
            "Staged CSV failed activation validation: " + "; ".join(summary.errors[:5])
        )

    backup_created: Optional[str] = None
    if active_csv_path.exists():
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        bak_csv = backup_dir / f"{active_csv_path.stem}.{stamp}.csv"
        shutil.copy2(active_csv_path, bak_csv)
        if active_manifest_path.exists():
            bak_man = backup_dir / f"{active_manifest_path.stem}.{stamp}.json"
            shutil.copy2(active_manifest_path, bak_man)
        backup_created = str(bak_csv)

    _atomic_write_text(active_csv_path, staged_csv.read_text(encoding="utf-8"))
    activated_manifest = {
        **manifest,
        "dataset_name": active_csv_path.name,
        "checksum": compute_sha256_file(active_csv_path),
        "activated_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_text(active_manifest_path, json.dumps(activated_manifest, indent=2) + "\n")
    return {
        "activated_csv": str(active_csv_path),
        "activated_manifest": str(active_manifest_path),
        "backup_created": backup_created,
        "manifest": activated_manifest,
    }


def dry_run_status(
    *,
    region: str = DEFAULT_REGION,
    staging_dir: Path = DEFAULT_STAGING_DIR,
    active_csv_path: Path = DEFAULT_ACTIVE_CSV_PATH,
    active_manifest_path: Path = DEFAULT_ACTIVE_MANIFEST_PATH,
) -> Dict[str, Any]:
    """Offline dry-run summary: shows endpoints, active/staged state, zero network calls."""
    clean_region = str(region or DEFAULT_REGION).strip().lower()
    staged_manifest = staging_dir / "refresh_manifest.json"
    active_ok = active_csv_path.is_file() and active_manifest_path.is_file()
    return {
        "mode": "dry_run_offline",
        "network_calls_executed": False,
        "region": clean_region,
        "official_public_offer_url": AWS_EC2_OFFER_URL_TEMPLATE.format(region=clean_region),
        "spot_pricing_note": (
            "AWS EC2 Spot pricing requires authenticated ec2:DescribeSpotPriceHistory; "
            "bulk offer refresh keeps Spot values empty and excluded."
        ),
        "bundled_static_csv": str(BUNDLED_CSV_PATH),
        "staged_manifest_present": staged_manifest.is_file(),
        "active_refreshed_dataset_present": active_ok,
    }


def sync_active_pricing_to_postgres(
    *,
    active_csv_path: Path = DEFAULT_ACTIVE_CSV_PATH,
    active_manifest_path: Path = DEFAULT_ACTIVE_MANIFEST_PATH,
    dsn: Optional[str] = None,
) -> int:
    """
    Validate active refreshed CSV + manifest integrity and sync them cleanly into
    PostgreSQL (`ec2_pricing_records`, `ec2_pricing_metadata`, and `ec2_pricing` view).
    """
    if not active_csv_path.is_file() or not active_manifest_path.is_file():
        raise RefreshValidationError(
            "Active pricing CSV or active_manifest.json missing; run --fetch --activate first."
        )
    manifest = json.loads(active_manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or compute_sha256_file(active_csv_path) != manifest.get("checksum"):
        raise RefreshValidationError(
            "Active CSV checksum mismatch against active_manifest.json; aborting Postgres sync."
        )
    with active_csv_path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        cols = tuple(reader.fieldnames or ())
        rows = list(reader)
    summary = validate_refreshed_pricing_records(rows, columns=cols)
    if not summary.is_valid:
        raise RefreshValidationError(
            "Active CSV failed validation prior to Postgres sync: " + "; ".join(summary.errors[:5])
        )

    local_runtime_dir = str(ROOT_DIR / "code" / "local_runtime")
    if local_runtime_dir not in sys.path:
        sys.path.insert(0, local_runtime_dir)
    from shared_store import PostgresSharedStore, get_database_dsn_from_env  # noqa: E402

    target_dsn = dsn or get_database_dsn_from_env()
    if not target_dsn:
        raise RefreshValidationError("NEXAQUERY_DATABASE_URL(_FILE) is not configured for Postgres sync.")
    store = PostgresSharedStore(target_dsn)
    try:
        return store.sync_ec2_pricing_snapshot(rows, manifest)
    finally:
        store.close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Safe, staged EC2 pricing refresh pipeline using official AWS Bulk Price List."
    )
    parser.add_argument("--region", default=DEFAULT_REGION, help="AWS region code (default: us-east-1)")
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Explicitly download EC2 pricing JSON from AWS Price List Bulk API into staging/.",
    )
    parser.add_argument(
        "--activate",
        action="store_true",
        help="Validate staging/ checksums and promote into active refreshed dataset with backup.",
    )
    parser.add_argument(
        "--sync-postgres",
        action="store_true",
        help="Sync activated EC2 pricing CSV and manifest metadata into shared PostgreSQL.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="HTTP timeout seconds for AWS Bulk API fetch.",
    )
    args = parser.parse_args(argv)

    if not args.fetch and not args.activate and not args.sync_postgres:
        print(json.dumps(dry_run_status(region=args.region), indent=2))
        return 0

    try:
        if args.fetch:
            staged = stage_refreshed_pricing(region=args.region, timeout_seconds=args.timeout)
            print(json.dumps({"stage": "staged", "manifest": staged["manifest"]}, indent=2))
        if args.activate:
            act = activate_staged_pricing()
            print(json.dumps({"stage": "activated", "backup": act["backup_created"], "manifest": act["manifest"]}, indent=2))
        if args.sync_postgres:
            synced = sync_active_pricing_to_postgres()
            print(json.dumps({"stage": "synced_postgres", "rows_synced": synced}, indent=2))
    except (RefreshValidationError, TimeoutError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
