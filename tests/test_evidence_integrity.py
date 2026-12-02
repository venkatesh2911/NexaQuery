"""
Unit tests for NexaQuery Task 02.1: Evidence Integrity Foundation & Trace Extraction.

All fixtures in this file are explicitly synthetic test fixtures modeling
Bedrock Agent streaming completion and trace payloads. They do NOT represent
live AWS Bedrock Agent runtime integration.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

INVOKE_LAMBDA_DIR = (
    Path(__file__).resolve().parent.parent / "code" / "lambdas" / "invoke-lambda"
)
if str(INVOKE_LAMBDA_DIR) not in sys.path:
    sys.path.insert(0, str(INVOKE_LAMBDA_DIR))

from evidence import (  # noqa: E402
    EvidenceType,
    ValidationStatus,
    extract_sql_query,
    extract_trace_observations,
    format_legacy_source_string,
    validate_document_reference,
    validate_sql_observation,
)


def _kb_trace(refs):
    """Synthetic Bedrock Agent KB trace event."""
    return {
        "trace": {
            "orchestrationTrace": {
                "observation": {
                    "type": "KNOWLEDGE_BASE",
                    "knowledgeBaseLookupOutput": {"retrievedReferences": refs},
                }
            }
        }
    }


def _sql_trace(
    sql_query: str | None,
    answer_text: str,
    execution_status: str = "success",
    error_code: str | None = None,
    error_message: str | None = None,
):
    """Synthetic Bedrock Agent Action Group structured SQL trace event."""
    payload = {
        "execution_status": execution_status,
        "sql_query": sql_query,
        "returned_information": answer_text,
        "error_code": error_code,
        "error_message": error_message,
    }
    return {
        "trace": {
            "orchestrationTrace": {
                "observation": {
                    "type": "ACTION_GROUP",
                    "actionGroupInvocationOutput": {
                        "text": json.dumps(payload),
                    },
                }
            }
        }
    }


def _load_invoke_lambda_with_stub_boto3():
    boto3_mod = types.ModuleType("boto3")
    boto3_mod.client = MagicMock()
    boto3_mod.resource = MagicMock()
    with patch.dict(sys.modules, {"boto3": boto3_mod}):
        if str(INVOKE_LAMBDA_DIR) not in sys.path:
            sys.path.insert(0, str(INVOKE_LAMBDA_DIR))
        spec = importlib.util.spec_from_file_location(
            "invoke_lambda_index", INVOKE_LAMBDA_DIR / "index.py"
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
    return mod


class TestEvidenceIntegrity(unittest.TestCase):
    """18+ tests covering KB, SQL, hybrid, empty, partial, malformed, and validation cases."""

    def setUp(self) -> None:
        self.meta_map = {
            "s3://kb-bucket/doc1.txt": {
                "Topic": "EC2 Instance Types",
                "Url": "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/instance-types.html",
            },
            "s3://kb-bucket/doc2.txt": {
                "Topic": "EC2 Pricing Overview",
                "Url": "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-pricing.html",
            },
            "s3://kb-bucket/doc3.txt": {
                "Topic": "EC2 Burstable Instances",
                "Url": "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/burstable-performance-instances.html",
            },
        }
        self.resolver = lambda uri: self.meta_map.get(uri, {})

    def test_01_kb_only_response_with_valid_citations(self) -> None:
        traces = [
            _kb_trace(
                [
                    {
                        "location": {"s3Location": {"uri": "s3://kb-bucket/doc1.txt"}},
                        "content": {"text": "Amazon EC2 provides a wide selection of instance types."},
                    }
                ]
            )
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["kb_observations"], 1)
        self.assertEqual(summary["sql_observations"], 0)
        self.assertEqual(items[0].evidence_type, EvidenceType.DOCUMENT.value)
        self.assertEqual(items[0].validation_status, ValidationStatus.VALID.value)
        self.assertEqual(
            items[0].source_url,
            "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/instance-types.html",
        )
        legacy = format_legacy_source_string(items)
        self.assertIn("[EC2 Instance Types]", legacy)

    def test_02_sql_only_response_with_valid_observation(self) -> None:
        traces = [
            _sql_trace(
                "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing ORDER BY on_demand_hourly_price ASC LIMIT 1",
                "t3.nano costs $0.0052 per hour.",
            )
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["sql_observations"], 1)
        self.assertEqual(summary["kb_observations"], 0)
        self.assertEqual(items[0].evidence_type, EvidenceType.DATABASE.value)
        self.assertEqual(items[0].validation_status, ValidationStatus.VALID.value)
        self.assertIn("SELECT instance_name", items[0].sql_query_reference)
        self.assertIn("SELECT instance_name", format_legacy_source_string(items))

    def test_03_hybrid_response_preserves_both_kb_and_sql(self) -> None:
        traces = [
            _sql_trace(
                "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 5",
                "t3.micro is $0.0104 per hour.",
            ),
            _kb_trace(
                [
                    {
                        "location": {"s3Location": {"uri": "s3://kb-bucket/doc3.txt"}},
                        "content": {"text": "T3 instances are burstable general purpose."},
                    }
                ]
            ),
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["sql_observations"], 1)
        self.assertEqual(summary["kb_observations"], 1)
        legacy = format_legacy_source_string(items)
        self.assertIn("SELECT instance_name", legacy)
        self.assertIn("[EC2 Burstable Instances]", legacy)

    def test_04_multiple_kb_observations_in_one_trace(self) -> None:
        traces = [
            _kb_trace(
                [
                    {
                        "location": {"s3Location": {"uri": "s3://kb-bucket/doc1.txt"}},
                        "content": {"text": "Chunk 1"},
                    }
                ]
            ),
            _kb_trace(
                [
                    {
                        "location": {"s3Location": {"uri": "s3://kb-bucket/doc2.txt"}},
                        "content": {"text": "Chunk 2"},
                    }
                ]
            ),
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["kb_observations"], 2)
        self.assertEqual(
            [i.document_id for i in items],
            ["s3://kb-bucket/doc1.txt", "s3://kb-bucket/doc2.txt"],
        )

    def test_05_multiple_sql_observations_in_one_trace(self) -> None:
        traces = [
            _sql_trace(
                "SELECT instance_name FROM ec2_pricing LIMIT 5",
                "First query result",
            ),
            _sql_trace(
                "SELECT instance_name, number_vcpus FROM ec2_pricing ORDER BY number_vcpus DESC LIMIT 3",
                "Second query result",
            ),
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["sql_observations"], 2)
        self.assertEqual(len(items), 2)
        self.assertIn("First query result", items[0].content)
        self.assertIn("Second query result", items[1].content)

    def test_06_repeated_trace_events_do_not_overwrite_earlier_evidence(self) -> None:
        traces = [
            _sql_trace("SELECT instance_name FROM ec2_pricing LIMIT 1", "Result A"),
            _kb_trace(
                [
                    {
                        "location": {"s3Location": {"uri": "s3://kb-bucket/doc1.txt"}},
                        "content": {"text": "Doc A"},
                    }
                ]
            ),
            _sql_trace(
                "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing LIMIT 2",
                "Result B",
            ),
        ]
        items, _ = extract_trace_observations(traces, self.resolver)
        self.assertEqual(len(items), 3)
        self.assertEqual(items[0].evidence_type, EvidenceType.DATABASE.value)
        self.assertEqual(items[1].evidence_type, EvidenceType.DOCUMENT.value)
        self.assertEqual(items[2].evidence_type, EvidenceType.DATABASE.value)

    def test_07_empty_agent_response(self) -> None:
        mod = _load_invoke_lambda_with_stub_boto3()
        answer, source, items, summary = mod.get_agent_response_with_evidence(
            {"completion": []}, resolve_kb_metadata_fn=self.resolver
        )
        self.assertEqual(answer, "No response text was returned by the agent.")
        self.assertEqual(source, "")
        self.assertEqual(items, [])
        self.assertEqual(summary["sql_observations"], 0)

    def test_08_missing_trace_field(self) -> None:
        mod = _load_invoke_lambda_with_stub_boto3()
        answer, source, items, _ = mod.get_agent_response_with_evidence(
            {"completion": [{"chunk": {"bytes": b"Hello from agent"}}]},
            resolve_kb_metadata_fn=self.resolver,
        )
        self.assertEqual(answer, "Hello from agent")
        self.assertEqual(source, "")
        self.assertEqual(items, [])

    def test_09_no_kb_chunks_returned(self) -> None:
        traces = [_kb_trace([])]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(items, [])
        self.assertEqual(summary["kb_observations"], 0)

    def test_10_no_sql_observation_returned(self) -> None:
        traces = [
            {
                "trace": {
                    "orchestrationTrace": {
                        "observation": {
                            "type": "ACTION_GROUP",
                            "actionGroupInvocationOutput": {},
                        }
                    }
                }
            }
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(items, [])
        self.assertEqual(summary["sql_observations"], 0)

    def test_11_partial_response_kb_only_when_sql_fails(self) -> None:
        traces = [
            {
                "trace": {
                    "orchestrationTrace": {
                        "observation": {
                            "type": "ACTION_GROUP",
                            "actionGroupInvocationOutput": {
                                "text": "Source: AthenaGuard\nReturned information: I could not execute that query."
                            },
                        }
                    }
                }
            },
            _kb_trace(
                [
                    {
                        "location": {"s3Location": {"uri": "s3://kb-bucket/doc1.txt"}},
                        "content": {"text": "EC2 instance docs"},
                    }
                ]
            ),
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["kb_observations"], 1)
        self.assertEqual(summary["invalid_observations"], 1)
        legacy = format_legacy_source_string(items)
        self.assertIn("[EC2 Instance Types]", legacy)
        self.assertNotIn("AthenaGuard", legacy)

    def test_12_partial_response_sql_only_when_kb_empty(self) -> None:
        traces = [
            _kb_trace([]),
            _sql_trace("SELECT instance_name FROM ec2_pricing LIMIT 1", "t3.micro"),
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["sql_observations"], 1)
        self.assertEqual(summary["kb_observations"], 0)
        self.assertIn("SELECT instance_name", format_legacy_source_string(items))

    def test_13_multiple_valid_document_references_preserved(self) -> None:
        traces = [
            _kb_trace(
                [
                    {
                        "location": {"s3Location": {"uri": "s3://kb-bucket/doc1.txt"}},
                        "content": {"text": "Text 1"},
                    },
                    {
                        "location": {"s3Location": {"uri": "s3://kb-bucket/doc2.txt"}},
                        "content": {"text": "Text 2"},
                    },
                    {
                        "location": {"s3Location": {"uri": "s3://kb-bucket/doc3.txt"}},
                        "content": {"text": "Text 3"},
                    },
                ]
            )
        ]
        items, _ = extract_trace_observations(traces, self.resolver)
        self.assertEqual(len(items), 3)
        legacy = format_legacy_source_string(items)
        self.assertIn("1. [EC2 Instance Types]", legacy)
        self.assertIn("2. [EC2 Pricing Overview]", legacy)
        self.assertIn("3. [EC2 Burstable Instances]", legacy)

    def test_14_missing_document_reference_is_not_fabricated(self) -> None:
        traces = [
            _kb_trace(
                [
                    {
                        "location": {},
                        "content": {"text": "Orphan chunk without S3 URI"},
                    }
                ]
            )
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["invalid_observations"], 1)
        self.assertEqual(items[0].validation_status, ValidationStatus.INVALID.value)
        self.assertIsNone(items[0].source_url)
        self.assertEqual(format_legacy_source_string(items), "")

        status, _ = validate_document_reference(None, None, None)
        self.assertEqual(status, ValidationStatus.INVALID)

    def test_15_sql_reference_without_valid_observation_marked_invalid(self) -> None:
        ok, _ = validate_sql_observation("DROP TABLE ec2_pricing", "Source: DROP TABLE")
        self.assertFalse(ok)
        ok2, _ = validate_sql_observation(
            "SELECT instance_name FROM ec2_pricing LIMIT 1", ""
        )
        self.assertFalse(ok2)

    def test_16_similar_text_from_two_distinct_sources_not_deduplicated(self) -> None:
        identical_text = "Amazon EC2 provides resizable compute capacity in the cloud."
        traces = [
            _kb_trace(
                [
                    {
                        "location": {"s3Location": {"uri": "s3://kb-bucket/doc1.txt"}},
                        "content": {"text": identical_text},
                    },
                    {
                        "location": {"s3Location": {"uri": "s3://kb-bucket/doc2.txt"}},
                        "content": {"text": identical_text},
                    },
                ]
            )
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["kb_observations"], 2)
        self.assertEqual(len(items), 2)

    def test_17_malformed_trace_data_does_not_crash(self) -> None:
        malformed_traces = [
            None,
            "not-a-dict",
            {"trace": None},
            {"trace": {"orchestrationTrace": "bad"}},
            {"trace": {"orchestrationTrace": {"observation": None}}},
            {
                "trace": {
                    "orchestrationTrace": {
                        "observation": {
                            "type": "KNOWLEDGE_BASE",
                            "knowledgeBaseLookupOutput": {"retrievedReferences": "bad"},
                        }
                    }
                }
            },
        ]
        items, summary = extract_trace_observations(malformed_traces, self.resolver)
        self.assertEqual(items, [])
        self.assertEqual(summary["kb_observations"], 0)

    def test_18_existing_response_contract_compatible(self) -> None:
        mod = _load_invoke_lambda_with_stub_boto3()
        fake_stream = {
            "completion": [
                {"chunk": {"bytes": b"Part 1. "}},
                {"chunk": {"bytes": b"Part 2."}},
                {
                    "trace": _sql_trace(
                        "SELECT instance_name FROM ec2_pricing LIMIT 1",
                        "t3.micro",
                    )
                },
            ]
        }
        with (
            patch.dict(os.environ, {"NEXAQUERY_AUTH_REQUIRED": "true", "NEXAQUERY_CLOUD_IDP_CONFIGURED": "true"}),
            patch.object(mod, "_verify_cloud_request_identity", return_value=(True, "mock-cloud-user", "")),
            patch.object(mod, "invoke_agent", return_value=fake_stream),
        ):
            out = mod.lambda_handler(
                {"body": {"query": "cheapest?", "session_id": "s1"}}, None
            )

        self.assertIn("answer", out)
        self.assertIn("source", out)
        self.assertEqual(out["answer"], "Part 1. Part 2.")
        self.assertIn("SELECT instance_name", out["source"])
        self.assertIn("evidence", out)
        self.assertEqual(len(out["evidence"]), 1)
        self.assertEqual(out["evidence_summary"]["sql_observations"], 1)


class TestFailClosedSQLEvidenceValidation(unittest.TestCase):
    """
    Task 02.1.2 regression tests (synthetic fixtures):
    Verify blocked, failed, malformed, and prose-containing-SELECT observations
    cannot become valid database evidence, while genuine SQL and KB evidence
    continue to work.
    """

    def setUp(self) -> None:
        self.meta_map = {
            "s3://kb-bucket/doc1.txt": {
                "Topic": "EC2 Instance Types",
                "Url": "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/instance-types.html",
            }
        }
        self.resolver = lambda uri: self.meta_map.get(uri, {})

    def test_blocked_01_athena_guard_only_select_queries_permitted(self) -> None:
        body = (
            "\n            Source: AthenaGuard\n"
            "            Returned information: I could not execute that database query safely "
            "(SQL_VALIDATION_ERROR): Only SELECT queries are permitted.\n\n            "
        )
        self.assertIsNone(extract_sql_query(body))
        ok, _ = validate_sql_observation(extract_sql_query(body), body)
        self.assertFalse(ok)

        items, summary = extract_trace_observations(
            [{"trace": {"orchestrationTrace": {"observation": {"type": "ACTION_GROUP", "actionGroupInvocationOutput": {"text": body}}}}}],
            self.resolver,
        )
        self.assertEqual(summary["sql_observations"], 0)
        self.assertEqual(summary["invalid_observations"], 1)
        self.assertEqual(items[0].validation_status, ValidationStatus.INVALID.value)
        self.assertIsNone(items[0].sql_query_reference)
        self.assertEqual(format_legacy_source_string(items), "")

    def test_blocked_02_athena_guard_error_with_other_select_occurrence(self) -> None:
        body = (
            "Source: AthenaGuard\n"
            "Returned information: Blocked query. Please SELECT a valid column from ec2_pricing."
        )
        self.assertIsNone(extract_sql_query(body))
        ok, _ = validate_sql_observation(None, body)
        self.assertFalse(ok)

    def test_blocked_03_source_athena_guard(self) -> None:
        body = "Source: AthenaGuard\nReturned information: Query rejected."
        self.assertIsNone(extract_sql_query(body))
        self.assertFalse(validate_sql_observation("AthenaGuard", body)[0])

    def test_blocked_04_source_not_found(self) -> None:
        body = "Source: Not Found\nReturned information: I don't know enough."
        self.assertIsNone(extract_sql_query(body))
        self.assertFalse(validate_sql_observation("Not Found", body)[0])

    def test_blocked_05_source_doc_retrieval(self) -> None:
        body = "Source: Doc retrieval\nReturned information: Getting info from knowledgebase."
        self.assertIsNone(extract_sql_query(body))
        self.assertFalse(validate_sql_observation("Doc retrieval", body)[0])

    def test_blocked_06_empty_source_field(self) -> None:
        body = "Source:   \nReturned information: Some text."
        self.assertIsNone(extract_sql_query(body))
        self.assertFalse(validate_sql_observation("", body)[0])

    def test_blocked_07_missing_source_field(self) -> None:
        body = "Returned information: SELECT instance_name FROM ec2_pricing LIMIT 1"
        self.assertIsNone(extract_sql_query(body))
        self.assertFalse(validate_sql_observation("SELECT instance_name FROM ec2_pricing LIMIT 1", body)[0])

    def test_blocked_08_malformed_observation(self) -> None:
        body = "Random unformatted text without headers SELECT * FROM ec2_pricing"
        self.assertIsNone(extract_sql_query(body))
        self.assertFalse(validate_sql_observation(None, body)[0])

    def test_blocked_09_sql_like_text_only_in_returned_information(self) -> None:
        body = (
            "Source: Not Found\n"
            "Returned information: Try running SELECT instance_name FROM ec2_pricing LIMIT 5"
        )
        self.assertIsNone(extract_sql_query(body))
        self.assertFalse(
            validate_sql_observation(
                "SELECT instance_name FROM ec2_pricing LIMIT 5", body
            )[0]
        )

    def test_blocked_10_execution_failure_with_valid_looking_select_in_source(self) -> None:
        body = json.dumps(
            {
                "execution_status": "failed",
                "sql_query": "SELECT instance_name FROM ec2_pricing LIMIT 5",
                "returned_information": (
                    "I encountered an error while querying the database "
                    "(ATHENA_EXECUTION_ERROR): The database query failed during execution."
                ),
                "error_code": "ATHENA_EXECUTION_ERROR",
                "error_message": "The database query failed during execution.",
            }
        )
        self.assertIsNone(extract_sql_query(body))
        ok, _ = validate_sql_observation(
            "SELECT instance_name FROM ec2_pricing LIMIT 5", body
        )
        self.assertFalse(ok)

        items, summary = extract_trace_observations(
            [{"trace": {"orchestrationTrace": {"observation": {"type": "ACTION_GROUP", "actionGroupInvocationOutput": {"text": body}}}}}],
            self.resolver,
        )
        self.assertEqual(summary["sql_observations"], 0)
        self.assertEqual(summary["invalid_observations"], 1)
        self.assertEqual(items[0].validation_status, ValidationStatus.INVALID.value)
        self.assertEqual(format_legacy_source_string(items), "")

    def test_blocked_11_sql_validation_failure_in_returned_info(self) -> None:
        body = (
            "Source: SELECT instance_name FROM ec2_pricing LIMIT 5\n"
            "Returned information: SQL_VALIDATION_ERROR: query blocked."
        )
        ok, _ = validate_sql_observation(extract_sql_query(body), body)
        self.assertFalse(ok)

    def test_blocked_12_arbitrary_prose_containing_select(self) -> None:
        body = (
            "Source: SELECT the best option for your workload\n"
            "Returned information: t3.micro is a good fit."
        )
        self.assertIsNone(extract_sql_query(body))
        self.assertFalse(
            validate_sql_observation(
                "SELECT the best option for your workload", body
            )[0]
        )

    def test_success_13_genuine_select_observation(self) -> None:
        body = json.dumps(
            {
                "execution_status": "success",
                "sql_query": "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing ORDER BY on_demand_hourly_price ASC LIMIT 1",
                "returned_information": "According to the latest information, t3.nano costs \\$0.0052 per hour.",
                "error_code": None,
                "error_message": None,
            }
        )
        q = extract_sql_query(body)
        self.assertEqual(
            q,
            "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing ORDER BY on_demand_hourly_price ASC LIMIT 1",
        )
        ok, _ = validate_sql_observation(q, body)
        self.assertTrue(ok)

    def test_success_14_multiple_returned_rows(self) -> None:
        body = json.dumps(
            {
                "execution_status": "success",
                "sql_query": "SELECT instance_name, number_vcpus FROM ec2_pricing ORDER BY number_vcpus DESC LIMIT 3",
                "returned_information": (
                    "Top instances:\n"
                    "1. u-24tb1.metal (448 vCPUs)\n"
                    "2. u-18tb1.metal (448 vCPUs)\n"
                    "3. u-12tb1.metal (448 vCPUs)"
                ),
                "error_code": None,
                "error_message": None,
            }
        )
        items, summary = extract_trace_observations(
            [{"trace": {"orchestrationTrace": {"observation": {"type": "ACTION_GROUP", "actionGroupInvocationOutput": {"text": body}}}}}],
            self.resolver,
        )
        self.assertEqual(summary["sql_observations"], 1)
        self.assertEqual(items[0].validation_status, ValidationStatus.VALID.value)
        self.assertIn("u-24tb1.metal", items[0].content)

    def test_success_15_whitespace_and_multiline_sql_variations(self) -> None:
        body = json.dumps(
            {
                "execution_status": "success",
                "sql_query": (
                    "  SELECT instance_name,\n"
                    "    on_demand_hourly_price\n"
                    "  FROM ec2_pricing\n"
                    "  WHERE number_vcpus >= 4\n"
                    "  LIMIT 5  "
                ),
                "returned_information": "Found 5 matching instances.",
                "error_code": None,
                "error_message": None,
            }
        )
        q = extract_sql_query(body)
        self.assertIsNotNone(q)
        self.assertTrue(validate_sql_observation(q, body)[0])

    def test_success_16_hybrid_preserves_valid_sql_and_kb(self) -> None:
        traces = [
            _sql_trace(
                "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing LIMIT 2",
                "t3.micro is $0.0104/hr.",
            ),
            _kb_trace(
                [
                    {
                        "location": {"s3Location": {"uri": "s3://kb-bucket/doc1.txt"}},
                        "content": {"text": "EC2 instance types guide."},
                    }
                ]
            ),
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["sql_observations"], 1)
        self.assertEqual(summary["kb_observations"], 1)
        legacy = format_legacy_source_string(items)
        self.assertIn("SELECT instance_name", legacy)
        self.assertIn("1. [EC2 Instance Types]", legacy)

    def test_integrity_17_to_20_invalid_sql_excluded_valid_kb_and_multi_preserved(self) -> None:
        traces = [
            _sql_trace(
                None,
                "I could not execute that database query safely (SQL_VALIDATION_ERROR): Only SELECT queries are permitted.",
                execution_status="blocked",
                error_code="SQL_VALIDATION_ERROR",
                error_message="Only SELECT queries are permitted.",
            ),
            _sql_trace(
                "SELECT instance_name FROM ec2_pricing LIMIT 1",
                "t3.nano is $0.0052/hr.",
            ),
            _kb_trace(
                [
                    {
                        "location": {"s3Location": {"uri": "s3://kb-bucket/doc1.txt"}},
                        "content": {"text": "EC2 instance types guide."},
                    }
                ]
            ),
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["invalid_observations"], 1)
        self.assertEqual(summary["sql_observations"], 1)
        self.assertEqual(summary["kb_observations"], 1)
        legacy = format_legacy_source_string(items)
        self.assertIn("SELECT instance_name FROM ec2_pricing LIMIT 1", legacy)
        self.assertIn("1. [EC2 Instance Types]", legacy)
        self.assertNotIn("Only SELECT queries are permitted", legacy)


class TestStructuredSQLExecutionStatus(unittest.TestCase):
    """
    Task 02.1.3 regression tests (synthetic fixtures):
    Verify structured execution_status contract (`success`, `blocked`, `failed`)
    and fail-closed handling for missing, unknown, malformed, or legacy text-only
    observations.
    """

    def setUp(self) -> None:
        self.meta_map = {
            "s3://kb-bucket/doc1.txt": {
                "Topic": "EC2 Instance Types",
                "Url": "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/instance-types.html",
            }
        }
        self.resolver = lambda uri: self.meta_map.get(uri, {})

    def test_01_structured_success_produces_valid_evidence(self) -> None:
        traces = [
            _sql_trace(
                "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing LIMIT 1",
                "t3.nano costs $0.0052/hr.",
                execution_status="success",
            )
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["sql_observations"], 1)
        self.assertEqual(items[0].validation_status, ValidationStatus.VALID.value)
        self.assertEqual(
            items[0].sql_query_reference,
            "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing LIMIT 1",
        )

    def test_02_structured_blocked_produces_invalid_evidence(self) -> None:
        traces = [
            _sql_trace(
                None,
                "Query blocked.",
                execution_status="blocked",
                error_code="SQL_VALIDATION_ERROR",
                error_message="Only SELECT queries are permitted.",
            )
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["sql_observations"], 0)
        self.assertEqual(summary["invalid_observations"], 1)
        self.assertEqual(items[0].validation_status, ValidationStatus.INVALID.value)
        self.assertIsNone(items[0].sql_query_reference)

    def test_03_structured_failed_produces_invalid_evidence(self) -> None:
        traces = [
            _sql_trace(
                "SELECT instance_name FROM ec2_pricing LIMIT 5",
                "Database execution failed.",
                execution_status="failed",
                error_code="ATHENA_EXECUTION_ERROR",
                error_message="The database query failed during execution.",
            )
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["sql_observations"], 0)
        self.assertEqual(summary["invalid_observations"], 1)
        self.assertEqual(items[0].validation_status, ValidationStatus.INVALID.value)
        self.assertEqual(format_legacy_source_string(items), "")

    def test_04_missing_execution_status_fails_closed(self) -> None:
        body = json.dumps(
            {
                "sql_query": "SELECT instance_name FROM ec2_pricing LIMIT 1",
                "returned_information": "t3.micro",
            }
        )
        self.assertIsNone(extract_sql_query(body))
        self.assertFalse(
            validate_sql_observation("SELECT instance_name FROM ec2_pricing LIMIT 1", body)[0]
        )

    def test_05_unknown_execution_status_fails_closed(self) -> None:
        body = json.dumps(
            {
                "execution_status": "generated_only",
                "sql_query": "SELECT instance_name FROM ec2_pricing LIMIT 1",
                "returned_information": "t3.micro",
            }
        )
        self.assertIsNone(extract_sql_query(body))
        self.assertFalse(
            validate_sql_observation("SELECT instance_name FROM ec2_pricing LIMIT 1", body)[0]
        )

    def test_06_malformed_structured_metadata_fails_closed(self) -> None:
        body = "{execution_status: success, broken json"
        self.assertIsNone(extract_sql_query(body))
        self.assertFalse(
            validate_sql_observation("SELECT instance_name FROM ec2_pricing LIMIT 1", body)[0]
        )

    def test_07_generated_select_without_execution_status_not_valid(self) -> None:
        body = json.dumps({"sql_query": "SELECT instance_name FROM ec2_pricing LIMIT 5"})
        self.assertIsNone(extract_sql_query(body))
        self.assertFalse(
            validate_sql_observation("SELECT instance_name FROM ec2_pricing LIMIT 5", body)[0]
        )

    def test_08_and_09_athena_guard_rejection_and_db_exception_invalid(self) -> None:
        blocked = _sql_trace(
            "SELECT instance_name FROM ec2_pricing LIMIT 1",
            "Blocked",
            execution_status="blocked",
            error_code="SQL_VALIDATION_ERROR",
            error_message="Rejected",
        )
        failed = _sql_trace(
            "SELECT instance_name FROM ec2_pricing LIMIT 1",
            "Failed",
            execution_status="failed",
            error_code="ATHENA_PERMISSION_ERROR",
            error_message="AccessDenied",
        )
        items, summary = extract_trace_observations([blocked, failed], self.resolver)
        self.assertEqual(summary["sql_observations"], 0)
        self.assertEqual(summary["invalid_observations"], 2)
        self.assertEqual(format_legacy_source_string(items), "")

    def test_10_successful_execution_with_empty_result_preserved(self) -> None:
        traces = [
            _sql_trace(
                "SELECT instance_name FROM ec2_pricing WHERE number_vcpus > 9999 LIMIT 5",
                "",
                execution_status="success",
            )
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["sql_observations"], 1)
        self.assertEqual(items[0].validation_status, ValidationStatus.VALID.value)
        self.assertEqual(items[0].content, "")

    def test_11_valid_query_with_unrelated_error_text_in_returned_info_rejected(self) -> None:
        body = json.dumps(
            {
                "execution_status": "success",
                "sql_query": "SELECT instance_name FROM ec2_pricing LIMIT 5",
                "returned_information": "ATHENA_EXECUTION_ERROR: query failed",
                "error_code": None,
                "error_message": None,
            }
        )
        self.assertFalse(
            validate_sql_observation("SELECT instance_name FROM ec2_pricing LIMIT 5", body)[0]
        )

    def test_12_and_13_valid_kb_survives_blocked_and_failed_sql(self) -> None:
        traces = [
            _sql_trace(None, "Blocked", execution_status="blocked", error_code="SQL_VALIDATION_ERROR"),
            _sql_trace(None, "Failed", execution_status="failed", error_code="ATHENA_EXECUTION_ERROR"),
            _kb_trace(
                [
                    {
                        "location": {"s3Location": {"uri": "s3://kb-bucket/doc1.txt"}},
                        "content": {"text": "EC2 instance types."},
                    }
                ]
            ),
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["kb_observations"], 1)
        self.assertEqual(summary["sql_observations"], 0)
        self.assertIn("1. [EC2 Instance Types]", format_legacy_source_string(items))

    def test_14_and_15_multiple_sql_and_hybrid_kb_sql_preserved(self) -> None:
        traces = [
            _sql_trace("SELECT instance_name FROM ec2_pricing LIMIT 1", "t3.nano"),
            _sql_trace("SELECT instance_name, number_vcpus FROM ec2_pricing LIMIT 2", "u-24tb1.metal"),
            _kb_trace(
                [
                    {
                        "location": {"s3Location": {"uri": "s3://kb-bucket/doc1.txt"}},
                        "content": {"text": "EC2 docs."},
                    }
                ]
            ),
        ]
        items, summary = extract_trace_observations(traces, self.resolver)
        self.assertEqual(summary["sql_observations"], 2)
        self.assertEqual(summary["kb_observations"], 1)
        legacy = format_legacy_source_string(items)
        self.assertIn("SELECT instance_name FROM ec2_pricing LIMIT 1", legacy)
        self.assertIn("SELECT instance_name, number_vcpus FROM ec2_pricing LIMIT 2", legacy)
        self.assertIn("1. [EC2 Instance Types]", legacy)

    def test_17_legacy_text_only_sql_cannot_become_valid_without_execution_proof(self) -> None:
        legacy_body = (
            "Source: SELECT instance_name FROM ec2_pricing LIMIT 1\n"
            "Returned information: t3.nano costs $0.0052/hr."
        )
        self.assertIsNone(extract_sql_query(legacy_body))
        ok, _ = validate_sql_observation(
            "SELECT instance_name FROM ec2_pricing LIMIT 1", legacy_body
        )
        self.assertFalse(ok)

        items, summary = extract_trace_observations(
            [
                {
                    "trace": {
                        "orchestrationTrace": {
                            "observation": {
                                "type": "ACTION_GROUP",
                                "actionGroupInvocationOutput": {"text": legacy_body},
                            }
                        }
                    }
                }
            ],
            self.resolver,
        )
        self.assertEqual(summary["sql_observations"], 0)
        self.assertEqual(summary["invalid_observations"], 1)
        self.assertEqual(items[0].validation_status, ValidationStatus.INVALID.value)
        self.assertIsNone(items[0].sql_query_reference)
        self.assertEqual(format_legacy_source_string(items), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
