"""
Lazy AWS and Bedrock connection helpers for action-lambda.

Avoids reading required Lambda environment variables or creating boto3 clients
at module import time so local unit testing and module inspection work cleanly.
"""

from __future__ import annotations

import os
from typing import Any

import boto3
from llama_index.llms.bedrock import Bedrock


class ConfigurationError(RuntimeError):
    """Raised when a required runtime environment variable is missing or empty."""


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if value is None or not value.strip():
        raise ConfigurationError(
            f"Missing required environment variable '{name}'."
        )
    return value.strip()


class Connections:
    """Lazy accessors for Lambda environment configuration and AWS clients."""

    _s3_resource: Any = None
    _bedrock_client: Any = None

    # Cross-region inference profile IDs required for Claude 4.x/Opus/Fable models
    # (no on-demand single-region support)
    MODELID_MAPPING = {
        "Opus48": ("us.anthropic.claude-opus-4-8", 1000000),
        "Fable5": ("us.anthropic.claude-fable-5", 1000000),
        "Sonnet46": ("us.anthropic.claude-sonnet-4-6", 200000),
        "Sonnet45": ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", 200000),
        "Haiku45": ("us.anthropic.claude-haiku-4-5-20251001-v1:0", 200000),
        "Titan": ("amazon.titan-tg1-large", 8000),
    }

    # Newer Claude models reject an explicit temperature of 0: Opus 4.8 returns
    # "`temperature` is deprecated for this model" and Fable 5 requires
    # temperature to be 1.0 or unset. llama-index's Bedrock class makes
    # temperature a required field, so it must be pinned to 1.0 for these models
    # rather than omitted. Older models keep temperature=0 for deterministic
    # text-to-SQL output.
    # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-opus-4-8.html
    FIXED_TEMPERATURE_MODELS = {"Opus48": 1.0, "Fable5": 1.0}

    @classmethod
    def get_region_name(cls) -> str:
        return _require_env("AWS_REGION")

    @classmethod
    def get_athena_bucket_name(cls) -> str:
        return _require_env("ATHENA_BUCKET_NAME")

    @classmethod
    def get_athena_workgroup(cls) -> str:
        return _require_env("ATHENA_WORKGROUP")

    @classmethod
    def get_text2sql_database(cls) -> str:
        return _require_env("TEXT2SQL_DATABASE")

    @classmethod
    def get_log_level(cls) -> str:
        return os.environ.get("LOG_LEVEL", "INFO").strip() or "INFO"

    @classmethod
    def get_fewshot_examples_path(cls) -> str:
        return _require_env("FEWSHOT_EXAMPLES_PATH")

    @classmethod
    def get_s3_resource(cls) -> Any:
        if cls._s3_resource is None:
            cls._s3_resource = boto3.resource("s3", region_name=cls.get_region_name())
        return cls._s3_resource

    @classmethod
    def get_bedrock_client(cls) -> Any:
        if cls._bedrock_client is None:
            cls._bedrock_client = boto3.client(
                "bedrock-runtime", region_name=cls.get_region_name()
            )
        return cls._bedrock_client

    @classmethod
    def get_bedrock_llm(cls, model_name: str = "Opus48", max_tokens: int = 256) -> Bedrock:
        entry = cls.MODELID_MAPPING.get(model_name)
        if not entry:
            raise ValueError(
                f"Unknown model: {model_name}. Available: {list(cls.MODELID_MAPPING.keys())}"
            )

        model_id, context_size = entry
        temperature = cls.FIXED_TEMPERATURE_MODELS.get(model_name, 0)
        return Bedrock(
            model=model_id,
            aws_region_name=cls.get_region_name(),
            max_tokens=max_tokens,
            temperature=temperature,
            context_size=context_size,
        )
