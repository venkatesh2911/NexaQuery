from __future__ import annotations

import csv
import json
import logging
import re
from typing import Any, Callable, Dict, Optional, Tuple

from llama_index.core import Settings, SQLDatabase, VectorStoreIndex
from llama_index.core.indices.struct_store import SQLTableRetrieverQueryEngine
from llama_index.core.objects import ObjectIndex, SQLTableNodeMapping, SQLTableSchema
from llama_index.core.prompts import Prompt, PromptTemplate
from llama_index.core.schema import TextNode
from llama_index.embeddings.bedrock import BedrockEmbedding
from sqlalchemy import create_engine

from athena_guard import (
    AthenaGuard,
    AthenaGuardConfig,
    ClassifiedError,
    ExecutionRecord,
)
from connections import Connections
from prompt_templates import (
    RESPONSE_TEMPLATE_STR,
    SQL_REPAIR_TEMPLATE_STR,
    SQL_TEMPLATE_STR,
    table_details,
)

# Set up logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

_QUERY_ENGINE: Optional[SQLTableRetrieverQueryEngine] = None
_OBJ_INDEX: Optional[ObjectIndex] = None
_GUARDED_DB: Optional["GuardedSQLDatabase"] = None
_FEW_SHOT_CACHE: Optional[Tuple[Any, Dict[str, Dict[str, str]]]] = None


def _strip_sql_fences(raw_sql: str) -> str:
    """Remove optional markdown code fences returned by an LLM."""
    cleaned = raw_sql.strip()
    match = re.match(r"^```(?:sql)?\s*(.*?)\s*```$", cleaned, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return cleaned


def build_llm_repair_fn(llm: Any) -> Callable[[str, ClassifiedError], str]:
    """Create a single-step SQL repair callback backed by the configured LLM."""

    def _repair(failed_sql: str, classified_error: ClassifiedError) -> str:
        prompt = SQL_REPAIR_TEMPLATE_STR.format(
            failed_sql=failed_sql,
            error_category=classified_error.category.value,
            error_details=classified_error.safe_message,
        )
        completion = llm.complete(prompt)
        text = getattr(completion, "text", str(completion))
        return _strip_sql_fences(text)

    return _repair


class GuardedSQLDatabase(SQLDatabase):
    """
    SQLDatabase subclass that enforces AthenaGuard validation, allow-listing,
    query limits, and single-attempt controlled repair on every SQL execution.
    """

    def __init__(
        self,
        *args: Any,
        guard: Optional[AthenaGuard] = None,
        repair_fn: Optional[Callable[[str, ClassifiedError], str]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.guard = guard or AthenaGuard()
        self.repair_fn = repair_fn
        self.last_record: Optional[ExecutionRecord] = None

    def run_sql(self, command: str) -> Tuple[str, Dict[str, Any]]:
        """
        Validate SQL with AthenaGuard before delegating to SQLDatabase.run_sql.
        Matches llama-index-core SQLDatabase.run_sql(self, command: str) -> Tuple[str, Dict].
        """
        self.last_record = None
        result, record = self.guard.execute_with_repair(
            sql=command,
            execute_fn=super().run_sql,
            repair_fn=self.repair_fn,
        )
        self.last_record = record
        return result  # type: ignore[return-value]


def create_sql_engine():
    """
    Connects to Amazon Athena using the enforced WorkGroup.

    Returns:
        engine (sqlalchemy.engine.base.Engine): SQLAlchemy engine.
    """
    s3_staging_dir = Connections.get_athena_bucket_name()
    region = Connections.get_region_name()
    database = Connections.get_text2sql_database()
    workgroup = Connections.get_athena_workgroup()
    conn_url = (
        f"awsathena+rest://athena.{region}.amazonaws.com/{database}"
        f"?s3_staging_dir=s3://{s3_staging_dir}&work_group={workgroup}"
    )
    engine = create_engine(conn_url)
    return engine


def get_few_shot_retriever(fewshot_examples_path: str):
    """
    Creates a few-shot retriever from a CSV file.
    """
    with open(fewshot_examples_path, newline="", encoding="utf-8-sig") as csvfile:
        reader = csv.DictReader(csvfile)
        data_dict: Dict[str, Dict[str, str]] = {}
        few_shot_nodes = []
        for row in reader:
            data_dict[row["example_input_question"]] = row
            few_shot_nodes.append(
                TextNode(text=json.dumps(row["example_input_question"]))
            )

    embed_model = BedrockEmbedding(
        client=Connections.get_bedrock_client(), model_name="amazon.titan-embed-text-v2:0"
    )
    Settings.embed_model = embed_model

    few_shot_index = VectorStoreIndex(few_shot_nodes)
    few_shot_retriever = few_shot_index.as_retriever(similarity_top_k=2)
    return few_shot_retriever, data_dict


def _get_few_shot_cache():
    global _FEW_SHOT_CACHE
    if _FEW_SHOT_CACHE is None:
        _FEW_SHOT_CACHE = get_few_shot_retriever(
            Connections.get_fewshot_examples_path()
        )
    return _FEW_SHOT_CACHE


def few_shot_examples_fn(**kwargs):
    """Retrieves few-shot examples for the text-to-SQL prompt."""
    few_shot_retriever, data_dict = _get_few_shot_cache()
    question = kwargs["query_str"]
    retrieved_nodes = few_shot_retriever.retrieve(question)
    result_strs = []
    for n in retrieved_nodes:
        logger.info(f"Few shots node:\n {n}")
        content = json.loads(n.get_content())
        raw_dict = data_dict[content]
        example = [f"{k.capitalize()}: {raw_dict[k]}" for k in raw_dict.keys()]
        result_strs.append("\n".join(example))

    example_set = "\n\n".join(result_strs) if result_strs else "No example set provided"
    logger.info("Example set provided:")
    logger.info(example_set)
    return example_set


SQL_PROMPT = PromptTemplate(
    SQL_TEMPLATE_STR,
    function_mappings={
        "few_shot_examples": few_shot_examples_fn,
    },
)

RESPONSE_PROMPT = Prompt(RESPONSE_TEMPLATE_STR)


def create_query_engine(
    model_name: str = "Sonnet46",
    sql_prompt: PromptTemplate = SQL_PROMPT,
    response_prompt: Prompt = RESPONSE_PROMPT,
):
    """
    Generates a guarded query engine and object index for answering questions
    using SQL retrieval with AthenaGuard enforcement.
    """
    engine = create_sql_engine()
    embed_model = BedrockEmbedding(
        client=Connections.get_bedrock_client(), model_name="amazon.titan-embed-text-v2:0"
    )
    llm = Connections.get_bedrock_llm(model_name=model_name, max_tokens=1024)

    Settings.embed_model = embed_model
    Settings.llm = llm

    guard_config = AthenaGuardConfig.from_env(
        database_name=Connections.get_text2sql_database()
    )
    guard = AthenaGuard(config=guard_config)
    repair_fn = build_llm_repair_fn(llm)

    sql_database = GuardedSQLDatabase(
        engine,
        sample_rows_in_table_info=2,
        guard=guard,
        repair_fn=repair_fn,
    )

    table_node_mapping = SQLTableNodeMapping(sql_database)
    table_schema_objs = []
    tables = list(sql_database._all_tables)
    for table in tables:
        table_schema_objs.append(
            SQLTableSchema(table_name=table, context_str=table_details[table])
        )

    obj_index = ObjectIndex.from_objects(
        table_schema_objs,
        table_node_mapping,
        VectorStoreIndex,
    )

    query_engine = SQLTableRetrieverQueryEngine(
        sql_database,
        obj_index.as_retriever(similarity_top_k=5),
        text_to_sql_prompt=sql_prompt,
        response_synthesis_prompt=response_prompt,
    )
    return query_engine, obj_index, sql_database


def get_query_engine() -> Tuple[SQLTableRetrieverQueryEngine, GuardedSQLDatabase]:
    """Lazily initialize and return the singleton guarded query engine."""
    global _QUERY_ENGINE, _OBJ_INDEX, _GUARDED_DB
    if _QUERY_ENGINE is None or _GUARDED_DB is None:
        _QUERY_ENGINE, _OBJ_INDEX, _GUARDED_DB = create_query_engine()
    return _QUERY_ENGINE, _GUARDED_DB
