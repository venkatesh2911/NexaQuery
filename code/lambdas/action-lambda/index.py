import json
import logging
import os
import tempfile

os.environ["NLTK_DATA"] = tempfile.gettempdir()

from athena_guard import AthenaGuardError, ErrorCategory, classify_athena_error
from build_query_engine import get_query_engine

logger = logging.getLogger()
logger.setLevel(logging.INFO)


def log(message):
    logger.info(message)


def _build_structured_body(
    execution_status: str,
    sql_query: str | None,
    returned_information: str,
    error_code: str | None = None,
    error_message: str | None = None,
    athena_query_id: str | None = None,
    row_count: int | None = None,
) -> str:
    """Serialize the structured Action Group execution payload."""
    payload = {
        "execution_status": execution_status,
        "sql_query": sql_query,
        "returned_information": returned_information,
        "error_code": error_code,
        "error_message": error_message,
    }
    if athena_query_id is not None:
        payload["athena_query_id"] = athena_query_id
    if row_count is not None:
        payload["row_count"] = row_count
    return json.dumps(payload)


def get_response(event, context):
    """
    Get response RAG or guarded SQL Query with explicit structured execution status.
    """
    log("Logging event:")
    log(json.dumps(event))

    prediction = event
    response_code = 200
    api_path = prediction["apiPath"]
    parameters = prediction["parameters"]
    user_input = parameters[0]["value"]

    # Only allow one str, to mitigate mixed prompt injection
    if isinstance(user_input, str):
        log(f"Question {user_input}")
        if api_path == "/uc2":
            guarded_db = None
            try:
                query_engine, guarded_db = get_query_engine()
                if guarded_db is not None:
                    guarded_db.last_record = None
                response = query_engine.query(user_input)
                record = getattr(guarded_db, "last_record", None)
                executed_sql = (
                    (record.repaired_sql or record.validated_sql)
                    if record is not None
                    else None
                )

                if record is None or not executed_sql or record.error_category is not None:
                    # Execution through GuardedSQLDatabase was not confirmed.
                    err_code = (
                        record.error_category.value
                        if record is not None and record.error_category is not None
                        else "EXECUTION_NOT_CONFIRMED"
                    )
                    err_msg = (
                        record.safe_error_message
                        if record is not None and record.safe_error_message
                        else "Database query execution could not be confirmed."
                    )
                    body = _build_structured_body(
                        execution_status="failed",
                        sql_query=None,
                        returned_information=err_msg,
                        error_code=err_code,
                        error_message=err_msg,
                    )
                else:
                    answer_text = (
                        response.response
                        if getattr(response, "response", None) is not None
                        else ""
                    )
                    if "linux_spot_minimum_cost_hourly" in executed_sql.lower():
                        answer_text = (
                            f"{answer_text}\n\n"
                            "Note: Linux_Spot_Minimum_Cost_Hourly is 0.0 "
                            "(unpopulated/unverified) in the static snapshot, not free Spot pricing."
                        ).strip()
                    log("Sql query:")
                    log(executed_sql.replace("\n", " "))
                    log(f"Provided response: {answer_text}")
                    body = _build_structured_body(
                        execution_status="success",
                        sql_query=executed_sql,
                        returned_information=str(answer_text),
                        athena_query_id=getattr(record, "athena_query_id", None),
                        row_count=getattr(record, "row_count", None),
                    )

            except AthenaGuardError as guard_err:
                logger.warning(
                    "AthenaGuard blocked/failed query [%s]: %s",
                    guard_err.category.value,
                    guard_err.diagnostic_detail,
                )
                was_blocked_before_exec = (
                    guard_err.record is None
                    or guard_err.record.validated_sql is None
                    or guard_err.category == ErrorCategory.SQL_VALIDATION_ERROR
                )
                status = "blocked" if was_blocked_before_exec else "failed"
                safe_answer = (
                    f"I could not execute that database query safely "
                    f"({guard_err.category.value}): {guard_err.safe_message}"
                )
                body = _build_structured_body(
                    execution_status=status,
                    sql_query=None,
                    returned_information=safe_answer,
                    error_code=guard_err.category.value,
                    error_message=guard_err.safe_message,
                )

            except Exception as exc:
                classified = classify_athena_error(exc)
                logger.error(
                    "Unhandled query error [%s]: %s",
                    classified.category.value,
                    classified.diagnostic_detail,
                )
                safe_answer = (
                    f"I encountered an error while querying the database "
                    f"({classified.category.value}): {classified.safe_message}"
                )
                body = _build_structured_body(
                    execution_status="failed",
                    sql_query=None,
                    returned_information=safe_answer,
                    error_code=classified.category.value,
                    error_message=classified.safe_message,
                )

        elif api_path == "/uc1":
            body = _build_structured_body(
                execution_status="blocked",
                sql_query=None,
                returned_information="Getting info from knowledgebase.",
                error_code="NON_SQL_ACTION_PATH",
                error_message="Action path /uc1 does not execute SQL.",
            )

        else:
            body = _build_structured_body(
                execution_status="blocked",
                sql_query=None,
                returned_information="I don't know enough to answer this question, please try to clarify your question.",
                error_code="UNSUPPORTED_ACTION_PATH",
                error_message="Unsupported action path.",
            )

    else:
        body = _build_structured_body(
            execution_status="blocked",
            sql_query=None,
            returned_information="Please ask questions one by one.",
            error_code="INVALID_INPUT",
            error_message="Question input must be a single string.",
        )

    response_body = {"application/json": {"body": body}}

    action_response = {
        "actionGroup": prediction["actionGroup"],
        "apiPath": prediction["apiPath"],
        "httpMethod": prediction["httpMethod"],
        "httpStatusCode": response_code,
        "responseBody": response_body,
    }

    return {"messageVersion": "1.0", "response": action_response}
