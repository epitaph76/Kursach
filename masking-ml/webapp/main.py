from __future__ import annotations

from datetime import date, datetime
import hmac
import os
from pathlib import Path
import secrets
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, field_validator
import psycopg
from psycopg import sql

from postgres_bridge import (
    apply_recommendations,
    apply_strategy_overrides,
    publish,
    recommend_request,
    scan_table,
)
from v4_masking import RECIPIENT_ROLES


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent / "v4" / "results"
DEFAULT_DSN = "postgresql://postgres:coursework_dev_only@127.0.0.1:55432/coursework"
ADMIN_TOKEN = secrets.token_urlsafe(32)

app = FastAPI(
    title="MaskLab",
    description="Local administrator dashboard for the PostgreSQL masking coursework",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


class RecommendationBody(BaseModel):
    table: str
    mode: Literal["dynamic", "static"]
    recipient_role: str
    sensitive_columns: list[str] = Field(min_length=1)

    @field_validator("recipient_role")
    @classmethod
    def valid_role(cls, value: str) -> str:
        if value not in RECIPIENT_ROLES:
            raise ValueError("unsupported recipient role")
        return value


class ApplyBody(BaseModel):
    payload: dict[str, Any]
    strategy_overrides: dict[str, str] = Field(default_factory=dict)


class PublishBody(BaseModel):
    source_table: str
    mode: Literal["dynamic", "static"]
    target: str = Field(min_length=1, max_length=63, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    rule_version: int = Field(ge=1)


def dsn() -> str:
    return os.environ.get("COURSEWORK_DATABASE_URL", DEFAULT_DSN)


def connect() -> psycopg.Connection[Any]:
    return psycopg.connect(dsn(), connect_timeout=5)


def require_local_admin(
    request: Request,
    x_masklab_token: Annotated[str | None, Header()] = None,
) -> None:
    origin = request.headers.get("origin")
    expected_origin = f"{request.url.scheme}://{request.headers.get('host', '')}"
    if origin and origin.rstrip("/") != expected_origin.rstrip("/"):
        raise HTTPException(status_code=403, detail="cross-origin administrative request rejected")
    if x_masklab_token is None or not hmac.compare_digest(x_masklab_token, ADMIN_TOKEN):
        raise HTTPException(status_code=403, detail="invalid local administrator token")


AdminGuard = Annotated[None, Depends(require_local_admin)]


def api_error(error: Exception, fallback: str) -> HTTPException:
    if isinstance(error, (ValueError, KeyError)):
        return HTTPException(status_code=422, detail=str(error))
    if isinstance(error, psycopg.Error):
        return HTTPException(status_code=409, detail=error.diag.message_primary or fallback)
    return HTTPException(status_code=500, detail=fallback)


def json_value(value: Any) -> Any:
    if isinstance(value, memoryview):
        value = bytes(value)
    if isinstance(value, bytes):
        return f"encrypted:{value.hex()[:24]}…"
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def next_rule_version(
    connection: psycopg.Connection[Any],
    source_table: str,
) -> int:
    schema_name, table_name = source_table.split(".", 1)
    row = connection.execute(
        """
        SELECT COALESCE(max(rule_version), 0) + 1
          FROM security_meta.masking_rules
         WHERE source_schema = %s AND source_table = %s
        """,
        (schema_name, table_name),
    ).fetchone()
    return int(row[0])


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"admin_token": ADMIN_TOKEN},
    )


@app.get("/api/health")
def health() -> dict[str, Any]:
    try:
        with connect() as connection:
            version = connection.execute("SHOW server_version").fetchone()[0]
        return {"status": "ok", "postgresql": version, "model": "V4 Role-Aware ML"}
    except Exception as error:
        raise api_error(error, "PostgreSQL is unavailable") from error


@app.get("/api/status")
def status() -> dict[str, Any]:
    try:
        with connect() as connection:
            version = connection.execute("SHOW server_version").fetchone()[0]
            table_count = connection.execute(
                """
                SELECT count(*) FROM pg_catalog.pg_class c
                JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = 'app' AND c.relkind IN ('r', 'p')
                """
            ).fetchone()[0]
            sensitive_count = connection.execute(
                "SELECT count(*) FROM security_meta.column_classification WHERE is_active AND is_sensitive"
            ).fetchone()[0]
            rule_count = connection.execute(
                """
                SELECT count(*)
                FROM security_meta.masking_rules r
                JOIN security_meta.column_classification cc
                  ON cc.source_schema = r.source_schema
                 AND cc.source_table = r.source_table
                 AND cc.source_column = r.source_column
                 AND cc.is_active
                 AND cc.is_sensitive
                WHERE r.is_active
                """
            ).fetchone()[0]
            operation_count = connection.execute(
                "SELECT count(*) FROM security_meta.masking_log"
            ).fetchone()[0]
            strategy_rows = connection.execute(
                """
                SELECT strategy, count(*) FROM security_meta.masking_rules
                WHERE is_active GROUP BY strategy ORDER BY strategy
                """
            ).fetchall()
            latest = connection.execute(
                """
                SELECT mode, target_schema::text || '.' || target_object::text,
                       status, finished_at
                FROM security_meta.masking_log
                ORDER BY finished_at DESC LIMIT 1
                """
            ).fetchone()
        return {
            "postgresql": version,
            "tables": table_count,
            "sensitive_columns": sensitive_count,
            "active_rules": rule_count,
            "operations": operation_count,
            "strategies": {name: count for name, count in strategy_rows},
            "latest_operation": None
            if latest is None
            else {
                "mode": latest[0],
                "target": latest[1],
                "status": latest[2],
                "finished_at": latest[3].isoformat(),
            },
        }
    except Exception as error:
        raise api_error(error, "Unable to read project status") from error


@app.get("/api/tables")
def tables() -> dict[str, Any]:
    try:
        with connect() as connection:
            rows = connection.execute(
                """
                SELECT n.nspname, c.relname, pg_catalog.obj_description(c.oid, 'pg_class')
                FROM pg_catalog.pg_class c
                JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = 'app' AND c.relkind IN ('r', 'p')
                ORDER BY c.relname
                """
            ).fetchall()
        return {
            "tables": [
                {"name": f"{schema_name}.{table_name}", "description": description or "Source table"}
                for schema_name, table_name, description in rows
            ]
        }
    except Exception as error:
        raise api_error(error, "Unable to read PostgreSQL catalog") from error


@app.get("/api/catalog")
def catalog(table: str = Query(...)) -> dict[str, Any]:
    try:
        with connect() as connection:
            table_row = connection.execute(
                """
                SELECT c.oid, n.nspname, c.relname
                FROM pg_catalog.pg_class c
                JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
                WHERE c.oid = pg_catalog.to_regclass(%s) AND c.relkind IN ('r', 'p')
                """,
                (table,),
            ).fetchone()
            if table_row is None:
                raise ValueError(f"table not found: {table}")
            table_oid, schema_name, table_name = table_row
            rows = connection.execute(
                """
                SELECT a.attname, pg_catalog.format_type(a.atttypid, a.atttypmod),
                       a.attnotnull,
                       EXISTS (
                           SELECT 1 FROM pg_catalog.pg_index i
                           WHERE i.indrelid = a.attrelid AND i.indisunique
                             AND a.attnum = ANY(i.indkey)
                       ) AS is_unique,
                       CASE
                           WHEN EXISTS (
                               SELECT 1 FROM pg_catalog.pg_constraint con
                               WHERE con.conrelid = a.attrelid AND con.contype = 'p'
                                 AND a.attnum = ANY(con.conkey)
                           ) AND EXISTS (
                               SELECT 1 FROM pg_catalog.pg_constraint con
                               WHERE con.conrelid = a.attrelid AND con.contype = 'f'
                                 AND a.attnum = ANY(con.conkey)
                           ) THEN 'pk_fk'
                           WHEN EXISTS (
                               SELECT 1 FROM pg_catalog.pg_constraint con
                               WHERE con.conrelid = a.attrelid AND con.contype = 'p'
                                 AND a.attnum = ANY(con.conkey)
                           ) THEN 'pk'
                           WHEN EXISTS (
                               SELECT 1 FROM pg_catalog.pg_constraint con
                               WHERE con.conrelid = a.attrelid AND con.contype = 'f'
                                 AND a.attnum = ANY(con.conkey)
                           ) THEN 'fk'
                           ELSE 'none'
                       END AS key_kind,
                       cc.is_sensitive, cc.data_category
                FROM pg_catalog.pg_attribute a
                LEFT JOIN security_meta.column_classification cc
                  ON cc.source_schema = %s AND cc.source_table = %s
                 AND cc.source_column = a.attname AND cc.is_active
                WHERE a.attrelid = %s AND a.attnum > 0 AND NOT a.attisdropped
                ORDER BY a.attnum
                """,
                (schema_name, table_name, table_oid),
            ).fetchall()
        return {
            "table": f"{schema_name}.{table_name}",
            "columns": [
                {
                    "name": name,
                    "sql_type": sql_type,
                    "nullable": not not_null,
                    "unique": is_unique,
                    "key": key_kind,
                    "classified": is_sensitive is not None,
                    "sensitive": bool(is_sensitive),
                    "category": category,
                }
                for name, sql_type, not_null, is_unique, key_kind, is_sensitive, category in rows
            ],
        }
    except Exception as error:
        raise api_error(error, "Unable to inspect table columns") from error


@app.post("/api/recommendations")
def recommendations(body: RecommendationBody, _: AdminGuard) -> dict[str, Any]:
    try:
        with connect() as connection:
            request = scan_table(
                connection,
                body.table,
                body.mode,
                body.recipient_role,
                set(body.sensitive_columns),
            )
        return recommend_request(request, MODEL_DIR)
    except Exception as error:
        raise api_error(error, "Unable to calculate recommendations") from error


@app.post("/api/rules/apply")
def apply_rules(body: ApplyBody, _: AdminGuard) -> dict[str, Any]:
    try:
        with connect() as connection:
            payload = apply_strategy_overrides(body.payload, body.strategy_overrides)
            rule_version = next_rule_version(connection, payload["source_table"])
            count = apply_recommendations(
                connection,
                payload,
                rule_version,
                allow_low_confidence=True,
            )
        return {"status": "approved", "applied_rules": count, "rule_version": rule_version}
    except Exception as error:
        raise api_error(error, "Unable to apply approved rules") from error


@app.post("/api/publish")
def publish_object(body: PublishBody, _: AdminGuard) -> dict[str, Any]:
    try:
        with connect() as connection:
            operation_id = publish(
                connection,
                body.source_table,
                body.mode,
                body.target,
                body.rule_version,
            )
        schema_name = "masked" if body.mode == "dynamic" else "masked_copy"
        return {
            "status": "succeeded",
            "operation_id": operation_id,
            "object": f"{schema_name}.{body.target}",
            "mode": body.mode,
        }
    except Exception as error:
        raise api_error(error, "Unable to publish masked object") from error


@app.get("/api/preview")
def preview(
    schema: Literal["masked", "masked_copy"],
    object_name: str,
    tenant_id: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    try:
        with connect() as connection:
            exists = connection.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM pg_catalog.pg_class c
                    JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
                    WHERE n.nspname = %s AND c.relname = %s
                      AND c.relkind IN ('r', 'p', 'v')
                )
                """,
                (schema, object_name),
            ).fetchone()[0]
            if not exists:
                raise ValueError(f"masked object not found: {schema}.{object_name}")
            with connection.transaction():
                connection.execute("SET LOCAL ROLE masked_reader")
                connection.execute("SELECT pg_catalog.set_config('app.tenant_id', %s, true)", (str(tenant_id),))
                cursor = connection.execute(
                    sql.SQL("SELECT * FROM {}.{} LIMIT %s").format(
                        sql.Identifier(schema), sql.Identifier(object_name)
                    ),
                    (limit,),
                )
                columns = [description.name for description in cursor.description]
                rows = [[json_value(value) for value in row] for row in cursor.fetchall()]
        return {"object": f"{schema}.{object_name}", "columns": columns, "rows": rows, "count": len(rows)}
    except Exception as error:
        raise api_error(error, "Unable to preview masked data") from error


@app.get("/api/rules")
def rules(
    table: str | None = Query(default=None),
    mode: Literal["dynamic", "static"] | None = Query(default=None),
    rule_version: int | None = Query(default=None, ge=1),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    try:
        conditions = ["r.is_active"]
        params: list[Any] = []
        if table and "." in table:
            schema_name, table_name = table.split(".", 1)
            conditions.append("r.source_schema = %s AND r.source_table = %s")
            params.extend([schema_name, table_name])
        if mode is not None:
            conditions.append("r.mode = %s")
            params.append(mode)
        if rule_version is not None:
            conditions.append("r.rule_version = %s")
            params.append(rule_version)
        where_clause = " AND ".join(conditions)
        params.append(limit)
        with connect() as connection:
            rows = connection.execute(
                f"""
                SELECT r.source_schema, r.source_table, r.source_column, r.mode, r.strategy,
                       r.rule_version, r.created_at
                FROM security_meta.masking_rules r
                JOIN security_meta.column_classification cc
                  ON cc.source_schema = r.source_schema
                 AND cc.source_table = r.source_table
                 AND cc.source_column = r.source_column
                 AND cc.is_active
                 AND cc.is_sensitive
                WHERE {where_clause}
                ORDER BY r.source_schema, r.source_table, r.source_column, r.mode
                LIMIT %s
                """,
                tuple(params),
            ).fetchall()
        return {
            "rules": [
                {
                    "table": f"{schema_name}.{table_name}",
                    "column": column,
                    "mode": mode_value,
                    "strategy": strategy,
                    "version": version,
                    "created_at": created_at.isoformat(),
                }
                for schema_name, table_name, column, mode_value, strategy, version, created_at in rows
            ]
        }
    except Exception as error:
        raise api_error(error, "Unable to read masking rules") from error


@app.get("/api/audit")
def audit(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    try:
        with connect() as connection:
            rows = connection.execute(
                """
                SELECT operation_id, initiated_by, mode,
                       source_schema::text || '.' || source_table::text,
                       target_schema::text || '.' || target_object::text,
                       rule_version, processed_rows, status, duration_ms, finished_at
                FROM security_meta.masking_log ORDER BY finished_at DESC LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return {
            "operations": [
                {
                    "operation_id": str(operation_id),
                    "initiated_by": initiated_by,
                    "mode": mode,
                    "source": source,
                    "target": target,
                    "version": version,
                    "rows": processed_rows,
                    "status": operation_status,
                    "duration_ms": float(duration_ms),
                    "finished_at": finished_at.isoformat(),
                }
                for (
                    operation_id,
                    initiated_by,
                    mode,
                    source,
                    target,
                    version,
                    processed_rows,
                    operation_status,
                    duration_ms,
                    finished_at,
                ) in rows
            ]
        }
    except Exception as error:
        raise api_error(error, "Unable to read audit log") from error
