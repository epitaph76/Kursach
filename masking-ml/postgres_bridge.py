"""Bridge between a live PostgreSQL catalog and the V4 masking recommender.

The model only proposes rules. Applying them requires an explicit CLI command,
and publishing a masked object remains a separate PostgreSQL operation.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import Any

import joblib
import psycopg
from psycopg.types.json import Jsonb

from masking_data import FLAGS, KEYS, MODES, STRATEGIES
from masking_policy import UsageRequirements
from v4_benchmark import V4_DIR, predict_bundle_probs
from v4_masking import (
    RECIPIENT_ROLES,
    build_masking_rule_payload,
    recommend_ml_v4,
    sql_feasible_mask,
    verify_policy_contract,
)


def split_sensitive(raw: str) -> set[str]:
    columns = {part.strip() for part in raw.split(",") if part.strip()}
    if not columns:
        raise ValueError("At least one sensitive column must be named explicitly")
    return columns


def scan_table(
    connection: psycopg.Connection[Any],
    table: str,
    mode: str,
    recipient_role: str,
    sensitive_columns: set[str],
) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"Unsupported mode: {mode!r}")
    if recipient_role not in RECIPIENT_ROLES:
        raise ValueError(f"Unsupported recipient_role: {recipient_role!r}")

    table_row = connection.execute(
        """
        SELECT c.oid, n.nspname, c.relname
          FROM pg_catalog.pg_class c
          JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
         WHERE c.oid = pg_catalog.to_regclass(%s)
           AND c.relkind IN ('r', 'p')
        """,
        (table,),
    ).fetchone()
    if table_row is None:
        raise ValueError(f"PostgreSQL table not found: {table!r}")

    table_oid, schema_name, table_name = table_row
    rows = connection.execute(
        """
        SELECT
            a.attname,
            pg_catalog.format_type(a.atttypid, a.atttypmod) AS sql_type,
            a.attnotnull,
            EXISTS (
                SELECT 1
                  FROM pg_catalog.pg_index i
                 WHERE i.indrelid = a.attrelid
                   AND i.indisunique
                   AND a.attnum = ANY(i.indkey)
            ) AS is_unique,
            EXISTS (
                SELECT 1
                  FROM pg_catalog.pg_constraint con
                 WHERE con.conrelid = a.attrelid
                   AND con.contype = 'p'
                   AND a.attnum = ANY(con.conkey)
            ) AS is_pk,
            EXISTS (
                SELECT 1
                  FROM pg_catalog.pg_constraint con
                 WHERE con.conrelid = a.attrelid
                   AND con.contype = 'f'
                   AND a.attnum = ANY(con.conkey)
            ) AS is_fk
          FROM pg_catalog.pg_attribute a
         WHERE a.attrelid = %s
           AND a.attnum > 0
           AND NOT a.attisdropped
         ORDER BY a.attnum
        """,
        (table_oid,),
    ).fetchall()

    present = {row[0] for row in rows}
    missing = sensitive_columns - present
    if missing:
        raise ValueError(f"Sensitive columns are absent from {schema_name}.{table_name}: {sorted(missing)}")

    classifications = []
    request_columns = []
    for column, sql_type, not_null, is_unique, is_pk, is_fk in rows:
        is_sensitive = column in sensitive_columns
        classifications.append({"column": column, "is_sensitive": is_sensitive})
        if not is_sensitive:
            continue

        key = "pk_fk" if is_pk and is_fk else "pk" if is_pk else "fk" if is_fk else "none"
        metadata = {
            "table": f"{schema_name}.{table_name}",
            "column": column,
            "sql_type": sql_type,
            "nullable": "0" if not_null else "1",
            "unique": "1" if is_unique else "0",
            "key": key,
            "mode": mode,
        }
        if metadata["nullable"] not in FLAGS or metadata["unique"] not in FLAGS or key not in KEYS:
            raise AssertionError(f"Internal metadata conversion failed for {column}")
        request_columns.append({"column_metadata": metadata})

    return {
        "source_table": f"{schema_name}.{table_name}",
        "recipient_role": recipient_role,
        "classification": classifications,
        "columns": request_columns,
    }


def recommend_request(request: dict[str, Any], run: Path = V4_DIR / "results") -> dict[str, Any]:
    meta_bundle = joblib.load(run / "v4_metadata_model.joblib")
    role_bundle = joblib.load(run / "v4_role_model.joblib")
    default_role = request.get("recipient_role", "unspecified")
    outputs = []

    for item in request["columns"]:
        meta_src = item["column_metadata"]
        keys = ("table", "column", "sql_type", "nullable", "unique", "key", "mode")
        row = {key: meta_src[key] for key in keys}
        role = item.get("recipient_role", default_role) or "unspecified"
        row_with_role = dict(row, recipient_role=role)

        if item.get("requirements") is not None:
            probs_arr = predict_bundle_probs(meta_bundle, [row])[0]
            probs = {STRATEGIES[i]: round(float(probs_arr[i]), 4) for i in range(len(STRATEGIES))}
            decision = verify_policy_contract(row, UsageRequirements(**item["requirements"]), probs)
        elif role == "unspecified":
            probs_arr = predict_bundle_probs(meta_bundle, [row])[0]
            probs = {STRATEGIES[i]: round(float(probs_arr[i]), 4) for i in range(len(STRATEGIES))}
            decision = recommend_ml_v4(row, probs, recipient_role="unspecified")
        else:
            probs_arr = predict_bundle_probs(role_bundle, [row_with_role])[0]
            probs = {STRATEGIES[i]: round(float(probs_arr[i]), 4) for i in range(len(STRATEGIES))}
            decision = recommend_ml_v4(row, probs, recipient_role=role)

        result = asdict(decision)
        result["recipient_role"] = role
        result["calibrated_probabilities"] = probs
        result["column_metadata"] = row_with_role
        outputs.append(result)

    return {
        "source_table": request["source_table"],
        "recipient_role": default_role,
        "classification": request["classification"],
        "recommendations": outputs,
    }


def apply_strategy_overrides(
    payload: dict[str, Any],
    overrides: dict[str, str],
) -> dict[str, Any]:
    """Rebuild administrator-selected rules from trusted source metadata."""
    updated = deepcopy(payload)
    recommendations = updated.get("recommendations", [])
    known_columns = {
        item.get("masking_rule", {}).get("source_column")
        or item.get("column_metadata", {}).get("column")
        for item in recommendations
    }
    unknown_columns = set(overrides) - known_columns
    if unknown_columns:
        raise ValueError(f"Unknown recommendation columns: {', '.join(sorted(unknown_columns))}")

    for recommendation in recommendations:
        metadata = recommendation.get("column_metadata")
        rule = recommendation.get("masking_rule") or {}
        column = rule.get("source_column") or (metadata or {}).get("column")
        selected = overrides.get(column)
        if selected is None:
            continue
        if selected not in STRATEGIES:
            raise ValueError(f"Unsupported masking strategy: {selected}")
        if not metadata:
            raise ValueError(f"Source metadata is missing for {column}")

        feasible = {
            STRATEGIES[index]
            for index, allowed in enumerate(sql_feasible_mask(metadata))
            if allowed
        }
        if selected not in feasible:
            raise ValueError(
                f"Strategy {selected} is incompatible with PostgreSQL column {column}"
            )

        rebuilt_rule, rebuilt_sql = build_masking_rule_payload(
            metadata,
            selected,
            show_fragment=True,
        )
        recommendation["strategy"] = selected
        recommendation["masking_rule"] = rebuilt_rule
        recommendation["masking_rule_sql"] = rebuilt_sql
        recommendation["reason"] = "administrator_override"
        recommendation["confidence"] = recommendation.get(
            "calibrated_probabilities", {}
        ).get(selected, 0.0)
        recommendation["low_confidence_warning"] = False

    return updated


def apply_recommendations(
    connection: psycopg.Connection[Any],
    payload: dict[str, Any],
    rule_version: int,
    allow_low_confidence: bool = False,
) -> int:
    if rule_version < 1:
        raise ValueError("rule_version must be positive")
    schema_name, table_name = payload["source_table"].split(".", 1)

    for recommendation in payload["recommendations"]:
        if recommendation["strategy"] is None or recommendation["masking_rule"] is None:
            raise ValueError(f"Recommendation requires manual resolution: {recommendation['reason']}")
        if recommendation["low_confidence_warning"] and not allow_low_confidence:
            column = recommendation["masking_rule"]["source_column"]
            raise ValueError(f"Low-confidence recommendation for {column}; review it or use --allow-low-confidence")

    with connection.transaction():
        for item in payload["classification"]:
            connection.execute(
                """
                UPDATE security_meta.column_classification
                   SET is_active = false
                 WHERE source_schema = %s AND source_table = %s
                   AND source_column = %s AND is_active
                """,
                (schema_name, table_name, item["column"]),
            )
            connection.execute(
                """
                INSERT INTO security_meta.column_classification (
                    source_schema, source_table, source_column, is_sensitive,
                    data_category, is_active, classification_version
                ) VALUES (%s, %s, %s, %s, %s, true, %s)
                """,
                (
                    schema_name,
                    table_name,
                    item["column"],
                    item["is_sensitive"],
                    "administrator_reviewed",
                    rule_version,
                ),
            )

        for recommendation in payload["recommendations"]:
            rule = recommendation["masking_rule"]
            connection.execute(
                """
                UPDATE security_meta.masking_rules
                   SET is_active = false
                 WHERE source_schema = %s AND source_table = %s
                   AND source_column = %s AND mode = %s AND is_active
                """,
                (schema_name, table_name, rule["source_column"], rule["mode"]),
            )
            connection.execute(
                """
                INSERT INTO security_meta.masking_rules (
                    source_schema, source_table, source_column, mode, strategy,
                    expected_type, domain_name, secret_ref, params, is_active, rule_version
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, true, %s)
                """,
                (
                    schema_name,
                    table_name,
                    rule["source_column"],
                    rule["mode"],
                    rule["strategy"],
                    rule["expected_type"],
                    rule["domain"],
                    rule["secret_ref"],
                    Jsonb(rule["params"]),
                    rule_version,
                ),
            )

    return len(payload["recommendations"])


def publish(
    connection: psycopg.Connection[Any],
    source_table: str,
    mode: str,
    target: str,
    rule_version: int,
) -> str:
    if mode == "dynamic":
        query = "SELECT security_meta.build_masked_view(%s::regclass, 'masked', %s, %s)"
    elif mode == "static":
        query = "SELECT security_meta.build_masked_copy(%s::regclass, 'masked_copy', %s, %s)"
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    with connection.transaction():
        operation_id = connection.execute(query, (source_table, target, rule_version)).fetchone()[0]
    return str(operation_id)


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def write_json(value: dict[str, Any], path: Path | None) -> None:
    rendered = json.dumps(value, indent=2, ensure_ascii=False)
    if path is None:
        print(rendered)
    else:
        path.write_text(rendered + "\n", encoding="utf-8")


def require_dsn(value: str | None) -> str:
    dsn = value or os.environ.get("COURSEWORK_DATABASE_URL")
    if not dsn:
        raise ValueError("Pass --dsn or set COURSEWORK_DATABASE_URL")
    return dsn


def main() -> None:
    parser = argparse.ArgumentParser(description="PostgreSQL catalog bridge for the V4 masking recommender")
    commands = parser.add_subparsers(dest="command", required=True)

    scan_cmd = commands.add_parser("scan", help="Read safe column metadata from pg_catalog")
    scan_cmd.add_argument("--dsn")
    scan_cmd.add_argument("--table", required=True)
    scan_cmd.add_argument("--mode", choices=MODES, required=True)
    scan_cmd.add_argument("--role", choices=RECIPIENT_ROLES, default="unspecified")
    scan_cmd.add_argument("--sensitive", required=True, help="Comma-separated columns confirmed as sensitive")
    scan_cmd.add_argument("--output", type=Path)

    recommend_cmd = commands.add_parser("recommend", help="Run the frozen V4 model on a scan request")
    recommend_cmd.add_argument("request", type=Path)
    recommend_cmd.add_argument("--run", type=Path, default=V4_DIR / "results")
    recommend_cmd.add_argument("--output", type=Path)

    apply_cmd = commands.add_parser("apply", help="Store administrator-approved recommendations")
    apply_cmd.add_argument("recommendations", type=Path)
    apply_cmd.add_argument("--dsn")
    apply_cmd.add_argument("--rule-version", type=int, required=True)
    apply_cmd.add_argument("--allow-low-confidence", action="store_true")

    publish_cmd = commands.add_parser("publish", help="Create a validated view or static copy")
    publish_cmd.add_argument("--dsn")
    publish_cmd.add_argument("--table", required=True)
    publish_cmd.add_argument("--mode", choices=MODES, required=True)
    publish_cmd.add_argument("--target", required=True)
    publish_cmd.add_argument("--rule-version", type=int, required=True)

    args = parser.parse_args()
    if args.command == "scan":
        with psycopg.connect(require_dsn(args.dsn)) as connection:
            request = scan_table(
                connection,
                args.table,
                args.mode,
                args.role,
                split_sensitive(args.sensitive),
            )
        write_json(request, args.output)
    elif args.command == "recommend":
        write_json(recommend_request(read_json(args.request), args.run), args.output)
    elif args.command == "apply":
        with psycopg.connect(require_dsn(args.dsn)) as connection:
            count = apply_recommendations(
                connection,
                read_json(args.recommendations),
                args.rule_version,
                allow_low_confidence=args.allow_low_confidence,
            )
        print(f"Applied {count} administrator-approved masking rules")
    else:
        with psycopg.connect(require_dsn(args.dsn)) as connection:
            operation_id = publish(connection, args.table, args.mode, args.target, args.rule_version)
        print(json.dumps({"operation_id": operation_id, "status": "succeeded"}))


if __name__ == "__main__":
    main()
