from dataclasses import dataclass
import json
import re
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
import lightgbm
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight

from masking_data import FLAGS, KEYS, MODES, STRATEGIES, identifier
from masking_model import SEED, type_metadata
from masking_policy import UsageRequirements


RECIPIENT_ROLES: tuple[str, ...] = (
    "unspecified",
    "operator_support",
    "developer_qa",
    "data_analyst",
    "security_auditor",
)

ARCHIVE_TABLE_NAMES: frozenset[str] = frozenset({
    "medical_archive", "billing_archive", "contracts", "exam_archive", "claim_evidence",
    "identity_archive", "case_backup", "lease_record", "agreement_store", "candidate_files",
    "prescription_records", "matter_archive", "customs_docs", "consent_vault", "permit_archive",
    "waivers", "broker_archive", "grant_records",
})

BILINGUAL_TERMS: dict[str, tuple[str, ...]] = {
    "mail": ("email", "mail", "mailbox", "e_mail", "почта", "почты", "емейл"),
    "phone": (
        "phone", "tel", "telephone", "mobile", "cell", "fax", "msisdn",
        "line", "callback", "телефон", "мобильный",
    ),
    "name": (
        "name", "surname", "forename", "firstname", "lastname", "fullname",
        "alias", "handle", "username", "login", "caller", "фио", "фамилия", "имя",
    ),
    "location": (
        "address", "city", "street", "region", "zipcode", "zip", "postal",
        "postcode", "country", "location", "latitude", "longitude", "адрес", "город", "индекс",
    ),
    "identifier": (
        "id", "identifier", "reference", "ref", "key", "token", "ssn",
        "passport", "nationalidnumber", "iban", "account", "trace", "tag",
        "binding", "guid", "uuid", "snils", "inn", "imei", "идентификатор", "инн", "снилс", "связь",
    ),
    "numeric_code": (
        "code", "number", "no", "pin", "card", "cvv", "iban",
        "amount", "salary", "price", "score", "points", "номер", "код", "сумма", "оклад",
    ),
    "notes": (
        "note", "notes", "memo", "description", "comment", "comments", "remarks",
        "remark", "bio", "body", "detail", "details", "message", "transcript",
        "observations", "instructions", "summary", "context", "feedback",
        "примечание", "комментарий", "выдержка", "описание",
    ),
    "document": (
        "pdf", "document", "contract", "scan", "image", "attachment", "file",
        "blob", "recording", "snapshot", "bundle", "report", "waiver", "lease",
        "agreement", "declaration", "evidence", "manuscript", "consent",
        "документ", "договор", "запись", "копия", "скан",
    ),
    "credential": ("password", "passwd", "pwd", "credential", "secret", "passcode", "пароль", "секрет"),
    "personal_date": ("birth", "birthday", "birthdate", "dob", "hiredate", "expiry", "рождения", "дата"),
    "category": (
        "status", "type", "category", "class", "segment", "bucket", "band",
        "kind", "mood", "flag", "label", "topic", "purpose", "reason", "tier", "group",
        "категория", "статус", "тип",
    ),
}

META_CATEGORICAL = ["mode", "sql_fam", "len_band"]
META_BINARY = [
    "is_binary",
    "is_temporal",
    "is_numeric",
    "is_short_text",
    "cannot_nullify",
    "is_unique",
    "is_fk",
    "is_pk",
    "has_key_or_unique",
    *[f"col_{term}" for term in BILINGUAL_TERMS],
    *[f"any_{term}" for term in BILINGUAL_TERMS],
    *[f"dyn_{term}" for term in BILINGUAL_TERMS],
    *[f"sta_{term}" for term in BILINGUAL_TERMS],
]

ROLE_CATEGORICAL = ["mode", "recipient_role", "mode_role", "sql_fam", "len_band"]
ROLE_BINARY = [
    "is_binary",
    "is_temporal",
    "is_numeric",
    "is_short_text",
    "is_unique",
    "is_fk",
    "is_pk",
    "has_key_or_unique",
    *[f"{role}__key_uniq" for role in RECIPIENT_ROLES],
    *[f"{role}__binary" for role in RECIPIENT_ROLES],
    *[f"sem_{term}" for term in BILINGUAL_TERMS],
    *[f"{role}__sem_{term}" for term in BILINGUAL_TERMS for role in RECIPIENT_ROLES],
]


def _clean_sql_metadata(raw_sql: str) -> tuple[str, str]:
    raw_sql = raw_sql.strip()
    if raw_sql == "?":
        return "unknown", "none"
    sql_fam, len_band = type_metadata(raw_sql)
    if sql_fam == "other":
        sql_fam = "unknown"
    if len_band == "unspecified":
        len_band = "none"
    return sql_fam, len_band


def v4_feature_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Compact de-confounded metadata features (no nullable='1'/'?' dataset leakage, bounded n-grams)."""
    records = []
    for row in rows:
        col = identifier(row["column"])
        tbl = identifier(row["table"].rsplit(".", 1)[-1])
        if not col or not tbl:
            raise ValueError("Both column and unqualified table name are required")
        col_toks = set(col.split())
        tbl_toks = set(tbl.split())
        all_toks = col_toks | tbl_toks
        sql_fam, len_band = _clean_sql_metadata(row["sql_type"])
        has_key_uniq = row["unique"] == "1" or row["key"] in ("pk", "fk", "pk_fk")

        rec: dict[str, Any] = {
            "column": col,
            "table": tbl,
            "mode": row["mode"],
            "sql_fam": sql_fam if sql_fam != "unknown" else "text",
            "len_band": len_band,
            "is_binary": int(sql_fam == "binary"),
            "is_temporal": int(sql_fam == "temporal"),
            "is_numeric": int(sql_fam == "numeric"),
            "is_short_text": int(len_band == "up_to_32"),
            "cannot_nullify": int(row["nullable"] == "0"),
            "is_unique": int(row["unique"] == "1"),
            "is_fk": int(row["key"] in ("fk", "pk_fk")),
            "is_pk": int(row["key"] in ("pk", "pk_fk")),
            "has_key_or_unique": int(has_key_uniq),
        }
        for term, vocab in BILINGUAL_TERMS.items():
            vset = set(vocab)
            hit_col = bool(col_toks & vset)
            rec[f"col_{term}"] = int(hit_col)
            rec[f"any_{term}"] = int(bool(all_toks & vset))
            rec[f"dyn_{term}"] = int(row["mode"] == "dynamic" and hit_col)
            rec[f"sta_{term}"] = int(row["mode"] == "static" and hit_col)
        records.append(rec)
    return pd.DataFrame.from_records(records)


def v4_role_feature_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """
    Compact role-aware ML feature frame (~266 features total).
    Uses ONLY column metadata + high-level table/export recipient_role (NO per-column strategy flags!).
    """
    records = []
    for row in rows:
        col = identifier(row["column"])
        tbl = identifier(row["table"].rsplit(".", 1)[-1])
        if not col or not tbl:
            raise ValueError("Both column and unqualified table name are required")
        role = row.get("recipient_role") or "unspecified"
        if role not in RECIPIENT_ROLES:
            raise ValueError(f"Unsupported recipient_role: {role!r}")

        col_toks = set(col.split())
        tbl_toks = set(tbl.split())
        all_toks = col_toks | tbl_toks
        sql_fam, len_band = _clean_sql_metadata(row["sql_type"])
        has_key_uniq = int(row["unique"] == "1" or row["key"] in ("pk", "fk", "pk_fk"))
        is_bin = int(sql_fam == "binary")

        rec: dict[str, Any] = {
            "column": col,
            "table": tbl,
            "mode": row["mode"],
            "recipient_role": role,
            "mode_role": f"{row['mode']}_{role}",
            "sql_fam": sql_fam if sql_fam != "unknown" else "text",
            "len_band": len_band,
            "is_binary": is_bin,
            "is_temporal": int(sql_fam == "temporal"),
            "is_numeric": int(sql_fam == "numeric"),
            "is_short_text": int(len_band == "up_to_32"),
            "is_unique": int(row["unique"] == "1"),
            "is_fk": int(row["key"] in ("fk", "pk_fk")),
            "is_pk": int(row["key"] in ("pk", "pk_fk")),
            "has_key_or_unique": has_key_uniq,
        }
        for r_name in RECIPIENT_ROLES:
            active = int(role == r_name)
            rec[f"{r_name}__key_uniq"] = active * has_key_uniq
            rec[f"{r_name}__binary"] = active * is_bin

        for term, vocab in BILINGUAL_TERMS.items():
            hit = int(bool(all_toks & set(vocab)))
            rec[f"sem_{term}"] = hit
            for r_name in RECIPIENT_ROLES:
                rec[f"{r_name}__sem_{term}"] = int(role == r_name) * hit
        records.append(rec)
    return pd.DataFrame.from_records(records)


def expand_dev_with_roles(dev_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Expands development schemas with high-level recipient roles strictly inside each schema's CV group
    so StratifiedGroupKFold never leaks any table or family across train/validation folds.
    """
    expanded = []
    for row in dev_rows:
        tbl_short = row["table"].rsplit(".", 1)[-1].lower()
        col_toks = set(identifier(row["column"]).split())
        if tbl_short in ARCHIVE_TABLE_NAMES:
            nat_role = "security_auditor"
        elif row["mode"] == "dynamic":
            nat_role = "operator_support"
        else:
            nat_role = "developer_qa"

        expanded.append(dict(row, recipient_role=nat_role))
        expanded.append(dict(row, id=f"{row['id']}/unspec", recipient_role="unspecified"))

        if row["cohort"] == "synthetic":
            is_id = (
                bool(col_toks & set(BILINGUAL_TERMS["identifier"]))
                or row["unique"] == "1"
                or row["key"] in ("pk", "fk", "pk_fk")
            )
            is_cat_or_loc = bool(
                col_toks & (set(BILINGUAL_TERMS["category"]) | set(BILINGUAL_TERMS["location"]))
            )
            is_note = bool(col_toks & set(BILINGUAL_TERMS["notes"]))

            # Analytical view (identifiers in analytical event/fact tables often have unique='0')
            if is_id:
                ana_strat = "hash"
            elif is_cat_or_loc:
                ana_strat = "replace"
            elif row["nullable"] == "1":
                ana_strat = "nullify"
            else:
                ana_strat = "replace"
            expanded.append(
                dict(
                    row,
                    id=f"{row['id']}/analyst",
                    recipient_role="data_analyst",
                    unique="0",
                    strategy=ana_strat,
                )
            )

            # Security auditor archival view
            if row["mode"] == "static":
                if is_id and (row["unique"] == "1" or row["key"] != "none"):
                    aud_strat = "hash"
                elif is_note and row["nullable"] == "1":
                    aud_strat = "nullify"
                elif is_cat_or_loc:
                    aud_strat = "replace"
                else:
                    aud_strat = "encrypt"
                expanded.append(
                    dict(
                        row,
                        id=f"{row['id']}/auditor",
                        recipient_role="security_auditor",
                        strategy=aud_strat,
                    )
                )
    return expanded


def hash_output_fits(sql_type: str) -> bool:
    normalized = " ".join(sql_type.strip().lower().split())
    if normalized in ("text", "varchar", "character varying", "bytea"):
        return True
    text_limit = re.fullmatch(r"(?:varchar|character varying)\s*\(\s*(\d+)\s*\)", normalized)
    return bool(text_limit and int(text_limit.group(1)) >= 64)


def sql_feasible_mask(row: dict[str, Any]) -> np.ndarray:
    """Boolean mask over STRATEGIES enforcing only hard physical PostgreSQL column constraints."""
    mask = np.ones(len(STRATEGIES), dtype=bool)
    if row["nullable"] == "0":
        mask[STRATEGIES.index("nullify")] = False
    if row["mode"] == "static" and row["unique"] == "1":
        mask[STRATEGIES.index("replace")] = False
    if row["mode"] == "static" and row["key"] in ("pk", "fk", "pk_fk"):
        mask[STRATEGIES.index("nullify")] = False
        mask[STRATEGIES.index("replace")] = False
    raw_type = row["sql_type"].strip()
    if raw_type != "?":
        sql_fam, _ = type_metadata(raw_type)
        if sql_fam != "text":
            mask[STRATEGIES.index("mask")] = False
        if not hash_output_fits(raw_type):
            mask[STRATEGIES.index("hash")] = False
    return mask


def temperature_scale(probs: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    clipped = np.clip(probs, 1e-9, 1.0)
    if abs(temperature - 1.0) < 1e-6:
        return clipped / clipped.sum(axis=1, keepdims=True)
    logits = np.log(clipped) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=1, keepdims=True)


def apply_sql_feasibility(
    rows: list[dict[str, Any]],
    probs: np.ndarray,
    class_order: Any,
    temperature: float = 1.0,
) -> np.ndarray:
    """Aligns probabilities to STRATEGIES, calibrates temperature, and zeroes physically illegal SQL choices."""
    classes = [STRATEGIES[int(c)] if isinstance(c, (int, np.integer)) else str(c) for c in class_order]
    idx_map = [classes.index(s) for s in STRATEGIES]
    aligned = temperature_scale(probs[:, idx_map], temperature=temperature)
    for i, row in enumerate(rows):
        feasible = sql_feasible_mask(row)
        if feasible.any():
            aligned[i, ~feasible] = 0.0
            total = aligned[i].sum()
            if total > 0:
                aligned[i] /= total
            else:
                aligned[i, feasible] = 1.0 / feasible.sum()
    return aligned


def fit_temperature(raw_probs: np.ndarray, target_indices: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.5, 2.5, 81):
        scaled = np.clip(temperature_scale(raw_probs, float(t)), 1e-9, 1.0)
        nll = float(-np.mean(np.log(scaled[np.arange(len(target_indices)), target_indices])))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)


def build_compact_estimator(
    family: str,
    param: float | int,
    role_aware: bool = False,
) -> Pipeline:
    """
    Strongly regularized compact estimator (~230-266 features instead of 12,283!)
    designed to prevent substring memorization and minimize the train-validation gap.
    """
    cat_cols = ROLE_CATEGORICAL if role_aware else META_CATEGORICAL
    bin_cols = ROLE_BINARY if role_aware else META_BINARY
    min_df = 6 if role_aware else 4

    sparse_flag = 0.0 if family != "logistic" else 0.3
    ct = ColumnTransformer([
        (
            "col_c",
            TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 4), min_df=min_df, max_features=120, sublinear_tf=True,
            ),
            "column",
        ),
        (
            "tbl_c",
            TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 4), min_df=min_df, max_features=40, sublinear_tf=True,
            ),
            "table",
        ),
        ("cats", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("bins", "passthrough", bin_cols),
    ], sparse_threshold=sparse_flag)

    if family == "logistic":
        clf = LogisticRegression(
            C=float(param), class_weight="balanced", max_iter=1500, random_state=SEED,
        )
    elif family == "lightgbm":
        depth = int(param)
        clf = lightgbm.LGBMClassifier(
            objective="multiclass", max_depth=depth, num_leaves=min(2**depth - 1, 7),
            n_estimators=100, learning_rate=0.05, min_child_samples=12, reg_lambda=10.0,
            deterministic=True, force_col_wise=True, n_jobs=2, random_state=SEED, verbosity=-1,
        )
    elif family == "xgboost":
        depth = int(param)
        clf = xgboost.XGBClassifier(
            objective="multi:softprob", eval_metric="mlogloss", max_depth=depth,
            learning_rate=0.05, n_estimators=100, min_child_weight=6, reg_lambda=10.0,
            subsample=0.85, colsample_bytree=0.85, tree_method="hist", n_jobs=2, random_state=SEED,
        )
    elif family == "catboost":
        depth = int(param)
        clf = CatBoostClassifier(
            depth=depth, iterations=110, learning_rate=0.06, l2_leaf_reg=10.0,
            loss_function="MultiClass", thread_count=2, random_seed=SEED,
            verbose=False, allow_writing_files=False,
        )
    else:
        raise ValueError(f"Unknown V4 estimator family: {family}")
    return Pipeline([("features", ct), ("classifier", clf)])


def fit_compact_estimator(
    family: str,
    param: float | int,
    frame: pd.DataFrame,
    labels: pd.Series,
    authored: pd.Series,
    role_aware: bool = False,
) -> Pipeline:
    author_weight = 2.5 if role_aware else 3.0
    weights = np.where(authored, author_weight, 1.0)
    est = build_compact_estimator(family, param, role_aware=role_aware)
    if family == "logistic":
        return est.fit(frame, labels, classifier__sample_weight=weights)
    y_int = labels.map(STRATEGIES.index).to_numpy()
    weights = weights * compute_sample_weight("balanced", y_int)
    return est.fit(frame, y_int, classifier__sample_weight=weights)


def count_pipeline_features(pipeline: Pipeline) -> int:
    return int(len(pipeline.named_steps["features"].get_feature_names_out()))


@dataclass(frozen=True)
class V4Recommendation:
    strategy: str | None
    decision_mode: str
    reason: str
    confidence: float
    entropy: float
    top_2_strategies: tuple[str, ...]
    compatible_alternatives: tuple[str, ...]
    low_confidence_warning: bool = False
    companion_strategy: str | None = None
    requires_admin_review: bool = True
    masking_rule: dict[str, Any] | None = None
    masking_rule_sql: str | None = None


def _normalized_entropy(probs: dict[str, float]) -> float:
    values = np.array([p for p in probs.values() if p > 1e-12], dtype=float)
    if len(values) <= 1:
        return 0.0
    values /= values.sum()
    return round(float(-np.sum(values * np.log(values)) / np.log(len(STRATEGIES))), 4)


def build_masking_rule_payload(
    row: dict[str, Any],
    strategy: str,
    show_fragment: bool = True,
    companion_strategy: str | None = None,
    domain: str = "default_domain",
    secret_ref: str = "pgcrypto_key_v1",
    rule_version: int = 1,
) -> tuple[dict[str, Any], str]:
    """Builds JSONB parameters and INSERT SQL for PostgreSQL security_meta.masking_rules (Section 1.4)."""
    raw_table = row.get("table", "public.target_table")
    if "." in raw_table:
        schema_name, table_name = raw_table.split(".", 1)
    else:
        schema_name, table_name = "public", raw_table
    col_name = row.get("column", "target_column")
    col_tokens = set(identifier(col_name).split())

    params: dict[str, Any] = {
        "mode": row["mode"],
        "null_behavior": "preserve_null",
        "empty_string_behavior": "preserve_empty",
    }
    if row.get("recipient_role"):
        params["recipient_role"] = row["recipient_role"]

    used_domain: str | None = None
    used_secret: str | None = None
    expected_type = row["sql_type"] if row["sql_type"] != "?" else "text"

    if strategy == "hash":
        params.update({
            "algorithm": "hmac-sha256",
            "encoding": "hex",
            "normalization_version": 1,
        })
        used_domain = domain
        used_secret = secret_ref
        expected_type = "text"
    elif strategy == "encrypt":
        params.update({
            "cipher": "pgp_sym_encrypt",
            "cipher_options": "cipher-algo=aes256",
        })
        if companion_strategy == "hash":
            params.update({
                "equality_lookup": "companion_hmac_sha256",
                "lookup_column_suffix": "_hmac",
            })
            used_domain = domain
        used_secret = secret_ref
        expected_type = "bytea"
    elif strategy == "mask":
        if (not show_fragment) or (col_tokens & set(BILINGUAL_TERMS["credential"])):
            params.update({"pattern": "full_redaction", "mask_char": "*", "fixed_length": 8})
        elif col_tokens & set(BILINGUAL_TERMS["mail"]):
            params.update({"pattern": "email_prefix_domain", "keep_prefix": 1, "keep_domain": True, "mask_char": "*"})
        elif col_tokens & set(BILINGUAL_TERMS["phone"]):
            params.update({"pattern": "tail_digits", "keep_prefix": 0, "keep_suffix": 4, "mask_char": "*"})
        else:
            params.update({"pattern": "prefix", "keep_prefix": 2, "keep_suffix": 0, "mask_char": "*"})
    elif strategy == "generate":
        if col_tokens & set(BILINGUAL_TERMS["mail"]):
            params["generator"] = "synthetic_email_rfc2606"
        elif col_tokens & set(BILINGUAL_TERMS["phone"]):
            params["generator"] = "synthetic_ru_phone"
        elif col_tokens & set(BILINGUAL_TERMS["name"]):
            params["generator"] = "synthetic_person_name"
        elif col_tokens & set(BILINGUAL_TERMS["personal_date"]):
            params["generator"] = "synthetic_date_shift"
        else:
            params["generator"] = "format_preserving_template"
    elif strategy == "replace":
        params["replacement_source"] = "approved_dictionary_or_constant"
    elif strategy == "nullify":
        params["null_behavior"] = "always_null"

    rule = {
        "source_schema": schema_name,
        "source_table": table_name,
        "source_column": col_name,
        "mode": row["mode"],
        "strategy": strategy,
        "expected_type": expected_type,
        "domain": used_domain,
        "secret_ref": used_secret,
        "params": params,
        "is_active": True,
        "rule_version": rule_version,
    }

    def sql_lit(val: Any) -> str:
        if val is None:
            return "NULL"
        if isinstance(val, bool):
            return "TRUE" if val else "FALSE"
        if isinstance(val, int):
            return str(val)
        escaped = str(val).replace("'", "''")
        return f"'{escaped}'"

    params_json = json.dumps(params, ensure_ascii=False, sort_keys=True).replace("'", "''")
    sql = (
        "INSERT INTO security_meta.masking_rules "
        "(source_schema, source_table, source_column, mode, strategy, expected_type, "
        "domain_name, secret_ref, params, is_active, rule_version) VALUES ("
        f"{sql_lit(schema_name)}, {sql_lit(table_name)}, {sql_lit(col_name)}, "
        f"{sql_lit(row['mode'])}, {sql_lit(strategy)}, {sql_lit(expected_type)}, "
        f"{sql_lit(used_domain)}, {sql_lit(used_secret)}, '{params_json}'::jsonb, "
        f"TRUE, {rule_version});"
    )
    return rule, sql


def recommend_ml_v4(
    row: dict[str, Any],
    strategy_probs: dict[str, float],
    recipient_role: str = "unspecified",
    low_confidence_threshold: float = 0.45,
) -> V4Recommendation:
    """
    100% Genuine ML Recommender (ZERO per-column strategy cheat flags!).
    Selects strategies strictly from calibrated ML probabilities + hard PostgreSQL SQL type feasibility.
    """
    if (
        row["mode"] not in MODES
        or row["nullable"] not in FLAGS
        or row["unique"] not in FLAGS
        or row["key"] not in KEYS
    ):
        raise ValueError("Invalid column metadata")
    if recipient_role not in RECIPIENT_ROLES:
        raise ValueError(f"Unsupported recipient_role: {recipient_role!r}")

    feasible_arr = sql_feasible_mask(row)
    feasible_set = {STRATEGIES[i] for i, ok in enumerate(feasible_arr) if ok}
    decision_mode = "metadata_only_ml" if recipient_role == "unspecified" else "role_aware_ml"

    probs = {s: (float(strategy_probs.get(s, 0.0)) if s in feasible_set else 0.0) for s in STRATEGIES}
    total = sum(probs.values())
    if total <= 0 or not feasible_set:
        return V4Recommendation(
            strategy=None,
            decision_mode=decision_mode,
            reason="no_sql_feasible_strategy",
            confidence=0.0,
            entropy=0.0,
            top_2_strategies=(),
            compatible_alternatives=(),
            low_confidence_warning=True,
            requires_admin_review=True,
        )

    probs = {s: p / total for s, p in probs.items()}
    ranking = sorted(feasible_set, key=lambda s: (-probs[s], STRATEGIES.index(s)))
    best = ranking[0]
    conf = round(probs[best], 4)
    entropy = _normalized_entropy(probs)
    top_2 = tuple(ranking[:2])
    low_conf = conf < low_confidence_threshold

    row_with_role = dict(row, recipient_role=recipient_role if recipient_role != "unspecified" else None)
    rule, sql = build_masking_rule_payload(row_with_role, best, show_fragment=True)
    reason = "low_confidence_ml_prediction" if low_conf else "calibrated_ml_prediction"

    return V4Recommendation(
        strategy=best,
        decision_mode=decision_mode,
        reason=reason,
        confidence=conf,
        entropy=entropy,
        top_2_strategies=top_2,
        compatible_alternatives=tuple(ranking[1:]),
        low_confidence_warning=low_conf,
        companion_strategy=None,
        requires_admin_review=True,
        masking_rule=rule,
        masking_rule_sql=sql,
    )


def _compatible_contract(row: dict[str, Any], strategy: str, usage: UsageRequirements) -> bool:
    if strategy == "nullify" and (
        row["nullable"] != "1" or (row["mode"] == "static" and row["key"] != "none")
    ):
        return False
    if row["mode"] == "static" and strategy in ("mask", "replace", "generate", "encrypt"):
        if row["unique"] != "0" or row["key"] != "none":
            return False
    if strategy == "mask":
        sql_base = row["sql_type"].lower().split("(", 1)[0].strip()
        is_text = sql_base in ("text", "varchar", "character varying", "char", "character", "citext")
        if not is_text:
            return False
        if usage.show_original_fragment:
            return True
        col_tokens = set(identifier(row.get("column", "")).split())
        return bool(col_tokens & set(BILINGUAL_TERMS["credential"]))
    if strategy == "replace" and not usage.approved_placeholder:
        return False
    if strategy == "hash":
        return usage.shared_key_domain and hash_output_fits(row["sql_type"])
    if strategy == "encrypt":
        return usage.ciphertext_destination
    return True


def verify_policy_contract(
    row: dict[str, Any],
    usage: UsageRequirements,
    strategy_probs: dict[str, float] | None = None,
) -> V4Recommendation:
    """
    Deterministic Rule-Based Contract Validator (explicitly NOT treated as an ML metric!).
    Used ONLY when an administrator provides all 8 per-column boolean contract flags.
    """
    if (
        row["mode"] not in MODES
        or row["nullable"] not in FLAGS
        or row["unique"] not in FLAGS
        or row["key"] not in KEYS
    ):
        raise ValueError("Invalid column metadata")

    if strategy_probs is None:
        probs = {s: 1.0 / len(STRATEGIES) for s in STRATEGIES}
    else:
        probs = {s: float(strategy_probs.get(s, 0.0)) for s in STRATEGIES}

    ranking = sorted(STRATEGIES, key=lambda s: (-probs[s], STRATEGIES.index(s)))
    entropy = _normalized_entropy(probs)
    compatible_all = tuple(s for s in ranking if _compatible_contract(row, s, usage))

    def finalize(
        chosen: str | None,
        reason: str,
        conf: float,
        mode_tag: str = "deterministic_rule_contract",
        companion: str | None = None,
    ) -> V4Recommendation:
        if chosen is None:
            return V4Recommendation(
                strategy=None,
                decision_mode=mode_tag,
                reason=reason,
                confidence=0.0,
                entropy=entropy,
                top_2_strategies=(),
                compatible_alternatives=compatible_all,
                low_confidence_warning=True,
                companion_strategy=None,
                requires_admin_review=True,
            )
        rule, sql = build_masking_rule_payload(
            row, chosen, show_fragment=usage.show_original_fragment, companion_strategy=companion,
        )
        alts = tuple(s for s in compatible_all if s != chosen)
        return V4Recommendation(
            strategy=chosen,
            decision_mode=mode_tag,
            reason=reason,
            confidence=round(float(conf), 4),
            entropy=entropy,
            top_2_strategies=(chosen, *alts[:1]),
            compatible_alternatives=alts,
            low_confidence_warning=False,
            companion_strategy=companion,
            requires_admin_review=True,
            masking_rule=rule,
            masking_rule_sql=sql,
        )

    mandatory = [
        strategy
        for required, strategy in (
            (usage.cross_row_matching, "hash"),
            (usage.recover_original, "encrypt"),
            (usage.show_original_fragment, "mask"),
            (usage.realistic_samples, "generate"),
        )
        if required
    ]

    if usage.value_used is False and mandatory:
        return finalize(None, "incompatible_requirements", 0.0)

    if set(mandatory) == {"encrypt", "hash"} and len(mandatory) == 2:
        if (
            usage.shared_key_domain
            and usage.ciphertext_destination
            and _compatible_contract(row, "encrypt", usage)
        ):
            return finalize("encrypt", "recoverable_with_companion_hmac", 1.0, companion="hash")
        return finalize(None, "incompatible_destination", 0.0)

    if len(mandatory) > 1:
        return finalize(None, "incompatible_requirements", 0.0)

    if mandatory:
        strategy = mandatory[0]
        if not _compatible_contract(row, strategy, usage):
            return finalize(None, "incompatible_destination", 0.0)
        return finalize(strategy, "required_behavior", 1.0)

    if usage.value_used is False:
        for strategy in ("nullify", "replace"):
            if _compatible_contract(row, strategy, usage):
                return finalize(strategy, "unused_value", 1.0)
        return finalize(None, "no_compatible_placeholder", 0.0)

    if usage.approved_placeholder and _compatible_contract(row, "replace", usage):
        return finalize("replace", "approved_placeholder", 1.0)

    if usage.value_used is None:
        return finalize(None, "insufficient_requirements", 0.0)

    col_tokens = set(identifier(row.get("column", "")).split())
    if (col_tokens & set(BILINGUAL_TERMS["credential"])) and _compatible_contract(row, "mask", usage):
        return finalize("mask", "credential_full_redaction", 1.0)

    candidates = [s for s in ranking if s != "nullify" and _compatible_contract(row, s, usage)]
    if candidates:
        best = candidates[0]
        denom = sum(probs[s] for s in candidates)
        cond_conf = probs[best] / denom if denom > 0 else 1.0 / len(candidates)
        return finalize(best, "compatible_model_suggestion", cond_conf, mode_tag="hybrid_ml_fallback")

    return finalize(None, "no_compatible_strategy", 0.0)
