from dataclasses import asdict, dataclass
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
        "binding", "guid", "uuid", "snils", "inn", "идентификатор", "инн", "снилс", "связь",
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
    "credential": ("password", "passwd", "pwd", "credential", "secret", "пароль", "секрет"),
    "personal_date": ("birth", "birthday", "birthdate", "dob", "hiredate", "expiry", "рождения", "дата"),
    "category": (
        "status", "type", "category", "class", "segment", "bucket", "band",
        "kind", "mood", "flag", "label", "topic", "purpose", "reason", "категория", "статус", "тип",
    ),
}

CATEGORICAL_FEATURES = ["mode", "sql_fam", "len_band"]
BINARY_FEATURES = [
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


def v4_feature_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """De-confounded metadata feature extraction without missingness ('?') label leakage."""
    records = []
    for row in rows:
        col = identifier(row["column"])
        tbl = identifier(row["table"].rsplit(".", 1)[-1])
        if not col or not tbl:
            raise ValueError("Both column and unqualified table name are required")
        col_toks = set(col.split())
        tbl_toks = set(tbl.split())
        all_toks = col_toks | tbl_toks
        raw_sql = row["sql_type"].strip()
        if raw_sql == "?":
            sql_fam, len_band = "unknown", "none"
        else:
            sql_fam, len_band = type_metadata(raw_sql)
            if sql_fam == "other":
                sql_fam = "unknown"
            if len_band == "unspecified":
                len_band = "none"

        rec: dict[str, Any] = {
            "column": col,
            "table": tbl,
            "col_tbl": f"{tbl} {col}",
            "column_dynamic": col if row["mode"] == "dynamic" else "",
            "column_static": col if row["mode"] == "static" else "",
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
            "has_key_or_unique": int(row["unique"] == "1" or row["key"] in ("pk", "fk", "pk_fk")),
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


def hash_output_fits(sql_type: str) -> bool:
    normalized = " ".join(sql_type.strip().lower().split())
    if normalized in ("text", "varchar", "character varying", "bytea"):
        return True
    text_limit = re.fullmatch(r"(?:varchar|character varying)\s*\(\s*(\d+)\s*\)", normalized)
    return bool(text_limit and int(text_limit.group(1)) >= 64)


def sql_feasible_mask(row: dict[str, Any]) -> np.ndarray:
    """Boolean mask over STRATEGIES enforcing PostgreSQL physical column constraints."""
    mask = np.ones(len(STRATEGIES), dtype=bool)
    if row["nullable"] == "0":
        mask[STRATEGIES.index("nullify")] = False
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
    """Aligns probabilities to STRATEGIES, applies temperature calibration, and zeroes infeasible classes."""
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
    """Finds optimal temperature T on OOF predictions minimizing multiclass negative log-likelihood."""
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.5, 2.5, 81):
        scaled = np.clip(temperature_scale(raw_probs, float(t)), 1e-9, 1.0)
        nll = float(-np.mean(np.log(scaled[np.arange(len(target_indices)), target_indices])))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)


def build_v4_estimator(family: str, param: float | int) -> Pipeline:
    if family == "logistic":
        text = [
            ("col_c", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True), "column"),
            ("tbl_c", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True), "table"),
            ("dyn_c", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True), "column_dynamic"),
            ("sta_c", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True), "column_static"),
        ]
        ct = ColumnTransformer(text + [
            ("cats", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("bins", "passthrough", BINARY_FEATURES),
        ])
        clf = LogisticRegression(C=float(param), class_weight="balanced", max_iter=1500, random_state=SEED)
        return Pipeline([("features", ct), ("classifier", clf)])

    ct = ColumnTransformer([
        ("cats", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ("bins", "passthrough", BINARY_FEATURES),
        ("col_c", TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, max_features=120), "column"),
        ("tbl_c", TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, max_features=50), "table"),
    ], sparse_threshold=0.0)
    depth = int(param)
    if family == "lightgbm":
        clf = lightgbm.LGBMClassifier(
            objective="multiclass", max_depth=depth, num_leaves=min(2**depth, 16),
            n_estimators=120, learning_rate=0.06, min_child_samples=6, reg_lambda=6,
            deterministic=True, force_col_wise=True, n_jobs=2, random_state=SEED, verbosity=-1,
        )
    elif family == "xgboost":
        clf = xgboost.XGBClassifier(
            objective="multi:softprob", eval_metric="mlogloss", max_depth=depth,
            learning_rate=0.06, n_estimators=120, min_child_weight=4, reg_lambda=6,
            subsample=0.9, colsample_bytree=0.9, tree_method="hist", n_jobs=2, random_state=SEED,
        )
    elif family == "catboost":
        clf = CatBoostClassifier(
            depth=depth, iterations=130, learning_rate=0.07, l2_leaf_reg=6,
            loss_function="MultiClass", thread_count=2, random_seed=SEED,
            verbose=False, allow_writing_files=False,
        )
    else:
        raise ValueError(f"Unknown V4 estimator family: {family}")
    return Pipeline([("features", ct), ("classifier", clf)])


def fit_v4_estimator(
    family: str,
    param: float | int,
    frame: pd.DataFrame,
    labels: pd.Series,
    authored: pd.Series,
) -> Pipeline:
    weights = np.where(authored, 3.0, 1.0)
    if family == "logistic":
        return build_v4_estimator(family, param).fit(frame, labels, classifier__sample_weight=weights)
    y_int = labels.map(STRATEGIES.index).to_numpy()
    weights = weights * compute_sample_weight("balanced", y_int)
    return build_v4_estimator(family, param).fit(frame, y_int, classifier__sample_weight=weights)


@dataclass(frozen=True)
class V4Recommendation:
    strategy: str | None
    reason: str
    confidence: float
    entropy: float
    compatible_alternatives: tuple[str, ...]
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


def _compatible_v4(row: dict[str, Any], strategy: str, usage: UsageRequirements) -> bool:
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
        # Full redaction of secret/credential fields (e.g. password masking without exposing fragments)
        col_tokens = set(identifier(row.get("column", "")).split())
        return bool(col_tokens & set(BILINGUAL_TERMS["credential"]))
    if strategy == "replace" and not usage.approved_placeholder:
        return False
    if strategy == "hash":
        return usage.shared_key_domain and hash_output_fits(row["sql_type"])
    if strategy == "encrypt":
        return usage.ciphertext_destination
    return True


def build_masking_rule_payload(
    row: dict[str, Any],
    strategy: str,
    usage: UsageRequirements,
    companion_strategy: str | None = None,
    domain: str = "default_domain",
    secret_ref: str = "pgcrypto_key_v1",
    rule_version: int = 1,
) -> tuple[dict[str, Any], str]:
    """Builds JSONB parameters and INSERT SQL for the PostgreSQL masking_rules catalog (Section 1.4)."""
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
        if not usage.show_original_fragment and (col_tokens & set(BILINGUAL_TERMS["credential"])):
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


def recommend_v4(
    row: dict[str, Any],
    usage: UsageRequirements,
    strategy_probs: dict[str, float] | None = None,
) -> V4Recommendation:
    """
    Neuro-symbolic V4 recommender combining calibrated ML probabilities, PostgreSQL constraints,
    dual cryptographic contract support (encrypt + companion HMAC), and masking_rules generation.
    """
    if (
        row["mode"] not in MODES
        or row["nullable"] not in FLAGS
        or row["unique"] not in FLAGS
        or row["key"] not in KEYS
    ):
        raise ValueError("Invalid column metadata")

    if strategy_probs is None:
        uniform = 1.0 / len(STRATEGIES)
        probs = {s: uniform for s in STRATEGIES}
    else:
        probs = {s: float(strategy_probs.get(s, 0.0)) for s in STRATEGIES}

    ranking = sorted(STRATEGIES, key=lambda s: (-probs[s], STRATEGIES.index(s)))
    entropy = _normalized_entropy(probs)
    compatible_all = tuple(s for s in ranking if _compatible_v4(row, s, usage))

    def finalize(
        chosen: str | None,
        reason: str,
        conf: float,
        companion: str | None = None,
    ) -> V4Recommendation:
        if chosen is None:
            return V4Recommendation(
                strategy=None,
                reason=reason,
                confidence=0.0,
                entropy=entropy,
                compatible_alternatives=compatible_all,
                companion_strategy=None,
                requires_admin_review=True,
                masking_rule=None,
                masking_rule_sql=None,
            )
        rule, sql = build_masking_rule_payload(row, chosen, usage, companion_strategy=companion)
        alts = tuple(s for s in compatible_all if s != chosen)
        return V4Recommendation(
            strategy=chosen,
            reason=reason,
            confidence=round(float(conf), 4),
            entropy=entropy,
            compatible_alternatives=alts,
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

    # Dual cryptographic contract: authorized recovery + deterministic equality lookup
    # (e.g. Always Encrypted deterministic / Cloud DLP encrypt + HMAC join index)
    if set(mandatory) == {"encrypt", "hash"} and len(mandatory) == 2:
        if (
            usage.shared_key_domain
            and usage.ciphertext_destination
            and _compatible_v4(row, "encrypt", usage)
        ):
            conf = max(0.85, probs["encrypt"] + probs["hash"])
            return finalize("encrypt", "recoverable_with_companion_hmac", min(1.0, conf), companion="hash")
        return finalize(None, "incompatible_destination", 0.0)

    if len(mandatory) > 1:
        return finalize(None, "incompatible_requirements", 0.0)

    if mandatory:
        strategy = mandatory[0]
        if not _compatible_v4(row, strategy, usage):
            return finalize(None, "incompatible_destination", 0.0)
        conf = max(0.9, probs[strategy])
        return finalize(strategy, "required_behavior", conf)

    if usage.value_used is False:
        for strategy in ("nullify", "replace"):
            if _compatible_v4(row, strategy, usage):
                return finalize(strategy, "unused_value", max(0.9, probs[strategy]))
        return finalize(None, "no_compatible_placeholder", 0.0)

    if usage.approved_placeholder and _compatible_v4(row, "replace", usage):
        return finalize("replace", "approved_placeholder", max(0.9, probs["replace"]))

    if usage.value_used is None:
        return finalize(None, "insufficient_requirements", 0.0)

    # Full redaction of secret/credential columns when value is retained as a redacted field
    col_tokens = set(identifier(row.get("column", "")).split())
    if (col_tokens & set(BILINGUAL_TERMS["credential"])) and _compatible_v4(row, "mask", usage):
        return finalize("mask", "credential_full_redaction", max(0.8, probs["mask"]))

    candidates = [s for s in ranking if s != "nullify" and _compatible_v4(row, s, usage)]
    if candidates:
        best = candidates[0]
        denom = sum(probs[s] for s in candidates)
        cond_conf = probs[best] / denom if denom > 0 else 1.0 / len(candidates)
        return finalize(best, "compatible_model_suggestion", cond_conf)

    return finalize(None, "no_compatible_strategy", 0.0)
