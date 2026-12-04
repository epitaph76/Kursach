import re
from itertools import product

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from masking_data import identifier


SEED = 42
STRUCTURED = ["sql_type", "mode", "nullable", "unique", "key", "length_band"]
CAT_CATEGORIES = ["column", "table", "first_token", "last_token", *STRUCTURED]


def type_metadata(sql_type):
    normalized = " ".join(sql_type.strip().casefold().split())
    base = normalized.split("(", 1)[0].strip()
    if normalized.endswith("[]"):
        return "array", "unspecified"
    if base in ("character varying", "varchar", "character", "char", "bpchar", "text", "citext"):
        match = re.fullmatch(r"[a-z ]+\(\s*(\d+)\s*\)", normalized)
        if match:
            length = int(match.group(1))
            band = "up_to_32" if length <= 32 else "up_to_100" if length <= 100 else "over_100"
        else:
            band = "unspecified"
        return "text", band
    for family, aliases in (
        ("numeric", ("number", "numeric", "decimal", "integer", "smallint", "bigint", "int", "int2", "int4", "int8", "serial", "bigserial", "real", "double precision", "float", "money")),
        ("temporal", ("date", "time", "datetime", "timestamp", "timestamptz", "timestamp with time zone", "timestamp without time zone", "time with time zone", "time without time zone", "interval")),
        ("binary", ("bytea", "blob", "binary", "varbinary")),
        ("json", ("json", "jsonb")),
        ("boolean", ("bool", "boolean")),
        ("uuid", ("uuid",)),
        ("network", ("inet", "cidr", "macaddr", "macaddr8")),
    ):
        if base in aliases:
            return family, "unspecified"
    return "other", "unspecified"


def feature_frame(rows):
    features = []
    for row in rows:
        column = identifier(row["column"])
        table = identifier(row["table"].rsplit(".", 1)[-1])
        if not column or not table:
            raise ValueError("Both column and unqualified table name are required")
        tokens = column.split()
        sql_type, length_band = type_metadata(row["sql_type"])
        features.append({
            "column": column,
            "table": table,
            "first_token": tokens[0],
            "last_token": tokens[-1],
            "column_dynamic": column if row["mode"] == "dynamic" else "",
            "column_static": column if row["mode"] == "static" else "",
            "sql_type": sql_type,
            "length_band": length_band,
            "mode": row["mode"],
            "nullable": row["nullable"],
            "unique": row["unique"],
            "key": row["key"],
        })
    return pd.DataFrame.from_records(features)


def candidate_specs():
    yield "majority", {}
    for strength, weight in product((0.3, 1.0, 3.0), (None, "balanced")):
        yield "logistic", {"C": strength, "class_weight": weight}
    for depth, iterations in product((4, 6), (300, 600)):
        yield "catboost", {"depth": depth, "iterations": iterations}


def build_estimator(name, params):
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "logistic":
        text_columns = ["column", "table", "column_dynamic", "column_static"]
        encoders = [
            (column, TfidfVectorizer(analyzer="char", ngram_range=(2, 5)), column)
            for column in text_columns
        ]
        encoders.append(("metadata", OneHotEncoder(handle_unknown="ignore"), STRUCTURED))
        return Pipeline([
            ("metadata", ColumnTransformer(encoders)),
            ("classifier", LogisticRegression(max_iter=1500, random_state=SEED, **params)),
        ])
    if name == "catboost":
        return Pipeline([
            ("metadata", ColumnTransformer(
                [
                    ("categories", "passthrough", CAT_CATEGORIES),
                    ("column_grams", CountVectorizer(
                        analyzer="char", ngram_range=(3, 5), max_features=180, min_df=2, binary=True
                    ), "column"),
                ],
                sparse_threshold=0.0,
            )),
            ("classifier", CatBoostClassifier(
                loss_function="MultiClass", learning_rate=0.05, random_seed=SEED,
                auto_class_weights="Balanced", thread_count=2, verbose=False, allow_writing_files=False,
                cat_features=list(range(len(CAT_CATEGORIES))), **params,
            )),
        ])
    raise ValueError(f"Unknown candidate: {name}")
