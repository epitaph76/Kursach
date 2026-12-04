import argparse
from pathlib import Path
from time import perf_counter

import joblib
import lightgbm
import numpy as np
import pandas as pd
import xgboost
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight

from experiment import ROOT, score, validation_splits
from masking_data import STRATEGIES, file_hash, read_json, write_json
from masking_model import SEED, STRUCTURED
from v2_experiment import SEMANTIC, build as build_v2, expanded_frame


SOURCE = ROOT / "v2" / "results" / "development.json"
OUTPUT = ROOT / "v3"
CONFIGURATIONS = (
    ("Logistic V2", "logistic", 0),
    ("CatBoost depth 3", "catboost", 3),
    ("CatBoost depth 5", "catboost", 5),
    ("XGBoost depth 3", "xgboost", 3),
    ("XGBoost depth 5", "xgboost", 5),
    ("LightGBM depth 3", "lightgbm", 3),
    ("LightGBM depth 5", "lightgbm", 5),
)


def build(model, depth):
    if model == "logistic":
        return build_v2(("regularized_logistic", 1.0, 3.0))
    transformer = ColumnTransformer([
        ("metadata", OneHotEncoder(handle_unknown="ignore"), STRUCTURED),
        ("terms", "passthrough", SEMANTIC),
        ("column_grams", TfidfVectorizer(
            analyzer="char", ngram_range=(2, 4), min_df=2, max_features=100,
        ), "column"),
        ("table_grams", TfidfVectorizer(
            analyzer="char", ngram_range=(2, 4), min_df=2, max_features=50,
        ), "table"),
    ], sparse_threshold=0.0)
    if model == "catboost":
        estimator = CatBoostClassifier(
            depth=depth, iterations=110, learning_rate=0.075, l2_leaf_reg=6,
            loss_function="MultiClass", thread_count=2, random_seed=SEED,
            verbose=False, allow_writing_files=False,
        )
    elif model == "xgboost":
        estimator = xgboost.XGBClassifier(
            objective="multi:softprob", eval_metric="mlogloss", max_depth=depth,
            learning_rate=0.075, n_estimators=110, min_child_weight=4, reg_lambda=6,
            subsample=0.9, colsample_bytree=0.9, tree_method="hist", n_jobs=2, random_state=SEED,
        )
    elif model == "lightgbm":
        estimator = lightgbm.LGBMClassifier(
            objective="multiclass", max_depth=depth, num_leaves=min(2**depth, 16),
            n_estimators=110, learning_rate=0.075, min_child_samples=8, reg_lambda=6,
            deterministic=True, force_col_wise=True, n_jobs=2, random_state=SEED, verbosity=-1,
        )
    else:
        raise ValueError(f"Unknown model: {model}")
    return Pipeline([("features", transformer), ("classifier", estimator)])


def fit(spec, inputs, labels, authored):
    _, model, depth = spec
    labels = labels.map(STRATEGIES.index).to_numpy()
    weights = np.where(authored, 3.0, 1.0)
    if model != "logistic":
        weights *= compute_sample_weight("balanced", labels)
    return build(model, depth).fit(inputs, labels, classifier__sample_weight=weights)


def predictions(model, frame):
    values = model.predict(frame).reshape(-1).astype(int)
    return [STRATEGIES[i] for i in values]


def benchmark(source, output):
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "metadata_model.joblib"
    report_path = output / "boosting_validation.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    rows = read_json(source)
    frame = expanded_frame(rows)
    labels = pd.Series([row["strategy"] for row in rows])
    authored = pd.Series([row["cohort"] == "authored_development" for row in rows])
    folds = validation_splits(rows, frame, labels)
    results = []
    for spec in CONFIGURATIONS:
        start = perf_counter()
        train_f1, valid_f1 = [], []
        oof = pd.Series("", index=labels.index)
        for train, valid in folds:
            model = fit(spec, frame.iloc[train], labels.iloc[train], authored.iloc[train])
            oof.iloc[valid] = predictions(model, frame.iloc[valid])
            train_f1.append(score(labels.iloc[train], predictions(model, frame.iloc[train]))["macro_f1"])
            valid_f1.append(score(labels.iloc[valid], oof.iloc[valid])["macro_f1"])
        if (oof == "").any():
            raise ValueError("An example was missed by out-of-fold evaluation")
        major = score(labels, oof)["macro_f1"]
        public = score(labels[authored], oof[authored])["macro_f1"]
        results.append({
            "configuration": spec, "author_oof_f1": public, "all_oof_f1": major,
            "training_f1": float(np.mean(train_f1)), "fold_f1": valid_f1,
            "selection_score": 0.7 * public + 0.3 * major, "seconds": perf_counter() - start,
        })
        print(f"{spec[0]}: authored {public:.4f}, all {major:.4f}", flush=True)
    winner = max(results, key=lambda row: row["selection_score"])
    joblib.dump(fit(winner["configuration"], frame, labels, authored), model_path, compress=3)
    write_json(report_path, {
        "development_sha256": file_hash(source), "model_sha256": file_hash(model_path),
        "development_examples": len(rows), "author_examples": int(authored.sum()),
        "winner": winner, "candidates": results,
    })


def freeze_booster_diagnostics(source, output):
    results = read_json(output / "boosting_validation.json")
    if results["development_sha256"] != file_hash(source):
        raise ValueError("Development changed since the grouped validation")
    rows = read_json(source)
    frame = expanded_frame(rows)
    labels = pd.Series([row["strategy"] for row in rows])
    authored = pd.Series([row["cohort"] == "authored_development" for row in rows])
    diagnostics = output / "diagnostic_models"
    diagnostics.mkdir(exist_ok=False)
    selected = {}
    for family in ("catboost", "xgboost", "lightgbm"):
        candidate = max(
            (row for row in results["candidates"] if row["configuration"][1] == family),
            key=lambda row: row["selection_score"],
        )
        path = diagnostics / f"{family}.joblib"
        joblib.dump(fit(candidate["configuration"], frame, labels, authored), path, compress=3)
        selected[family] = {"configuration": candidate["configuration"], "sha256": file_hash(path)}
    write_json(diagnostics / "manifest.json", selected)


def main():
    parser = argparse.ArgumentParser(description="Compare boosting models using grouped development folds.")
    parser.add_argument("--development", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--freeze-diagnostics", action="store_true")
    args = parser.parse_args()
    action = freeze_booster_diagnostics if args.freeze_diagnostics else benchmark
    action(args.development, args.output)


if __name__ == "__main__":
    main()
