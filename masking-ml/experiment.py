import argparse
import json
from pathlib import Path
from statistics import mean, pstdev

import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

from masking_data import (
    FLAGS, KEYS, MODES, STRATEGIES, column_fingerprint, file_hash, partition, read_json, write_json,
)
from masking_model import SEED, build_estimator, candidate_specs, feature_frame


ROOT = Path(__file__).resolve().parent


def prepare(run):
    dev, test, audit = partition(ROOT / "data")
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "development.json", dev)
    sealed = run / "sealed_test.json"
    write_json(sealed, test)
    audit["test_sha256"] = file_hash(sealed)
    write_json(run / "split_audit.json", audit)
    print(f"Development: {len(dev)} examples. Test sealed: {len(test)} examples.", flush=True)


def validation_splits(rows, frame, labels):
    groups = [row["group"] for row in rows]
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(split.split(frame, labels, groups))
    for training, validation in folds:
        if {groups[i] for i in training} & {groups[i] for i in validation}:
            raise ValueError("A schema group straddles the training and validation sets")
        if {column_fingerprint(rows[i]) for i in training} & {
            column_fingerprint(rows[i]) for i in validation
        }:
            raise ValueError("A column fingerprint straddles the training and validation sets")
        if set(labels.iloc[training]) != set(STRATEGIES) or set(labels.iloc[validation]) != set(STRATEGIES):
            raise ValueError("Each fold must contain all six strategies in both sets")
    return folds


def train(run):
    manifest_path = run / "frozen_model.json"
    if manifest_path.exists():
        raise FileExistsError(f"Model already frozen in {run}")

    dev_path = run / "development.json"
    rows = read_json(dev_path)
    frame = feature_frame(rows)
    labels = frame["mode"].copy()
    labels[:] = [row["strategy"] for row in rows]
    folds = validation_splits(rows, frame, labels)
    candidates = []
    for name, params in candidate_specs():
        scores = []
        for training, validation in folds:
            estimator = build_estimator(name, params)
            estimator.fit(frame.iloc[training], labels.iloc[training])
            predicted = estimator.predict(frame.iloc[validation]).reshape(-1)
            scores.append(float(f1_score(labels.iloc[validation], predicted, labels=STRATEGIES, average="macro")))
        candidates.append({
            "name": name, "params": params, "fold_scores": scores, "mean": mean(scores), "std": pstdev(scores),
        })
        print(f"{name} {params}: {mean(scores):.4f}", flush=True)

    baselines = next(row for row in candidates if row["name"] == "majority")
    winner = max((row for row in candidates if row["name"] != "majority"), key=lambda row: row["mean"])
    model_path, baseline_path = run / "model.joblib", run / "baseline.joblib"
    joblib.dump(build_estimator(winner["name"], winner["params"]).fit(frame, labels), model_path, compress=3)
    joblib.dump(build_estimator("majority", {}).fit(frame, labels), baseline_path, compress=3)
    write_json(manifest_path, {
        "winner": winner,
        "baseline": baselines,
        "candidates": candidates,
        "folds": [
            {
                "training_rows": len(training),
                "validation_rows": len(validation),
                "validation_groups": sorted({rows[i]["group"] for i in validation}),
            }
            for training, validation in folds
        ],
        "development_sha256": file_hash(dev_path),
        "model_sha256": file_hash(model_path),
        "baseline_sha256": file_hash(baseline_path),
    })
    print(f"Frozen winner: {winner['name']} {winner['params']}", flush=True)


def score(labels, predictions):
    precision, recall, f1, counts = precision_recall_fscore_support(
        labels, predictions, labels=STRATEGIES, zero_division=0,
    )
    return {
        "examples": len(labels),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": mean(float(value) for value, count in zip(f1, counts) if count),
        "by_class": {
            strategy: {
                "precision": float(p) if count else None,
                "recall": float(r) if count else None,
                "f1": float(f) if count else None,
                "support": int(count),
            }
            for strategy, p, r, f, count in zip(STRATEGIES, precision, recall, f1, counts)
        },
        "confusion_matrix": confusion_matrix(labels, predictions, labels=STRATEGIES).tolist(),
    }


def evaluate(run):
    destination = run / "evaluation.json"
    if destination.exists():
        raise FileExistsError(f"Test already evaluated in {run}")
    frozen = read_json(run / "frozen_model.json")
    audit = read_json(run / "split_audit.json")
    sealed = run / "sealed_test.json"
    model_path, baseline_path = run / "model.joblib", run / "baseline.joblib"
    for path, digest in (
        (sealed, audit["test_sha256"]), (model_path, frozen["model_sha256"]),
        (baseline_path, frozen["baseline_sha256"]),
    ):
        if file_hash(path) != digest:
            raise ValueError(f"{path.name} changed after freezing")
    test = read_json(sealed)
    frame = feature_frame(test)
    predicted = joblib.load(model_path).predict(frame).reshape(-1).tolist()
    base = joblib.load(baseline_path).predict(frame).reshape(-1).tolist()
    labels = [row["strategy"] for row in test]
    cohorts = {}
    for name in ("public", "synthetic"):
        indices = [i for i, row in enumerate(test) if row["cohort"] == name]
        cohorts[name] = score([labels[i] for i in indices], [predicted[i] for i in indices])
    overall = score(labels, predicted)
    results = {
        "model": frozen["winner"]["name"],
        "strategy_order": list(STRATEGIES),
        "overall": overall,
        "holdout_cohorts": cohorts,
        "majority": score(labels, base),
        "test_sha256": audit["test_sha256"],
        "model_sha256": frozen["model_sha256"],
        "predictions": [
            {"id": row["id"], "cohort": row["cohort"], "expected": row["strategy"], "predicted": prediction}
            for row, prediction in zip(test, predicted, strict=True)
        ],
    }
    write_json(destination, results)
    print(f"Test macro-F1: {overall['macro_f1']:.4f}. Accuracy: {overall['accuracy']:.4f}.", flush=True)


def suggest(run, args):
    model = joblib.load(run / "model.joblib")
    frame = feature_frame([{field: getattr(args, field) for field in (
        "table", "column", "sql_type", "mode", "nullable", "unique", "key",
    )}])
    strategy = str(model.predict(frame).reshape(-1)[0])
    probabilities = model.predict_proba(frame)[0]
    class_index = list(model.classes_).index(strategy)
    print(json.dumps({
        "strategy": strategy,
        "model_score": float(probabilities[class_index]),
        "requires_admin_review": True,
    }, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="Benchmark masking-strategy recommendations.")
    parser.add_argument("--run", type=Path, default=ROOT / "results")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "train", "evaluate"):
        commands.add_parser(command)
    predict = commands.add_parser("suggest")
    for option in ("table", "column", "sql-type"):
        predict.add_argument(f"--{option}", required=True)
    predict.add_argument("--mode", choices=MODES, required=True)
    predict.add_argument("--nullable", choices=FLAGS, default="?")
    predict.add_argument("--unique", choices=FLAGS, default="?")
    predict.add_argument("--key", choices=KEYS, default="?")
    args = parser.parse_args()
    if args.command == "suggest":
        suggest(args.run, args)
    else:
        {"prepare": prepare, "train": train, "evaluate": evaluate}[args.command](args.run)


if __name__ == "__main__":
    main()
