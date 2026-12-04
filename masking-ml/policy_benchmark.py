import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, fields
from pathlib import Path

import joblib
import numpy as np

from boosting_experiment import ROOT, predictions
from experiment import score
from masking_data import (
    FLAGS, KEYS, MODES, STRATEGIES, column_fingerprint, file_hash, group_development, read_json, write_json,
)
from masking_model import SEED, feature_frame
from masking_policy import UsageRequirements, recommend
from v2_experiment import expanded_frame


V3 = ROOT / "v3"
CARD_FIELDS = ("family", "case", "table", "column", "sql_type", "nullable", "unique", "key", "mode")
POLICY_FIELDS = tuple(field.name for field in fields(UsageRequirements))
CSV_FIELDS = CARD_FIELDS + POLICY_FIELDS + ("expected", "business_requirement", "source")
MODELS = {
    "v1": ROOT / "results" / "model.joblib",
    "v2": ROOT / "v2" / "results" / "model.joblib",
    "v3_metadata": V3 / "metadata_model.joblib",
    **{family: V3 / "diagnostic_models" / f"{family}.joblib"
       for family in ("catboost", "xgboost", "lightgbm")},
}
REVIEW = "review"


def load_cards(path, cohort):
    examples = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != CSV_FIELDS:
            raise ValueError(f"{path.name} has an unexpected schema")
        for line_num, row in enumerate(reader, 2):
            if not all(row.values()) or None in row:
                raise ValueError(f"{path.name}:{line_num} has a missing or extra field")
            if row["nullable"] not in FLAGS or row["unique"] not in FLAGS or row["key"] not in KEYS:
                raise ValueError(f"{path.name}:{line_num} has an invalid column constraint")
            if row["mode"] not in MODES or row["expected"] not in (*STRATEGIES, REVIEW):
                raise ValueError(f"{path.name}:{line_num} has an invalid expected result")
            if cohort == "public" and (not row["source"].startswith("https://") or row["expected"] == REVIEW):
                raise ValueError(f"{path.name}:{line_num} requires a published example and decision")
            usage = {
                name: (None if row[name] == "?" else row[name] == "1")
                for name in POLICY_FIELDS
            }
            if row["value_used"] not in FLAGS or any(row[name] not in ("0", "1") for name in POLICY_FIELDS[1:]):
                raise ValueError(f"{path.name}:{line_num} has an invalid requirement flag")
            examples.append({
                **{name: row[name] for name in CARD_FIELDS},
                "requirements": usage, "cohort": cohort, "strategy": row["expected"],
                "id": f"{row['family']}/{row['case']}", "source": row["source"],
                "business_requirement": row["business_requirement"],
            })
    return examples


def archived_fingerprints():
    files = [
        ROOT / version / filename
        for version in ("results", "v2/results")
        for filename in ("development.json", "sealed_test.json")
    ]
    fingerprints = {column_fingerprint(row) for file in files for row in read_json(file)}
    for folder, filenames in (
        (ROOT / "data", ("development_public.csv", "development_synthetic.csv", "test_public.csv", "test_synthetic.csv")),
        (ROOT / "v2", ("public_development.csv", "public_test.csv", "synthetic_test.csv")),
    ):
        for filename in filenames:
            with (folder / filename).open(encoding="utf-8-sig", newline="") as stream:
                fingerprints.update(column_fingerprint(row) for row in csv.DictReader(stream))
    fingerprints.add(column_fingerprint({"table": "users", "column": "email"}))
    return fingerprints


def freeze(run):
    archive = archived_fingerprints()
    cards = load_cards(V3 / "public_policy_cards.csv", "public") + load_cards(V3 / "synthetic_policy_cards.csv", "synthetic")
    included = [row for row in cards if column_fingerprint(row) not in archive]
    included = group_development(included)
    if len({row["id"] for row in included}) != len(included):
        raise ValueError("Duplicate case IDs in the new test")
    for cohort in ("public", "synthetic"):
        subset = [row for row in included if row["cohort"] == cohort]
        if len({row["group"] for row in subset}) < 6 or not set(STRATEGIES) <= {row["strategy"] for row in subset}:
            raise ValueError(f"Too little independent {cohort} coverage")
    if not any(row["strategy"] == REVIEW for row in included):
        raise ValueError("The fixed review safety cases are missing")
    run.mkdir(parents=True, exist_ok=False)
    holdout = run / "sealed_test.json"
    write_json(holdout, included)
    diagnostics = read_json(V3 / "diagnostic_models" / "manifest.json")
    model_digests = {name: file_hash(path) for name, path in MODELS.items()}
    if any(selected["sha256"] != model_digests[family] for family, selected in diagnostics.items()):
        raise ValueError("A diagnostic booster's saved model does not match the grouped-validation selection")
    write_json(run / "audit.json", {
        "test_sha256": file_hash(holdout),
        "model_sha256": model_digests,
        "policy_and_evaluator_sha256": {
            filename: file_hash(ROOT / filename) for filename in ("masking_policy.py", "policy_benchmark.py")
        },
        "excluded_archived_matches": sorted({row["id"] for row in cards} - {row["id"] for row in included}),
        "examples": dict(Counter(row["cohort"] for row in included)),
        "groups": {cohort: len({row["group"] for row in included if row["cohort"] == cohort})
                   for cohort in ("public", "synthetic")},
        "public_class_counts": dict(Counter(row["strategy"] for row in included if row["cohort"] == "public")),
    })
    print(f"Sealed {len(included)} new policy cases", flush=True)


def distributions(model, frame):
    encoded = model.classes_.astype(int)
    probabilities = model.predict_proba(frame)
    return [[STRATEGIES[encoded[j]] for j in np.argsort(-values, kind="stable")] for values in probabilities]


def _macro_f1(target, predicted):
    labels = np.unique(target)
    return float(np.mean([
        2 * np.count_nonzero((target == label) & (predicted == label))
        / (np.count_nonzero(target == label) + np.count_nonzero(predicted == label))
        for label in labels
    ]))


def paired_interval(expected, base, candidate, groups, iterations=2000):
    group_rows = defaultdict(list)
    for index, group in enumerate(groups):
        group_rows[group].append(index)
    blocks = list(group_rows.values())
    target, old, new = map(np.asarray, (expected, base, candidate))
    rng = np.random.default_rng(SEED)
    changes = []
    for indices in rng.integers(len(blocks), size=(iterations, len(blocks))):
        sample = np.concatenate([blocks[i] for i in indices])
        changes.append(_macro_f1(target[sample], new[sample]) - _macro_f1(target[sample], old[sample]))
    return np.percentile(changes, [2.5, 97.5]).tolist()


def evaluate(run):
    output = run / "evaluation.json"
    if output.exists():
        raise FileExistsError("This locked test has already been scored")
    audit = read_json(run / "audit.json")
    holdout = run / "sealed_test.json"
    frozen_paths = (
        [(holdout, audit["test_sha256"])]
        + [(path, audit["model_sha256"][name]) for name, path in MODELS.items()]
        + [(ROOT / filename, digest) for filename, digest in audit["policy_and_evaluator_sha256"].items()]
    )
    for path, digest in frozen_paths:
        if digest != file_hash(path):
            raise ValueError(f"Locked artifact changed: {path.name}")
    rows = read_json(holdout)
    if {column_fingerprint(row) for row in rows} & archived_fingerprints():
        raise ValueError("A held-out column matches a known case")
    plain, enhanced = feature_frame(rows), expanded_frame(rows)
    metadata = joblib.load(MODELS["v3_metadata"])
    rankings = distributions(metadata, enhanced)
    predicted = {
        "v1": joblib.load(MODELS["v1"]).predict(plain).reshape(-1).tolist(),
        "v2": joblib.load(MODELS["v2"]).predict(enhanced).reshape(-1).tolist(),
        "v3_metadata": predictions(metadata, enhanced),
    }
    for family in ("catboost", "xgboost", "lightgbm"):
        predicted[family] = predictions(joblib.load(MODELS[family]), enhanced)
    decisions = [
        recommend(row, UsageRequirements(**row["requirements"]), ranking)
        for row, ranking in zip(rows, rankings, strict=True)
    ]
    predicted["v3_policy"] = [decision.strategy or REVIEW for decision in decisions]
    actual = [row["strategy"] for row in rows]
    subsets = {
        cohort: [i for i, row in enumerate(rows) if row["cohort"] == cohort and actual[i] != REVIEW]
        for cohort in ("public", "synthetic")
    }
    results = {
        name: {
            cohort: score([actual[i] for i in indices], [picks[i] for i in indices])
            for cohort, indices in subsets.items()
        }
        for name, picks in predicted.items()
    }
    main = subsets["public"]
    interval = paired_interval(
        [actual[i] for i in main], [predicted["v3_metadata"][i] for i in main],
        [predicted["v3_policy"][i] for i in main], [rows[i]["group"] for i in main],
    )
    safety = [i for i, expected in enumerate(actual) if expected == REVIEW]
    write_json(output, {
        "test_sha256": audit["test_sha256"], "metrics": results, "public_delta_ci95": interval,
        "mandatory_review": {"examples": len(safety), "passed": sum(decisions[i].strategy is None for i in safety)},
        "extra_reviews": {
            cohort: sum(decisions[i].strategy is None for i in indices) for cohort, indices in subsets.items()
        },
        "predictions": [
            {
                "id": row["id"], "actual": actual[i], "cohort": row["cohort"],
                **{name: picks[i] for name, picks in predicted.items()}, "reason": decisions[i].reason,
            }
            for i, row in enumerate(rows)
        ],
    })
    print(json.dumps({
        name: {cohort: value["macro_f1"] for cohort, value in parts.items()}
        for name, parts in results.items()
    }))


def cli_suggest(args):
    with args.request.open(encoding="utf-8-sig") as stream:
        request = json.load(stream)
    keys = ("table", "column", "sql_type", "nullable", "unique", "key", "mode")
    row = {key: request["column_metadata"][key] for key in keys}
    requirements = UsageRequirements(**request["requirements"])
    ranking = distributions(joblib.load(MODELS["v3_metadata"]), expanded_frame([row]))[0]
    print(json.dumps(asdict(recommend(row, requirements, ranking)), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="Evaluate context-aware strategy recommendations.")
    parser.add_argument("--run", type=Path, default=V3 / "policy_results")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze")
    commands.add_parser("evaluate")
    suggestion = commands.add_parser("suggest")
    suggestion.add_argument("request", type=Path)
    args = parser.parse_args()
    if args.command == "suggest":
        cli_suggest(args)
    else:
        {"freeze": freeze, "evaluate": evaluate}[args.command](args.run)


if __name__ == "__main__":
    main()
