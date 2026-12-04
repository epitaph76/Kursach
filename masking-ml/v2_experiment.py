import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from experiment import ROOT, score, validation_splits
from masking_data import (
    FLAGS, KEYS, MODES, STRATEGIES, column_fingerprint, file_hash, group_development, read_json, write_json,
)
from masking_model import SEED, STRUCTURED, feature_frame


DATA = ROOT / "v2"
V1 = ROOT / "results"
V2 = DATA / "results"
FIELDS = ("family", "table", "column", "sql_type", "nullable", "unique", "key", "mode", "strategy", "reference")
POLICY_TERMS = {
    "mail": ("email", "mail", "mailbox", "почта", "почты", "емейл"),
    "phone": ("phone", "tel", "telephone", "mobile", "fax", "телефон", "мобильный"),
    "name": ("name", "surname", "forename", "firstname", "lastname", "фио", "фамилия", "имя"),
    "location": ("address", "city", "street", "region", "zipcode", "postal", "адрес", "город", "индекс"),
    "identifier": ("id", "identifier", "reference", "ref", "key", "token", "ssn", "passport", "идентификатор", "инн"),
    "numeric_code": ("code", "number", "no", "pin", "card", "iban", "номер"),
    "notes": ("note", "notes", "memo", "description", "comment", "remarks", "примечание", "комментарий"),
    "document": ("pdf", "document", "contract", "scan", "image", "attachment", "file", "документ", "договор"),
    "credential": ("password", "credential", "secret", "пароль"),
    "personal_date": ("birth", "birthday", "dob", "рождения"),
}
SEMANTIC = list(POLICY_TERMS)
ADVENTUREWORKS_SCHEMAS = {"humanresources", "person", "production", "purchasing", "sales"}


def collect(path, cohort, allowed_providers):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != FIELDS:
            raise ValueError(f"{path.name} has an unexpected schema")
        rows = []
        for row in reader:
            if not all(row.values()) or None in row:
                raise ValueError(f"Missing field in {path.name}")
            provider = row["family"].split("/", 1)[0]
            if (
                provider not in allowed_providers or row["mode"] not in MODES
                or row["strategy"] not in STRATEGIES or row["nullable"] not in FLAGS
                or row["unique"] not in FLAGS or row["key"] not in KEYS
                or (row["strategy"] == "nullify" and row["nullable"] == "0")
            ):
                raise ValueError(f"Invalid annotation: {row}")
            row["id"] = "/".join(row[key] for key in ("family", "table", "column", "mode", "strategy"))
            row["cohort"] = cohort
            row["provider"] = provider
            rows.append(row)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate annotation in {path.name}")
    return rows


def prepare(run):
    old_development = read_json(V1 / "development.json")
    old_test = read_json(V1 / "sealed_test.json")
    old_fingerprints = {column_fingerprint(row) for row in old_development + old_test}
    old_fingerprints.add(column_fingerprint({"table": "users", "column": "email"}))
    old_test_fingerprints = {column_fingerprint(row) for row in old_test}
    new_policies = collect(
        DATA / "public_development.csv", "authored_development", {"greenmask", "pgstream"}
    )
    for row in new_policies:
        family = row["family"]
        if family.startswith("greenmask/") and family.split("/", 1)[1].split(".")[0] in ADVENTUREWORKS_SCHEMAS:
            row["family"] = "greenmask/adventureworks"
    external = collect(DATA / "public_test.csv", "external", {"dalibo", "pgedge"})
    challenge = collect(DATA / "synthetic_test.csv", "challenge", {"challenge"})
    unfiltered_test = external + challenge
    test = [row for row in unfiltered_test if column_fingerprint(row) not in old_fingerprints]
    reserved = {column_fingerprint(row) for row in unfiltered_test} | old_test_fingerprints
    prior_family = [row for row in new_policies if row["family"].startswith("greenmask/bookings.")]
    dev = group_development([
        row for row in old_development + new_policies
        if column_fingerprint(row) not in reserved and row not in prior_family
    ])
    fingerprints = {column_fingerprint(row) for row in test}
    if fingerprints & ({column_fingerprint(row) for row in dev} | old_fingerprints):
        raise ValueError("A V2 test column straddles the development or V1 sets")
    if {r["strategy"] for r in test} != set(STRATEGIES):
        raise ValueError("The fixed test must cover all six strategies")
    if {r["provider"] for r in test if r["cohort"] == "external"} != {"dalibo", "pgedge"}:
        raise ValueError("An external test provider is missing")

    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "development.json", dev)
    write_json(run / "sealed_test.json", test)
    audit = {
        "sha256": file_hash(run / "sealed_test.json"),
        "development_sha256": file_hash(run / "development.json"),
        "development": dict(Counter(row["cohort"] for row in dev)),
        "validation_groups": len({row["group"] for row in dev}),
        "extracted_author_policies": len(new_policies),
        "removed_development_ids": sorted(
            row["id"] for row in old_development + new_policies
            if column_fingerprint(row) in reserved or row in prior_family
        ),
        "test": dict(Counter(row["cohort"] for row in test)),
        "test_providers": dict(Counter(row["provider"] for row in test)),
        "removed_test_ids": sorted(
            row["id"] for row in unfiltered_test if column_fingerprint(row) in old_fingerprints
        ),
    }
    write_json(run / "audit.json", audit)
    print(f"Prepared {len(dev)} development examples and sealed {len(test)} test examples.", flush=True)


def expanded_frame(rows):
    frame = feature_frame(rows)
    words = frame["column"].str.split()
    for feature, vocabulary in POLICY_TERMS.items():
        terms = set(vocabulary)
        frame[feature] = words.map(lambda tokens: int(bool(terms.intersection(tokens))))
    return frame


def build(spec):
    family, strength, _ = spec
    if family == "regularized_logistic":
        text = [
            (column, TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True), column)
            for column in ("column", "table", "column_dynamic", "column_static")
        ]
        transformer = ColumnTransformer(text + [
            ("metadata", OneHotEncoder(handle_unknown="ignore"), STRUCTURED),
            ("semantics", "passthrough", SEMANTIC),
        ])
        model = LogisticRegression(C=strength, class_weight="balanced", max_iter=1500, random_state=SEED)
    else:
        categories = [*STRUCTURED, "first_token", "last_token"]
        transformer = ColumnTransformer([
            ("metadata", "passthrough", categories),
            ("semantics", "passthrough", SEMANTIC),
        ])
        model = CatBoostClassifier(
            depth=strength, iterations=110, learning_rate=0.07, l2_leaf_reg=6,
            cat_features=list(range(len(categories))), auto_class_weights="Balanced",
            loss_function="MultiClass", verbose=False, allow_writing_files=False,
            thread_count=2, random_seed=SEED,
        )
    return Pipeline([("features", transformer), ("classifier", model)])


def fit(spec, frame, labels, authored):
    weights = authored.map({True: spec[2], False: 1.0})
    return build(spec).fit(frame, labels, classifier__sample_weight=weights.to_numpy())


def flat_prediction(model, frame):
    return model.predict(frame).reshape(-1).tolist()


def develop(run):
    manifest = run / "frozen.json"
    if manifest.exists():
        raise FileExistsError("A model has already been frozen in this run")
    datafile = run / "development.json"
    rows = read_json(datafile)
    frame = expanded_frame(rows)
    labels = pd.Series([row["strategy"] for row in rows])
    authored = pd.Series([row["cohort"] == "authored_development" for row in rows])
    folds = validation_splits(rows, frame, labels)
    specs = [
        ("regularized_logistic", 0.3, 1.0), ("regularized_logistic", 1.0, 1.0),
        ("regularized_logistic", 0.3, 3.0), ("regularized_logistic", 1.0, 3.0),
        ("shallow_catboost", 3, 1.0), ("shallow_catboost", 3, 3.0),
        ("shallow_catboost", 5, 1.0), ("shallow_catboost", 5, 3.0),
    ]
    results = []
    for spec in specs:
        oof = pd.Series("", index=labels.index)
        fold_training_scores = []
        for tr, val in folds:
            model = fit(spec, frame.iloc[tr], labels.iloc[tr], authored.iloc[tr])
            oof.iloc[val] = flat_prediction(model, frame.iloc[val])
            fold_training_scores.append(score(labels.iloc[tr], flat_prediction(model, frame.iloc[tr]))["macro_f1"])
        if (oof == "").any():
            raise ValueError("An example was missed by out-of-fold evaluation")
        all_f1 = score(labels, oof)["macro_f1"]
        author_f1 = score(labels[authored], oof[authored])["macro_f1"]
        objective = 0.7 * author_f1 + 0.3 * all_f1
        results.append({
            "spec": spec, "author_oof_f1": author_f1, "all_oof_f1": all_f1,
            "mean_fit_f1": sum(fold_training_scores) / len(folds), "objective": objective,
        })
        print(f"{spec}: authored OOF {author_f1:.4f}, all OOF {all_f1:.4f}", flush=True)
    best = max(results, key=lambda row: row["objective"])
    model_path = run / "model.joblib"
    joblib.dump(fit(best["spec"], frame, labels, authored), model_path, compress=3)
    write_json(manifest, {
        "winner": best, "candidates": results, "model_sha256": file_hash(model_path),
        "development_sha256": file_hash(datafile), "original_model_sha256": file_hash(V1 / "model.joblib"),
    })
    print(f"Frozen V2 model: {best['spec']}", flush=True)


def indistinguishable(rows, frame):
    encode = defaultdict(list)
    for i, vector in enumerate(frame.itertuples(index=False, name=None)):
        encode[vector].append(rows[i])
    return [
        [{"id": row["id"], "expected": row["strategy"], "reference": row["reference"]} for row in matches]
        for matches in encode.values() if len({row["strategy"] for row in matches}) > 1
    ]


def evaluate(run):
    output = run / "evaluation.json"
    if output.exists():
        raise FileExistsError("V2's test was already scored in this run")
    frozen, audit = read_json(run / "frozen.json"), read_json(run / "audit.json")
    test_path, model_path = run / "sealed_test.json", run / "model.joblib"
    for path, digest in (
        (test_path, audit["sha256"]), (model_path, frozen["model_sha256"]),
        (V1 / "model.joblib", frozen["original_model_sha256"]),
        (run / "development.json", audit["development_sha256"]),
    ):
        if file_hash(path) != digest:
            raise ValueError(f"Hash mismatch for {path.name}")
    if frozen["development_sha256"] != audit["development_sha256"]:
        raise ValueError("The trained model used an unfrozen development set")
    rows = read_json(test_path)
    frame = expanded_frame(rows)
    predictions = {
        "v1": flat_prediction(joblib.load(V1 / "model.joblib"), feature_frame(rows)),
        "v2": flat_prediction(joblib.load(model_path), frame),
    }
    slices = {
        "all": list(range(len(rows))),
        **{
            cohort: [i for i, row in enumerate(rows) if row["cohort"] == cohort]
            for cohort in ("external", "challenge")
        },
    }
    scores = {
        model: {
            subset: score([rows[i]["strategy"] for i in indices], [predicted[i] for i in indices])
            for subset, indices in slices.items()
        }
        for model, predicted in predictions.items()
    }
    write_json(output, {
        "test_sha256": audit["sha256"], "metrics": scores,
        "indistinguishable_conflicts": indistinguishable(rows, frame),
        "predictions": [
            {
                "id": row["id"], "cohort": row["cohort"], "expected": row["strategy"],
                "v1": predictions["v1"][i], "v2": predictions["v2"][i],
            }
            for i, row in enumerate(rows)
        ],
    })
    for name in predictions:
        print(name, {part: round(m["macro_f1"], 4) for part, m in scores[name].items()}, flush=True)


def suggest(run, args):
    model = joblib.load(run / "model.joblib")
    frame = expanded_frame([{name: getattr(args, name) for name in (
        "table", "column", "sql_type", "mode", "nullable", "unique", "key"
    )}])
    p = model.predict_proba(frame)[0]
    index = int(p.argmax())
    print(json.dumps({
        "strategy": str(model.classes_[index]), "model_score": float(p[index]), "requires_admin_review": True,
    }))


def main():
    parser = argparse.ArgumentParser(description="Benchmark masking strategies on new policy sources.")
    parser.add_argument("--run", type=Path, default=V2)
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
        {"prepare": prepare, "train": develop, "evaluate": evaluate}[args.command](args.run)


if __name__ == "__main__":
    main()
