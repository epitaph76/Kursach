import argparse
from collections import Counter
from dataclasses import asdict
import csv
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd

from boosting_experiment import predictions as booster_predictions
from experiment import ROOT, score, validation_splits
from masking_data import (
    FLAGS,
    KEYS,
    MODES,
    STRATEGIES,
    column_fingerprint,
    file_hash,
    group_development,
    read_json,
    write_json,
)
from masking_model import feature_frame
from masking_policy import UsageRequirements, recommend as recommend_v3
from policy_benchmark import REVIEW, archived_fingerprints, distributions, load_cards, paired_interval
from v2_experiment import expanded_frame
from v4_masking import (
    apply_sql_feasibility,
    fit_temperature,
    fit_v4_estimator,
    recommend_v4,
    v4_feature_frame,
)


V4_DIR = ROOT / "v4"
DEV_SOURCE = ROOT / "v2" / "results" / "development.json"

CANDIDATES: tuple[tuple[str, str, float | int], ...] = (
    ("V4 Logistic C=0.5", "logistic", 0.5),
    ("V4 Logistic C=0.8", "logistic", 0.8),
    ("V4 Logistic C=1.0", "logistic", 1.0),
    ("V4 LightGBM depth=3", "lightgbm", 3),
    ("V4 XGBoost depth=4", "xgboost", 4),
    ("V4 CatBoost depth=4", "catboost", 4),
)

PRIOR_MODELS = {
    "v1": ROOT / "results" / "model.joblib",
    "v2": ROOT / "v2" / "results" / "model.joblib",
    "v3_metadata": ROOT / "v3" / "metadata_model.joblib",
    "v3_lightgbm": ROOT / "v3" / "diagnostic_models" / "lightgbm.joblib",
}


def all_prior_fingerprints() -> set[tuple[str, str]]:
    """Collects every (table, column) fingerprint used across V1, V2, and V3."""
    seen = archived_fingerprints()
    v3_sealed = ROOT / "v3" / "policy_results" / "sealed_test.json"
    if v3_sealed.exists():
        seen.update(column_fingerprint(r) for r in read_json(v3_sealed))
    for fname in ("public_policy_cards.csv", "synthetic_policy_cards.csv"):
        path = ROOT / "v3" / fname
        if path.exists():
            with path.open(encoding="utf-8-sig", newline="") as stream:
                seen.update(column_fingerprint(r) for r in csv.DictReader(stream))
    return seen


def train(run: Path, source: Path = DEV_SOURCE) -> None:
    """Selects and calibrates the best V4 metadata model using strict 5-fold grouped CV."""
    run.mkdir(parents=True, exist_ok=True)
    report_path = run / "cv_selection.json"
    model_path = run / "v4_metadata_model.joblib"
    if report_path.exists() or model_path.exists():
        raise FileExistsError(f"Training artifacts already exist in {run}")

    rows = read_json(source)
    frame = v4_feature_frame(rows)
    labels = pd.Series([row["strategy"] for row in rows])
    target_idx = labels.map(STRATEGIES.index).to_numpy()
    authored = pd.Series([row["cohort"] == "authored_development" for row in rows])
    folds = validation_splits(rows, frame, labels)

    results = []
    oof_probs_by_name: dict[str, np.ndarray] = {}

    for label, family, param in CANDIDATES:
        start = perf_counter()
        raw_oof = np.zeros((len(rows), len(STRATEGIES)), dtype=float)
        fold_scores = []
        train_scores = []

        for tr_idx, val_idx in folds:
            est = fit_v4_estimator(
                family, param, frame.iloc[tr_idx], labels.iloc[tr_idx], authored.iloc[tr_idx],
            )
            tr_rows = [rows[i] for i in tr_idx]
            val_rows = [rows[i] for i in val_idx]

            tr_probs = apply_sql_feasibility(tr_rows, est.predict_proba(frame.iloc[tr_idx]), est.classes_)
            val_probs = apply_sql_feasibility(val_rows, est.predict_proba(frame.iloc[val_idx]), est.classes_)
            raw_oof[val_idx] = val_probs

            tr_pred = [STRATEGIES[i] for i in tr_probs.argmax(axis=1)]
            val_pred = [STRATEGIES[i] for i in val_probs.argmax(axis=1)]
            train_scores.append(score(labels.iloc[tr_idx], tr_pred)["macro_f1"])
            fold_scores.append(score(labels.iloc[val_idx], val_pred)["macro_f1"])

        oof_probs_by_name[label] = raw_oof
        oof_pred = pd.Series([STRATEGIES[i] for i in raw_oof.argmax(axis=1)])
        auth_f1 = score(labels[authored], oof_pred[authored])["macro_f1"]
        all_f1 = score(labels, oof_pred)["macro_f1"]
        temperature = fit_temperature(raw_oof, target_idx)
        calibrated = temperature_scale_feasible(rows, raw_oof, temperature)
        nll_raw = float(-np.mean(np.log(np.clip(raw_oof[np.arange(len(rows)), target_idx], 1e-9, 1.0))))
        nll_cal = float(-np.mean(np.log(np.clip(calibrated[np.arange(len(rows)), target_idx], 1e-9, 1.0))))

        results.append({
            "label": label,
            "family": family,
            "param": param,
            "author_oof_f1": auth_f1,
            "all_oof_f1": all_f1,
            "selection_score": 0.7 * auth_f1 + 0.3 * all_f1,
            "training_f1": float(np.mean(train_scores)),
            "fold_f1": fold_scores,
            "temperature": temperature,
            "oof_nll_raw": round(nll_raw, 4),
            "oof_nll_calibrated": round(nll_cal, 4),
            "seconds": round(perf_counter() - start, 3),
        })
        print(
            f"{label}: authored OOF {auth_f1:.4f}, all OOF {all_f1:.4f}, "
            f"sel={0.7 * auth_f1 + 0.3 * all_f1:.4f}, T={temperature}",
            flush=True,
        )

    # Also evaluate soft-voting ensemble of top logistic + top booster on OOF
    top_lr = max((r for r in results if r["family"] == "logistic"), key=lambda r: r["selection_score"])
    top_boost = max((r for r in results if r["family"] != "logistic"), key=lambda r: r["selection_score"])
    ens_oof = 0.7 * oof_probs_by_name[top_lr["label"]] + 0.3 * oof_probs_by_name[top_boost["label"]]
    ens_pred = pd.Series([STRATEGIES[i] for i in ens_oof.argmax(axis=1)])
    ens_auth = score(labels[authored], ens_pred[authored])["macro_f1"]
    ens_all = score(labels, ens_pred)["macro_f1"]
    ens_temp = fit_temperature(ens_oof, target_idx)
    ens_cal = temperature_scale_feasible(rows, ens_oof, ens_temp)
    results.append({
        "label": f"V4 SoftEnsemble (0.7*{top_lr['label']} + 0.3*{top_boost['label']})",
        "family": "ensemble",
        "param": 0.7,
        "components": [
            {"family": top_lr["family"], "param": top_lr["param"], "weight": 0.7},
            {"family": top_boost["family"], "param": top_boost["param"], "weight": 0.3},
        ],
        "author_oof_f1": ens_auth,
        "all_oof_f1": ens_all,
        "selection_score": 0.7 * ens_auth + 0.3 * ens_all,
        "training_f1": float(0.7 * top_lr["training_f1"] + 0.3 * top_boost["training_f1"]),
        "fold_f1": [],
        "temperature": ens_temp,
        "oof_nll_raw": round(float(-np.mean(np.log(np.clip(ens_oof[np.arange(len(rows)), target_idx], 1e-9, 1.0)))), 4),
        "oof_nll_calibrated": round(float(-np.mean(np.log(np.clip(ens_cal[np.arange(len(rows)), target_idx], 1e-9, 1.0)))), 4),
        "seconds": 0.0,
    })
    print(
        f"SoftEnsemble: authored OOF {ens_auth:.4f}, all OOF {ens_all:.4f}, "
        f"sel={0.7 * ens_auth + 0.3 * ens_all:.4f}",
        flush=True,
    )

    winner = max(results, key=lambda r: r["selection_score"])
    if winner["family"] == "ensemble":
        bundle = {
            "kind": "ensemble",
            "temperature": winner["temperature"],
            "models": [
                {
                    "weight": comp["weight"],
                    "estimator": fit_v4_estimator(comp["family"], comp["param"], frame, labels, authored),
                }
                for comp in winner["components"]
            ],
        }
    else:
        bundle = {
            "kind": "single",
            "family": winner["family"],
            "param": winner["param"],
            "temperature": winner["temperature"],
            "estimator": fit_v4_estimator(winner["family"], winner["param"], frame, labels, authored),
        }

    # Also save the SoftEnsemble bundle for diagnostic comparison if single won (or vice versa)
    ensemble_path = run / "v4_ensemble_model.joblib"
    ens_entry = next(r for r in results if r["family"] == "ensemble")
    ens_bundle = {
        "kind": "ensemble",
        "temperature": ens_entry["temperature"],
        "models": [
            {
                "weight": comp["weight"],
                "estimator": fit_v4_estimator(comp["family"], comp["param"], frame, labels, authored),
            }
            for comp in ens_entry["components"]
        ],
    }
    joblib.dump(bundle, model_path, compress=3)
    joblib.dump(ens_bundle, ensemble_path, compress=3)

    write_json(report_path, {
        "development_sha256": file_hash(source),
        "development_examples": len(rows),
        "authored_examples": int(authored.sum()),
        "winner": winner,
        "candidates": results,
        "v4_metadata_model_sha256": file_hash(model_path),
        "v4_ensemble_model_sha256": file_hash(ensemble_path),
    })
    print(f"Frozen V4 winner: {winner['label']}", flush=True)


def temperature_scale_feasible(rows: list[dict[str, Any]], probs: np.ndarray, temperature: float) -> np.ndarray:
    return apply_sql_feasibility(rows, probs, STRATEGIES, temperature=temperature)


def predict_v4_bundle(bundle: dict[str, Any], rows: list[dict[str, Any]]) -> np.ndarray:
    frame = v4_feature_frame(rows)
    temp = float(bundle.get("temperature", 1.0))
    if bundle["kind"] == "single":
        est = bundle["estimator"]
        return apply_sql_feasibility(rows, est.predict_proba(frame), est.classes_, temperature=temp)
    combined = np.zeros((len(rows), len(STRATEGIES)), dtype=float)
    for item in bundle["models"]:
        est = item["estimator"]
        part = apply_sql_feasibility(rows, est.predict_proba(frame), est.classes_, temperature=1.0)
        combined += float(item["weight"]) * part
    return apply_sql_feasibility(rows, combined, STRATEGIES, temperature=temp)


def freeze(run: Path) -> None:
    """Seals the fresh V4 policy benchmark ensuring zero overlap with V1, V2, and V3."""
    model_path = run / "v4_metadata_model.joblib"
    ensemble_path = run / "v4_ensemble_model.joblib"
    if not model_path.exists() or not ensemble_path.exists():
        raise FileNotFoundError("Run 'train' before 'freeze' to lock V4 models first")

    holdout_path = run / "sealed_test.json"
    audit_path = run / "audit.json"
    if holdout_path.exists() or audit_path.exists():
        raise FileExistsError(f"Holdout already frozen in {run}")

    archive = all_prior_fingerprints()
    cards = (
        load_cards(V4_DIR / "public_policy_cards.csv", "public")
        + load_cards(V4_DIR / "synthetic_policy_cards.csv", "synthetic")
    )
    included = [row for row in cards if column_fingerprint(row) not in archive]
    included = group_development(included)
    if len({row["id"] for row in included}) != len(included):
        raise ValueError("Duplicate case IDs in V4 test")
    for cohort in ("public", "synthetic"):
        subset = [row for row in included if row["cohort"] == cohort]
        if len({row["group"] for row in subset}) < 4 or not set(STRATEGIES) <= {row["strategy"] for row in subset}:
            raise ValueError(f"Insufficient independent {cohort} coverage in V4 test")
    if not any(row["strategy"] == REVIEW for row in included):
        raise ValueError("Mandatory review safety cases are missing in V4 test")

    write_json(holdout_path, included)
    model_hashes = {name: file_hash(path) for name, path in PRIOR_MODELS.items()}
    model_hashes["v4_metadata"] = file_hash(model_path)
    model_hashes["v4_ensemble"] = file_hash(ensemble_path)

    write_json(audit_path, {
        "test_sha256": file_hash(holdout_path),
        "model_sha256": model_hashes,
        "code_sha256": {
            fname: file_hash(ROOT / fname) for fname in ("v4_masking.py", "v4_benchmark.py")
        },
        "excluded_prior_matches": sorted({row["id"] for row in cards} - {row["id"] for row in included}),
        "examples": dict(Counter(row["cohort"] for row in included)),
        "groups": {
            cohort: len({row["group"] for row in included if row["cohort"] == cohort})
            for cohort in ("public", "synthetic")
        },
        "public_class_counts": dict(Counter(row["strategy"] for row in included if row["cohort"] == "public")),
    })
    print(f"Sealed {len(included)} fresh V4 policy cards.", flush=True)


def _evaluate_rows(
    rows: list[dict[str, Any]],
    v4_bundle: dict[str, Any],
    v4_ens_bundle: dict[str, Any],
) -> dict[str, Any]:
    plain = feature_frame(rows)
    enhanced_v2 = expanded_frame(rows)
    v3_meta_model = joblib.load(PRIOR_MODELS["v3_metadata"])
    v3_rankings = distributions(v3_meta_model, enhanced_v2)

    v4_probs = predict_v4_bundle(v4_bundle, rows)
    v4_ens_probs = predict_v4_bundle(v4_ens_bundle, rows)

    predicted: dict[str, list[str]] = {
        "v1": joblib.load(PRIOR_MODELS["v1"]).predict(plain).reshape(-1).tolist(),
        "v2": joblib.load(PRIOR_MODELS["v2"]).predict(enhanced_v2).reshape(-1).tolist(),
        "v3_metadata": booster_predictions(v3_meta_model, enhanced_v2),
        "v3_lightgbm": booster_predictions(joblib.load(PRIOR_MODELS["v3_lightgbm"]), enhanced_v2),
        "v4_metadata": [STRATEGIES[i] for i in v4_probs.argmax(axis=1)],
        "v4_ensemble": [STRATEGIES[i] for i in v4_ens_probs.argmax(axis=1)],
    }

    v3_decisions = [
        recommend_v3(row, UsageRequirements(**row["requirements"]), ranking)
        for row, ranking in zip(rows, v3_rankings, strict=True)
    ]
    predicted["v3_policy"] = [d.strategy or REVIEW for d in v3_decisions]

    v4_decisions = [
        recommend_v4(
            row,
            UsageRequirements(**row["requirements"]),
            {STRATEGIES[j]: float(v4_probs[i, j]) for j in range(len(STRATEGIES))},
        )
        for i, row in enumerate(rows)
    ]
    predicted["v4_policy"] = [d.strategy or REVIEW for d in v4_decisions]

    actual = [row["strategy"] for row in rows]
    subsets = {
        cohort: [i for i, row in enumerate(rows) if row["cohort"] == cohort and actual[i] != REVIEW]
        for cohort in ("public", "synthetic")
    }
    metrics = {
        name: {
            cohort: score([actual[i] for i in indices], [picks[i] for i in indices])
            for cohort, indices in subsets.items()
        }
        for name, picks in predicted.items()
    }
    pub = subsets["public"]
    ci_v4_vs_meta = paired_interval(
        [actual[i] for i in pub],
        [predicted["v4_metadata"][i] for i in pub],
        [predicted["v4_policy"][i] for i in pub],
        [rows[i]["group"] for i in pub],
    )
    ci_v4_meta_vs_v3_meta = paired_interval(
        [actual[i] for i in pub],
        [predicted["v3_metadata"][i] for i in pub],
        [predicted["v4_metadata"][i] for i in pub],
        [rows[i]["group"] for i in pub],
    )
    ci_v4_policy_vs_v3_policy = paired_interval(
        [actual[i] for i in pub],
        [predicted["v3_policy"][i] for i in pub],
        [predicted["v4_policy"][i] for i in pub],
        [rows[i]["group"] for i in pub],
    )
    safety_idx = [i for i, exp in enumerate(actual) if exp == REVIEW]
    return {
        "metrics": metrics,
        "public_delta_ci95": {
            "v4_policy_vs_v4_metadata": ci_v4_vs_meta,
            "v4_metadata_vs_v3_metadata": ci_v4_meta_vs_v3_meta,
            "v4_policy_vs_v3_policy": ci_v4_policy_vs_v3_policy,
        },
        "mandatory_review": {
            "examples": len(safety_idx),
            "v3_passed": sum(v3_decisions[i].strategy is None for i in safety_idx),
            "v4_passed": sum(v4_decisions[i].strategy is None for i in safety_idx),
        },
        "extra_reviews": {
            "v3_policy": {c: sum(v3_decisions[i].strategy is None for i in idx) for c, idx in subsets.items()},
            "v4_policy": {c: sum(v4_decisions[i].strategy is None for i in idx) for c, idx in subsets.items()},
        },
        "predictions": [
            {
                "id": row["id"],
                "actual": actual[i],
                "cohort": row["cohort"],
                **{name: picks[i] for name, picks in predicted.items()},
                "v3_reason": v3_decisions[i].reason,
                "v4_reason": v4_decisions[i].reason,
                "v4_confidence": v4_decisions[i].confidence,
                "v4_companion": v4_decisions[i].companion_strategy,
            }
            for i, row in enumerate(rows)
        ],
    }


def evaluate(run: Path) -> None:
    output = run / "evaluation.json"
    if output.exists():
        raise FileExistsError(f"Evaluation already exists in {run}")

    audit = read_json(run / "audit.json")
    holdout = run / "sealed_test.json"
    model_path = run / "v4_metadata_model.joblib"
    ensemble_path = run / "v4_ensemble_model.joblib"

    checks = (
        [(holdout, audit["test_sha256"])]
        + [(path, audit["model_sha256"][name]) for name, path in PRIOR_MODELS.items()]
        + [
            (model_path, audit["model_sha256"]["v4_metadata"]),
            (ensemble_path, audit["model_sha256"]["v4_ensemble"]),
        ]
        + [(ROOT / fname, digest) for fname, digest in audit["code_sha256"].items()]
    )
    for path, digest in checks:
        if file_hash(path) != digest:
            raise ValueError(f"Locked artifact changed: {path.name}")

    v4_rows = read_json(holdout)
    if {column_fingerprint(r) for r in v4_rows} & all_prior_fingerprints():
        raise ValueError("V4 holdout overlaps with V1/V2/V3 fingerprints")

    v4_bundle = joblib.load(model_path)
    v4_ens_bundle = joblib.load(ensemble_path)

    fresh_eval = _evaluate_rows(v4_rows, v4_bundle, v4_ens_bundle)

    # Also report regression comparison on the archived V3 benchmark (read-only diagnostic)
    v3_rows = read_json(ROOT / "v3" / "policy_results" / "sealed_test.json")
    v3_regression = _evaluate_rows(v3_rows, v4_bundle, v4_ens_bundle)

    payload = {
        "test_sha256": audit["test_sha256"],
        "fresh_v4_holdout": fresh_eval,
        "archived_v3_regression": {
            "metrics": {
                name: {c: {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"]} for c, m in parts.items()}
                for name, parts in v3_regression["metrics"].items()
            },
            "public_delta_ci95": v3_regression["public_delta_ci95"],
            "mandatory_review": v3_regression["mandatory_review"],
            "extra_reviews": v3_regression["extra_reviews"],
        },
    }
    write_json(output, payload)
    summary = {
        name: {c: round(m["macro_f1"], 4) for c, m in parts.items()}
        for name, parts in fresh_eval["metrics"].items()
    }
    print(json.dumps(summary, indent=2), flush=True)


def cli_suggest(run: Path, request_path: Path, emit_sql: bool = False) -> None:
    with request_path.open(encoding="utf-8-sig") as stream:
        request = json.load(stream)
    bundle = joblib.load(run / "v4_metadata_model.joblib")

    # Supports single column_metadata or batch "columns": [...]
    items = request["columns"] if "columns" in request else [request]
    outputs = []
    for item in items:
        meta_src = item["column_metadata"]
        keys = ("table", "column", "sql_type", "nullable", "unique", "key", "mode")
        row = {k: meta_src[k] for k in keys}
        probs_arr = predict_v4_bundle(bundle, [row])[0]
        probs_map = {STRATEGIES[j]: round(float(probs_arr[j]), 4) for j in range(len(STRATEGIES))}

        if "requirements" in item and item["requirements"] is not None:
            reqs = UsageRequirements(**item["requirements"])
            decision = recommend_v4(row, reqs, probs_map)
            result = asdict(decision)
            result["metadata_probabilities"] = probs_map
        else:
            best_idx = int(probs_arr.argmax())
            best_strategy = STRATEGIES[best_idx]
            dummy_reqs = UsageRequirements(
                value_used=True,
                show_original_fragment=(best_strategy == "mask"),
                realistic_samples=(best_strategy == "generate"),
                approved_placeholder=(best_strategy == "replace"),
                shared_key_domain=(best_strategy == "hash"),
                ciphertext_destination=(best_strategy == "encrypt"),
            )
            decision = recommend_v4(row, dummy_reqs, probs_map)
            result = {
                "strategy": best_strategy,
                "reason": "metadata_only_calibrated_prediction",
                "confidence": round(float(probs_arr[best_idx]), 4),
                "entropy": decision.entropy,
                "metadata_probabilities": probs_map,
                "requires_admin_review": True,
                "masking_rule": decision.masking_rule,
                "masking_rule_sql": decision.masking_rule_sql,
            }
        outputs.append(result)

    if emit_sql:
        for out in outputs:
            if out.get("masking_rule_sql"):
                print(out["masking_rule_sql"])
            else:
                print(f"-- REVIEW REQUIRED ({out['reason']})")
    else:
        payload = outputs[0] if "columns" not in request else {"recommendations": outputs}
        print(json.dumps(payload, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="V4 calibrated constraint-aware ML & policy recommender for PostgreSQL masking_rules."
    )
    parser.add_argument("--run", type=Path, default=V4_DIR / "results")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train")
    commands.add_parser("freeze")
    commands.add_parser("evaluate")
    suggest_cmd = commands.add_parser("suggest")
    suggest_cmd.add_argument("request", type=Path)
    suggest_cmd.add_argument("--sql", action="store_true", help="Print INSERT INTO masking_rules SQL statements")
    args = parser.parse_args()

    if args.command == "suggest":
        cli_suggest(args.run, args.request, emit_sql=args.sql)
    else:
        {"train": train, "freeze": freeze, "evaluate": evaluate}[args.command](args.run)


if __name__ == "__main__":
    main()
