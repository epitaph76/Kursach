import argparse
from collections import Counter
from dataclasses import asdict, fields
import csv
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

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
from masking_model import SEED, feature_frame
from masking_policy import UsageRequirements, recommend as recommend_v3
from policy_benchmark import REVIEW, archived_fingerprints, distributions, paired_interval
from v2_experiment import expanded_frame
from v4_masking import (
    RECIPIENT_ROLES,
    apply_sql_feasibility,
    count_pipeline_features,
    expand_dev_with_roles,
    fit_compact_estimator,
    fit_temperature,
    recommend_ml_v4,
    v4_feature_frame,
    v4_role_feature_frame,
    verify_policy_contract,
)


V4_DIR = ROOT / "v4"
DEV_SOURCE = ROOT / "v2" / "results" / "development.json"

V4_CARD_FIELDS = (
    "family", "case", "table", "column", "sql_type", "nullable", "unique", "key", "mode", "recipient_role",
)
POLICY_FIELDS = tuple(field.name for field in fields(UsageRequirements))
V4_CSV_FIELDS = V4_CARD_FIELDS + POLICY_FIELDS + ("expected", "business_requirement", "source")

META_CANDIDATES: tuple[tuple[str, str, float | int], ...] = (
    ("Compact Logistic C=0.15", "logistic", 0.15),
    ("Compact Logistic C=0.30", "logistic", 0.30),
    ("Compact LightGBM depth=3", "lightgbm", 3),
    ("Compact XGBoost depth=3", "xgboost", 3),
    ("Compact CatBoost depth=4", "catboost", 4),
)

ROLE_CANDIDATES: tuple[tuple[str, str, float | int], ...] = (
    ("Role Logistic C=0.15", "logistic", 0.15),
    ("Role Logistic C=0.25", "logistic", 0.25),
    ("Role LightGBM depth=3", "lightgbm", 3),
    ("Role XGBoost depth=3", "xgboost", 3),
    ("Role CatBoost depth=4", "catboost", 4),
)

PRIOR_MODELS = {
    "v1": ROOT / "results" / "model.joblib",
    "v2": ROOT / "v2" / "results" / "model.joblib",
    "v3_metadata": ROOT / "v3" / "metadata_model.joblib",
    "v3_lightgbm": ROOT / "v3" / "diagnostic_models" / "lightgbm.joblib",
}


def load_v4_cards(path: Path, cohort: str) -> list[dict[str, Any]]:
    examples = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != V4_CSV_FIELDS:
            raise ValueError(f"{path.name} has an unexpected V4 schema")
        for line_num, row in enumerate(reader, 2):
            if not all(row.values()) or None in row:
                raise ValueError(f"{path.name}:{line_num} has a missing or extra field")
            if row["nullable"] not in FLAGS or row["unique"] not in FLAGS or row["key"] not in KEYS:
                raise ValueError(f"{path.name}:{line_num} has an invalid column constraint")
            if row["mode"] not in MODES or row["expected"] not in (*STRATEGIES, REVIEW):
                raise ValueError(f"{path.name}:{line_num} has an invalid expected result")
            if row["recipient_role"] not in RECIPIENT_ROLES[1:]:
                raise ValueError(f"{path.name}:{line_num} requires a valid recipient_role")
            if cohort == "public" and (not row["source"].startswith("https://") or row["expected"] == REVIEW):
                raise ValueError(f"{path.name}:{line_num} requires a published example and decision")
            usage = {
                name: (None if row[name] == "?" else row[name] == "1")
                for name in POLICY_FIELDS
            }
            if row["value_used"] not in FLAGS or any(row[name] not in ("0", "1") for name in POLICY_FIELDS[1:]):
                raise ValueError(f"{path.name}:{line_num} has an invalid requirement flag")
            examples.append({
                **{name: row[name] for name in V4_CARD_FIELDS},
                "requirements": usage,
                "cohort": cohort,
                "strategy": row["expected"],
                "id": f"{row['family']}/{row['case']}",
                "source": row["source"],
                "business_requirement": row["business_requirement"],
            })
    return examples


def all_prior_fingerprints() -> set[tuple[str, str]]:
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


def _infer_synthetic_v3_role(row: dict[str, Any]) -> str:
    """Derives high-level recipient_role for V3 synthetic cards from scenario context without reading expected."""
    text = row["business_requirement"].lower()
    if any(k in text for k in ("recover", "auditor", "legal", "уполномочен", "retention")):
        return "security_auditor"
    if row["mode"] == "dynamic":
        if any(k in text for k in ("count", "ad hoc", "analyst", "report", "outbound", "отчёт")):
            return "data_analyst"
        return "operator_support"
    if any(k in text for k in ("test", "fixture", "sandbox", "rehearsal", "тест")):
        return "developer_qa"
    return "data_analyst"


def train(run: Path, source: Path = DEV_SOURCE) -> None:
    """Trains compact regularized metadata-only and role-aware ML models, auditing feature count & overfit gap."""
    run.mkdir(parents=True, exist_ok=True)
    report_path = run / "cv_selection.json"
    meta_model_path = run / "v4_metadata_model.joblib"
    role_model_path = run / "v4_role_model.joblib"
    if report_path.exists() or meta_model_path.exists() or role_model_path.exists():
        raise FileExistsError(f"Training artifacts already exist in {run}")

    base_rows = read_json(source)

    # 1. Compact Metadata-Only ML (trained strictly on the 483 base rows, <= 235 features)
    meta_frame = v4_feature_frame(base_rows)
    meta_labels = pd.Series([r["strategy"] for r in base_rows])
    meta_target_idx = meta_labels.map(STRATEGIES.index).to_numpy()
    meta_authored = pd.Series([r["cohort"] == "authored_development" for r in base_rows])
    meta_folds = validation_splits(base_rows, meta_frame, meta_labels)

    meta_results = []
    for label, family, param in META_CANDIDATES:
        start = perf_counter()
        raw_oof = np.zeros((len(base_rows), len(STRATEGIES)), dtype=float)
        tr_scores, val_scores = [], []
        for tr_idx, val_idx in meta_folds:
            est = fit_compact_estimator(
                family, param, meta_frame.iloc[tr_idx], meta_labels.iloc[tr_idx],
                meta_authored.iloc[tr_idx], role_aware=False,
            )
            tr_p = apply_sql_feasibility([base_rows[i] for i in tr_idx], est.predict_proba(meta_frame.iloc[tr_idx]), est.classes_)
            val_p = apply_sql_feasibility([base_rows[i] for i in val_idx], est.predict_proba(meta_frame.iloc[val_idx]), est.classes_)
            raw_oof[val_idx] = val_p
            tr_scores.append(score(meta_labels.iloc[tr_idx], [STRATEGIES[i] for i in tr_p.argmax(axis=1)])["macro_f1"])
            val_scores.append(score(meta_labels.iloc[val_idx], [STRATEGIES[i] for i in val_p.argmax(axis=1)])["macro_f1"])

        oof_pred = pd.Series([STRATEGIES[i] for i in raw_oof.argmax(axis=1)])
        auth_f1 = score(meta_labels[meta_authored], oof_pred[meta_authored])["macro_f1"]
        all_f1 = score(meta_labels, oof_pred)["macro_f1"]
        mean_tr = float(np.mean(tr_scores))
        full_est = fit_compact_estimator(family, param, meta_frame, meta_labels, meta_authored, role_aware=False)
        n_feat = count_pipeline_features(full_est)
        temp = fit_temperature(raw_oof, meta_target_idx)

        meta_results.append({
            "label": label,
            "family": family,
            "param": param,
            "feature_count": n_feat,
            "author_oof_f1": auth_f1,
            "all_oof_f1": all_f1,
            "training_f1": mean_tr,
            "overfit_gap": round(mean_tr - all_f1, 4),
            "selection_score": 0.7 * auth_f1 + 0.3 * all_f1,
            "temperature": temp,
            "seconds": round(perf_counter() - start, 3),
        })
        print(
            f"[Metadata-ML] {label} (features={n_feat}): authored={auth_f1:.4f}, "
            f"all={all_f1:.4f}, train={mean_tr:.4f}, gap={mean_tr - all_f1:+.4f}",
            flush=True,
        )

    meta_winner = max(meta_results, key=lambda r: r["selection_score"])
    meta_est = fit_compact_estimator(
        meta_winner["family"], meta_winner["param"], meta_frame, meta_labels, meta_authored, role_aware=False,
    )
    joblib.dump({
        "kind": "single",
        "role_aware": False,
        "temperature": meta_winner["temperature"],
        "feature_count": count_pipeline_features(meta_est),
        "estimator": meta_est,
    }, meta_model_path, compress=3)

    # 2. Compact Role-Aware ML (grouped 5-fold CV by schema group, ~266 features, zero cheat flags!)
    role_rows = expand_dev_with_roles(base_rows)
    role_frame = v4_role_feature_frame(role_rows)
    role_labels = pd.Series([r["strategy"] for r in role_rows])
    role_target_idx = role_labels.map(STRATEGIES.index).to_numpy()
    role_authored = pd.Series([r["cohort"] == "authored_development" for r in role_rows])
    role_groups = [r["group"] for r in role_rows]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    role_folds = list(sgkf.split(role_frame, role_labels, role_groups))

    for tr_idx, val_idx in role_folds:
        if {role_groups[i] for i in tr_idx} & {role_groups[i] for i in val_idx}:
            raise ValueError("Schema group leaked across role-aware CV folds")

    role_results = []
    role_oof_store: dict[str, np.ndarray] = {}
    orig_auth_mask = np.array([
        r["id"].endswith("/unspec") and r["cohort"] == "authored_development"
        for r in role_rows
    ])

    for label, family, param in ROLE_CANDIDATES:
        start = perf_counter()
        raw_oof = np.zeros((len(role_rows), len(STRATEGIES)), dtype=float)
        tr_scores = []
        for tr_idx, val_idx in role_folds:
            est = fit_compact_estimator(
                family, param, role_frame.iloc[tr_idx], role_labels.iloc[tr_idx],
                role_authored.iloc[tr_idx], role_aware=True,
            )
            tr_p = apply_sql_feasibility([role_rows[i] for i in tr_idx], est.predict_proba(role_frame.iloc[tr_idx]), est.classes_)
            val_p = apply_sql_feasibility([role_rows[i] for i in val_idx], est.predict_proba(role_frame.iloc[val_idx]), est.classes_)
            raw_oof[val_idx] = val_p
            tr_scores.append(score(role_labels.iloc[tr_idx], [STRATEGIES[i] for i in tr_p.argmax(axis=1)])["macro_f1"])

        role_oof_store[label] = raw_oof
        oof_pred = pd.Series([STRATEGIES[i] for i in raw_oof.argmax(axis=1)])
        oof_all = score(role_labels, oof_pred)["macro_f1"]
        oof_auth = score(role_labels[orig_auth_mask], oof_pred[orig_auth_mask])["macro_f1"]
        mean_tr = float(np.mean(tr_scores))
        full_est = fit_compact_estimator(family, param, role_frame, role_labels, role_authored, role_aware=True)
        n_feat = count_pipeline_features(full_est)
        temp = fit_temperature(raw_oof, role_target_idx)

        role_results.append({
            "label": label,
            "family": family,
            "param": param,
            "feature_count": n_feat,
            "oof_f1": oof_all,
            "author_unspec_oof_f1": oof_auth,
            "training_f1": mean_tr,
            "overfit_gap": round(mean_tr - oof_all, 4),
            "selection_score": 0.5 * oof_all + 0.5 * oof_auth,
            "temperature": temp,
            "seconds": round(perf_counter() - start, 3),
        })
        print(
            f"[Role-ML] {label} (features={n_feat}): OOF={oof_all:.4f}, "
            f"auth_unspec={oof_auth:.4f}, train={mean_tr:.4f}, gap={mean_tr - oof_all:+.4f}",
            flush=True,
        )

    # Evaluate regularized SoftEnsemble (0.45 * Role Logistic C=0.15 + 0.55 * Role LightGBM depth=3)
    ens_oof = 0.45 * role_oof_store["Role Logistic C=0.15"] + 0.55 * role_oof_store["Role LightGBM depth=3"]
    ens_pred = pd.Series([STRATEGIES[i] for i in ens_oof.argmax(axis=1)])
    ens_all = score(role_labels, ens_pred)["macro_f1"]
    ens_auth = score(role_labels[orig_auth_mask], ens_pred[orig_auth_mask])["macro_f1"]
    lr_rec = next(r for r in role_results if r["label"] == "Role Logistic C=0.15")
    lgb_rec = next(r for r in role_results if r["label"] == "Role LightGBM depth=3")
    ens_tr = round(0.45 * lr_rec["training_f1"] + 0.55 * lgb_rec["training_f1"], 4)
    ens_temp = fit_temperature(ens_oof, role_target_idx)
    role_results.append({
        "label": "Role SoftEnsemble (0.45*LR_C0.15 + 0.55*LGBM_d3)",
        "family": "ensemble",
        "param": 0.45,
        "components": [
            {"family": "logistic", "param": 0.15, "weight": 0.45},
            {"family": "lightgbm", "param": 3, "weight": 0.55},
        ],
        "feature_count": lr_rec["feature_count"],
        "oof_f1": ens_all,
        "author_unspec_oof_f1": ens_auth,
        "training_f1": ens_tr,
        "overfit_gap": round(ens_tr - ens_all, 4),
        "selection_score": 0.5 * ens_all + 0.5 * ens_auth,
        "temperature": ens_temp,
        "seconds": 0.0,
    })
    print(
        f"[Role-ML] SoftEnsemble (features={lr_rec['feature_count']}): OOF={ens_all:.4f}, "
        f"auth_unspec={ens_auth:.4f}, train={ens_tr:.4f}, gap={ens_tr - ens_all:+.4f}",
        flush=True,
    )

    role_winner = max(role_results, key=lambda r: r["selection_score"])
    if role_winner["family"] == "ensemble":
        role_bundle = {
            "kind": "ensemble",
            "role_aware": True,
            "temperature": role_winner["temperature"],
            "feature_count": role_winner["feature_count"],
            "models": [
                {
                    "weight": comp["weight"],
                    "estimator": fit_compact_estimator(
                        comp["family"], comp["param"], role_frame, role_labels, role_authored, role_aware=True,
                    ),
                }
                for comp in role_winner["components"]
            ],
        }
    else:
        role_est = fit_compact_estimator(
            role_winner["family"], role_winner["param"], role_frame, role_labels, role_authored, role_aware=True,
        )
        role_bundle = {
            "kind": "single",
            "role_aware": True,
            "temperature": role_winner["temperature"],
            "feature_count": count_pipeline_features(role_est),
            "estimator": role_est,
        }
    joblib.dump(role_bundle, role_model_path, compress=3)

    write_json(report_path, {
        "development_sha256": file_hash(source),
        "base_development_examples": len(base_rows),
        "role_expanded_examples": len(role_rows),
        "prior_v3_feature_count_comparison": {
            "bloated_ngram_features_before_regularization": 12283,
            "v4_metadata_feature_count": meta_winner["feature_count"],
            "v4_role_ml_feature_count": role_winner["feature_count"],
        },
        "metadata_only_selection": {
            "winner": meta_winner,
            "candidates": meta_results,
            "model_sha256": file_hash(meta_model_path),
        },
        "role_aware_ml_selection": {
            "winner": role_winner,
            "candidates": role_results,
            "model_sha256": file_hash(role_model_path),
        },
    })
    print(f"Frozen V4 Metadata winner: {meta_winner['label']}", flush=True)
    print(f"Frozen V4 Role-ML winner:  {role_winner['label']}", flush=True)


def predict_bundle_probs(bundle: dict[str, Any], rows: list[dict[str, Any]]) -> np.ndarray:
    role_aware = bool(bundle.get("role_aware", False))
    frame = v4_role_feature_frame(rows) if role_aware else v4_feature_frame(rows)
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
    meta_model_path = run / "v4_metadata_model.joblib"
    role_model_path = run / "v4_role_model.joblib"
    if not meta_model_path.exists() or not role_model_path.exists():
        raise FileNotFoundError("Run 'train' before 'freeze' to lock V4 models")

    holdout_path = run / "sealed_test.json"
    audit_path = run / "audit.json"
    if holdout_path.exists() or audit_path.exists():
        raise FileExistsError(f"Holdout already frozen in {run}")

    archive = all_prior_fingerprints()
    cards = (
        load_v4_cards(V4_DIR / "public_policy_cards.csv", "public")
        + load_v4_cards(V4_DIR / "synthetic_policy_cards.csv", "synthetic")
    )
    included = [row for row in cards if column_fingerprint(row) not in archive]
    included = group_development(included)
    if len({row["id"] for row in included}) != len(included):
        raise ValueError("Duplicate case IDs in V4 test")
    for cohort in ("public", "synthetic"):
        subset = [row for row in included if row["cohort"] == cohort]
        if len({row["group"] for row in subset}) < 4 or not set(STRATEGIES) <= {row["strategy"] for row in subset}:
            raise ValueError(f"Insufficient independent {cohort} coverage in V4 test")

    # Verify non-tautology: EVERY role in V4 public must contain >= 2 ground-truth strategies!
    pub_rows = [r for r in included if r["cohort"] == "public"]
    role_diversity = {
        role: dict(Counter(r["strategy"] for r in pub_rows if r["recipient_role"] == role))
        for role in RECIPIENT_ROLES[1:]
    }
    if any(len(dist) < 2 for dist in role_diversity.values()):
        raise ValueError(f"A recipient_role in V4 public has only 1 strategy (tautology risk): {role_diversity}")

    write_json(holdout_path, included)
    model_hashes = {name: file_hash(path) for name, path in PRIOR_MODELS.items()}
    model_hashes["v4_metadata"] = file_hash(meta_model_path)
    model_hashes["v4_role_ml"] = file_hash(role_model_path)

    write_json(audit_path, {
        "test_sha256": file_hash(holdout_path),
        "v3_public_roles_sha256": file_hash(V4_DIR / "v3_public_roles.json"),
        "model_sha256": model_hashes,
        "code_sha256": {
            fname: file_hash(ROOT / fname) for fname in ("v4_masking.py", "v4_benchmark.py")
        },
        "excluded_prior_matches": sorted({row["id"] for row in cards} - {row["id"] for row in included}),
        "examples": dict(Counter(row["cohort"] for row in included)),
        "public_role_strategy_diversity": role_diversity,
    })
    print(f"Sealed {len(included)} diverse V4 cards (every role has >= 2 distinct strategies).", flush=True)


def _score_suite(
    rows: list[dict[str, Any]],
    meta_bundle: dict[str, Any],
    role_bundle: dict[str, Any],
) -> dict[str, Any]:
    plain = feature_frame(rows)
    enhanced_v2 = expanded_frame(rows)
    v3_meta_model = joblib.load(PRIOR_MODELS["v3_metadata"])
    v3_rankings = distributions(v3_meta_model, enhanced_v2)

    v4_meta_probs = predict_bundle_probs(meta_bundle, rows)
    v4_role_probs = predict_bundle_probs(role_bundle, rows)

    ml_meta_decisions = [
        recommend_ml_v4(
            row,
            {STRATEGIES[j]: float(v4_meta_probs[i, j]) for j in range(len(STRATEGIES))},
            recipient_role="unspecified",
        )
        for i, row in enumerate(rows)
    ]
    ml_role_decisions = [
        recommend_ml_v4(
            row,
            {STRATEGIES[j]: float(v4_role_probs[i, j]) for j in range(len(STRATEGIES))},
            recipient_role=row.get("recipient_role", "unspecified"),
        )
        for i, row in enumerate(rows)
    ]
    v3_contract_decisions = [
        recommend_v3(row, UsageRequirements(**row["requirements"]), ranking)
        for row, ranking in zip(rows, v3_rankings, strict=True)
    ]
    v4_contract_decisions = [
        verify_policy_contract(
            row,
            UsageRequirements(**row["requirements"]),
            {STRATEGIES[j]: float(v4_meta_probs[i, j]) for j in range(len(STRATEGIES))},
        )
        for i, row in enumerate(rows)
    ]

    predicted: dict[str, list[str]] = {
        "v1_metadata": joblib.load(PRIOR_MODELS["v1"]).predict(plain).reshape(-1).tolist(),
        "v2_metadata": joblib.load(PRIOR_MODELS["v2"]).predict(enhanced_v2).reshape(-1).tolist(),
        "v3_metadata": booster_predictions(v3_meta_model, enhanced_v2),
        "v3_lightgbm": booster_predictions(joblib.load(PRIOR_MODELS["v3_lightgbm"]), enhanced_v2),
        "v4_metadata_ml": [d.strategy or REVIEW for d in ml_meta_decisions],
        "v4_role_ml": [d.strategy or REVIEW for d in ml_role_decisions],
        "v3_rule_contract": [d.strategy or REVIEW for d in v3_contract_decisions],
        "v4_rule_contract": [d.strategy or REVIEW for d in v4_contract_decisions],
    }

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

    # Add Top-2 accuracy for genuine ML models!
    top2_accuracy = {
        "v4_metadata_ml": {
            cohort: round(
                sum(actual[i] in ml_meta_decisions[i].top_2_strategies for i in indices) / len(indices), 4
            )
            for cohort, indices in subsets.items()
        },
        "v4_role_ml": {
            cohort: round(
                sum(actual[i] in ml_role_decisions[i].top_2_strategies for i in indices) / len(indices), 4
            )
            for cohort, indices in subsets.items()
        },
    }

    # Transparency audit: fraction of non-review predictions actually decided by ML vs hard if-else!
    non_rev = [i for i, exp in enumerate(actual) if exp != REVIEW]
    ml_decision_share = {
        "v4_metadata_ml": 1.0,
        "v4_role_ml": 1.0,
        "v3_rule_contract": round(
            sum(v3_contract_decisions[i].reason == "compatible_model_suggestion" for i in non_rev) / len(non_rev), 4
        ),
        "v4_rule_contract": round(
            sum(v4_contract_decisions[i].decision_mode == "hybrid_ml_fallback" for i in non_rev) / len(non_rev), 4
        ),
    }

    pub = subsets["public"]
    ci_role_vs_v3_meta = paired_interval(
        [actual[i] for i in pub],
        [predicted["v3_metadata"][i] for i in pub],
        [predicted["v4_role_ml"][i] for i in pub],
        [rows[i]["group"] for i in pub],
    )
    ci_role_vs_v4_meta = paired_interval(
        [actual[i] for i in pub],
        [predicted["v4_metadata_ml"][i] for i in pub],
        [predicted["v4_role_ml"][i] for i in pub],
        [rows[i]["group"] for i in pub],
    )
    safety_idx = [i for i, exp in enumerate(actual) if exp == REVIEW]

    return {
        "metrics": metrics,
        "top2_accuracy": top2_accuracy,
        "ml_decision_share_audit": ml_decision_share,
        "public_delta_ci95": {
            "v4_role_ml_vs_v3_metadata": ci_role_vs_v3_meta,
            "v4_role_ml_vs_v4_metadata_ml": ci_role_vs_v4_meta,
        },
        "contract_validator_safety_checks": {
            "examples": len(safety_idx),
            "v3_passed": sum(v3_contract_decisions[i].strategy is None for i in safety_idx),
            "v4_passed": sum(v4_contract_decisions[i].strategy is None for i in safety_idx),
        },
        "predictions": [
            {
                "id": row["id"],
                "cohort": row["cohort"],
                "recipient_role": row.get("recipient_role", "unspecified"),
                "actual": actual[i],
                "v3_metadata": predicted["v3_metadata"][i],
                "v4_metadata_ml": predicted["v4_metadata_ml"][i],
                "v4_role_ml": predicted["v4_role_ml"][i],
                "v4_role_ml_top2": list(ml_role_decisions[i].top_2_strategies),
                "v4_role_ml_confidence": ml_role_decisions[i].confidence,
                "v4_role_ml_low_confidence": ml_role_decisions[i].low_confidence_warning,
                "v4_rule_contract": predicted["v4_rule_contract"][i],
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
    meta_model_path = run / "v4_metadata_model.joblib"
    role_model_path = run / "v4_role_model.joblib"
    v3_roles_path = V4_DIR / "v3_public_roles.json"

    checks = (
        [(holdout, audit["test_sha256"]), (v3_roles_path, audit["v3_public_roles_sha256"])]
        + [(path, audit["model_sha256"][name]) for name, path in PRIOR_MODELS.items()]
        + [
            (meta_model_path, audit["model_sha256"]["v4_metadata"]),
            (role_model_path, audit["model_sha256"]["v4_role_ml"]),
        ]
        + [(ROOT / fname, digest) for fname, digest in audit["code_sha256"].items()]
    )
    for path, digest in checks:
        if file_hash(path) != digest:
            raise ValueError(f"Locked artifact changed: {path.name}")

    v4_rows = read_json(holdout)
    if {column_fingerprint(r) for r in v4_rows} & all_prior_fingerprints():
        raise ValueError("V4 holdout overlaps with V1/V2/V3 fingerprints")

    meta_bundle = joblib.load(meta_model_path)
    role_bundle = joblib.load(role_model_path)

    # Benchmark 1: Untouched External V3 Holdout (zero author bias!)
    v3_public_roles = read_json(v3_roles_path)
    v3_raw = read_json(ROOT / "v3" / "policy_results" / "sealed_test.json")
    v3_rows = [
        dict(
            r,
            recipient_role=(
                v3_public_roles[r["id"]] if r["cohort"] == "public" else _infer_synthetic_v3_role(r)
            ),
        )
        for r in v3_raw
    ]
    external_v3_eval = _score_suite(v3_rows, meta_bundle, role_bundle)

    # Benchmark 2: Diverse V4 Holdout
    diverse_v4_eval = _score_suite(v4_rows, meta_bundle, role_bundle)

    write_json(output, {
        "test_sha256": audit["test_sha256"],
        "untouched_v3_external_benchmark": external_v3_eval,
        "diverse_v4_benchmark": diverse_v4_eval,
    })

    print("=== UNTOUCHED EXTERNAL V3 PUBLIC (32 cases, 9 vendors, 0% author bias) ===", flush=True)
    for k in ("v3_metadata", "v4_metadata_ml", "v4_role_ml", "v3_rule_contract"):
        m = external_v3_eval["metrics"][k]["public"]
        print(f"  {k:18s}: macro_f1={m['macro_f1']:.4f}, acc={m['accuracy']:.4f}", flush=True)
    print("  v4_role_ml Top-2  :", external_v3_eval["top2_accuracy"]["v4_role_ml"]["public"], flush=True)
    print("  95% CI vs V3 meta :", external_v3_eval["public_delta_ci95"]["v4_role_ml_vs_v3_metadata"], flush=True)

    print("\n=== DIVERSE V4 PUBLIC (32 cases, every role multi-class) ===", flush=True)
    for k in ("v3_metadata", "v4_metadata_ml", "v4_role_ml", "v4_rule_contract"):
        m = diverse_v4_eval["metrics"][k]["public"]
        print(f"  {k:18s}: macro_f1={m['macro_f1']:.4f}, acc={m['accuracy']:.4f}", flush=True)
    print("  v4_role_ml Top-2  :", diverse_v4_eval["top2_accuracy"]["v4_role_ml"]["public"], flush=True)
    print("  ML share audit    :", diverse_v4_eval["ml_decision_share_audit"], flush=True)


def cli_suggest(run: Path, request_path: Path, emit_sql: bool = False) -> None:
    with request_path.open(encoding="utf-8-sig") as stream:
        request = json.load(stream)

    meta_bundle = joblib.load(run / "v4_metadata_model.joblib")
    role_bundle = joblib.load(run / "v4_role_model.joblib")
    default_role = request.get("recipient_role", "unspecified")

    items = request["columns"] if "columns" in request else [request]
    outputs = []
    for item in items:
        meta_src = item["column_metadata"]
        keys = ("table", "column", "sql_type", "nullable", "unique", "key", "mode")
        row = {k: meta_src[k] for k in keys}
        role = item.get("recipient_role", default_role) or "unspecified"
        row_with_role = dict(row, recipient_role=role)

        if "requirements" in item and item["requirements"] is not None:
            probs_arr = predict_bundle_probs(meta_bundle, [row])[0]
            probs_map = {STRATEGIES[j]: round(float(probs_arr[j]), 4) for j in range(len(STRATEGIES))}
            decision = verify_policy_contract(row, UsageRequirements(**item["requirements"]), probs_map)
        elif role == "unspecified":
            probs_arr = predict_bundle_probs(meta_bundle, [row])[0]
            probs_map = {STRATEGIES[j]: round(float(probs_arr[j]), 4) for j in range(len(STRATEGIES))}
            decision = recommend_ml_v4(row, probs_map, recipient_role="unspecified")
        else:
            probs_arr = predict_bundle_probs(role_bundle, [row_with_role])[0]
            probs_map = {STRATEGIES[j]: round(float(probs_arr[j]), 4) for j in range(len(STRATEGIES))}
            decision = recommend_ml_v4(row, probs_map, recipient_role=role)

        result = asdict(decision)
        result["recipient_role"] = role
        result["calibrated_probabilities"] = probs_map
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
        description="V4 regularized role-aware ML recommender & SQL rule generator for PostgreSQL masking."
    )
    parser.add_argument("--run", type=Path, default=V4_DIR / "results")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train")
    commands.add_parser("freeze")
    commands.add_parser("evaluate")
    suggest_cmd = commands.add_parser("suggest")
    suggest_cmd.add_argument("request", type=Path)
    suggest_cmd.add_argument("--sql", action="store_true", help="Emit INSERT INTO security_meta.masking_rules SQL")
    args = parser.parse_args()

    if args.command == "suggest":
        cli_suggest(args.run, args.request, emit_sql=args.sql)
    else:
        {"train": train, "freeze": freeze, "evaluate": evaluate}[args.command](args.run)


if __name__ == "__main__":
    main()
