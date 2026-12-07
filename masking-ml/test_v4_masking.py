from collections import Counter
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from experiment import ROOT
from masking_data import STRATEGIES, column_fingerprint, read_json
from masking_policy import UsageRequirements
from v4_benchmark import V4_DIR, all_prior_fingerprints, predict_bundle_probs
from v4_masking import (
    RECIPIENT_ROLES,
    apply_sql_feasibility,
    recommend_ml_v4,
    sql_feasible_mask,
    v4_feature_frame,
    v4_role_feature_frame,
    verify_policy_contract,
)


class V4MaskingTests(unittest.TestCase):
    base_row = {
        "table": "hr.зарплатный_реестр",
        "column": "инн_сотрудника",
        "sql_type": "varchar(64)",
        "nullable": "0",
        "unique": "1",
        "key": "none",
        "mode": "static",
    }

    def test_compact_models_avoid_feature_explosion_and_large_overfit_gap(self):
        cv = read_json(V4_DIR / "results" / "cv_selection.json")
        meta_winner = cv["metadata_only_selection"]["winner"]
        role_winner = cv["role_aware_ml_selection"]["winner"]
        self.assertLessEqual(meta_winner["feature_count"], 280)
        self.assertLessEqual(role_winner["feature_count"], 280)
        self.assertLessEqual(role_winner["overfit_gap"], 0.06)

    def test_deconfounded_features_exclude_nullable_one_bias(self):
        unknown_nullable = dict(self.base_row, nullable="?", unique="?")
        known_nullable = dict(self.base_row, nullable="1", unique="0")
        f_unknown = v4_feature_frame([unknown_nullable])
        f_known = v4_feature_frame([known_nullable])
        self.assertEqual(int(f_unknown["cannot_nullify"].iloc[0]), 0)
        self.assertEqual(int(f_known["cannot_nullify"].iloc[0]), 0)

        # Role feature frame deliberately omits nullable shortcuts altogether
        role_df = v4_role_feature_frame([dict(known_nullable, recipient_role="data_analyst")])
        self.assertNotIn("can_nullify", role_df.columns)
        self.assertNotIn("cannot_nullify", role_df.columns)

    def test_sql_feasibility_blocks_impossible_postgresql_strategies(self):
        non_null_int = {
            "table": "billing.orders",
            "column": "amount",
            "sql_type": "integer",
            "nullable": "0",
            "unique": "1",
            "key": "none",
            "mode": "static",
        }
        mask = sql_feasible_mask(non_null_int)
        self.assertFalse(mask[STRATEGIES.index("nullify")])
        self.assertFalse(mask[STRATEGIES.index("mask")])
        self.assertFalse(mask[STRATEGIES.index("hash")])
        self.assertFalse(mask[STRATEGIES.index("replace")])
        raw_probs = np.array([[0.25, 0.25, 0.20, 0.20, 0.05, 0.05]])
        calibrated = apply_sql_feasibility([non_null_int], raw_probs, STRATEGIES, temperature=0.8)
        self.assertEqual(calibrated[0, STRATEGIES.index("nullify")], 0.0)
        self.assertEqual(calibrated[0, STRATEGIES.index("replace")], 0.0)
        self.assertAlmostEqual(float(calibrated[0].sum()), 1.0, places=6)

    def test_role_ml_shifts_prediction_for_same_column_without_cheat_flags(self):
        bundle = joblib.load(V4_DIR / "results" / "v4_role_model.joblib")
        mail_dynamic = {
            "table": "app.users",
            "column": "email",
            "sql_type": "varchar(254)",
            "nullable": "1",
            "unique": "0",
            "key": "none",
            "mode": "dynamic",
            "recipient_role": "operator_support",
        }
        mail_qa = dict(mail_dynamic, mode="static", recipient_role="developer_qa")
        mail_analyst = dict(mail_dynamic, mode="dynamic", recipient_role="data_analyst")

        probs = predict_bundle_probs(bundle, [mail_dynamic, mail_qa, mail_analyst])
        picks = [STRATEGIES[int(p.argmax())] for p in probs]
        self.assertEqual(picks[0], "mask")
        self.assertEqual(picks[1], "generate")
        self.assertEqual(picks[2], "nullify")

        rec = recommend_ml_v4(
            mail_qa,
            {STRATEGIES[j]: float(probs[1, j]) for j in range(len(STRATEGIES))},
            recipient_role="developer_qa",
        )
        self.assertEqual(rec.decision_mode, "role_aware_ml")
        self.assertEqual(len(rec.top_2_strategies), 2)
        self.assertIn("INSERT INTO security_meta.masking_rules", rec.masking_rule_sql)

    def test_v4_holdout_is_disjoint_and_non_tautological_across_roles(self):
        prior = all_prior_fingerprints()
        sealed = read_json(V4_DIR / "results" / "sealed_test.json")
        self.assertTrue(prior.isdisjoint({column_fingerprint(r) for r in sealed}))
        pub = [r for r in sealed if r["cohort"] == "public"]
        for role in RECIPIENT_ROLES[1:]:
            strategies_in_role = Counter(r["strategy"] for r in pub if r["recipient_role"] == role)
            self.assertGreaterEqual(len(strategies_in_role), 2, f"Role {role} is tautological")

    def test_deterministic_contract_validator_is_explicitly_labeled(self):
        row = {
            "table": "kyc.submissions",
            "column": "taxpayer_ref",
            "sql_type": "text",
            "nullable": "0",
            "unique": "0",
            "key": "none",
            "mode": "static",
        }
        dual_ok = UsageRequirements(
            value_used=True,
            cross_row_matching=True,
            recover_original=True,
            shared_key_domain=True,
            ciphertext_destination=True,
        )
        rec = verify_policy_contract(row, dual_ok)
        self.assertEqual(rec.decision_mode, "deterministic_rule_contract")
        self.assertEqual(rec.strategy, "encrypt")
        self.assertEqual(rec.companion_strategy, "hash")

    def test_cli_suggest_supports_role_ml_and_sql_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            req_path = Path(tmp) / "request.json"
            req_path.write_text(
                json.dumps({
                    "recipient_role": "data_analyst",
                    "column_metadata": {
                        "table": "app.зарплатный_реестр",
                        "column": "инн_сотрудника",
                        "sql_type": "varchar(64)",
                        "nullable": "0",
                        "unique": "1",
                        "key": "none",
                        "mode": "static",
                    },
                }),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(ROOT / "v4_benchmark.py"), "suggest", str(req_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["decision_mode"], "role_aware_ml")
            self.assertEqual(payload["strategy"], "hash")
            self.assertIn("calibrated_probabilities", payload)

            proc_sql = subprocess.run(
                [sys.executable, str(ROOT / "v4_benchmark.py"), "suggest", str(req_path), "--sql"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(proc_sql.stdout.strip().startswith("INSERT INTO security_meta.masking_rules"))


if __name__ == "__main__":
    unittest.main()
