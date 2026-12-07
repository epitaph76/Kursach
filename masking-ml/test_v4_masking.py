import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiment import ROOT
from masking_data import STRATEGIES, column_fingerprint, read_json
from masking_policy import UsageRequirements
from v4_benchmark import V4_DIR, all_prior_fingerprints, predict_v4_bundle
from v4_masking import (
    apply_sql_feasibility,
    build_masking_rule_payload,
    recommend_v4,
    sql_feasible_mask,
    v4_feature_frame,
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

    def test_deconfounded_features_ignore_unknown_nullable_leakage(self):
        unknown_nullable = dict(self.base_row, nullable="?", unique="?")
        known_nullable = dict(self.base_row, nullable="1", unique="0")
        f_unknown = v4_feature_frame([unknown_nullable])
        f_known = v4_feature_frame([known_nullable])
        self.assertEqual(int(f_unknown["cannot_nullify"].iloc[0]), 0)
        self.assertEqual(int(f_known["cannot_nullify"].iloc[0]), 0)
        self.assertEqual(int(f_unknown["col_identifier"].iloc[0]), 1)

    def test_sql_feasibility_blocks_impossible_postgresql_strategies(self):
        non_null_int = {
            "table": "billing.orders",
            "column": "amount",
            "sql_type": "integer",
            "nullable": "0",
            "unique": "0",
            "key": "none",
            "mode": "dynamic",
        }
        mask = sql_feasible_mask(non_null_int)
        self.assertFalse(mask[STRATEGIES.index("nullify")])
        self.assertFalse(mask[STRATEGIES.index("mask")])
        self.assertFalse(mask[STRATEGIES.index("hash")])
        raw_probs = np.array([[0.30, 0.05, 0.25, 0.30, 0.05, 0.05]])
        calibrated = apply_sql_feasibility([non_null_int], raw_probs, STRATEGIES, temperature=0.8)
        self.assertEqual(calibrated[0, STRATEGIES.index("nullify")], 0.0)
        self.assertEqual(calibrated[0, STRATEGIES.index("mask")], 0.0)
        self.assertEqual(calibrated[0, STRATEGIES.index("hash")], 0.0)
        self.assertAlmostEqual(float(calibrated[0].sum()), 1.0, places=6)

    def test_dual_crypto_contract_recommends_encrypt_with_companion_hmac(self):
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
        rec = recommend_v4(row, dual_ok)
        self.assertEqual(rec.strategy, "encrypt")
        self.assertEqual(rec.companion_strategy, "hash")
        self.assertEqual(rec.reason, "recoverable_with_companion_hmac")
        self.assertIsNotNone(rec.masking_rule)
        self.assertEqual(rec.masking_rule["params"]["equality_lookup"], "companion_hmac_sha256")
        self.assertIn("INSERT INTO security_meta.masking_rules", rec.masking_rule_sql)

        # Missing shared_key_domain or unique static constraint must still trigger mandatory review!
        no_domain = UsageRequirements(
            value_used=True,
            cross_row_matching=True,
            recover_original=True,
            shared_key_domain=False,
            ciphertext_destination=True,
        )
        self.assertIsNone(recommend_v4(row, no_domain).strategy)
        self.assertIsNone(recommend_v4(dict(row, unique="1"), dual_ok).strategy)

    def test_credential_full_redaction_and_conflict_rejection(self):
        pwd_row = {
            "table": "auth.accounts",
            "column": "passcode_secret",
            "sql_type": "text",
            "nullable": "0",
            "unique": "0",
            "key": "none",
            "mode": "static",
        }
        rec = recommend_v4(pwd_row, UsageRequirements(value_used=True))
        self.assertEqual(rec.strategy, "mask")
        self.assertEqual(rec.reason, "credential_full_redaction")
        self.assertEqual(rec.masking_rule["params"]["pattern"], "full_redaction")

        conflict = recommend_v4(
            pwd_row,
            UsageRequirements(value_used=True, show_original_fragment=True, realistic_samples=True),
        )
        self.assertIsNone(conflict.strategy)
        self.assertEqual(conflict.reason, "incompatible_requirements")

    def test_v4_holdout_is_disjoint_from_all_prior_versions(self):
        prior = all_prior_fingerprints()
        sealed = read_json(V4_DIR / "results" / "sealed_test.json")
        v4_fps = {column_fingerprint(r) for r in sealed}
        self.assertTrue(prior.isdisjoint(v4_fps))

    def test_cli_suggest_outputs_json_and_sql(self):
        with tempfile.TemporaryDirectory() as tmp:
            req_path = Path(tmp) / "request.json"
            req_path.write_text(
                json.dumps({
                    "column_metadata": {
                        "table": "app.зарплатный_реестр",
                        "column": "инн_сотрудника",
                        "sql_type": "varchar(64)",
                        "nullable": "0",
                        "unique": "1",
                        "key": "none",
                        "mode": "static",
                    },
                    "requirements": {
                        "value_used": True,
                        "cross_row_matching": True,
                        "shared_key_domain": True,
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
            self.assertEqual(payload["strategy"], "hash")
            self.assertIn("metadata_probabilities", payload)
            self.assertIn("INSERT INTO security_meta.masking_rules", payload["masking_rule_sql"])

            proc_sql = subprocess.run(
                [sys.executable, str(ROOT / "v4_benchmark.py"), "suggest", str(req_path), "--sql"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(proc_sql.stdout.strip().startswith("INSERT INTO security_meta.masking_rules"))


if __name__ == "__main__":
    unittest.main()
