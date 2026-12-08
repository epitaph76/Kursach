import unittest

from postgres_bridge import apply_recommendations, apply_strategy_overrides, split_sensitive


class PostgresBridgeTests(unittest.TestCase):
    def test_sensitive_columns_are_explicit_and_deduplicated(self):
        self.assertEqual(split_sensitive("email, phone, email"), {"email", "phone"})
        with self.assertRaises(ValueError):
            split_sensitive(" , ")

    def test_low_confidence_rule_is_not_applied_without_override(self):
        payload = {
            "source_table": "app.customers",
            "classification": [],
            "recommendations": [
                {
                    "strategy": "mask",
                    "reason": "low_confidence_ml_prediction",
                    "low_confidence_warning": True,
                    "masking_rule": {
                        "source_column": "email",
                        "mode": "dynamic",
                    },
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "Low-confidence recommendation"):
            apply_recommendations(object(), payload, rule_version=1)

    def test_administrator_can_replace_strategy_with_feasible_rule(self):
        payload = {
            "source_table": "app.customers",
            "classification": [],
            "recommendations": [
                {
                    "strategy": "mask",
                    "confidence": 0.8,
                    "calibrated_probabilities": {"mask": 0.8, "encrypt": 0.15},
                    "low_confidence_warning": False,
                    "column_metadata": {
                        "table": "app.customers",
                        "column": "email",
                        "sql_type": "character varying(254)",
                        "nullable": "1",
                        "unique": "0",
                        "key": "none",
                        "mode": "dynamic",
                        "recipient_role": "operator_support",
                    },
                    "masking_rule": {
                        "source_column": "email",
                        "mode": "dynamic",
                    },
                }
            ],
        }

        updated = apply_strategy_overrides(payload, {"email": "encrypt"})
        recommendation = updated["recommendations"][0]
        self.assertEqual(recommendation["strategy"], "encrypt")
        self.assertEqual(recommendation["masking_rule"]["expected_type"], "bytea")
        self.assertEqual(recommendation["masking_rule"]["secret_ref"], "pgcrypto_key_v1")
        self.assertEqual(recommendation["reason"], "administrator_override")
        self.assertFalse(recommendation["low_confidence_warning"])

    def test_administrator_cannot_select_incompatible_strategy(self):
        payload = {
            "source_table": "app.customers",
            "classification": [],
            "recommendations": [
                {
                    "strategy": "mask",
                    "low_confidence_warning": False,
                    "column_metadata": {
                        "table": "app.customers",
                        "column": "tenant_id",
                        "sql_type": "integer",
                        "nullable": "0",
                        "unique": "0",
                        "key": "none",
                        "mode": "dynamic",
                        "recipient_role": "operator_support",
                    },
                    "masking_rule": {
                        "source_column": "tenant_id",
                        "mode": "dynamic",
                    },
                }
            ],
        }

        with self.assertRaisesRegex(ValueError, "incompatible"):
            apply_strategy_overrides(payload, {"tenant_id": "nullify"})


if __name__ == "__main__":
    unittest.main()
