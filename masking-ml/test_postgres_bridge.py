import unittest

from postgres_bridge import apply_recommendations, split_sensitive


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


if __name__ == "__main__":
    unittest.main()
