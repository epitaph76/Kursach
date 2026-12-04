import unittest

from masking_policy import UsageRequirements, recommend
from policy_benchmark import paired_interval


class PolicyTests(unittest.TestCase):
    metadata = {
        "sql_type": "text", "nullable": "1", "unique": "0", "key": "none", "mode": "static",
    }

    def test_same_column_obeys_distinct_business_needs(self):
        hidden = recommend(self.metadata, UsageRequirements(value_used=False))
        fake = recommend(self.metadata, UsageRequirements(value_used=True, realistic_samples=True))
        cipher = recommend(self.metadata, UsageRequirements(
            value_used=True, recover_original=True, ciphertext_destination=True,
        ))
        self.assertEqual((hidden.strategy, fake.strategy, cipher.strategy), ("nullify", "generate", "encrypt"))
        self.assertTrue(cipher.requires_admin_review)

    def test_matching_requires_shared_domain_and_compatible_output(self):
        scope = UsageRequirements(value_used=True, cross_row_matching=True, shared_key_domain=True)
        unknown = UsageRequirements(value_used=True, cross_row_matching=True)
        self.assertEqual(recommend(dict(self.metadata, key="fk"), scope).strategy, "hash")
        self.assertIsNone(recommend(dict(self.metadata, sql_type="varchar(32)"), scope).strategy)
        self.assertIsNone(recommend(self.metadata, unknown).strategy)

    def test_required_absence_needs_nullable_column_or_approved_placeholder(self):
        metadata = dict(self.metadata, nullable="0")
        self.assertIsNone(recommend(metadata, UsageRequirements(value_used=False)).strategy)
        decision = recommend(metadata, UsageRequirements(value_used=False, approved_placeholder=True))
        self.assertEqual(decision.strategy, "replace")

    def test_conflict_requires_review(self):
        decision = recommend(self.metadata, UsageRequirements(recover_original=True, realistic_samples=True))
        self.assertIsNone(decision.strategy)
        self.assertEqual(decision.reason, "incompatible_requirements")

    def test_static_key_is_not_randomized_and_numbers_are_not_partially_revealed(self):
        self.assertIsNone(recommend(
            dict(self.metadata, unique="1"), UsageRequirements(realistic_samples=True)
        ).strategy)
        self.assertIsNone(recommend(
            dict(self.metadata, sql_type="integer"), UsageRequirements(show_original_fragment=True)
        ).strategy)

    def test_unknown_context_and_invalid_boolean_are_handled(self):
        self.assertIsNone(recommend(self.metadata, UsageRequirements()).strategy)
        with self.assertRaises(ValueError):
            UsageRequirements(recover_original="false")

    def test_estimated_interval_pairs_predictions_on_the_same_groups(self):
        interval = paired_interval(
            ["mask", "hash", "mask", "hash"], ["hash", "mask", "hash", "mask"],
            ["mask", "hash", "mask", "hash"], ["a", "a", "b", "b"], iterations=30,
        )
        self.assertEqual(interval, [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
