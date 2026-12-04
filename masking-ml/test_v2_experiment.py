import tempfile
import unittest
from pathlib import Path

from masking_data import column_fingerprint, file_hash, read_json
from v2_experiment import V1, expanded_frame, indistinguishable, prepare


class V2ExperimentTests(unittest.TestCase):
    def test_prepare_seals_new_test_and_excludes_all_old_groups(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "run"
            prepare(run)
            audit = read_json(run / "audit.json")
            dev = read_json(run / "development.json")
            test = read_json(run / "sealed_test.json")
            previous = read_json(V1 / "development.json") + read_json(V1 / "sealed_test.json")
            seen = {column_fingerprint(row) for row in dev + previous}
            test_fingerprints = {column_fingerprint(row) for row in test}
            self.assertTrue(seen.isdisjoint(test_fingerprints))
            self.assertTrue(audit["development"]["authored_development"] > 0)
            self.assertFalse(any(row["family"].startswith("greenmask/bookings.") for row in dev))
            aw_groups = {row["group"] for row in dev if row["family"] == "greenmask/adventureworks"}
            self.assertEqual(len(aw_groups), 1)
            self.assertEqual(audit["sha256"], file_hash(run / "sealed_test.json"))
            self.assertEqual(
                {row["provider"] for row in test if row["cohort"] == "external"},
                {"dalibo", "pgedge"},
            )
            example = test[0]
            changed = dict(example, family="test", strategy="encrypt", reference="secret label", provider="other")
            self.assertTrue(expanded_frame([example]).equals(expanded_frame([changed])))
            duplicate = dict(example, strategy="encrypt")
            conflicts = indistinguishable([example, duplicate], expanded_frame([example, duplicate]))
            self.assertEqual(len(conflicts), 1)


if __name__ == "__main__":
    unittest.main()
