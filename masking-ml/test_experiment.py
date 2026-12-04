import tempfile
import unittest
from pathlib import Path

import pandas as pd

from experiment import ROOT, evaluate, score, validation_splits
from masking_data import SCHEMA_HOLDOUTS, STRATEGIES, column_fingerprint, file_hash, partition, write_json
from masking_model import feature_frame, type_metadata


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev, cls.test, cls.audit = partition(ROOT / "data")

    def test_duplicates_match_across_snake_case_and_source_schema(self):
        actual = column_fingerprint({"table": "shop.Customers", "column": "FirstName"})
        expected = column_fingerprint({"table": "customer", "column": "first_name"})
        self.assertEqual(actual, expected)

    def test_holdout_has_no_cross_split_families_or_columns(self):
        test_families = {row["family"] for row in self.test}
        self.assertEqual({row["family"] for row in self.test if row["cohort"] == "public"}, SCHEMA_HOLDOUTS)
        self.assertTrue({row["family"].split("/")[-1] for row in self.dev}.isdisjoint(test_families))
        self.assertTrue({column_fingerprint(row) for row in self.dev}.isdisjoint(
            {column_fingerprint(row) for row in self.test}
        ))
        self.assertEqual({row["strategy"] for row in self.test}, set(STRATEGIES))

    def test_every_example_has_one_validation_fold(self):
        frame = feature_frame(self.dev)
        labels = pd.Series([row["strategy"] for row in self.dev])
        folds = validation_splits(self.dev, frame, labels)
        self.assertEqual(len(folds), 5)
        ids = sorted(i for _, validation in folds for i in validation)
        self.assertEqual(ids, list(range(len(self.dev))))

    def test_features_use_only_input_metadata(self):
        row = dict(self.dev[0])
        changed = dict(row, family="another_family", group="secret", cohort="holdout", strategy="encrypt")
        self.assertTrue(feature_frame([row]).equals(feature_frame([changed])))
        self.assertEqual(type_metadata("CHARACTER VARYING(45)"), ("text", "up_to_100"))

    def test_score_distinguishes_absent_classes_from_zero_recall(self):
        result = score(["mask", "generate"], ["mask", "mask"])
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)
        self.assertEqual(result["by_class"]["generate"]["recall"], 0)
        self.assertIsNone(result["by_class"]["encrypt"]["recall"])
        self.assertEqual(result["confusion_matrix"][4][0], 1)

    def test_changed_holdout_fails_before_loading_model(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            sealed = run / "sealed_test.json"
            write_json(sealed, ["original"])
            write_json(run / "split_audit.json", {"test_sha256": file_hash(sealed)})
            write_json(run / "frozen_model.json", {"model_sha256": "unused", "baseline_sha256": "unused"})
            sealed.write_text('["changed"]', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sealed_test.json changed"):
                evaluate(run)
            self.assertFalse((run / "evaluation.json").exists())


if __name__ == "__main__":
    unittest.main()
