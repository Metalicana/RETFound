import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("completeness", SCRIPTS / "audit_prediction_completeness.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class CompletenessTests(unittest.TestCase):
    def test_decimal_binary_labels_and_paths(self):
        rows = [{"Filename": "data/AMD/a.npz", "Ground_Truth": "1.0", "Pred_AMD": "0.0"}]
        result = audit.align({"a": 1}, rows, "Pred_AMD", "fixture")
        self.assertEqual(result["a"]["prediction"], 0)
        self.assertEqual(result["a"]["correct"], 0)
        self.assertEqual(result["a"]["source_truth_missing"], 0)

    def test_invalid_and_absent_remain_distinct_without_imputation(self):
        result = audit.align({"a": 1, "b": 0},
                             [{"Filename": "a.npz", "Ground_Truth": "1", "Pred_GL": "-1"}],
                             "Pred_GL", "fixture")
        self.assertEqual(result["a"]["status"], "invalid_prediction")
        self.assertEqual(result["b"]["status"], "absent_row")
        self.assertEqual(result["a"]["raw_prediction"], "-1")
        for row in result.values():
            self.assertIsNone(row["prediction"])
            self.assertIsNone(row["correct"])
            self.assertEqual(row["cause"], "NOT ESTABLISHED")
        self.assertIsNone(audit.score(list(result.values()))["f1_macro"])

    def test_duplicate_ids_and_conflicting_truth_fail(self):
        row = {"Filename": "a.npz", "Ground_Truth": "1", "Pred_GL": "0"}
        with self.assertRaises(ValueError):
            audit.index([row, row])
        with self.assertRaises(ValueError):
            audit.align({"a": 0}, [row], "Pred_GL", "fixture")

    def test_missing_reference_needs_explicit_allowlist(self):
        row = {"Filename": "a.npz", "Ground_Truth": "-1", "Pred_GL": "0"}
        with self.assertRaises(ValueError):
            audit.align({"a": 1}, [row], "Pred_GL", "fixture")
        result = audit.align({"a": 1}, [row], "Pred_GL", "fixture", ("a",))
        self.assertEqual(result["a"]["truth"], 1)
        self.assertEqual(result["a"]["prediction"], 0)
        self.assertEqual(result["a"]["source_truth_missing"], 1)

    def test_explicit_errors_preserved_not_inferred_from_minus_one(self):
        row = {"Filename": "a.npz", "Ground_Truth": "0", "Pred_GL": "-1", "Error": "request timed out"}
        result = audit.align({"a": 0}, [row], "Pred_GL", "fixture")["a"]
        self.assertEqual(result["error"], "Error: request timed out")
        self.assertEqual(result["cause"], "NOT ESTABLISHED")

    def test_shared_intersection_is_case_aligned(self):
        def row(y, p):
            return dict(truth=y, prediction=p)
        agent = {"a": row(1, 1), "b": row(0, None), "c": row(0, 0)}
        baseline = {"c": row(0, None), "b": row(0, 0), "a": row(1, 0)}
        result = audit.paired_metrics(agent, baseline)
        self.assertEqual(result["matched_n"], 1)
        self.assertEqual(result["agent_tp"], 1)
        self.assertEqual(result["baseline_fn"], 1)
        self.assertEqual(result["agent_f1_macro"], .5)

    def test_metrics_against_exact_amd_counts(self):
        rows = [dict(truth=y, prediction=p) for y, p, n in
                ((1, 1, 101), (0, 0, 85), (0, 1, 11), (1, 0, 13)) for _ in range(n)]
        result = audit.score(rows)
        pos, neg = Fraction(202, 226), Fraction(170, 194)
        self.assertAlmostEqual(result["f1_macro"], float((pos + neg) / 2))
        self.assertAlmostEqual(result["f1_weighted"], float((114 * pos + 96 * neg) / 210))
        self.assertAlmostEqual(result["accuracy"], 186 / 210)
        self.assertEqual(result["n"], 210)

    def test_f1_reachability_is_qualified_by_metric_and_balance(self):
        check = audit.rounded_f1_check()
        self.assertEqual(check["enumerated_confusion_matrices"], 15876)
        self.assertEqual(check["matrices_rounding_to_0_886_at_three_decimals"], 0)
        self.assertEqual(round(check["balanced_positive_f1_counterexample"]["f1_positive"], 3), .886)
        self.assertEqual(round(check["unbalanced_macro_f1_counterexample"]["f1_macro"], 3), .886)

    def test_csv_preserves_anonymous_columns_and_rejects_bad_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.csv"
            path.write_text("Filename,,\na.npz,one,two\n")
            self.assertEqual(audit.read_csv(path)[0]["_unnamed_2"], "two")
            path.write_text("Filename,Pred_GL\na.npz,1,extra\n")
            with self.assertRaises(ValueError):
                audit.read_csv(path)

    def test_saved_artifact_integration(self):
        with tempfile.TemporaryDirectory() as folder:
            from contextlib import redirect_stdout
            import io
            out = Path(folder) / "audit"
            with redirect_stdout(io.StringIO()):
                audit.run(audit.ROOT, out)
            rows = audit.read_csv(out / "agent_per_case.csv")
            self.assertEqual(len(rows), 1201)
            failures = audit.read_csv(out / "agent_unavailable_cases.csv")
            self.assertEqual(len(failures), 237)
            self.assertTrue(all(r["prediction"] == "" for r in failures))
            self.assertTrue(all(r["cause"] == "NOT ESTABLISHED" for r in failures))
            self.assertTrue(all(r["baseline_methods"] == r["baselines_with_valid_prediction"] for r in failures))
            pairs = audit.read_csv(out / "matched_pair_metrics.csv")
            self.assertEqual(len(pairs), 42)
            self.assertEqual({int(r["matched_n"]) for r in pairs if r["task"] == "amd"}, {210})
            self.assertEqual({int(r["matched_n"]) for r in pairs if r["task"] == "glaucoma"}, {249, 250})
            self.assertEqual(len(audit.read_csv(out / "method_completeness.csv")), 47)
            provenance = json.loads((out / "provenance.json").read_text())
            import hashlib
            for name, digest in provenance["source_sha256"].items():
                self.assertEqual(hashlib.sha256((audit.ROOT / name).read_bytes()).hexdigest(), digest)
            for name, digest in provenance["output_sha256"].items():
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)
            with self.assertRaises(ValueError):
                audit.run(audit.ROOT, out)


if __name__ == "__main__":
    unittest.main()
