import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

spec = importlib.util.spec_from_file_location(
    "integrity_audit", Path(__file__).resolve().parents[1] / "scripts/audit_dataset_integrity.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def case(task="glaucoma", key="data_00001", truth=1):
    return dict(task=task, case_id=key, expected_truth=str(truth), metadata_present="1",
                metadata_label=str(truth), metadata_split="test", agent_status="invalid_prediction",
                agent_correct="", manifest_image_path=f"data/Glaucoma/Test/{key}.npz")


class DatasetIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root / "data_00001.npz"

    def tearDown(self):
        self.temp.cleanup()

    def save(self, **changes):
        values = dict(oct_bscans=np.arange(60, dtype=np.uint8).reshape(3, 4, 5),
                      slo_fundus=np.arange(20, dtype=np.uint8).reshape(4, 5), glaucoma=np.array(1))
        values.update(changes)
        np.savez(self.path, **values)

    def inspect(self, row=None, path=None, limit=1024**2):
        return audit.inspect_case(row or case(), path or self.path, self.root, limit)

    def test_valid_npz_labels_arrays_and_no_source_mutation(self):
        self.save()
        before = audit.sha256(self.path)
        result = self.inspect()
        self.assertTrue(result["npz_reference_verified"])
        self.assertEqual(result["archive_crc"], "passed")
        self.assertEqual(result["central_slice_index"], 1)
        self.assertEqual(result["arrays"]["oct_bscans"]["shape"], [3, 4, 5])
        self.assertFalse(any(i["severity"] == "error" for i in result["issues"]))
        self.assertEqual(before, audit.sha256(self.path))

    def test_missing_file_is_not_marked_corrupt(self):
        result = self.inspect()
        self.assertEqual(audit.status(result), "missing")
        self.assertEqual(result["issues"][0]["code"], "file_not_found_at_selected_root")

    def test_truncated_zip_reports_archive_error(self):
        self.save()
        self.path.write_bytes(self.path.read_bytes()[:100])
        result = self.inspect()
        self.assertEqual(audit.status(result), "error")
        self.assertTrue(any(i["code"] == "decode_or_archive_error" for i in result["issues"]))

    def test_missing_required_image_array(self):
        np.savez(self.path, glaucoma=np.array(1))
        result = self.inspect()
        self.assertEqual(sum(i["code"] == "missing_required_array" for i in result["issues"]), 2)

    def test_nan_and_bad_shapes_are_errors(self):
        self.save(oct_bscans=np.full((3, 4, 5), np.nan), slo_fundus=np.zeros((3, 4, 2)))
        result = self.inspect()
        codes = {i["code"] for i in result["issues"]}
        self.assertIn("oct_bscans_nonfinite", codes)
        self.assertIn("slo_fundus_unexpected_shape", codes)

    def test_constant_pixels_are_qc_warning_not_corruption(self):
        self.save(oct_bscans=np.zeros((3, 4, 5), dtype=np.uint8))
        result = self.inspect()
        self.assertEqual(audit.status(result), "warning")
        self.assertTrue(any(i["code"] == "oct_bscans_constant_pixels" for i in result["issues"]))

    def test_pickle_image_not_loaded(self):
        self.save(slo_fundus=np.array({"unsafe_image": "object"}, dtype=object))
        result = self.inspect()
        self.assertTrue(any(i["code"] == "required_array_unreadable" for i in result["issues"]))
        self.assertEqual(audit.status(result), "error")

    def test_object_label_not_loaded_and_images_still_checked(self):
        self.save(glaucoma=np.array({"label": 1}, dtype=object))
        result = self.inspect()
        self.assertFalse(result["npz_reference_verified"])
        self.assertEqual(audit.status(result), "warning")
        self.assertIn("slo_fundus", result["arrays"])

    def test_label_disagreement_and_split_detected(self):
        self.save(glaucoma=np.array(0))
        row = case()
        row["metadata_split"] = "training"
        row["metadata_label"] = "0"
        result = self.inspect(row)
        codes = {i["code"] for i in result["issues"]}
        self.assertTrue({"npz_reference_disagreement", "metadata_reference_disagreement", "not_test_in_metadata"} <= codes)
        self.assertFalse(result["npz_reference_verified"])

    def test_resource_limit_is_blocked_not_corrupt(self):
        self.save()
        result = self.inspect(limit=1)
        self.assertEqual(audit.status(result), "blocked")

    def test_image_decode_and_duplicate_label_conflict(self):
        path = self.root / "image.png"
        Image.fromarray(np.arange(60, dtype=np.uint8).reshape(4, 5, 3)).save(path)
        a = self.inspect(case("drishti", "a", 1), path)
        b = self.inspect(case("drishti", "b", 0), path)
        self.assertEqual(a["image_decode"], "passed")
        groups = audit.add_duplicates([a, b])
        self.assertEqual(len(groups), 1)
        self.assertTrue(groups[0]["conflicting_labels"])
        self.assertEqual(audit.status(a), "error")

    def test_no_cross_task_filename_fallback(self):
        roots = dict(fairvision=self.root, drishti=self.root, refuge=self.root)
        self.assertEqual(audit.resolve_path(case("amd"), roots), self.root / "AMD/Test/data_00001.npz")
        self.assertEqual(audit.resolve_path(case("dr"), roots), self.root / "DR/Test/data_00001.npz")
        row = case("drishti", "a")
        row["manifest_image_path"] = "data_drishti/../secret/a.png"
        with self.assertRaises(ValueError):
            audit.resolve_path(row, roots)

    def test_mappings_do_not_guess_unknown_stages(self):
        self.assertEqual(audit.label("early.dry", "amd"), 1)
        self.assertEqual(audit.label("moderate.npdr", "dr"), 0)
        self.assertEqual(audit.label("severe.npdr", "dr"), 1)
        self.assertIsNone(audit.label("not a label", "amd"))
        self.assertIsNone(audit.label(3, "amd"))

    def test_explicit_refuge_test_images_layout(self):
        row = case("refuge", "T0001", 0)
        row["manifest_image_path"] = "data_refuge/Test/T0001.jpg"
        roots = dict(refuge=self.root / "legacy", refuge_images=self.root / "REFUGE2/test/images")
        self.assertEqual(audit.resolve_path(row, roots), roots["refuge_images"] / "T0001.jpg")
        del roots["refuge_images"]
        self.assertEqual(audit.resolve_path(row, roots), roots["refuge"] / "Test/T0001.jpg")

    def test_explicit_refuge_layout_keeps_identity_validation(self):
        row = case("refuge", "T0001", 0)
        roots = dict(refuge=self.root, refuge_images=self.root / "test/images")
        for path in ("data_refuge/Test/T0002.jpg", "data_refuge/../Test/T0001.jpg"):
            row["manifest_image_path"] = path
            with self.assertRaises(ValueError):
                audit.resolve_path(row, roots)


if __name__ == "__main__":
    unittest.main()
