"""Headless visualization checks on a small, non-square volume."""

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from check_result import choose_slice, error_map, main, visualize
from data import labels_to_regions


class VisualizationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.predictions = self.root / "predictions"
        self.output = self.root / "preview" / "slice.png"
        (self.root / "image").mkdir()
        (self.predictions / "labels").mkdir(parents=True)
        self.pred_path = self.predictions / "labels" / "sample.npy"

        image = np.full((5, 6, 8, 4), -9, dtype=np.float32)
        image[:, 1:-1, 1:-1, :] = np.arange(6)[None, None, :, None]
        np.save(self.root / "image" / "sample.npy", image)
        self.pred = np.zeros(image.shape[:3], dtype=np.uint8)
        self.pred[4, 1:4, 1:5] = 4
        self.pred[1, 2, 1:5] = [0, 1, 4, 2]
        np.save(self.pred_path, self.pred)

    def test_labeled_and_unlabeled(self):
        rendered_z = visualize(self.root, self.predictions, "sample", self.output)
        self.assertEqual(rendered_z, 4)
        with Image.open(self.output) as preview:
            preview.load()
            self.assertEqual(preview.format, "PNG")
            self.assertEqual(preview.mode, "RGB")
            unlabeled_width = preview.width

        target = np.zeros_like(self.pred)
        target[1, 2, 1:5] = [2, 4, 4, 0]
        (self.root / "mask").mkdir()
        np.save(self.root / "mask" / "sample.npy", labels_to_regions(target))
        rendered_z = visualize(self.root, self.predictions, "sample", self.output)
        self.assertEqual(rendered_z, 1)
        with Image.open(self.output) as preview:
            preview.load()
            self.assertGreater(preview.width, unlabeled_width)
            self.assertNotIn(str(self.root), str(preview.info))

    def test_cli_explicit_slice_and_modality(self):
        args = [
            "--data-dir",
            str(self.root),
            "--predictions",
            str(self.predictions),
            "--output",
            str(self.output),
            "--case-id",
            "sample",
            "--modality",
            "t1ce",
            "--slice",
            "0",
        ]
        log = io.StringIO()
        with redirect_stdout(log):
            main(args)
        self.assertIn("z=0", log.getvalue())
        self.assertIn("T1CE", log.getvalue())
        self.assertNotIn(str(self.root), log.getvalue())
        self.assertTrue(self.output.is_file())

    def test_empty_reference_and_predictions(self):
        mask = labels_to_regions(np.zeros_like(self.pred))
        self.assertEqual(choose_slice(mask, self.pred), 4)
        self.assertEqual(choose_slice(mask, np.zeros_like(self.pred)), 2)
        for z in (-1, 5):
            with self.assertRaisesRegex(ValueError, "slice index"):
                choose_slice(mask, self.pred, z)

    def test_error_categories(self):
        target = np.array([[0, 1, 2, 4, 0]])
        pred = np.array([[2, 0, 4, 4, 0]])
        np.testing.assert_array_equal(error_map(target, pred), [[1, 2, 3, 0, 0]])

    def test_invalid_predictions_and_paths(self):
        with self.assertRaisesRegex(ValueError, "case ID"):
            visualize(self.root, self.predictions, "../sample", self.output)
        with self.assertRaisesRegex(ValueError, "png"):
            visualize(self.root, self.predictions, "sample", self.pred_path)
        for invalid in (self.pred[1:], self.pred[..., None], np.full_like(self.pred, 3)):
            np.save(self.pred_path, invalid)
            with self.assertRaisesRegex(ValueError, "aligned"):
                visualize(self.root, self.predictions, "sample", self.output)


if __name__ == "__main__":
    unittest.main()
