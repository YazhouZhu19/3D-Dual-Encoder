"""Tiny end-to-end tests from synthetic MR volumes to restored segmentations."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch

import experiments
import main
from data import labels_to_regions, preprocess
from dataset import TrainDataset, case_ids, load_case, make_split, validate_split
from evaluation import run_evaluation
from inference import predict
from metrics import score_regions, summarize
from model import seg_net
from synthetic import generate


class MetricsTests(unittest.TestCase):
    def test_anisotropic_surface_distances_and_empty_regions(self):
        a = np.zeros((4, 4, 4), dtype=np.uint8)
        b = a.copy()
        a[1, 1, 1] = 4
        b[2, 1, 1] = 2
        scores = score_regions(
            labels_to_regions(a), labels_to_regions(b), (3, 2, 1), include_hd95=True
        )
        self.assertEqual(scores["hd95_WT"], 3.0)
        self.assertIsNone(scores["hd95_ET"])
        self.assertIsNone(scores["sensitivity_ET"])
        self.assertEqual(scores["dice_TC"], 0)
        self.assertAlmostEqual(scores["specificity_WT"], 62 / 63)
        perfect = score_regions(labels_to_regions(b), labels_to_regions(b), include_hd95=True)
        self.assertEqual(perfect["mean_dice"], 1.0)
        self.assertEqual(perfect["hd95_ET"], 0)
        aggregate = summarize([scores, perfect])
        self.assertEqual(aggregate["mean_dice"], {"n": 2, "mean": 0.5, "std": 0.5})
        self.assertEqual(aggregate["hd95_ET"]["n"], 1)
        self.assertEqual(aggregate["sensitivity_ET"]["n"], 0)

    def test_sliding_window_and_tta_preserve_voxels(self):
        class Pixelwise(torch.nn.Module):
            def forward(self, x):
                return x[:, :3]

        image = np.random.default_rng(0).normal(size=(7, 9, 13, 4)).astype(np.float32)
        expected = torch.tensor(image[..., :3]).sigmoid().numpy()
        for window in (None, [4, 5, 5], [8, 6, 16]):
            result = predict(Pixelwise(), image, "cpu", window, overlap=0.3, tta=True)
            np.testing.assert_allclose(result, expected, atol=1e-6)
        with self.assertRaises(ValueError):
            predict(Pixelwise(), image, "cpu", [4, 4, 4], overlap=1)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.data = generate(cls.root / "toy", cases=6, size=12)
        cls.ids = case_ids(cls.data)
        cls.split = make_split(cls.ids, val_fraction=0.2, test_fraction=0.2)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.work = self.root / self._testMethodName
        self.work.mkdir()
        self.cfg = main.Config(
            base_channels=1, batch_size=3, patch_size=[10, 10, 10], augment=True, seed=11, lr=0.001
        )

    def test_partition_integrity_and_invalid_inputs(self):
        self.assertEqual(self.split, make_split(self.ids[::-1], test_fraction=0.2))
        self.assertEqual(len(set(sum(self.split.values(), []))), len(self.ids))
        for invalid in (
            {"train": ["x"], "val": self.ids},
            {"train": self.ids, "val": self.ids[:1]},
            {"train": self.ids, "val": []},
        ):
            with self.assertRaises(ValueError):
                validate_split(invalid, self.ids)
        with self.assertRaises(ValueError):
            make_split(self.ids[:1])
        with self.assertRaises(ValueError):
            main.Config(threshold=0)
        case = self.ids[0]
        image, mask = load_case(self.data, case)
        (self.work / "image").mkdir()
        (self.work / "mask").mkdir()
        path = self.work / "image" / f"{case}.npy"
        np.save(path, image)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            case_ids(self.work)
        bad_mask = mask.copy()
        bad_mask[0, 0, 0] = [0, 1, 0]
        np.save(self.work / "mask" / f"{case}.npy", bad_mask)
        with self.assertRaisesRegex(ValueError, "aligned binary"):
            load_case(self.work, case)
        np.save(path, np.full_like(image, np.nan))
        with self.assertRaisesRegex(ValueError, "intensities"):
            load_case(self.work, case, labeled=False)

    def test_training_patch_padding_and_repeatability(self):
        cases = TrainDataset(self.data, self.ids, 42, [15, 9, 14], augment=True)
        image, target = cases[0]
        self.assertEqual(image.shape, (4, 15, 9, 14))
        self.assertEqual(target.shape, (3, 15, 9, 14))
        self.assertTrue(torch.all(image[:, 0] == -9))
        self.assertTrue(torch.all(target[:, 0] == 0))
        self.assertTrue(torch.equal(cases[0][0], image))

    def test_resume_reproduces_continuous_run_and_rejects_drift(self):
        baseline = self.work / "baseline"
        resumed = self.work / "resumed"
        expected = main.train(self.data, baseline, self.split, self.cfg, 2, device="cpu")
        main.train(self.data, resumed, self.split, self.cfg, 1, device="cpu")
        with patch(
            "sys.argv",
            [
                "main.py",
                "--data-dir",
                str(self.data),
                "--output",
                str(resumed),
                "--device",
                "cpu",
                "--resume",
                "--epochs",
                "2",
            ],
        ):
            main.main()
        result = torch.load(resumed / "last.pt", map_location="cpu", weights_only=True)
        self.assertEqual(result["history"], expected)
        original = torch.load(baseline / "last.pt", map_location="cpu", weights_only=True)
        for key, weight in result["model"].items():
            torch.testing.assert_close(original["model"][key], weight, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "changed"):
            main.train(self.data, resumed, self.split, main.Config(), 3, "cpu", resume=True)
        with self.assertRaises(FileExistsError):
            main.train(self.data, resumed, self.split, self.cfg, 3, "cpu")

    def test_best_checkpoint_labeled_and_unlabeled_inference(self):
        run = self.work / "train"
        history = main.train(self.data, run, self.split, self.cfg, 2, "cpu")
        output = self.work / "evaluation"
        report = run_evaluation(
            self.data, run / "best.pt", output, device="cpu", subset="test", save_probabilities=True
        )
        self.assertEqual(report["cases"], self.split["test"])
        self.assertEqual(report["epoch"], max(history, key=lambda r: r["val_mean_dice"])["epoch"])
        case = report["cases"][0]
        self.assertEqual(json.loads((output / "summary.json").read_text()), report)
        with (output / "cases.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["case_id"] for r in rows], [case])
        labels = np.load(output / "labels" / f"{case}.npy")
        self.assertEqual(np.load(output / "probabilities" / f"{case}.npy").shape, (12, 12, 12, 3))
        nii = nib.load(output / "nifti" / f"{case}.nii.gz")
        np.testing.assert_array_equal(nii.get_fdata().T, labels)
        _, truth = load_case(self.data, case)
        self.assertEqual(
            report["metrics"]["mean_dice"]["mean"],
            score_regions(labels_to_regions(labels), truth)["mean_dice"],
        )
        unlabeled = self.work / "unlabeled"
        preprocess(self.root / "toy" / "raw" / case, unlabeled, shape=None, unlabeled=True)
        pred = self.work / "predict"
        info = run_evaluation(
            unlabeled, run / "best.pt", pred, device="cpu", subset="all", predict_only=True
        )
        self.assertNotIn("metrics", info)
        np.testing.assert_array_equal(np.load(pred / "labels" / f"{case}.npy"), labels)

    def test_suite_metrics_only_and_resume(self):
        suite = self.work / "experiment"
        args = [
            "experiments.py",
            "--data-dir",
            str(self.data),
            "--output",
            str(suite),
            "--device",
            "cpu",
            "--arms",
            "single",
            "legacy_original",
            "--seeds",
            "5",
            "--epochs",
            "1",
            "--base-channels",
            "1",
            "--metrics-only",
        ]
        with patch("sys.argv", args):
            experiments.main()
        original = (suite / "results.csv").read_bytes()
        self.assertEqual(len(original.splitlines()), 3)
        self.assertFalse((suite / "single/seed-5/test/labels").exists())
        with patch("sys.argv", args + ["--resume"]), patch("experiments.train") as train:
            experiments.main()
            train.assert_not_called()
        self.assertEqual(original, (suite / "results.csv").read_bytes())

    def test_bare_legacy_state_dict(self):
        path = self.work / "legacy.npz"
        torch.save(seg_net().state_dict(), path)
        model, cfg, split, epoch = main.load_model(path, "cpu")
        self.assertEqual(model.variant, "legacy")
        self.assertEqual(cfg.base_channels, 8)
        self.assertIsNone(split)
        self.assertIsNone(epoch)


if __name__ == "__main__":
    unittest.main()
