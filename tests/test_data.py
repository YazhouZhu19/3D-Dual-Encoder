"""BraTS preprocessing, segmentation geometry and old stack migration."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import nibabel as nib
import numpy as np

import data
from create_finalData import pack, unpack


class Transforms(unittest.TestCase):
    def test_normalization(self):
        image = np.array([0, 1, 2, 3, 99], dtype=np.int16)
        normalized = data.normalize(image, bottom=75, down=0)
        self.assertEqual(normalized.dtype, np.float32)
        self.assertEqual(normalized[0], -9)
        self.assertEqual(normalized[-1], normalized[-2])
        self.assertAlmostEqual(normalized[1:].mean(), 0, places=6)
        self.assertAlmostEqual(normalized[1:].std(), 1, places=6)
        np.testing.assert_array_equal(data.normalize([0, 0]), [-9, -9])
        np.testing.assert_array_equal(data.normalize([0, 2, 2]), [-9, 0, 0])
        with self.assertRaises(ValueError):
            data.normalize([0, np.nan])

    def test_nested_masks_and_priority(self):
        labels = np.array([[[0, 1, 2, 4]]])
        regions = data.labels_to_regions(labels)
        self.assertEqual(regions.dtype, np.uint8)
        np.testing.assert_array_equal(regions[0, 0], [[0, 0, 0], [1, 1, 0], [1, 0, 0], [1, 1, 1]])
        np.testing.assert_array_equal(data.regions_to_labels(regions), labels)
        regions[..., 3, :2] = 0
        np.testing.assert_array_equal(data.regions_to_labels(regions), labels)
        with self.assertRaises(ValueError):
            data.labels_to_regions(np.array([[[3]]]))
        with self.assertRaises(ValueError):
            data.regions_to_labels(regions * 0.5)

    @unittest.skipUnless(find_spec("SimpleITK"), "optional SimpleITK is missing")
    def test_n4(self):
        volume = np.ones((8, 8, 8), dtype=np.float32)
        volume[::2] = 0.8
        corrected = data._correct_n4(volume, (2.0, 1.0, 1.0))
        self.assertEqual(volume.shape, corrected.shape)
        self.assertTrue(np.isfinite(corrected).all())


class NiftiCases(unittest.TestCase):
    affine = np.array([[0, -2, 0, 3], [1.5, 0, 0, 1], [0, 0, 3.5, -2], [0, 0, 0, 1]])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "raw"
        self.out = self.root / "prepared"
        self.folder = self.raw / "HGG" / "A"
        self.folder.mkdir(parents=True)
        self.labels = np.zeros((9, 7, 5), dtype=np.uint8)
        self.labels[4, 2:5, 1] = [1, 2, 4]
        self.volumes = []
        for i, name in enumerate(("flair", "t1", "t1ce", "t2")):
            volume = np.arange(self.labels.size, dtype=np.float32).reshape(self.labels.shape)
            volume[3, 3, i] = 0
            self.volumes.append(volume)
            self.write(name, volume)

    def write(self, name, volume, affine=None):
        image = nib.Nifti1Image(volume, self.affine if affine is None else affine)
        image.header.set_xyzt_units("mm")
        ext = ".nii" if name == "flair" else ".nii.gz"
        nib.save(image, self.folder / f"A_{name}{ext}")

    def test_center_pad_crop_and_restore(self):
        self.write("seg", self.labels)
        data.preprocess(self.raw, self.out, shape=(10, 5, 7))
        image = np.load(self.out / "image/A.npy")
        mask = np.load(self.out / "mask/A.npy")
        self.assertEqual(image.shape, (10, 5, 7, 4))
        self.assertEqual(image.dtype, np.float32)
        self.assertEqual(mask.shape, (10, 5, 7, 3))
        self.assertEqual(mask.dtype, np.uint8)
        window = data.valid_window(self.out, "A", image.shape[:3])
        self.assertEqual(window, (slice(3, 8), slice(0, 5), slice(0, 7)))
        np.testing.assert_array_equal(image[:3], -9)
        np.testing.assert_array_equal(image[-2:], -9)
        for i, volume in enumerate(self.volumes):
            np.testing.assert_allclose(image[window][..., i], data.normalize(volume.T)[:, 1:6, 1:8])
        self.assertEqual(data.spacing_zyx(self.out, "A"), (3.5, 2.0, 1.5))
        labels = data.regions_to_labels(mask)
        labels[:3] = 4  # Padding must not leak into native-space segmentation.
        path = self.root / "predictions/A.nii.gz"
        data.save_nifti(labels, self.out, "A", path)
        pred = nib.load(path)
        np.testing.assert_array_equal(pred.affine, self.affine)
        np.testing.assert_array_equal(pred.get_fdata(), self.labels)
        self.assertEqual(pred.header.get_xyzt_units()[0], "mm")
        self.assertEqual(pred.get_data_dtype(), np.uint8)
        with self.assertRaises(ValueError):
            data.save_nifti(labels[1:], self.out, "A", path)
        with self.assertRaises(ValueError):
            data.valid_window(self.out, "A", (9, 5, 7))

    def test_lost_tumor_voxels_reported(self):
        self.labels[0, 0, 0] = 4
        self.write("seg", self.labels)
        with self.assertWarnsRegex(UserWarning, "excludes 1 tumor"):
            data.preprocess(self.raw, self.out, shape=(5, 5, 7))
        meta = json.loads((self.out / "meta/A.json").read_text())
        self.assertEqual(meta["cropped_tumor_voxels"], 1)
        stack = self.root / "stack"
        pack(self.out, stack)
        dest = self.root / "back"
        unpack(stack / "finalImage.npy", dest, masks=stack / "finalMask.npy", ids=stack / "ids.txt")
        mask = np.load(dest / "mask/A.npy")
        prediction, target = data.scoring_grid(data.regions_to_labels(mask), mask, dest, "A")
        np.testing.assert_array_equal(target, data.labels_to_regions(self.labels.T))
        self.assertEqual(target[..., 0].sum(), 4)
        self.assertEqual(prediction[..., 0].sum(), 3)

    def test_unlabeled_and_original_shape(self):
        with self.assertRaisesRegex(ValueError, "A_seg"):
            data.preprocess(self.raw, self.out, shape=None)
        data.preprocess(self.raw, self.out, shape=None, unlabeled=True)
        self.assertFalse((self.out / "mask").exists())
        self.assertEqual(np.load(self.out / "image/A.npy").shape, (5, 7, 9, 4))
        with self.assertRaises(FileExistsError):
            data.preprocess(self.raw, self.out, shape=None, unlabeled=True)
        self.assertEqual(data.valid_window(self.out, "B", (5, 7, 9)), (slice(None),) * 3)
        self.assertEqual(data.spacing_zyx(self.out, "B"), (1, 1, 1))
        with self.assertRaises(FileNotFoundError):
            data.save_nifti(self.labels, self.out, "B", self.root / "B.nii.gz")

    def test_reject_misaligned_segmentation(self):
        self.write("seg", self.labels, np.eye(4))
        with self.assertRaisesRegex(ValueError, "grid mismatch"):
            data.preprocess(self.raw, self.out, shape=None)
        self.assertFalse(self.out.exists())

    def test_geometry_survives_stack_roundtrip(self):
        self.write("seg", self.labels)
        data.preprocess(self.raw, self.out, shape=None)
        stack = self.root / "stack"
        pack(self.out, stack)
        dest = self.root / "back"
        unpack(stack / "finalImage.npy", dest, masks=stack / "finalMask.npy", ids=stack / "ids.txt")
        self.assertEqual(data.spacing_zyx(dest, "A"), (3.5, 2.0, 1.5))
        for relative in ["image/A.npy", "mask/A.npy", "meta/A.json"]:
            self.assertEqual((dest / relative).read_bytes(), (self.out / relative).read_bytes())


class LegacyStacks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "stack"
        (self.root / "image").mkdir()
        for name, value in (("B", 1), ("A", 0)):
            image = np.full((2, 3, 4, 4), value, dtype=float, order="F")
            np.save(self.root / "image" / f"{name}.npy", image)

    def test_pair_by_name(self):
        (self.root / "mask").mkdir()
        for name, value in (("A", 0), ("B", 1)):
            np.save(self.root / "mask" / f"{name}.npy", np.full((2, 3, 4, 3), value))
        pack(self.root, self.out)
        self.assertEqual((self.out / "ids.txt").read_text().splitlines(), ["A", "B"])
        for file, dtype in (("finalImage.npy", np.float32), ("finalMask.npy", np.uint8)):
            array = np.load(self.out / file)
            self.assertEqual(array.dtype, dtype)
            np.testing.assert_array_equal(array[0], 0)
            np.testing.assert_array_equal(array[1], 1)

    def test_unlabeled_and_id_validation(self):
        pack(self.root, self.out)
        self.assertFalse((self.out / "finalMask.npy").exists())
        dest = self.root / "back"
        for names in ["A\nA", "A\n../B", "A"]:
            path = self.root / "list.txt"
            path.write_text(names)
            with self.assertRaises(ValueError):
                unpack(self.out / "finalImage.npy", dest, ids=path)
        unpack(self.out / "finalImage.npy", dest)
        np.testing.assert_array_equal(np.load(dest / "image/case_0001.npy"), 1)

    def test_reject_missing_and_non_nested_masks(self):
        (self.root / "mask").mkdir()
        mask = np.zeros((2, 3, 4, 3), dtype=np.uint8)
        np.save(self.root / "mask/A.npy", mask)
        with self.assertRaisesRegex(ValueError, "IDs do not match"):
            pack(self.root, self.out)
        mask[..., 2] = 1
        np.save(self.root / "mask/B.npy", mask)
        with self.assertRaisesRegex(ValueError, "ET inside TC"):
            pack(self.root, self.out)
        self.assertFalse(self.out.exists())
