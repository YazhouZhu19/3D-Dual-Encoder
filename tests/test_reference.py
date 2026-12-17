"""Keep the published synthetic experiment tables consistent with one another."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np

from dataset import validate_split
from experiments import ARMS
from metrics import summarize

REFERENCE = Path(__file__).resolve().parents[1] / "docs" / "synthetic"


def read_csv(name):
    with (REFERENCE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class ReferenceTests(unittest.TestCase):
    def test_split_and_per_case_scores(self):
        ids = [f"toy_{i:03}" for i in range(20)]
        split = validate_split(json.loads((REFERENCE / "split.json").read_text()), ids)
        self.assertEqual([len(split[k]) for k in ("train", "val", "test")], [12, 4, 4])
        runs = read_csv("results.csv")
        cases = read_csv("cases.csv")
        self.assertEqual(len(cases), len(runs) * len(split["test"]))
        for run in runs:
            with self.subTest(arm=run["arm"], seed=run["seed"]):
                selected = [
                    row for row in cases if (row["arm"], row["seed"]) == (run["arm"], run["seed"])
                ]
                self.assertCountEqual([row["case_id"] for row in selected], split["test"])
                region_means = []
                for key in ("dice_WT", "dice_TC", "dice_ET"):
                    region_means.append(np.mean([float(row[key]) for row in selected]))
                    self.assertAlmostEqual(region_means[-1], float(run[key]))
                self.assertAlmostEqual(np.mean(region_means), float(run["mean_dice"]))

    def test_seed_averages_and_experiment_names(self):
        aggregate = json.loads((REFERENCE / "aggregate.json").read_text())
        runs = read_csv("results.csv")
        self.assertEqual(len(runs), len(aggregate) * 3)
        for arm, reference in aggregate.items():
            selected = [run for run in runs if run["arm"] == arm]
            self.assertCountEqual([row["seed"] for row in selected], ["7", "19", "42"])
            for row in selected:
                self.assertEqual(ARMS[arm], (row["variant"], row["loss"]))
            metrics = summarize([{k: float(row[k]) for k in reference} for row in selected])
            for key, stats in reference.items():
                for field, expected in stats.items():
                    self.assertAlmostEqual(metrics[key][field], expected)
