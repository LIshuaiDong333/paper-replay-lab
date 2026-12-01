import csv
import hashlib
import io
import itertools
import tempfile
import unittest
from pathlib import Path

from replay import VARIANTS, read_counts, source_bytes, summarize


def fixture(rows):
    file = io.StringIO()
    writer = csv.writer(file)
    writer.writerow(["Question ID", *VARIANTS, "# of correct per question"])
    writer.writerows(rows)
    return file.getvalue().encode()


class ReplayTests(unittest.TestCase):
    def test_row_validation_and_spreadsheet_footer(self):
        row = ["Q1", *(["correct"] * 9), "fail", "9"]
        footer = ["Accuracy", *(["90"] * 10), "90"]
        self.assertEqual(read_counts(fixture([row, footer]), 1), [9])
        for invalid in ([row, row], [row[:-1] + ["8"]], [row[:1] + ["maybe"] + row[2:]], []):
            with self.subTest(rows=invalid), self.assertRaises(ValueError):
                read_counts(fixture(invalid), 1)

    def test_curve_matches_exhaustive_subsets(self):
        hits = [set(range(4)), set(range(2, 10)), set(range(10))]
        report = summarize([len(x) for x in hits])
        for k, actual in enumerate(report["all_k_pct"], 1):
            subsets = list(itertools.combinations(range(10), k))
            successes = sum(set(s).issubset(h) for h in hits for s in subsets)
            self.assertAlmostEqual(actual, 100 * successes / (len(hits) * len(subsets)), places=5)
        self.assertEqual(report["perfect_seeds"], 1)
        self.assertEqual(report["correct"], 22)
        self.assertAlmostEqual(report["recomputed_pct"]["robustness"], 1000 / 22, places=5)

    def test_all_wrong_and_all_correct(self):
        self.assertIsNone(summarize([0])["recomputed_pct"]["robustness"])
        self.assertEqual(summarize([10, 10])["all_k_pct"], [100] * 10)

    def test_offline_missing_and_corrupt_inputs(self):
        data = b"original"
        item = {"filename": "sample.csv", "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest()}
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                source_bytes({}, item, cache, True)
            (cache / item["filename"]).write_bytes(data)
            self.assertEqual(source_bytes({}, item, cache, True), data)
            (cache / item["filename"]).write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                source_bytes({}, item, cache, True)


if __name__ == "__main__":
    unittest.main()
