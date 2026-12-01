import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from reproduce import HERE, acquire, paragraphs


class ReproductionTests(unittest.TestCase):
    def test_paragraphs_preserve_all_bytes_and_blank_lines(self):
        for s in ("", "\n", "A\r\n\r\nB", "the café\n \nthird line\n", "a\n\n\nb"):
            self.assertEqual("".join(paragraphs(s)), s)

    def test_verified_cache_is_reused_offline(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "item").write_bytes(b"example")
            manifest = {"item": {"sha256": sha256(b"example").hexdigest()}}
            with patch("reproduce.urlopen", side_effect=AssertionError("unexpected network call")):
                self.assertEqual(acquire("item", manifest, directory), directory / "item")

    def test_published_counts_and_segment_examples(self):
        result = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        rows = result["documents"]
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(r["bytes"] for r in rows), 2364296)
        self.assertEqual(sum(r["bpe"]["tokens"] for r in rows), 596297)
        self.assertEqual(sum(r["superbpe"]["tokens"] for r in rows), 417530)
        for row in result["examples"]:
            self.assertEqual("".join(row["bpe"]), row["text"])
            self.assertEqual("".join(row["superbpe"]), row["text"])
