import unittest

from replay import accumulate, checked, counts, hit, select


def view(x, y, score):
    return {"point": [x, y], "coverage": score}


class ReplayTests(unittest.TestCase):
    def test_boundary_in_both_dimensions(self):
        candidates = [view(0, 0, 1), view(14, 14, 2), view(100, 0, 99)]
        self.assertEqual(select(candidates), [14, 14])
        self.assertTrue(hit([14, 14], [1, 1, 14, 14]))
        self.assertFalse(hit([0, 14], [1, 1, 14, 14]))
        self.assertFalse(hit(None, [0, 0, 100, 100]))

    def test_chain_does_not_merge_endpoints(self):
        candidates = [view(0, 0, 3), view(12, 0, 4), view(24, 0, 99)]
        self.assertEqual(select(candidates), [12, 0])

    def test_group_and_member_ties_keep_first(self):
        self.assertEqual(select([view(0, 0, 42), view(300, 10, 42)]), [0, 0])
        self.assertEqual(select([view(1, 1, 50), view(2, 1, 50)]), [1, 1])

    def test_tie_by_average_coverage_and_choose_actual_member(self):
        self.assertEqual(select([view(0, 0, "unknown"), view(2, 0, 20),
                                 view(30, 0, 12), view(32, 0, 13)]), [32, 0])
        self.assertIsNone(select([]))

    def test_paired_gain_identity(self):
        stats = counts()
        for a, b in [(False, True), (True, False), (True, True), (False, True)]:
            accumulate(stats, a, b)
        self.assertEqual(stats["mvp_hits"] - stats["full_image_hits"], stats["rescued"] - stats["lost"])
        self.assertEqual(stats["total"], 4)

    def test_modified_input_rejected(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            checked(b'{}')


if __name__ == "__main__":
    unittest.main()
