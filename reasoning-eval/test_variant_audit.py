import unittest
from collections import Counter
from variant_audit import budget_curve, first_failure, peer_orders


class VariantAuditTests(unittest.TestCase):
    def test_charge_full_cap_for_unresolved_questions(self):
        curve = budget_curve(Counter({1: 2, 3: 1, None: 1}))
        self.assertEqual(curve[0], {"detected": 2, "probes": 4})
        self.assertEqual(curve[2], {"detected": 3, "probes": 8})
        self.assertEqual(curve[-1], {"detected": 3, "probes": 15})

    def test_target_labels_and_cold_holdout_do_not_leak(self):
        ok = [True] * 10
        def miss(i):
            flags = ok.copy()
            flags[i] = False
            return flags
        target = {"Q1": miss(9), "Q2": ok, "Q6": ok}
        peer = {"Q1": miss(6), "Q2": miss(3), "Q6": miss(6)}
        def q1(t, p):
            return next(orders for q, _, orders in peer_orders({"t": t, "p": p}, "t") if q == "Q1")
        orders = q1(target, peer)
        self.assertEqual(orders, q1({q: ok for q in target}, peer))
        self.assertEqual(orders["cold"][0], 3)
        self.assertEqual(orders["peer"][0], 6)
        swapped = q1(target, dict(peer, Q1=miss(1), Q6=miss(1)))
        self.assertEqual(orders["cold"], swapped["cold"])
        self.assertEqual(swapped["peer"][0], 1)
        self.assertEqual(first_failure(miss(6), orders["peer"]), 1)
        self.assertIsNone(first_failure(ok, orders["peer"]))


if __name__ == "__main__":
    unittest.main()
