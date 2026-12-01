import json
from pathlib import Path
import unittest
import torch

from mechanism import forward, frequencies, rotate
from retrieval import batch
from upstream import real_rotary


def parameters(width, heads, kv_heads):
    branch_width = width // (2 * heads)
    kv_width = 2 * kv_heads * branch_width
    return {
        "q_proj.weight": torch.randn(width, width) / width**0.5,
        "k_proj.weight": torch.randn(kv_width, width) / width**0.5,
        "v_proj.weight": torch.randn(kv_width, width) / width**0.5,
        "out_proj.weight": torch.randn(width, width) / width**0.5,
        "subln.weight": torch.ones(2 * branch_width),
        **{f"lambda_{key}": 0.1 * torch.randn(branch_width) for key in ("q1", "k1", "q2", "k2")},
    }


class MechanismTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        torch.set_num_threads(1)

    def test_rotary_real_and_complex_agree_and_preserve_length(self):
        x = torch.randn(2, 7, 4, 8)
        phase = frequencies(7, 8)
        reference = real_rotary(x, phase.cos(), phase.sin(), interleaved=True)
        candidate = torch.stack([rotate(x[:, :, i], phase) for i in range(4)], dim=2)
        torch.testing.assert_close(reference, candidate)
        torch.testing.assert_close(x.norm(dim=-1), candidate.norm(dim=-1))

    def test_future_tokens_do_not_change_causal_prefix(self):
        x = torch.randn(2, 9, 32)
        weights = parameters(32, 4, 2)
        output = forward(x, weights, 4, 2, 4)
        x[:, 5:] *= -17
        torch.testing.assert_close(output[:, :5], forward(x, weights, 4, 2, 4)[:, :5])

    def test_shift_identity_on_arbitrary_attention_rows(self):
        a, b = torch.randn(2, 3, 11).softmax(-1).unbind()
        values = torch.randn(3, 11)
        for gate in (0, 0.7, 1, 1.4):
            w = a - gate*b
            shift = (w*(values+4)).sum(-1) - (w*values).sum(-1)
            torch.testing.assert_close(shift, torch.full_like(shift, 4*(1-gate)))

    def test_task_has_one_slot_of_each_role_and_shift_invariant_target(self):
        roles, values, target = batch(torch.Generator().manual_seed(5), 32, 16)
        self.assertTrue(torch.all((roles==0).sum(-1)==1))
        self.assertTrue(torch.all((roles==1).sum(-1)==1))
        shifted = ((roles==0)*(values+4)).sum(-1) - ((roles==1)*(values+4)).sum(-1)
        torch.testing.assert_close(shifted, target)

    def test_published_parity_summary_aggregates_all_rows(self):
        report = json.loads(Path(__file__).with_name("results.json").read_text())
        parity = report["parity"]
        self.assertEqual(parity["cases"], len(parity["rows"]))
        for key in ("output", "input_grad", "parameter_grad"):
            self.assertEqual(parity["max_"+key+"_abs"], max(r[key+"_max_abs"] for r in parity["rows"]))


if __name__ == "__main__":
    unittest.main()
