"""Numerical parity for complete attention outputs, input and all parameter gradients."""
import torch
from mechanism import forward, frequencies
from upstream import official_class


def run_parity(directory):
    implementation = official_class(directory)
    cases = [(1, 1, 32, 2, 2, 0, "causal"),
             (2, 7, 64, 4, 4, 3, "causal"),
             (2, 11, 96, 4, 2, 7, "window"),
             (1, 16, 128, 8, 1, 11, "causal"),
             (3, 9, 64, 4, 2, 0, "open")]
    rows = []
    for seed in (17, 41, 89):
        for batch, length, width, heads, kv, depth, mode in cases:
            torch.manual_seed(seed)
            layer = implementation(width, depth, heads, kv)
            with torch.no_grad():
                layer.subln.weight.uniform_(0.6, 1.3)
            original = torch.randn(batch, length, width, requires_grad=True)
            duplicate = original.detach().clone().requires_grad_()
            weights = {k: value.detach().clone().requires_grad_() for k, value in layer.named_parameters()}
            phase = frequencies(length, width // (heads * 2))
            mask = None
            if mode == "open":
                mask = torch.zeros(length, length)
            elif mode == "window":
                distance = torch.arange(length)[:, None] - torch.arange(length)[None, :]
                mask = torch.zeros(length, length).masked_fill((distance < 0) | (distance >= 3), -torch.inf)
            official = layer(original, (phase.cos(), phase.sin()), mask)
            candidate = forward(duplicate, weights, heads, kv, depth, mask)
            cotangent = torch.randn_like(official)
            first = torch.autograd.grad(official, (original, *layer.parameters()), grad_outputs=cotangent)
            second = torch.autograd.grad(candidate, (duplicate, *weights.values()), grad_outputs=cotangent)
            def check(a, b):
                torch.testing.assert_close(a, b, atol=4e-5, rtol=3e-5)
                return (a-b).detach().abs().max().item()
            rows.append({"seed": seed, "shape": [batch, length, width], "heads": heads, "kv_heads": kv,
                         "depth": depth, "mask": mode, "output_max_abs": check(official, candidate),
                         "input_grad_max_abs": check(first[0], second[0]),
                         "parameter_grad_max_abs": max(check(a, b) for a, b in zip(first[1:], second[1:]))})
    return rows
