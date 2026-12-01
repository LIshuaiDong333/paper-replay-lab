"""Readable float32 reference implementation of a Diff Transformer V1 attention layer."""
import math
import torch
from torch.nn.functional import linear


def frequencies(length, width):
    index = torch.arange(0, width, 2, dtype=torch.float32)
    return torch.outer(torch.arange(length), 10000 ** (-index / width))


def rotate(x, phase):
    pairs = torch.view_as_complex(x.contiguous().reshape(*x.shape[:-1], -1, 2))
    shifts = torch.polar(torch.ones_like(phase), phase)
    return torch.view_as_real(pairs * shifts).flatten(-2)


def forward(x, w, heads, kv_heads, depth, mask=None):
    batch, length, width = x.shape
    branch_width = width // (2 * heads)
    copies = heads // kv_heads
    if width % (2 * heads) or branch_width % 2 or heads % kv_heads:
        raise ValueError("incompatible projection grouping or odd rotary width")
    phase = frequencies(length, branch_width)
    def project(key, n):
        return linear(x, w[key]).reshape(batch, length, n, -1)
    q = project("q_proj.weight", 2 * heads)
    k = project("k_proj.weight", 2 * kv_heads)
    v = project("v_proj.weight", kv_heads)
    if mask is None:
        mask = torch.full((length, length), -torch.inf).triu(1)
    base = 0.8 - 0.6 * math.exp(-0.3 * depth)
    gate = base + (w["lambda_q1"] @ w["lambda_k1"]).exp() - (w["lambda_q2"] @ w["lambda_k2"]).exp()
    outputs = []
    for head in range(heads):
        branch_values = []
        for branch in (0, 1):
            channel = 2 * head + branch
            query = rotate(q[:, :, channel], phase)
            key = rotate(k[:, :, channel // copies], phase)
            logits = torch.einsum("bid,bjd->bij", query, key) / math.sqrt(branch_width)
            probs = torch.softmax(logits + mask, dim=-1)
            branch_values.append(torch.einsum("bij,bjd->bid", probs, v[:, :, head // copies]))
        mixed = branch_values[0] - gate * branch_values[1]
        normalized = mixed / torch.sqrt(mixed.square().mean(-1, keepdim=True) + 1e-5)
        outputs.append(normalized * w["subln.weight"] * (1 - base))
    return linear(torch.cat(outputs, dim=-1), w["out_proj.weight"])
