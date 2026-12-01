"""Load SHA-256-verified upstream source, with an explicit CPU RoPE adapter."""
import contextlib
import hashlib
import importlib.util
import io
from pathlib import Path
import sys
import types
import urllib.request
from unittest.mock import patch
import torch

COMMIT = "b3783e7d6c080cd682345aa80f3b2322e447da38"
HASHES = {
    "multihead_diffattn.py": "a49056a3227df0730d61c3ee547198a887539ca99e7aacb59585a3ca5ecece5d",
    "rms_norm.py": "c7857f1f0348592c9458452f802d41875f9e15f64b4d6bfb3e2e46856baea1c1",
}


def fetch(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in HASHES.items():
        path = directory / name
        if not path.exists():
            url = f"https://raw.githubusercontent.com/microsoft/unilm/{COMMIT}/Diff-Transformer/{name}"
            mirror = f"https://cdn.jsdelivr.net/gh/microsoft/unilm@{COMMIT}/Diff-Transformer/{name}"
            try:
                with urllib.request.urlopen(url, timeout=15) as response:
                    data = response.read()
            except OSError:
                with urllib.request.urlopen(mirror, timeout=25) as response:
                    data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("download digest mismatch for " + name)
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("cached digest mismatch for " + name)


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def real_rotary(x, cosine, sine, *, interleaved):
    assert interleaved
    even, odd = x[..., ::2], x[..., 1::2]
    c, s = cosine[:, None], sine[:, None]
    return torch.stack((even * c - odd * s, even * s + odd * c), dim=-1).flatten(-2)


def unused_flash(*args, **kwargs):
    raise AssertionError("the upstream naive operator unexpectedly called FlashAttention")


def official_class(directory):
    fetch(directory)
    rotary = types.ModuleType("kernel.rotary")
    rotary.apply_rotary_emb = real_rotary
    flash = types.ModuleType("flash_attn")
    flash.flash_attn_func = unused_flash
    overrides = {"kernel.rotary": rotary, "flash_attn": flash, "apex.normalization": None,
                 "rms_norm": load_source("pinned_rms", directory / "rms_norm.py")}
    with patch.dict(sys.modules, overrides), contextlib.redirect_stdout(io.StringIO()):
        return load_source("pinned_attention", directory / "multihead_diffattn.py").MultiheadDiffAttn
