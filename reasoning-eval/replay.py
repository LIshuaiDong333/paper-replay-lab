"""Replay the ICLR 2025 DynaMath outcome matrices using Python's standard library."""

import argparse
import base64
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
VARIANTS = [f"Variant {i}" for i in range(1, 11)]
METRICS = ("average", "all_ten", "robustness")


def verified(data, entry):
    if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"Source integrity check failed for {entry['filename']}")
    return data


def source_bytes(manifest, entry, cache, offline):
    path = cache / entry["filename"]
    if path.exists():
        return verified(path.read_bytes(), entry)
    if offline:
        raise FileNotFoundError(f"No cached source at {path}. Run once without --offline.")
    relative = quote(manifest["directory"] + "/" + entry["filename"])
    repo, ref = manifest["repository"], manifest["commit"]
    url = f"https://api.github.com/repos/{repo}/contents/{relative}?ref={ref}"
    try:
        with urlopen(Request(url, headers={"User-Agent": "dynamath-replay"}), timeout=15) as response:
            data = base64.b64decode(json.load(response)["content"])
    except (URLError, TimeoutError):
        # The pinned public mirror also works after GitHub's anonymous API quota is exhausted.
        url = f"https://cdn.jsdelivr.net/gh/{repo}@{ref}/{relative}"
        with urlopen(url, timeout=30) as response:
            data = response.read()
    verified(data, entry)
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def read_flags(data, expected_seeds=501):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    required = {"Question ID", "# of correct per question", *VARIANTS}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("Incomplete CSV header")
    outcomes = {}
    for row in reader:
        seed = row["Question ID"]
        if not re.fullmatch(r"Q[1-9][0-9]*", seed or ""):
            continue  # The spreadsheets append empty rows and summary formulas.
        if seed in outcomes:
            raise ValueError(f"Repeated seed: {seed}")
        flags = [row[key] for key in VARIANTS]
        if any(flag not in {"fail", "correct"} for flag in flags):
            raise ValueError(f"Unexpected verdict for {seed}")
        outcomes[seed] = tuple(flag == "correct" for flag in flags)
        if sum(outcomes[seed]) != int(row["# of correct per question"]):
            raise ValueError(f"Inconsistent upstream row total for {seed}")
    if set(outcomes) != {f"Q{i}" for i in range(1, expected_seeds + 1)}:
        raise ValueError(f"Expected one row for each of {expected_seeds} seeds")
    return outcomes


def read_counts(data, expected_seeds=501):
    return [sum(row) for row in read_flags(data, expected_seeds).values()]


def summarize(counts):
    if not counts:
        raise ValueError("Cannot score an empty matrix")
    n = len(counts)
    histogram = Counter(counts)
    # Exact average over k-variant subsets; comb(h, k) is zero for h < k.
    curve = [
        round(100 * sum(freq * math.comb(h, k) for h, freq in histogram.items())
              / (n * math.comb(10, k)), 6)
        for k in range(1, 11)
    ]
    correct = sum(counts)
    pct = {"average": curve[0], "all_ten": curve[-1],
           "robustness": round(1000 * histogram[10] / correct, 6) if correct else None}
    return {"seeds": n, "verdicts": n * 10, "correct": correct, "perfect_seeds": histogram[10],
            "recomputed_pct": pct, "all_k_pct": curve}


def replay(manifest, cache, offline=False):
    models = []
    matches = Counter()
    for entry in manifest["files"]:
        result = summarize(read_counts(source_bytes(manifest, entry, cache, offline)))
        paper = entry["paper_pct"]
        displayed = {key: round(result["recomputed_pct"][key], 1) for key in METRICS}
        diff = {key: round(displayed[key] - paper[key], 1) for key in METRICS}
        matches.update(key for key in METRICS if diff[key] == 0)
        models.append({"model": entry["model"], **result, "paper_pct": paper, "display_delta_pp": diff})
    return {"commit": manifest["commit"], "models": models, "n_models": len(models),
            "n_verdicts": sum(m["verdicts"] for m in models),
            "matching_printed_cells": dict(matches)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=HERE / ".inputs")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path, help="write JSON instead of printing it")
    args = parser.parse_args()
    manifest = json.loads((HERE / "sources.json").read_text(encoding="utf8"))
    report = json.dumps(replay(manifest, args.cache, args.offline), indent=2) + "\n"
    if args.output:
        with args.output.open("w", encoding="utf8", newline="\n") as out:
            out.write(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
