"""Original extension: order variant checks to expose fragile DynaMath questions sooner."""
import argparse
from collections import Counter
import json
from pathlib import Path

from replay import HERE, read_flags, source_bytes

N_VARIANTS = 10
FOLDS = 5
METHODS = ("published", "cold", "peer")


def fold(question):
    return (int(question[1:]) - 1) % FOLDS


def priority(variants, *signals):
    # Each signal is a failure count. Original variant index breaks exact ties.
    return sorted(variants, key=lambda v: tuple(-score[v] for score in signals) + (v,))


def first_failure(flags, order):
    return next((i for i, v in enumerate(order, 1) if not flags[v]), None)


def peer_orders(matrices, target):
    peers = [matrix for name, matrix in matrices.items() if name != target]
    if not peers:
        raise ValueError("The transfer policy needs at least one other model")
    variants = range(N_VARIANTS)
    by_question = {
        q: [sum(not matrix[q][v] for matrix in peers) for v in variants] for q in peers[0]
    }
    totals = [sum(counts[v] for counts in by_question.values()) for v in variants]
    folds = [[0] * N_VARIANTS for _ in range(FOLDS)]
    for q, counts in by_question.items():
        for v in variants:
            folds[fold(q)][v] += counts[v]
    for q, counts in by_question.items():
        cold = [totals[v] - folds[fold(q)][v] for v in variants]
        yield q, counts, {"published": list(variants), "cold": priority(variants, cold),
                          "peer": priority(variants, counts, cold)}


def budget_curve(firsts):
    # The histogram includes None for questions whose ten published verdicts all pass.
    curve = []
    for cap in range(1, N_VARIANTS + 1):
        detected = sum(n for at, n in firsts.items() if at is not None and at <= cap)
        probes = sum(n * min(at or cap, cap) for at, n in firsts.items())
        curve.append({"detected": detected, "probes": probes})
    return curve


def evaluate_model(matrices, target):
    hist = {name: Counter() for name in METHODS}
    examples = {}
    for q, votes, orders in sorted(peer_orders(matrices, target), key=lambda x: int(x[0][1:])):
        flags = matrices[target][q]
        firsts = {name: first_failure(flags, order) for name, order in orders.items()}
        for name, hit in firsts.items():
            hist[name][hit] += 1
        if firsts["peer"] != firsts["published"]:
            key = "earlier" if firsts["peer"] < firsts["published"] else "later"
            if key not in examples:
                examples[key] = {"question": q, "peer_failures": votes, "target_passed": flags,
                                 "order": [v + 1 for v in orders["peer"]], "first": firsts}
    total = len(matrices[target])
    return {"model": target, "questions": total, "fragile": total - hist["published"][None],
            "methods": {k: budget_curve(v) for k, v in hist.items()}, "examples": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=HERE / ".inputs")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    matrices = {f["model"]: read_flags(source_bytes(manifest, f, args.cache, args.offline))
                for f in manifest["files"]}
    report = {"commit": manifest["commit"], "folds": FOLDS, "peer_count": len(matrices) - 1,
              "models": [evaluate_model(matrices, m) for m in matrices]}
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_bytes(payload.encode("utf-8"))
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
