"""Replay operator parity and a signed-retrieval diagnostic on the CPU."""
import argparse
import json
from pathlib import Path
import platform
import torch
from parity import run_parity
from retrieval import run_retrieval
from upstream import COMMIT, HASHES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parent / ".work")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = run_parity(args.cache)
    report = {
        "paper": "Differential Transformer", "venue": "ICLR 2025",
        "upstream_commit": COMMIT, "upstream_sha256": HASHES,
        "runtime": {"device":"cpu","dtype":"float32","torch":str(torch.__version__),"python":platform.python_version()},
        "parity": {"cases": len(rows), "max_output_abs": max(r["output_max_abs"] for r in rows),
                   "max_input_grad_abs": max(r["input_grad_max_abs"] for r in rows),
                   "max_parameter_grad_abs": max(r["parameter_grad_max_abs"] for r in rows),
                   "rows":rows},
        "retrieval":run_retrieval()
    }
    args.output.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    print("CPU parity cases:", len(rows))
    for row in report["retrieval"]["mean_by_condition"]:
        print(row["operator"], "offset", row["offset"], "MSE", format(row["mse"],".6f"))


if __name__ == "__main__":
    main()
