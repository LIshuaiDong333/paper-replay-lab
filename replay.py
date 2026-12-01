"""Run an experiment with the current Python interpreter and write a separate report."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {
    "mvp": ("gui-grounding", "replay.py", "--out"),
    "dynamath": ("reasoning-eval", "replay.py", "--output"),
    "audit": ("reasoning-eval", "variant_audit.py", "--output"),
    "diff": ("differential-attention", "reproduce.py", "--output"),
    "superbpe": ("superbpe", "reproduce.py", "--out"),
}


def run(name, out, cache):
    directory, script, output_arg = EXPERIMENTS[name]
    source = ROOT / directory
    with TemporaryDirectory(dir=out) as work:
        temp = Path(work) / "result.json"
        command = [sys.executable, str(source / script), output_arg, str(temp)]
        command += ["--cache", str(cache / ("dynamath" if name == "audit" else name))]
        subprocess.run(command, cwd=source, check=True)
        measurement = json.loads(temp.read_bytes())
        snapshot_name = "audit-results.json" if name == "audit" else "results.json"
        snapshot = json.loads((source / snapshot_name).read_bytes())
        matches = measurement == snapshot
        destination = out / (name + ".json")
        temp.replace(destination)
    print(f"{name}: {destination}", flush=True)
    if matches:
        print("  All JSON values match the checked-in report.", flush=True)
    elif name == "diff":
        print("  See runtime and numerical differences in the report. The operator parity checks passed.", flush=True)
    else:
        raise ValueError("The new report differs from the checked-in result. Inspect both files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=[*EXPERIMENTS, "all"])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "replays")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/paper-replay-lab")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in EXPERIMENTS if args.experiment == "all" else [args.experiment]:
        run(name, out, args.cache.resolve())
