"""Recompute MVP coordinate selection from the authors' released per-view predictions."""
import argparse
import base64
import hashlib
import json
import sys
from tempfile import NamedTemporaryFile
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


REV = "988ff3c61b9f7632d780ae27c83260de75b3c95f"
UPSTREAM = "ZJUSCL/MVP"
ARTIFACT = "results/mvp_qwen3vl8b.json"
SHA256 = "f1a25c2b4a120cee4d5aeaffb0923fd55503149700a4b1de1ab0276f5b59b185"
BLOB_ID = "ea16871bef769c8eef2b915e588db0c4c290e05a"


def checked(data):
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Input does not match the pinned SHA-256.")
    return json.loads(data)


def load(source, cache=None):
    if source:
        return checked(source.read_bytes())
    target = cache / (SHA256 + ".json") if cache is not None else None
    if target is not None and target.exists():
        return checked(target.read_bytes())
    raw = f"https://raw.githubusercontent.com/{UPSTREAM}/{REV}/{ARTIFACT}"
    blob = f"https://api.github.com/repos/{UPSTREAM}/git/blobs/{BLOB_ID}"
    mirror = f"https://cdn.jsdelivr.net/gh/{UPSTREAM}@{REV}/{ARTIFACT}"
    for url in (blob, mirror, raw):
        request = Request(url, headers={"User-Agent": "paper-replay-lab"})
        try:
            with urlopen(request, timeout=15) as response:
                data = response.read()
        except (URLError, TimeoutError, ConnectionError):
            if url == raw:
                raise
            continue
        if url == blob:
            data = base64.b64decode(json.loads(data)["content"])
        parsed = checked(data)
        if target is not None:
            cache.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=cache, delete=False) as temp:
                temp.write(data)
            Path(temp.name).replace(target)
        return parsed


def select(views, threshold=14):
    """Ordered clique grouping, then the best-covered member of the best group."""
    groups = []
    for view in views:
        x, y = view["point"]
        for group in groups:
            if all(max(abs(x - v["point"][0]), abs(y - v["point"][1])) <= threshold for v in group):
                group.append(view)
                break
        else:
            groups.append([view])
    if not groups:
        return None

    def coverage(view):
        value = view.get("coverage", 0)
        return 0 if isinstance(value, str) else value

    def weight(group):
        return len(group) + sum(map(coverage, group)) / (1000 * len(group))

    best = max(groups, key=weight)
    return max(best, key=coverage)["point"]


def hit(point, bbox):
    if point is None:
        return False
    x, y = point
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def counts():
    return dict(total=0, full_image_hits=0, mvp_hits=0, rescued=0, lost=0)


def accumulate(bucket, before, after):
    bucket["total"] += 1
    bucket["full_image_hits"] += int(before)
    bucket["mvp_hits"] += int(after)
    bucket["rescued"] += int(after and not before)
    bucket["lost"] += int(before and not after)


def evaluate(artifact):
    rows = artifact["details"]
    overall, by_group, by_ui_type = counts(), {}, {}
    unique, seen = counts(), set()
    thresholds = {t: 0 for t in (0, 5, 10, 14, 25, 40)}
    point_disagreements = label_disagreements = empty = missing_full = 0
    for row in rows:
        views = row["_debug"]["predictions"]
        full = [v["point"] for v in views if v["stage"] == "full_image"]
        if len(full) > 1:
            raise ValueError("Expected at most one full-image prediction per row.")
        before = hit(full[0] if full else None, row["bbox"])
        missing_full += not full
        empty += not views
        selected = select(views)
        after = hit(selected, row["bbox"])
        point_disagreements += selected != row["point"]
        label_disagreements += after != (row["correctness"] == "correct")
        for bucket in (overall, by_group.setdefault(row["group"], counts()),
                       by_ui_type.setdefault(row["ui_type"], counts())):
            accumulate(bucket, before, after)
        key = (row["img_path"], row["prompt_to_evaluate"], tuple(row["bbox"]))
        if key not in seen:
            accumulate(unique, before, after)
            seen.add(key)
        for t in thresholds:
            thresholds[t] += hit(select(views, t), row["bbox"])

    return {
        "upstream_commit": REV,
        "input_sha256": SHA256,
        "overall": overall,
        "by_group": by_group,
        "by_ui_type": by_ui_type,
        "first_occurrence_per_image_instruction_box": unique,
        "sensitivity_threshold_px_vs_hits": thresholds,
        "checks": {
            "different_final_points": point_disagreements,
            "different_hit_labels": label_disagreements,
            "no_prediction_in_any_view": empty,
            "no_full_image_prediction": missing_full,
            "released_correct": artifact["metrics"]["overall"]["num_correct_action"],
            "released_total": artifact["metrics"]["overall"]["num_total"],
        },
        "paper_table_percent": {"Qwen3-VL-8B-Instruct": 55.0, "with_MVP": 65.3},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Optional local copy of the pinned upstream file")
    parser.add_argument("--cache", type=Path, help="Cache the verified upstream input for offline reuse")
    parser.add_argument("--out", type=Path, help="Write aggregate JSON (default: stdout)")
    args = parser.parse_args()
    report = evaluate(load(args.input, args.cache))
    checks = report["checks"]
    if (checks["different_final_points"] or checks["different_hit_labels"]
            or report["overall"]["mvp_hits"] != checks["released_correct"]
            or report["overall"]["total"] != checks["released_total"]):
        raise ValueError(f"Independent replay disagrees with the pinned release: {checks}")
    text = json.dumps(report, indent=2, ensure_ascii=True) + "\n"
    if args.out:
        args.out.write_bytes(text.encode("utf-8"))
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
