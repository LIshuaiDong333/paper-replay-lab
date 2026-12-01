"""Run the released 200k tokenizers on six pinned English documents."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
import zipfile

from tokenizers import Tokenizer, decoders

HERE = Path(__file__).parent
BOOKS = ("austen-emma", "carroll-alice", "melville-moby_dick")
TUTORIALS = ("controlflow", "datastructures", "errors")
EXAMPLES = (
    "At the end of the day, the rest of the team went home.",
    "for index in range(10): return value[index]",
)


def acquire(name, manifest, cache):
    spec = manifest[name]
    target = cache / name
    if target.exists() and sha256(target.read_bytes()).hexdigest() == spec["sha256"]:
        return target
    errors = []
    owner, repo, revision, relative = spec["url"].removeprefix("https://raw.githubusercontent.com/").split("/", 3)
    mirror = f"https://cdn.jsdelivr.net/gh/{owner}/{repo}@{revision}/{relative}"
    for url in (spec["blob"], mirror, spec["url"]):
        try:
            request = Request(url, headers={"Accept": "application/vnd.github.raw+json",
                                                  "User-Agent": "paper-replay-lab"})
            with urlopen(request, timeout=45) as response:
                data = response.read()
            if sha256(data).hexdigest() != spec["sha256"]:
                raise ValueError("download digest mismatch")
            with NamedTemporaryFile(dir=cache, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(target)
            return target
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
    raise RuntimeError(f"Cannot fetch verified asset {name}: {errors}")


def paragraphs(text):
    pending = []
    for line in text.splitlines(keepends=True):
        pending.append(line)
        if not line.strip():
            yield "".join(pending)
            pending = []
    if pending:
        yield "".join(pending)


def documents(paths):
    with zipfile.ZipFile(paths["gutenberg"]) as archive:
        for book in BOOKS:
            yield "fiction", book, archive.read("gutenberg/" + book + ".txt").decode("utf-8")
    for doc in TUTORIALS:
        yield "tutorial", doc, paths[doc].read_bytes().decode("utf-8")


def encode_document(tokenizer, text):
    counts = Counter()
    for part in paragraphs(text):
        ids = tokenizer.encode(part, add_special_tokens=False).ids
        if tokenizer.decode(ids, skip_special_tokens=False) != part:
            raise ValueError("Tokenizer did not preserve input text")
        counts.update(ids)
    if counts and max(counts) >= 200000:
        raise ValueError("An added special token affected the corpus comparison")
    across = sum(n for token, n in counts.items()
                 if re.search(r"[a-z] [a-z]", tokenizer.decode([token], skip_special_tokens=False), re.I | re.ASCII))
    return {"tokens": counts.total(), "cross_word_tokens": across}


def run(cache):
    cache.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((HERE / "assets.json").read_text())
    paths = {key: acquire(key, manifest, cache) for key in manifest}
    tokenizers = {n: Tokenizer.from_file(str(paths[n])) for n in ("bpe", "superbpe")}
    for t in tokenizers.values():
        if t.get_vocab_size(with_added_tokens=False) != 200000:
            raise ValueError("Vocabularies must have exactly 200k base entries")
        t.no_padding()
        t.no_truncation()
        # The released baseline JSON omits its byte-level decoder. Encoding uses the original model.
        t.decoder = decoders.ByteLevel()
    rows = []
    for group, name, text in documents(paths):
        row = {"group": group, "document": name, "bytes": len(text.encode("utf-8"))}
        row.update({k: encode_document(t, text) for k, t in tokenizers.items()})
        rows.append(row)
    examples = []
    for text in EXAMPLES:
        row = {"text": text}
        for key, tokenizer in tokenizers.items():
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            row[key] = [tokenizer.decode([i], skip_special_tokens=False) for i in ids]
        examples.append(row)
    return {"tokenizers_version": version("tokenizers"), "base_vocabulary": 200000,
            "transition": 80000, "documents": rows, "examples": examples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/paper-replay-lab/superbpe")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args.cache), indent=2, ensure_ascii=False) + "\n"
    if args.out:
        with args.out.open("w", encoding="utf-8", newline="\n") as writer:
            writer.write(report)
    else:
        print(report, end="")
