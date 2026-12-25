"""Load, validate, checksum, de-duplicate and split the CTINexus reports."""
import hashlib
import json
import os
import random
import re
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=ROOT / "configs" / "config.yaml"):
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def storage_dir(cfg):
    """Folder for large files: model weights and checkpoints."""
    path = Path(os.environ.get("CTI_STORAGE") or cfg["storage_dir"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def validate_report(r):
    """Return a list of structure problems (an empty list means the record is valid)."""
    problems = []
    if not isinstance(r, dict):
        return ["record is not an object"]
    for field, kind in [("text", str), ("entities", list),
                        ("explicit_triplets", list), ("implicit_triplets", list)]:
        if not isinstance(r.get(field), kind):
            problems.append(f"missing or malformed field: {field}")
    if problems:
        return problems
    if not r["text"].strip():
        problems.append("empty text")
    for i, e in enumerate(r["entities"]):
        if not str(e.get("entity_name") or "").strip() or not e.get("entity_type"):
            problems.append(f"entity {i} has no name or type")
        if not isinstance(e.get("mentions"), list):
            problems.append(f"entity {i} has no mentions list")
    for i, t in enumerate(r["explicit_triplets"]):
        if any(not isinstance(t.get(k), str) or not t[k].strip() for k in ("subject", "relation", "object")):
            problems.append(f"explicit triple {i} is incomplete")
    return problems


def load_reports(raw_dir):
    """Return (reports, checksums, invalid). Nothing is skipped without being listed in `invalid`."""
    reports, checksums, invalid = {}, {}, []
    for path in sorted(Path(raw_dir).glob("*.json")):
        raw = path.read_bytes()
        checksums[path.name] = sha256_bytes(raw)
        try:
            record = json.loads(raw.decode("utf-8"))
            problems = validate_report(record)
        except (UnicodeDecodeError, json.JSONDecodeError) as err:
            problems = [f"unreadable JSON: {err}"]
        if problems:
            invalid.append({"report_id": path.stem, "problems": problems})
        else:
            reports[path.stem] = record
    return reports, checksums, invalid


def shingles(text, n):
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}


def group_duplicates(reports, n, threshold):
    """Join reports whose word sequences overlap by at least `threshold` (Jaccard)."""
    sets = {k: shingles(r["text"], n) for k, r in reports.items()}
    parent = {k: k for k in reports}

    def find(k):
        while parent[k] != k:
            k = parent[k]
        return k

    pairs, highest_below = [], 0.0
    for a, b in combinations(sorted(reports), 2):
        score = len(sets[a] & sets[b]) / len(sets[a] | sets[b])
        if score >= threshold:
            pairs.append({"a": a, "b": b, "jaccard": round(score, 4)})
            parent[find(b)] = find(a)
        else:
            highest_below = max(highest_below, score)
    groups = {}
    for k in sorted(reports):
        groups.setdefault(find(k), []).append(k)
    return list(groups.values()), pairs, highest_below


def find_related(reports, n, threshold):
    """Pairs from one source: same file name apart from a trailing _1, or shared text.

    Overlap = shared word sequences divided by those of the shorter report.
    """
    sets = {k: shingles(r["text"], n) for k, r in reports.items()}
    pairs = []
    for a, b in combinations(sorted(reports), 2):
        same_name = re.sub(r"_\d+$", "", a) == re.sub(r"_\d+$", "", b)
        overlap = len(sets[a] & sets[b]) / min(len(sets[a]), len(sets[b]))
        if same_name or overlap >= threshold:
            pairs.append({"a": a, "b": b, "same_article_name": same_name, "overlap": round(overlap, 3)})
    return pairs


def keep_related_together(split, pairs):
    """Move related reports that sit in different splits into one: training if any of
    them is already there, otherwise test. Returns (new split, list of moves)."""
    where = {k: name for name, ids in split.items() for k in ids}
    moves, changed = [], True
    while changed:                      # repeat, in case reports are linked in a chain
        changed = False
        for p in pairs:
            ends = {where[p["a"]], where[p["b"]]}
            if len(ends) == 2:
                goal = "train" if "train" in ends else "test"
                k = p["a"] if where[p["a"]] != goal else p["b"]
                moves.append({"report_id": k, "from": where[k], "to": goal})
                where[k] = goal
                changed = True
    return {name: sorted(k for k in where if where[k] == name) for name in split}, moves


def split_groups(groups, fractions, seed):
    """Shuffle whole groups, so duplicates can never sit in two different splits."""
    groups = sorted(groups)
    random.Random(seed).shuffle(groups)
    n_train = round(len(groups) * fractions["train"])
    n_val = round(len(groups) * fractions["validation"])
    parts = {"train": groups[:n_train],
             "validation": groups[n_train:n_train + n_val],
             "test": groups[n_train + n_val:]}
    return {name: sorted(k for g in gs for k in g) for name, gs in parts.items()}
