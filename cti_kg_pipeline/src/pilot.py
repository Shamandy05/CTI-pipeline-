"""Milestone 1: check the data, align mentions, count labels, freeze the split and label mapping.

Run from the project folder:  python -m src.pilot
"""
import csv
from collections import Counter, defaultdict
import json

from src import data
from src.align import align_report, normalise
from src.labels import map_entity_type, map_relation

FROZEN = data.ROOT / "configs" / "frozen"


def freeze(obj, name):
    """Write a frozen file once. A later run must reproduce it exactly, or it stops."""
    path = FROZEN / name
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != obj:
            raise RuntimeError(f"{path} is frozen but this run produced something different.")
    else:
        data.save_json(obj, path)


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(config=None):
    cfg = config or data.load_config()
    out = data.ROOT / cfg["output_dir"] / "pilot"
    out.mkdir(parents=True, exist_ok=True)
    reports, checksums, invalid = data.load_reports(data.ROOT / cfg["dataset"]["raw_dir"])

    # 1. Split by duplicate group. Only the first copy in a group is used, so nothing counts twice.
    s = cfg["split"]
    groups, pairs, highest_below = data.group_duplicates(reports, s["shingle_words"], s["near_duplicate_jaccard"])
    split = data.split_groups(groups, s, cfg["seed"])
    related = data.find_related(reports, s["shingle_words"], s["related_overlap"])
    split, moves = data.keep_related_together(split, related)
    unused = sorted(k for g in groups for k in g[1:])
    split_of = {k: name for name, ids in split.items() for k in ids}

    # 2. Align every mention, then trace what happens to every explicit triple.
    align_log, entity_rows, triple_rows = [], [], []
    for rid, r in reports.items():
        if rid in unused:
            continue
        mentions, log = align_report(rid, r)
        for row in log:
            align_log.append({"split": split_of[rid], **row})
        located = {m["entity_id"] for m in mentions}
        by_name = {}
        for e in r["entities"]:
            entity_rows.append({"split": split_of[rid], "report_id": rid, "entity_id": e["entity_id"], "raw_type": e["entity_type"],
                                "type": map_entity_type(e["entity_type"]), "aligned": e["entity_id"] in located})
            for name in [e["entity_name"]] + e["mentions"]:
                by_name.setdefault(normalise(name), e)
        for t in r["explicit_triplets"]:
            subj, obj = by_name.get(normalise(t["subject"])), by_name.get(normalise(t["object"]))
            cls, inverted = map_relation(t["relation"])
            ends = [subj, obj]
            triple_rows.append({"split": split_of[rid], "report_id": rid, **t, "class": cls, "inverted": inverted,
                                "types": [map_entity_type(e["entity_type"]) if e else None for e in ends],
                                "aligned": all(e is not None and e["entity_id"] in located for e in ends)})

    # 3. Keep a label only if TRAINING has enough of it. Test counts never influence this.
    lab = cfg["labels"]
    ent_train = Counter(e["type"] for e in entity_rows if e["split"] == "train" and e["aligned"] and e["type"])
    entity_types = sorted(t for t, n in ent_train.items() if n >= lab["min_train_entities"])
    rel_train, rel_reports = Counter(), defaultdict(set)
    for t in triple_rows:
        if t["split"] == "train" and t["aligned"] and t["class"] and set(t["types"]) <= set(entity_types):
            rel_train[t["class"]] += 1
            rel_reports[t["class"]].add(t["report_id"])
    relation_types = sorted(c for c, n in rel_train.items()
                            if n >= lab["min_train_triples"] and len(rel_reports[c]) >= lab["min_train_reports"])

    def fate(t):
        if not t["aligned"]:
            return "not found in text"
        if t["class"] is None:
            return "relation outside label set"
        if t["class"] not in relation_types:
            return "relation class too rare"
        if not set(t["types"]) <= set(entity_types):
            return "entity type too rare or unusable"
        return "usable"
    for t in triple_rows:
        t["status"] = fate(t)
        t["types"] = " -> ".join(str(x) for x in t["types"])

    # 4. Freeze.
    freeze({"seed": cfg["seed"], "commit": cfg["dataset"]["commit"], "duplicate_pairs": pairs, "related_pairs": related, "moves": moves,
            "unused_duplicates": unused, "splits": split}, "split_manifest.json")
    freeze({"entity_types": entity_types, "relation_types": relation_types,
            "raw_entity_types": {t: map_entity_type(t) for t in sorted({e["raw_type"] for e in entity_rows})},
            "relation_phrases": {p: list(map_relation(p)) for p in sorted({normalise(t["relation"]) for t in triple_rows})}},
           "label_mapping.json")
    data.save_json({"repo": cfg["dataset"]["repo"], "commit": cfg["dataset"]["commit"], "sha256": checksums}, out / "checksums.json")
    write_csv(align_log, out / "alignment_log.csv")
    write_csv(triple_rows, out / "triple_log.csv")

    # 5. Summary.
    names = ["train", "validation", "test"]
    usable = [t for t in triple_rows if t["status"] == "usable"]
    summary = {
        "reports_in_release": len(reports) + len(invalid), "invalid_reports": invalid, "unused_duplicates": unused,
        "highest_similarity_between_groups": round(highest_below, 3), "related_pairs": related, "moved_to_avoid_leakage": moves,
        "reports_used": {n: sum(k not in unused for k in split[n]) for n in names},
        "names_and_aliases": len(align_log), "alignment_methods": dict(Counter(a["method"] for a in align_log)),
        "ambiguous_names": sum(a["ambiguous"] for a in align_log),
        "occurrences_removed_by_overlap": sum(a["removed_by_overlap"] for a in align_log),
        "entities": len(entity_rows), "entities_aligned": sum(e["aligned"] for e in entity_rows),
        "entities_usable": sum(e["aligned"] and e["type"] in entity_types for e in entity_rows),
        "triples": len(triple_rows), "triple_status": dict(Counter(t["status"] for t in triple_rows)),
        "usable_share_by_split": {n: round(sum(t["split"] == n for t in usable) / sum(t["split"] == n for t in triple_rows), 3) for n in names},
        "entity_counts": {t: {n: sum(e["type"] == t and e["aligned"] and e["split"] == n for e in entity_rows) for n in names}
                          for t in sorted({e["type"] for e in entity_rows if e["type"]})},
        "relation_counts": {c: {n: sum(t["class"] == c and t["split"] == n for t in usable) for n in names} for c in relation_types},
        "dropped_relation_classes": {c: n for c, n in rel_train.items() if c not in relation_types},
        "dropped_entity_types": {t: n for t, n in ent_train.items() if t not in entity_types},
    }
    data.save_json(summary, out / "summary.json")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, ensure_ascii=False))
