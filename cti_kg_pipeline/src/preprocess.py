"""Milestone 2: turn aligned reports into training examples for both tokenizers.

Run from the project folder:  python -m src.preprocess
"""
import json
from collections import Counter

from src import data
from src.align import align_report, normalise

NO_RELATION = "NO_RELATION"


def load_frozen():
    folder = data.ROOT / "configs" / "frozen"
    return [json.loads((folder / f).read_text(encoding="utf-8")) for f in ("split_manifest.json", "label_mapping.json")]


def build_example(report_id, report, split, labels):
    """One report with its gold mentions and gold triples.

    A gold triple is [subject entity_id, relation, object entity_id].
    `unusable` lists every annotated triple we cannot score, with the reason.
    """
    mentions = []
    for m in align_report(report_id, report)[0]:
        kind = labels["raw_entity_types"][m["raw_type"]]
        if kind in labels["entity_types"]:
            mentions.append({"start": m["start"], "end": m["end"], "text": m["text"], "type": kind, "entity_id": m["entity_id"]})
    aligned = {m["entity_id"] for m in align_report(report_id, report)[0]}
    usable_ids = {m["entity_id"] for m in mentions}
    ids = {}
    for e in report["entities"]:
        for name in [e["entity_name"]] + e["mentions"]:
            ids.setdefault(normalise(name), e["entity_id"])

    triples, unusable, unknown_pairs = [], [], []
    for t in report["explicit_triplets"]:
        s, o = ids[normalise(t["subject"])], ids[normalise(t["object"])]
        relation, inverted = labels["relation_phrases"][normalise(t["relation"])]
        if inverted:
            s, o = o, s
        if not {s, o} <= aligned:
            reason = "not found in text"
        elif relation not in labels["relation_types"]:
            reason = "relation outside label set"
            unknown_pairs.append([s, o])       # related somehow, so never a "no relation" example
        elif not {s, o} <= usable_ids:
            reason = "entity type too rare or unusable"
        elif s == o:
            reason = "both names are the same entity"
        else:
            reason = None
        if reason:
            unusable.append({**t, "reason": reason})
        elif [s, relation, o] not in triples:
            triples.append([s, relation, o])
        else:
            unusable.append({**t, "reason": "repeats another triple after mapping"})
    return {"report_id": report_id, "split": split, "text": report["text"], "mentions": mentions,
            "triples": triples, "unknown_pairs": unknown_pairs, "unusable": unusable}


def build_examples(cfg):
    manifest, labels = load_frozen()
    reports, _, _ = data.load_reports(data.ROOT / cfg["dataset"]["raw_dir"])
    return [build_example(k, reports[k], split, labels) for split, ids in manifest["splits"].items()
            for k in ids if k not in manifest["unused_duplicates"]], labels


# ---------- entity labels ----------

def tag_names(entity_types):
    return ["O"] + [f"{p}-{t}" for t in entity_types for p in "BI"]


def encode(text, tokenizer, max_tokens, mentions=(), tag_ids=None):
    """Tokenise a whole report. Adds one BIO tag per token (-100 = special token, ignored)."""
    enc = tokenizer(text, return_offsets_mapping=True)
    if len(enc["input_ids"]) > max_tokens:
        raise ValueError(f"Report has {len(enc['input_ids'])} tokens; the limit is {max_tokens}. Nothing is cut silently.")
    out = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "offsets": enc["offset_mapping"]}
    if tag_ids is not None:
        out["labels"] = [-100 if a == b else tag_ids["O"] for a, b in out["offsets"]]
        for m in mentions:
            inside = [i for i, (a, b) in enumerate(out["offsets"]) if a < b and a < m["end"] and m["start"] < b]
            for n, i in enumerate(inside):
                out["labels"][i] = tag_ids[("I-" if n else "B-") + m["type"]]
    return out


def trim_end(text, start, last_token):
    """RoBERTa can merge punctuation into one token, such as ').'. Keep only the closing
    bracket or quote that belongs to the name. Single-character tokens are left alone."""
    a, b = last_token
    piece = text[a:b]
    if len(piece) < 2 or any(c.isalnum() for c in piece):
        return b
    end = a
    for i, c in enumerate(piece):
        opener = {")": "(", "]": "[", "}": "{"}.get(c)
        before = text[start:a + i]
        if opener and before.count(opener) > before.count(c):
            end = a + i + 1
        elif c in "\"'" and before.count(c) % 2:
            end = a + i + 1
        elif c == "." and piece[i + 1:i + 2] in (",", ";", ":"):    # abbreviation, as in 'Corp.,'
            end = a + i + 1
        else:
            break
    return end


def decode(tags, offsets, text):
    """Turn BIO tag names back into character spans. The same rule serves both models."""
    spans, current = [], None
    for tag, (a, b) in zip(tags, offsets):
        if a == b:            # special or empty token: it carries no text, so it cannot end a name
            continue
        if tag == "O":
            current = None
        elif tag.startswith("B-") or current is None or current["type"] != tag[2:]:
            current = {"type": tag[2:], "tokens": [(a, b)]}
            spans.append(current)
        else:
            current["tokens"].append((a, b))
    result = []
    for s in spans:
        start = s["tokens"][0][0]
        end = trim_end(text, start, s["tokens"][-1])
        if end > start:
            result.append({"start": start, "end": end, "text": text[start:end], "type": s["type"]})
    return result


# ---------- relation candidates ----------

def gap(a, b):
    """Characters between two mentions."""
    return max(0, max(a["start"], b["start"]) - min(a["end"], b["end"]))


def candidate_pairs(mentions):
    """Every ordered pair of mentions in the report. Used in training AND prediction."""
    return [(i, j) for i in range(len(mentions)) for j in range(len(mentions)) if i != j]


def label_pairs(example):
    """Give each candidate pair a relation, NO_RELATION, or leave it out when the truth is unclear.

    The closest mention pair of a related entity pair is the positive example. Other mention
    pairs of the same two entities are left out, as we cannot tell which one states the fact.
    """
    m = example["mentions"]
    gold = {}
    for s, relation, o in example["triples"]:
        gold.setdefault((s, o), relation)      # two classes for one pair is rare: the first is trained
    unknown = {tuple(p) for p in example["unknown_pairs"]}
    groups = {}
    for i, j in candidate_pairs(m):
        groups.setdefault((m[i]["entity_id"], m[j]["entity_id"]), []).append((i, j))
    rows = []
    for ids, pairs in groups.items():
        if ids in gold:
            i, j = min(pairs, key=lambda p: (gap(m[p[0]], m[p[1]]), p))
            rows.append((i, j, gold[ids]))
        elif ids not in unknown and ids[0] != ids[1]:
            rows += [(i, j, NO_RELATION) for i, j in pairs]
    return rows


def load_tokenizer(model_cfg):
    """Use the local copy if there is one (works offline); otherwise download it once."""
    from transformers import AutoTokenizer
    args = {"revision": model_cfg["revision"], "use_fast": True, "cache_dir": data.storage_dir(data.load_config()) / "hf"}
    try:
        return AutoTokenizer.from_pretrained(model_cfg["name"], local_files_only=True, **args)
    except OSError:
        return AutoTokenizer.from_pretrained(model_cfg["name"], **args)


def run(config=None):
    cfg = config or data.load_config()
    examples, labels = build_examples(cfg)
    out = data.ROOT / cfg["output_dir"] / "preprocessing"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "examples.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in examples)

    names = tag_names(labels["entity_types"])
    tag_ids = {n: i for i, n in enumerate(names)}
    summary = {"splits": {}, "tokenizers": {}, "unusable": dict(Counter(u["reason"] for e in examples for u in e["unusable"]))}
    for split in ("train", "validation", "test"):
        part = [e for e in examples if e["split"] == split]
        rows = [r for e in part for r in label_pairs(e)]
        positives = sum(r[2] != NO_RELATION for r in rows)
        gold = sum(len(e["triples"]) for e in part)
        summary["splits"][split] = {
            "reports": len(part), "mentions": sum(len(e["mentions"]) for e in part), "gold_triples": gold,
            "unusable_triples": sum(len(e["unusable"]) for e in part), "positive_pairs": positives,
            "no_relation_pairs": len(rows) - positives, "best_possible_recall": round(positives / gold, 3)}
    for key, model in cfg["models"].items():
        tok = load_tokenizer(model)
        lengths, total, exact = [], 0, 0
        for e in examples:
            enc = encode(e["text"], tok, cfg["preprocessing"]["max_tokens"], e["mentions"], tag_ids)
            tags = ["O" if i < 0 else names[i] for i in enc["labels"]]
            found = {(s["start"], s["end"], s["type"]) for s in decode(tags, enc["offsets"], e["text"])}
            gold = {(m["start"], m["end"], m["type"]) for m in e["mentions"]}
            lengths.append(len(enc["input_ids"]))
            total, exact = total + len(gold), exact + len(gold & found)
        summary["tokenizers"][key] = {"longest_report_tokens": max(lengths), "mentions": total, "recovered_exactly": exact}
    data.save_json(summary, out / "summary.json")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
