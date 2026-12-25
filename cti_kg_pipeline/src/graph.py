"""Milestone 4: turn the selected model's triples into a checked, traceable knowledge graph.

Run from the project folder:  python -m src.graph
"""
import csv
import json
import re
from collections import Counter, defaultdict

import networkx as nx

from src import data, preprocess as pp
from src.normalise import Merger, compare_with_annotations

REQUIRED = ("report_id", "split", "subject", "subject_type", "relation", "object", "object_type",
            "confidence", "subject_start", "subject_end", "object_start", "object_end")


def evidence_span(text, first, last):
    """The whole sentence, or run of sentences, that contains both names."""
    ends = [m.end() for m in re.finditer(r"[.!?][\"')\]]*\s+(?=[A-Z0-9\"'(])", text)]
    start = max([0] + [e for e in ends if e <= first])
    end = min([len(text)] + [e for e in ends if e >= last])
    return start, start + len(text[start:end].rstrip())


def to_records(extracted, texts):
    """One flat row per predicted relation, with its evidence."""
    rows = []
    for r in extracted["reports"]:
        for rel in r["relations"]:
            s, o = r["mentions"][rel["subject"]], r["mentions"][rel["object"]]
            text = texts[r["report_id"]]
            a, b = evidence_span(text, min(s["start"], o["start"]), max(s["end"], o["end"]))
            rows.append({"report_id": r["report_id"], "split": r["split"], "subject": s["text"], "subject_type": s["type"],
                         "relation": rel["relation"], "object": o["text"], "object_type": o["type"], "confidence": rel["confidence"],
                         "subject_start": s["start"], "subject_end": s["end"], "object_start": o["start"], "object_end": o["end"],
                         "evidence_start": a, "evidence_end": b, "evidence": text[a:b]})
    return rows


def broken_name(text, start, end):
    """True if a name has no letter or digit, or is cut inside a word ('vanti' from 'Ivanti')."""
    def splits_word(i):
        return 0 < i < len(text) and text[i - 1].isalnum() and text[i].isalnum()
    return not any(c.isalnum() for c in text[start:end]) or splits_word(start) or splits_word(end)


def check(row, texts, labels):
    """Return the reason a triple must be rejected, or None."""
    if any(row.get(k) in (None, "") for k in REQUIRED):
        return "missing field"
    if row["relation"] not in labels["relation_types"]:
        return "relation not allowed"
    if not {row["subject_type"], row["object_type"]} <= set(labels["entity_types"]):
        return "entity type not allowed"
    text = texts.get(row["report_id"], "")
    if any(text[row[f"{e}_start"]:row[f"{e}_end"]] != row[e] for e in ("subject", "object")):
        return "offsets do not match the text"
    if any(broken_name(text, row[f"{e}_start"], row[f"{e}_end"]) for e in ("subject", "object")):
        return "broken name (cut inside a word, or no letters)"
    return None


def seen_type_pairs(examples):
    """(subject type, relation, object type) combinations found in the TRAINING annotations."""
    pairs = set()
    for e in examples:
        if e["split"] == "train":
            kinds = {m["entity_id"]: m["type"] for m in e["mentions"]}
            pairs |= {(kinds[s], r, kinds[o]) for s, r, o in e["triples"]}
    return pairs


def build_graph(rows, threshold, review_below, texts, labels, usual):
    """Return (graph, rejected rows, review list, counts)."""
    counts, rejected, valid = Counter(), [], []
    for row in rows:
        if row.get("confidence") is not None and row["confidence"] < threshold:
            counts["below the confidence threshold"] += 1      # the model itself does not claim these
            continue
        counts["claimed by the model"] += 1
        reason = check(row, texts, labels)
        if reason:
            rejected.append({**row, "reason": reason})
        else:
            valid.append(row)

    merger = Merger([(r["report_id"], r[f"{e}_type"], r[e]) for r in valid for e in ("subject", "object")])
    best = {}
    for row in valid:
        for e in ("subject", "object"):
            row[f"{e}_id"], row[f"{e}_rule"] = merger.entity_id(row["report_id"], row[f"{e}_type"], row[e])
        if row["subject_id"] == row["object_id"]:
            rejected.append({**row, "reason": "both ends are the same entity"})
            continue
        # As in the evaluation: one relation per ordered pair of entities in a report.
        key = (row["report_id"], row["subject_id"], row["object_id"])
        old = best.get(key)
        if old is None:
            best[key] = row
            continue
        keep, drop = (row, old) if row["confidence"] > old["confidence"] else (old, row)
        best[key] = keep
        if keep["relation"] == drop["relation"]:
            counts["repeats in the same report"] += 1
        else:
            rejected.append({**drop, "reason": "a more confident relation links the same pair"})

    # Surface forms decide the display name and reveal merges that a person should check.
    forms, rules, types_of = defaultdict(Counter), defaultdict(set), defaultdict(set)
    for row in best.values():
        for e in ("subject", "object"):
            forms[row[f"{e}_id"]][row[e]] += 1
            rules[row[f"{e}_id"]].add(row[f"{e}_rule"])
            if row[f"{e}_rule"] != "generic":
                types_of[row[f"{e}_id"].split(":", 1)[1]].add(row[f"{e}_type"])
    review, g = [], nx.MultiDiGraph()
    for node, names in sorted(forms.items()):
        kind = next(t for t in labels["entity_types"] if t.replace(" ", "") == node.split(":", 1)[0])
        other = sorted(types_of[node.split(":", 1)[1]] - {kind}) if "generic" not in rules[node] else []
        reasons = []
        if "descriptor" in rules[node] and len({n.lower() for n in names}) > 1:
            reasons.append("merged after dropping a describing word")
        if other:
            reasons.append(f"same name also has type {', '.join(other)} (not merged)")
        for reason in reasons:
            review.append({"kind": "entity", "item": node, "reason": reason, "names": " | ".join(sorted(names)), "report_id": "", "confidence": "", "evidence": ""})
        g.add_node(node, name=names.most_common(1)[0][0], type=kind, aliases=sorted(names), generic="generic" in rules[node], needs_review=bool(reasons))
    for (report_id, kind, short), longs in merger.unclear_acronyms.items():
        review.append({"kind": "entity", "item": f"{kind}:{short}", "reason": "acronym with several meanings (not merged)",
                       "names": " | ".join(longs), "report_id": report_id, "confidence": "", "evidence": ""})

    for row in best.values():
        s, o, relation = row["subject_id"], row["object_id"], row["relation"]
        source = {k: row[k] for k in ("report_id", "split", "confidence", "subject", "subject_start", "subject_end", "object",
                                      "object_start", "object_end", "evidence", "evidence_start", "evidence_end")}
        if g.has_edge(s, o, relation):
            counts["same fact in another report"] += 1
            g[s][o][relation]["sources"].append(source)
        else:
            g.add_edge(s, o, relation, relation=relation, sources=[source])
    for s, o, relation, edge in g.edges(keys=True, data=True):
        edge["confidence"] = max(x["confidence"] for x in edge["sources"])
        reasons = []
        if edge["confidence"] < review_below:
            reasons.append("low confidence")
        if (g.nodes[s]["type"], relation, g.nodes[o]["type"]) not in usual:
            reasons.append("type combination never seen in training annotations")
        edge["needs_review"], edge["review_reason"] = bool(reasons), "; ".join(reasons)
        if reasons:
            x = edge["sources"][0]
            review.append({"kind": "triple", "item": f"{s} | {relation} | {o}", "reason": edge["review_reason"], "names": f"{x['subject']} | {x['object']}",
                           "report_id": x["report_id"], "confidence": edge["confidence"], "evidence": x["evidence"]})
    return g, rejected, review, counts


def validate_graph(g, texts, labels):
    """Final check of the finished graph. Returns a list of problems (empty = valid)."""
    problems = []
    for n, d in g.nodes(data=True):
        if d.get("type") not in labels["entity_types"] or not d.get("name"):
            problems.append(f"bad node: {n}")
    for s, o, relation, d in g.edges(keys=True, data=True):
        where = f"{s} -{relation}-> {o}"
        if s == o:
            problems.append(f"self-loop: {where}")
        if relation not in labels["relation_types"]:
            problems.append(f"relation not allowed: {where}")
        if not d.get("sources"):
            problems.append(f"no source: {where}")
        for x in d.get("sources", []):
            text = texts.get(x["report_id"], "")
            if any(text[x[f"{k}_start"]:x[f"{k}_end"]] != x[k] or not x[k] for k in ("subject", "object", "evidence")):
                problems.append(f"source does not match its report: {where}")
            if not 0 <= x["confidence"] <= 1:
                problems.append(f"bad confidence: {where}")
    return problems


def write_rows(rows, path, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def export(g, folder):
    data.save_json(nx.node_link_data(g, edges="edges"), folder / "graph.json")
    flat = nx.MultiDiGraph()          # GraphML (Gephi, Cytoscape) cannot store lists
    for n, d in g.nodes(data=True):
        flat.add_node(n, **{**d, "aliases": " | ".join(d["aliases"])})
    for s, o, k, d in g.edges(keys=True, data=True):
        flat.add_edge(s, o, k, **{**d, "sources": json.dumps(d["sources"], ensure_ascii=False)})
    nx.write_graphml(flat, folder / "graph.graphml")
    rows = [{"subject_id": s, "relation": k, "object_id": o, "needs_review": d["needs_review"], "review_reason": d["review_reason"], **x}
            for s, o, k, d in g.edges(keys=True, data=True) for x in d["sources"]]
    write_rows(rows, folder / "edges_with_sources.csv", list(rows[0]) if rows else ["subject_id"])


def load_graph(folder):
    return nx.node_link_graph(json.loads((folder / "graph.json").read_text(encoding="utf-8")), edges="edges")


def run(config=None):
    cfg = config or data.load_config()
    out = data.ROOT / cfg["output_dir"] / "graph"
    out.mkdir(parents=True, exist_ok=True)
    extracted = json.loads((data.ROOT / cfg["output_dir"] / "extraction" / "extracted.json").read_text(encoding="utf-8"))
    examples, labels = pp.build_examples(cfg)
    texts = {e["report_id"]: e["text"] for e in examples}
    rows = to_records(extracted, texts)
    g, rejected, review, counts = build_graph(rows, extracted["threshold"], cfg["graph"]["review_confidence"], texts, labels, seen_type_pairs(examples))
    problems = validate_graph(g, texts, labels)
    if problems:
        raise RuntimeError(f"The graph is not valid: {problems[:5]}")
    export(g, out)
    fields = ["reason", "report_id", "split", "subject", "subject_type", "relation", "object", "object_type", "confidence", "evidence"]
    write_rows(rejected, out / "rejected_triples.csv", fields)
    write_rows(review, out / "review_list.csv", ["kind", "reason", "item", "names", "report_id", "confidence", "evidence"])

    raw, _, _ = data.load_reports(data.ROOT / cfg["dataset"]["raw_dir"])
    where = {e["report_id"]: e["split"] for e in examples}
    merging = {name: compare_with_annotations([(k, raw[k]) for k, s in where.items() if s in splits], labels["raw_entity_types"])
               for name, splits in [("training reports (rules written here)", {"train"}), ("validation and test reports", {"validation", "test"})]}
    parts = sorted((len(c) for c in nx.weakly_connected_components(g)), reverse=True)
    edges = [d for *_, d in g.edges(data=True)]
    summary = {
        "model": extracted["model"], "threshold": extracted["threshold"], "counts": dict(counts),
        "rejected": dict(Counter(r["reason"] for r in rejected)),
        "nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "connected_parts": len(parts), "largest_part": parts[0] if parts else 0,
        "nodes_by_type": dict(Counter(d["type"] for _, d in g.nodes(data=True)).most_common()),
        "edges_by_relation": dict(Counter(k for *_, k in g.edges(keys=True)).most_common()),
        "edges_by_split": dict(Counter("+".join(sorted({x["split"] for x in d["sources"]})) for d in edges)),
        "entities_in_several_reports": sum(len({x["report_id"] for *_, d in list(g.in_edges(n, data=True)) + list(g.out_edges(n, data=True)) for x in d["sources"]}) > 1 for n in g),
        "edges_flagged_for_review": sum(d["needs_review"] for d in edges), "review_list": dict(Counter(re.sub(r"type .*\(", "another type (", r["reason"]) for r in review)),
        "merging_vs_annotations": merging}
    data.save_json(summary, out / "summary.json")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, ensure_ascii=False))
