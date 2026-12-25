"""Milestone 6: graph quality, error analysis and a readable picture of the graph.

Run from the project folder:  python -m src.report
"""
import csv
import json
import math
import random
import textwrap
from collections import Counter

import matplotlib.pyplot as plt
import networkx as nx

from src import data, graph, metrics
from src.train import load_splits


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ratio(a, b):
    return a / b if b else 0.0


def graph_quality(g, summary, texts, labels):
    claimed = summary["counts"].get("claimed by the model", 0)
    repeats = summary["counts"].get("repeats in the same report", 0) + summary["counts"].get("same fact in another report", 0)
    traceable = 0
    for s, o, k, d in g.edges(keys=True, data=True):
        one = nx.MultiDiGraph()
        one.add_nodes_from([(s, g.nodes[s]), (o, g.nodes[o])])
        one.add_edge(s, o, k, **d)
        traceable += not graph.validate_graph(one, texts, labels)
    return {"entities": g.number_of_nodes(), "edges": g.number_of_edges(), "claimed_triples": claimed,
            "duplicate_rate": ratio(repeats, claimed), "rejection_rate": ratio(sum(summary["rejected"].values()), claimed),
            "edges_with_valid_source": ratio(traceable, g.number_of_edges()),
            "edges_flagged_for_review": ratio(summary["edges_flagged_for_review"], g.number_of_edges())}


def entity_errors(examples, predictions):
    """What happened to each annotated name: found, wrong type, wrong boundary or missed."""
    rows = {}
    for e, p in zip(examples, predictions, strict=True):
        for m in e["mentions"]:
            touching = [x for x in p["mentions"] if x["start"] < m["end"] and m["start"] < x["end"]]
            same = [x for x in touching if (x["start"], x["end"]) == (m["start"], m["end"])]
            fate = ("correct" if any(x["type"] == m["type"] for x in same) else "wrong type" if same
                    else "wrong boundary" if touching else "missed")
            rows.setdefault(m["type"], Counter())[fate] += 1
    return {t: {k: c[k] for k in ("correct", "wrong type", "wrong boundary", "missed")} for t, c in rows.items()}


def triple_errors(examples, predictions, threshold):
    """Why predicted triples are wrong, and why annotated triples were not found."""
    predicted, annotated, confused = Counter(), Counter(), Counter()
    for e, p in zip(examples, predictions, strict=True):
        gold = {tuple(t) for t in e["triples"]}
        found = metrics.triple_set(p, e, threshold)
        gold_pairs, found_pairs = {(s, o): r for s, r, o in gold}, {(s, o): r for s, r, o in found}
        outside = {tuple(x) for x in e["unknown_pairs"]}
        located = {m["entity_id"] for m in e["mentions"]
                   if (m["start"], m["end"], m["type"]) in metrics.entity_set(p["mentions"])}
        for s, r, o in found:
            if (s, r, o) in gold:
                reason = "correct"
            elif isinstance(s, tuple) or isinstance(o, tuple):
                reason = "a name is not an exact annotated name"
            elif (s, o) in gold_pairs:
                reason = "right names, wrong relation"
                confused[f"{gold_pairs[(s, o)]} predicted as {r}"] += 1
            elif (o, s) in gold_pairs:
                reason = "right names, wrong direction"
            elif (s, o) in outside or (o, s) in outside:
                reason = "right names, annotated relation is outside our labels"
            else:
                reason = "right names, but no relation is annotated"
            predicted[reason] += 1
        for s, r, o in gold:
            if (s, r, o) in found:
                reason = "found"
            elif not {s, o} <= located:
                reason = "a name was missed or not exact"
            elif (s, o) in found_pairs:
                reason = "wrong relation"
            elif (o, s) in found_pairs:
                reason = "wrong direction"
            else:
                reason = "both names found, no relation predicted"
            annotated[reason] += 1
    return {"predicted": dict(predicted.most_common()), "annotated": dict(annotated.most_common()), "confused": dict(confused.most_common(10))}


def sample_edges(g, examples, count, seed):
    """Random test edges with their sentence, for a person to judge. `judgement` is left empty on purpose."""
    gold = {e["report_id"]: {(a["text"].lower(), r, b["text"].lower()) for s, r, o in e["triples"]
                             for a in e["mentions"] if a["entity_id"] == s for b in e["mentions"] if b["entity_id"] == o} for e in examples}
    rows = [{"subject": x["subject"], "relation": k, "object": x["object"], "confidence": round(x["confidence"], 3),
             "matches_an_annotation": (x["subject"].lower(), k, x["object"].lower()) in gold[x["report_id"]],
             "report_id": x["report_id"], "characters": f"{x['evidence_start']}-{x['evidence_end']}", "evidence": x["evidence"], "judgement": ""}
            for _, _, k, d in g.edges(keys=True, data=True) for x in d["sources"] if x["report_id"] in gold]
    return random.Random(seed).sample(rows, min(count, len(rows)))


COLOURS = {"Attacker": "#c0392b", "Malware": "#7d4fb3", "Tool": "#8d6e3f", "Vulnerability": "#d98200", "Organization": "#2a78d6",
           "Infrastructure": "#1f8a8a", "Malware Characteristic": "#b0559b", "Indicator": "#5f7a2f", "Location": "#3a9d5d",
           "Time": "#6b7280", "Event": "#a0522d", "Information": "#4a6fa5", "Credential": "#9a7d0a"}


def pick_subgraph(g, hypotheses, per_side):
    """Two entities joined by a GCN guess, each with its most confident extracted facts."""
    for h in hypotheses:
        a, b = h["id_a"], h["id_b"]
        chosen = []
        for n in (a, b):
            if n in g:
                edges = [(s, o, k, d) for s, o, k, d in g.edges(keys=True, data=True) if n in (s, o)]
                chosen.append(sorted(edges, key=lambda e: (-e[3]["confidence"], e[0], e[1]))[:per_side])
        if len(chosen) == 2 and all(len(c) >= 3 for c in chosen):
            unique = {(s, o, k): d for c in chosen for s, o, k, d in c}
            return h, [(s, o, k, d) for (s, o, k), d in unique.items()]
    return None, []


def draw_subgraph(g, hypothesis, edges, path):
    """Solid numbered arrows = extracted claims, listed with their source. Red dashes = GCN guess."""
    a, b = hypothesis["id_a"], hypothesis["id_b"]
    view = nx.Graph([(s, o) for s, o, _, _ in edges])
    view.add_nodes_from([a, b])
    centre = {a: (-1.5, 0.0), b: (1.5, 0.0)}
    pos = dict(centre)
    for hub, side in ((a, -1), (b, 1)):
        around = sorted(n for n in view if n not in pos and view.has_edge(n, hub))
        for i, n in enumerate(around):       # fan the neighbours out on the outer side of each hub
            angle = math.radians(-115 + 230 * (i / max(1, len(around) - 1)))
            pos[n] = (centre[hub][0] + side * 1.25 * math.cos(angle), 1.25 * math.sin(angle))
    fig, (ax, notes) = plt.subplots(2, 1, figsize=(14, 13), height_ratios=[8, 5])
    for i, (s, o, k, _) in enumerate(edges, 1):
        ax.annotate("", pos[o], pos[s], arrowprops={"arrowstyle": "-|>", "color": "#4b5563", "lw": 1.4, "shrinkA": 16, "shrinkB": 16})
        x, y = [(p + q) / 2 for p, q in zip(pos[s], pos[o])]
        ax.text(x, y, f"{i}. {k}", fontsize=9, ha="center", va="center", bbox={"fc": "white", "ec": "none", "pad": 1})
    ax.plot(*zip(pos[a], pos[b]), color="#dc2626", ls="--", lw=2, zorder=0)
    ax.text(0, 0.05, f"GCN GUESS, NOT VERIFIED\n(score {float(hypothesis['gcn_score']):.2f})", color="#dc2626", ha="center", va="bottom", fontsize=10, weight="bold")
    for n in view:
        kind = g.nodes[n]["type"]
        ax.scatter(*pos[n], s=620 if n in (a, b) else 380, color=COLOURS[kind], zorder=3, edgecolor="white", linewidth=2)
        if n in (a, b):              # centre names sit on the inner side, clear of the arrows
            ax.text(pos[n][0] + (0.17 if n == a else -0.17), -0.09, g.nodes[n]["name"], ha="left" if n == a else "right", va="top", fontsize=12, weight="bold", zorder=4)
            continue
        up = pos[n][1] >= -0.01
        ax.text(pos[n][0], pos[n][1] + (0.12 if up else -0.12), "\n".join(textwrap.wrap(g.nodes[n]["name"], 24)), ha="center",
                va="bottom" if up else "top", fontsize=10, zorder=4)
    kinds = sorted({g.nodes[n]["type"] for n in view})
    handles = [plt.Line2D([], [], marker="o", ls="", ms=10, color=COLOURS[k], label=k) for k in kinds]
    handles += [plt.Line2D([], [], color="#4b5563", label="extracted by the model (see numbered source)"),
                plt.Line2D([], [], color="#dc2626", ls="--", label="GCN guess (unverified)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=4, frameon=False, fontsize=9)
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-1.6, 1.6)
    ax.axis("off")
    notes.axis("off")
    lines = ["Where each claim comes from (model predictions, not confirmed facts)"]
    for i, (s, o, k, d) in enumerate(edges, 1):
        x = max(d["sources"], key=lambda x: x["confidence"])
        first, second = sorted([(x["subject_start"], x["subject_end"]), (x["object_start"], x["object_end"])])
        quote = x["evidence"][first[0] - x["evidence_start"]:second[1] - x["evidence_start"]]
        if len(quote) > 120:          # keep both names visible and shorten the middle
            quote = quote[:75] + " ... " + quote[-40:]
        quote = "... " + " ".join(quote.split()) + " ..."
        lines.append(f"{i}. {x['subject']} - {k} - {x['object']}   [confidence {x['confidence']:.2f}, {x['split']} report]\n"
                     f"    {textwrap.shorten(x['report_id'].replace('-', ' '), 80, placeholder=' ...')}: \"{quote}\"")
    notes.text(0, 1, "\n".join(lines).replace("$", r"\$"), va="top", fontsize=9, linespacing=1.45)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(config=None):
    cfg = config or data.load_config()
    base = data.ROOT / cfg["output_dir"]
    out = base / "report"
    out.mkdir(parents=True, exist_ok=True)
    selection, summary = read(base / "extraction" / "selection.json"), read(base / "graph" / "summary.json")
    splits, labels = load_splits(cfg)
    test, g = splits["test"], graph.load_graph(base / "graph")
    texts = {e["report_id"]: e["text"] for part in splits.values() for e in part}
    errors = {}
    for key, chosen in selection["models"].items():
        predictions = read(base / "extraction" / f"test_predictions_{key}.json")
        errors[key] = {"entities": entity_errors(test, predictions), "triples": triple_errors(test, predictions, chosen["threshold"])}
    sample = sample_edges(g, test, 20, cfg["seed"])
    if sample:
        graph.write_rows(sample, out / "sampled_test_edges.csv", list(sample[0]))
    with open(base / "links" / "hypotheses.csv", encoding="utf-8-sig") as f:
        hypothesis, edges = pick_subgraph(g, list(csv.DictReader(f)), 7)
    if hypothesis:
        draw_subgraph(g, hypothesis, edges, out / "subgraph.png")
    result = {"selected_model": selection["selected_model"], "graph_quality": graph_quality(g, summary, texts, labels),
              "errors_on_test": errors, "merges_to_review": {k: v for k, v in summary["review_list"].items() if "confidence" not in k and "combination" not in k}}
    data.save_json(result, out / "report.json")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
