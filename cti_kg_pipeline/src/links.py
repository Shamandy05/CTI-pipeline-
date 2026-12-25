"""Milestone 5: can a small GCN find links that were hidden from it?

The graph here is the ANNOTATED one (CTINexus), so extraction errors do not affect the test.
Run from the project folder:  python -m src.links
"""
import csv
import json
import random
import zlib

import networkx as nx
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch_geometric.nn import GCNConv

from src import data, preprocess as pp
from src.align import normalise
from src.normalise import Merger, clean, is_generic


def annotated_graph(cfg):
    """Return (undirected graph of annotated links, all pairs that must never be a negative)."""
    examples, labels = pp.build_examples(cfg)
    raw, _, _ = data.load_reports(data.ROOT / cfg["dataset"]["raw_dir"])
    types = labels["raw_entity_types"]
    merger = Merger([(e["report_id"], types[x["entity_type"]], x["entity_name"]) for e in examples
                     for x in raw[e["report_id"]]["entities"] if types[x["entity_type"]] in labels["entity_types"]])
    g, known = nx.Graph(), set()
    for e in examples:
        report, node, by_name = raw[e["report_id"]], {}, {}
        for x in report["entities"]:
            kind = types[x["entity_type"]]
            if kind in labels["entity_types"]:
                node[x["entity_id"]] = merger.entity_id(e["report_id"], kind, x["entity_name"])[0], kind, x["entity_name"]
            for n in [x["entity_name"]] + x["mentions"]:
                by_name.setdefault(normalise(n), x["entity_id"])
        for s, _, o in e["triples"]:
            (a, kind_a, name_a), (b, kind_b, name_b) = node[s], node[o]
            if a != b:                      # direction and repeats are dropped: one undirected link per pair
                for n, kind, name in ((a, kind_a, name_a), (b, kind_b, name_b)):
                    if n not in g:
                        g.add_node(n, type=kind, name=name)
                g.add_edge(a, b)
        # Every annotated pair counts as known, even if we could not use it as a triple.
        pairs = [(by_name[normalise(t["subject"])], by_name[normalise(t["object"])]) for t in report["explicit_triplets"]]
        pairs += [(t["subject"]["entity_id"], t["object"]["entity_id"]) for t in report["implicit_triplets"]]
        known |= {frozenset((node[a][0], node[b][0])) for a, b in pairs if a in node and b in node and node[a][0] != node[b][0]}
    return g, known, labels["entity_types"]


def sample_non_links(n_nodes, count, forbidden, rng):
    """Random pairs that are not in `forbidden`. They are ASSUMED to be unrelated."""
    found = set()
    while len(found) < count:
        a, b = rng.randrange(n_nodes), rng.randrange(n_nodes)
        pair = (min(a, b), max(a, b))
        if a != b and pair not in forbidden and pair not in found:
            found.add(pair)
    return sorted(found)


def split_links(links, known, n_nodes, cfg, seed):
    """Hide validation and test links, and give each part as many non-links. Pairs are (small, large)."""
    rng = random.Random(seed)
    links = sorted(links)
    rng.shuffle(links)
    a = round(len(links) * cfg["train"])
    b = a + round(len(links) * cfg["validation"])
    negatives = sample_non_links(n_nodes, len(links) - a, known | set(links), rng)
    rng.shuffle(negatives)
    return {"train": links[:a], "validation": links[a:b], "test": links[b:],
            "validation_neg": negatives[:b - a], "test_neg": negatives[b - a:]}


def message_edges(split):
    """The only links the GCN may read: training links, in both directions."""
    pairs = torch.tensor(split["train"]).t()
    return torch.cat([pairs, pairs.flip(0)], dim=1)


def node_features(g, nodes, entity_types, size):
    """Entity type plus the words of the name. Nothing here is computed from links."""
    x = torch.zeros(len(nodes), len(entity_types) + size)
    for i, n in enumerate(nodes):
        x[i, entity_types.index(g.nodes[n]["type"])] = 1
        words = clean(g.nodes[n]["name"]).split()
        for w in words:
            x[i, len(entity_types) + zlib.crc32(w.encode()) % size] += 1 / len(words)
    return x


class GCN(nn.Module):
    def __init__(self, n_in, cfg):
        super().__init__()
        self.first, self.second = GCNConv(n_in, cfg["hidden"]), GCNConv(cfg["hidden"], cfg["embedding"])
        self.dropout = nn.Dropout(cfg["dropout"])

    def forward(self, x, edges):
        return self.second(self.dropout(self.first(x, edges).relu()), edges)


def dot(z, pairs):
    a, b = torch.as_tensor(pairs).t()
    return (z[a] * z[b]).sum(1)


def auc_ap(positive, negative):
    y = [1] * len(positive) + [0] * len(negative)
    scores = np.concatenate([positive, negative])
    return {"roc_auc": float(roc_auc_score(y, scores)), "average_precision": float(average_precision_score(y, scores))}


def train_gcn(x, split, cfg, seed):
    """Return node embeddings from the epoch with the best validation average precision."""
    torch.manual_seed(seed)
    rng = random.Random(seed + 1000)
    model, edges = GCN(x.shape[1], cfg), message_edges(split)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    # Training non-links avoid every evaluation pair, linked or not, so they reveal nothing about them.
    blocked = {tuple(p) for part in split.values() for p in part}
    best, best_epoch, best_z = -1.0, 0, None
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        z = model(x, edges)
        pos, neg = dot(z, split["train"]), dot(z, sample_non_links(len(x), len(split["train"]), blocked, rng))
        nn.functional.binary_cross_entropy_with_logits(torch.cat([pos, neg]), torch.cat([torch.ones_like(pos), torch.zeros_like(neg)])).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            z = model(x, edges)
            score = auc_ap(dot(z, split["validation"]).numpy(), dot(z, split["validation_neg"]).numpy())["average_precision"]
        if score > best:
            best, best_epoch, best_z = score, epoch, z
        elif epoch - best_epoch >= cfg["patience"]:
            break
    return best_z, best_epoch


def common_neighbours(split, pairs):
    """Shared neighbours, counted on training links only."""
    near = {}
    for a, b in split["train"]:
        near.setdefault(a, set()).add(b)
        near.setdefault(b, set()).add(a)
    return np.array([len(near.get(a, set()) & near.get(b, set())) for a, b in pairs], dtype=float)


def sanity_checks(x, split, cfg, seed):
    """Not competitors: these show whether the GCN's score comes from learning at all.

    Hiding an entity's only link leaves it isolated, which can give the answer away.
    """
    seen = {n for p in split["train"] for n in p}

    def isolated(pairs):
        return np.array([(a not in seen) + (b not in seen) for a, b in pairs], dtype=float)
    torch.manual_seed(seed)
    with torch.no_grad():
        z = GCN(x.shape[1], cfg).eval()(x, message_edges(split))
    return {"untrained_gcn_roc_auc": auc_ap(dot(z, split["test"]).numpy(), dot(z, split["test_neg"]).numpy())["roc_auc"],
            "counting_isolated_ends_roc_auc": auc_ap(isolated(split["test"]), isolated(split["test_neg"]))["roc_auc"],
            "test_links_with_an_isolated_end": float((isolated(split["test"]) > 0).mean()),
            "test_non_links_with_an_isolated_end": float((isolated(split["test_neg"]) > 0).mean())}


def smoke(cfg):
    cfg["link_prediction"].update(seeds=[0, 1], max_epochs=5)
    return cfg


def run(config=None):
    cfg = config or data.load_config()
    c = cfg["link_prediction"]
    out = data.ROOT / cfg["output_dir"] / "links"
    out.mkdir(parents=True, exist_ok=True)
    g, known, entity_types = annotated_graph(cfg)
    nodes = sorted(g)
    index = {n: i for i, n in enumerate(nodes)}

    def as_pair(a, b):
        return min(index[a], index[b]), max(index[a], index[b])
    links = {as_pair(a, b) for a, b in g.edges}
    known = {as_pair(*p) for p in known if all(n in index for n in p)}
    x = node_features(g, nodes, entity_types, c["name_features"])

    per_seed, hypotheses = [], []
    for seed in c["seeds"]:
        split = split_links(links, known, len(nodes), c, seed)
        z, epoch = train_gcn(x, split, c, seed)
        seen = {n for p in split["train"] for n in p}
        test = split["test"]
        per_seed.append({"seed": seed, "best_epoch": epoch, "test_links": len(test),
                         "gcn": auc_ap(dot(z, test).numpy(), dot(z, split["test_neg"]).numpy()),
                         "common_neighbours": auc_ap(common_neighbours(split, test), common_neighbours(split, split["test_neg"])),
                         "test_links_with_a_common_neighbour": float((common_neighbours(split, test) > 0).mean()),
                         "checks": sanity_checks(x, split, c, seed)})
        if seed == c["seeds"][0]:         # new-link suggestions come from the first seed only
            ok = torch.tensor([not is_generic(g.nodes[n]["name"]) and i in seen for i, n in enumerate(nodes)])
            scores = torch.triu(z @ z.t(), diagonal=1)
            scores[~ok] = scores[:, ~ok] = -torch.inf
            scores[torch.tril(torch.ones_like(scores)).bool()] = -torch.inf
            for a, b in known | links | set(split["validation_neg"]) | set(split["test_neg"]):
                scores[a, b] = -torch.inf
            for k in scores.flatten().topk(c["hypotheses"]).indices.tolist():
                a, b = nodes[k // len(nodes)], nodes[k % len(nodes)]
                hypotheses.append({"status": "UNVERIFIED HYPOTHESIS", "entity_a": g.nodes[a]["name"], "type_a": g.nodes[a]["type"],
                                   "entity_b": g.nodes[b]["name"], "type_b": g.nodes[b]["type"], "gcn_score": round(torch.sigmoid(scores.flatten()[k]).item(), 4),
                                   "id_a": a, "id_b": b})

    def spread(method, metric):
        v = [s[method][metric] for s in per_seed]
        return {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))}
    parts = sorted((len(p) for p in nx.connected_components(g)), reverse=True)
    summary = {
        "graph": {"entities": len(nodes), "links": len(links), "separate_parts": len(parts), "largest_part": parts[0],
                  "entities_with_one_link": sum(d == 1 for _, d in g.degree()) / len(nodes),
                  "links_with_a_common_neighbour": sum(bool(set(g[a]) & set(g[b])) for a, b in g.edges) / len(links),
                  "average_links_per_entity": 2 * len(links) / len(nodes)},
        "results": {m: {k: spread(m, k) for k in ("roc_auc", "average_precision")} for m in ("gcn", "common_neighbours")},
        "test_links_with_a_common_neighbour": float(np.mean([s["test_links_with_a_common_neighbour"] for s in per_seed])),
        "checks": {k: spread("checks", k) for k in per_seed[0]["checks"]},
        "seeds_where_gcn_wins": {k: sum(s["gcn"][k] > s["common_neighbours"][k] for s in per_seed) for k in ("roc_auc", "average_precision")},
        "per_seed": per_seed}
    data.save_json(summary, out / "summary.json")
    with open(out / "hypotheses.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(hypotheses[0]))
        w.writeheader()
        w.writerows(hypotheses)
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
