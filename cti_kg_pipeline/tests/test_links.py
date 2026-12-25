import copy

import numpy as np
import pytest
import torch

from src import data, links as L

CFG = data.load_config()
C = {**CFG["link_prediction"], "max_epochs": 4}
G, KNOWN, TYPES = L.annotated_graph(CFG)
NODES = sorted(G)
INDEX = {n: i for i, n in enumerate(NODES)}


def pair(a, b):
    return min(INDEX[a], INDEX[b]), max(INDEX[a], INDEX[b])


LINKS = {pair(a, b) for a, b in G.edges}
KNOWN_PAIRS = {pair(*p) for p in KNOWN if all(n in INDEX for n in p)}
X = L.node_features(G, NODES, TYPES, 64)


def split(seed=0):
    return L.split_links(LINKS, KNOWN_PAIRS, len(NODES), C, seed)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_hidden_pairs_never_enter_message_passing_in_either_direction(seed):
    s = split(seed)
    used = {tuple(e) for e in L.message_edges(s).t().tolist()}
    for part in ("validation", "test", "validation_neg", "test_neg"):
        for a, b in s[part]:
            assert (a, b) not in used and (b, a) not in used
    assert used == {(a, b) for a, b in s["train"]} | {(b, a) for a, b in s["train"]}


def test_parts_do_not_overlap_and_non_links_are_not_annotated():
    s = split()
    parts = [set(v) for v in s.values()]
    assert sum(map(len, parts)) == len(set.union(*parts))
    assert not (set(s["validation_neg"]) | set(s["test_neg"])) & (LINKS | KNOWN_PAIRS)
    assert len(s["test"]) == len(s["test_neg"]) and len(s["validation"]) == len(s["validation_neg"])


def test_embeddings_do_not_change_when_test_answers_are_swapped():
    """If swapping which test pairs are real changes the embeddings, the answers have leaked."""
    s = split()
    swapped = {**copy.deepcopy(s), "test": s["test_neg"], "test_neg": s["test"]}
    a, b = L.train_gcn(X, s, C, 0), L.train_gcn(X, swapped, C, 0)
    assert torch.equal(a[0], b[0]) and a[1] == b[1]


def test_features_ignore_links():
    without = G.copy()
    without.remove_edges_from(list(G.edges))
    assert torch.equal(X, L.node_features(without, NODES, TYPES, 64))


def test_baseline_counts_training_links_only():
    s = {"train": [(0, 1), (1, 2)], "test": [(0, 2), (2, 3)]}
    assert L.common_neighbours(s, [(0, 2), (0, 1), (2, 3)]).tolist() == [1, 0, 0]


def test_metrics_by_hand():
    assert L.auc_ap(np.array([3., 2.]), np.array([1., 0.])) == {"roc_auc": 1.0, "average_precision": 1.0}
    assert L.auc_ap(np.zeros(2), np.zeros(2)) == {"roc_auc": 0.5, "average_precision": 0.5}


def test_same_seed_gives_same_split():
    assert split(3) == split(3) != split(4)
