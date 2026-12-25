"""Metric, selection and test-lock checks. A tiny random model is used, so no download is needed."""
import pytest
import torch
from transformers import BertConfig, BertModel

from src import data, metrics, preprocess as pp, train
from src.model import Extractor

CFG = data.load_config()


def mention(a, b, kind="Malware", entity=None):
    return {"start": a, "end": b, "text": f"t{a}", "type": kind, "entity_id": entity}


GOLD = {"mentions": [mention(0, 5, entity=0), mention(10, 15, entity=1), mention(20, 25, entity=0)], "triples": [[0, "USES", 1]]}


def predicted(mentions, *relations):
    return {"mentions": mentions, "relations": [{"subject": s, "relation": r, "object": o, "confidence": c} for s, r, o, c in relations]}


def f1(p, threshold=0.5):
    return metrics.score([GOLD], [p], threshold)


def test_perfect_prediction_scores_one():
    s = f1(predicted([mention(0, 5), mention(10, 15), mention(20, 25)], (0, "USES", 1, 0.9)))
    assert s["entity"]["f1"] == s["triple"]["f1"] == 1


def test_hand_computed_scores():
    s = f1(predicted([mention(0, 5), mention(10, 14)], (0, "USES", 1, 0.9)))
    assert (s["entity"]["precision"], s["entity"]["recall"]) == (1 / 2, 1 / 3)
    assert s["triple"]["f1"] == 0                       # one wrong boundary makes the triple wrong


@pytest.mark.parametrize("mentions, relation", [
    ([mention(0, 5), mention(10, 15)], (1, "USES", 0, 0.9)),             # wrong direction
    ([mention(0, 5), mention(10, 15)], (0, "TARGETS", 1, 0.9)),          # wrong relation
    ([mention(0, 5, "Tool"), mention(10, 15)], (0, "USES", 1, 0.9)),     # wrong type
    ([mention(0, 5), mention(10, 15)], (0, "USES", 1, 0.4))])            # below the threshold
def test_wrong_triples_do_not_count(mentions, relation):
    assert f1(predicted(mentions, relation))["triple"]["correct"] == 0


def test_repeated_fact_counts_once():
    s = f1(predicted([mention(0, 5), mention(10, 15), mention(20, 25)], (0, "USES", 1, 0.9), (2, "USES", 1, 0.8)))
    assert (s["triple"]["correct"], s["triple"]["predicted"]) == (1, 1)


def result(model, triple, entity):
    return {"model": model, "validation": {"triple": {"f1": triple}, "entity": {"f1": entity}}}


def test_selection_rule_and_tie_break():
    assert train.select([result("a", .5, .9), result("b", .6, .1)])[1] == "b"
    assert train.select([result("a", .5, .6), result("b", .5, .7)])[1] == "b"


def test_test_set_is_locked_before_selection(tmp_path):
    with pytest.raises(RuntimeError, match="locked"):
        train.evaluate_test({**CFG, "output_dir": str(tmp_path)})


def test_smoke_test_never_touches_validation_or_test_reports():
    splits, _ = train.load_splits(train.smoke_config(CFG))
    assert all(e["split"] == "train" for part in splits.values() for e in part)


def test_negative_pairs_are_repeatable():
    e = train.load_splits(CFG)[0]["train"][0]
    assert train.sample_pairs(e, 5, 43) == train.sample_pairs(e, 5, 43) != train.sample_pairs(e, 5, 44)


def test_model_learns_one_report_end_to_end():
    """If the model cannot memorise a single report, the loss, heads or decoding are broken."""
    torch.manual_seed(0)
    text = "Emotet uses Mimikatz against Acme"
    words = [(0, 6), (7, 11), (12, 20), (21, 28), (29, 33)]
    kinds = [(0, "Malware"), (2, "Tool"), (4, "Organization")]
    m = [{"start": words[i][0], "end": words[i][1], "text": text[slice(*words[i])], "type": k, "entity_id": n} for n, (i, k) in enumerate(kinds)]
    example = {"report_id": "x", "text": text, "mentions": m, "triples": [[0, "USES", 1], [0, "TARGETS", 2]], "unknown_pairs": []}
    encoder = BertModel(BertConfig(vocab_size=10, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64), add_pooling_layer=False)
    model = Extractor(encoder, ["Malware", "Organization", "Tool"], ["TARGETS", "USES"], 0.0)
    ids = {n: i for i, n in enumerate(model.tags)}
    enc = {"input_ids": [1, 2, 3, 4, 5, 6, 7], "offsets": [(0, 0)] + words + [(0, 0)],
           "labels": [-100, ids["B-Malware"], 0, ids["B-Tool"], 0, ids["B-Organization"], -100]}
    optimizer = torch.optim.Adam(model.parameters(), 0.01)
    model.train()
    for _ in range(60):
        optimizer.zero_grad()
        train.report_loss(model, model.encode([enc])[0], enc, example, pp.label_pairs(example)).backward()
        optimizer.step()
    s = metrics.score([example], [model.predict(text, enc)], 0.5)
    assert s["entity"]["f1"] == s["triple"]["f1"] == 1
