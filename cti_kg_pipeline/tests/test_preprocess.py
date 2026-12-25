import pytest

from src import data, preprocess as pp

CFG = data.load_config()
EXAMPLES, LABELS = pp.build_examples(CFG)
NAMES = pp.tag_names(LABELS["entity_types"])
TAG_IDS = {n: i for i, n in enumerate(NAMES)}


@pytest.fixture(scope="module", params=list(CFG["models"]))
def tokenizer(request):
    return pp.load_tokenizer(CFG["models"][request.param])


def round_trip(text, mentions, tok):
    enc = pp.encode(text, tok, 512, mentions, TAG_IDS)
    return pp.decode(["O" if i < 0 else NAMES[i] for i in enc["labels"]], enc["offsets"], text)


def test_every_real_mention_survives_both_tokenizers(tokenizer):
    for e in EXAMPLES:
        got = [(s["start"], s["end"], s["type"]) for s in round_trip(e["text"], e["mentions"], tokenizer)]
        assert got == [(m["start"], m["end"], m["type"]) for m in e["mentions"]], e["report_id"]


@pytest.mark.parametrize("text, name", [
    ("They hit the Democratic National Committee (DNC). Then left.", "Democratic National Committee (DNC)"),
    ("Google\u2019s \u201cLockBit\u201d, was used.", "LockBit"), ("Victims in the U.S. were hit.", "U.S."),
    ("Signed by CyberLink Corp., a software firm.", "CyberLink Corp."), ("Run by  Turkey -  Tubitak. Then", "Turkey -  Tubitak")])
def test_tricky_punctuation(tokenizer, text, name):
    a = text.index(name)
    spans = round_trip(text, [{"start": a, "end": a + len(name), "type": "Organization"}], tokenizer)
    assert [s["text"] for s in spans] == [name]


def test_long_reports_raise_instead_of_being_cut(tokenizer):
    with pytest.raises(ValueError):
        pp.encode("word " * 600, tokenizer, 512)


def test_no_triple_disappears():
    reports, _, _ = data.load_reports(data.ROOT / CFG["dataset"]["raw_dir"])
    for e in EXAMPLES:
        assert len(e["triples"]) + len(e["unusable"]) == len(reports[e["report_id"]]["explicit_triplets"])


def example(triples, unknown=()):
    text = "Emotet hit Acme. Emotet again."
    spans = [(0, 6, 0), (11, 15, 1), (17, 23, 0)]
    return {"text": text, "triples": triples, "unknown_pairs": list(unknown),
            "mentions": [{"start": a, "end": b, "text": text[a:b], "type": "Malware", "entity_id": i} for a, b, i in spans]}


def test_pair_labels_use_closest_mentions_and_direction():
    rows = pp.label_pairs(example([[0, "TARGETS", 1]]))
    assert [r for r in rows if r[2] != pp.NO_RELATION] == [(2, 1, "TARGETS")]
    assert (1, 0, pp.NO_RELATION) in rows and (0, 1, pp.NO_RELATION) not in rows


def test_unknown_relations_are_never_negatives():
    rows = pp.label_pairs(example([], [[0, 1]]))
    assert {(r[0], r[1]) for r in rows} == {(1, 0), (1, 2)}
