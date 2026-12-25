import copy
import json

import pytest

from src import data, pilot
from src.align import align_report, find_all, locate
from src.labels import map_entity_type, map_relation

CFG = data.load_config()
REPORTS, CHECKSUMS, INVALID = data.load_reports(data.ROOT / CFG["dataset"]["raw_dir"])


def make(text, *entities):
    return {"text": text, "explicit_triplets": [], "implicit_triplets": [],
            "entities": [{"entity_id": i, "entity_name": n, "entity_type": "Malware", "mentions": list(m)}
                         for i, (n, m) in enumerate(entities)]}


def test_curly_quotes_keep_original_offsets():
    text = "Google\u2019s team found it."
    assert locate("Google's team", text) == ("exact", [(0, 13)])


def test_whole_words_only():
    assert find_all("Conti", "Continental and Conti") == [(16, 21)]


def test_short_names_do_not_ignore_case():
    assert locate("US", "contact us today")[0] == "failed"


def test_failures_and_ambiguity_are_logged():
    _, log = align_report("r", make("Emotet and Emotet", ("Emotet", []), ("Ghost", [])))
    assert [(x["name"], x["method"], x["ambiguous"]) for x in log] == [("Emotet", "exact", True), ("Ghost", "failed", False)]


def test_longest_span_wins_and_loss_is_logged():
    mentions, log = align_report("r", make("Cuba ransomware spread", ("Cuba", []), ("Cuba ransomware", [])))
    assert [m["text"] for m in mentions] == ["Cuba ransomware"]
    assert log[0]["removed_by_overlap"] == 1


def test_real_mentions_match_text_and_do_not_overlap():
    for rid, r in REPORTS.items():
        mentions, log = align_report(rid, r)
        assert len(log) == sum(1 + len(e["mentions"]) for e in r["entities"])
        for m in mentions:
            assert r["text"][m["start"]:m["end"]] == m["text"]
        assert all(a["end"] <= b["start"] for a, b in zip(mentions, mentions[1:]))


@pytest.mark.parametrize("phrase, expected", [
    ("targets", ("TARGETS", False)), ("allows attackers to", ("ENABLES", False)),
    ("is distributed via", ("USES", False)), ("was exploited by", ("EXPLOITS", True)),
    ("does not affect", (None, False)), ("is also known as", ("ALIAS_OF", False)),
    ("initially extorted victims by", ("TARGETS", False)), ("demanded", (None, False))])
def test_relation_rules(phrase, expected):
    assert map_relation(phrase) == expected


def test_entity_types():
    assert map_entity_type("Malware Characteristic:Behavior") == "Malware Characteristic"
    assert map_entity_type("This entity cannot be classified into any of the existing types") is None


def test_duplicates_are_grouped():
    base = " ".join(f"word{i}" for i in range(50))
    r = {"a": {"text": base}, "b": {"text": base + " extra"}, "c": {"text": "something else entirely in this report"}}
    groups, _, _ = data.group_duplicates(r, 5, 0.5)
    assert ["a", "b"] in groups and ["c"] in groups


def test_frozen_split_has_no_leakage():
    m = json.loads((pilot.FROZEN / "split_manifest.json").read_text(encoding="utf-8"))
    parts = [set(v) for v in m["splits"].values()]
    assert sum(map(len, parts)) == len(set.union(*parts)) == len(REPORTS)
    where = {k: n for n, ids in m["splits"].items() for k in ids}
    assert all(where[p["a"]] == where[p["b"]] for p in m["duplicate_pairs"] + m["related_pairs"])


def test_excerpts_of_one_article_are_related():
    r = {"flax": {"text": "one two three four five six"}, "flax_1": {"text": "completely different words appear in here"},
         "other": {"text": "nothing shared with any of the rest"}}
    assert [(p["a"], p["b"]) for p in data.find_related(r, 5, 0.1)] == [("flax", "flax_1")]


def test_related_chains_end_in_one_split():
    split = {"train": ["a"], "validation": ["b"], "test": ["c"]}
    new, _ = data.keep_related_together(split, [{"a": "b", "b": "c"}, {"a": "a", "b": "b"}])
    assert new == {"train": ["a", "b", "c"], "validation": [], "test": []}


def test_validation_catches_bad_records():
    r = copy.deepcopy(next(iter(REPORTS.values())))
    assert data.validate_report(r) == []
    del r["text"]
    assert data.validate_report(r)


def test_frozen_files_cannot_change(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "FROZEN", tmp_path)
    pilot.freeze({"x": 1}, "f.json")
    pilot.freeze({"x": 1}, "f.json")
    with pytest.raises(RuntimeError):
        pilot.freeze({"x": 2}, "f.json")
