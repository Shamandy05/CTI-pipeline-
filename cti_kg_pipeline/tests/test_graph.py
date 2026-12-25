import copy

import pytest

from src import data, graph, preprocess as pp
from src.normalise import Merger, compare_with_annotations

LABELS = pp.load_frozen()[1]
TEXT = "Intro here. Cuba ransomware uses Mimikatz. The end."
TEXTS = {"r1": TEXT, "r2": TEXT}
USUAL = {("Malware", "USES", "Tool")}


def ids(*names, kind="Malware", report="r1"):
    m = Merger([(report, kind, n) for n in names])
    return [m.entity_id(report, kind, n)[0] for n in names]


@pytest.mark.parametrize("a, b, kind", [
    ("COLDRIVER", "Coldriver", "Attacker"), ("Cuba", "the Cuba ransomware", "Malware"),
    ("CVE-2023-0669", "a zero-day vulnerability (CVE-2023-0669)", "Vulnerability"),
    ("Threat Analysis Group (TAG)", "TAG", "Organization"), ("Threat Actor", "threat actors", "Attacker")])
def test_names_that_must_merge(a, b, kind):
    x, y = ids(a, b, kind=kind)
    assert x == y


@pytest.mark.parametrize("a, b, kind", [
    ("Cuba ransomware", "Conti ransomware", "Malware"), ("two flaws (CVE-2023-1111 and CVE-2023-2222)", "CVE-2023-1111", "Vulnerability"),
    ("APT28", "APT29", "Attacker")])
def test_names_that_must_not_merge(a, b, kind):
    x, y = ids(a, b, kind=kind)
    assert x != y


def test_types_and_generic_names_stay_apart():
    m = Merger([])
    assert m.entity_id("r1", "Malware", "Cuba")[0] != m.entity_id("r1", "Attacker", "Cuba")[0]
    assert m.entity_id("r1", "Attacker", "attackers")[0] != m.entity_id("r2", "Attacker", "attackers")[0]
    assert m.entity_id("r1", "Malware", "Cuba")[0] == m.entity_id("r2", "Malware", "Cuba")[0]


def test_acronym_with_two_meanings_is_not_merged():
    m = Merger([("r", "Tool", "Secure Remote Access (SRA)"), ("r", "Tool", "Simple Report Agent (SRA)")])
    assert m.unclear_acronyms and m.entity_id("r", "Tool", "SRA")[0] == "Tool:sra"


def test_merge_scores_by_hand():
    r = {"entities": [{"entity_id": 0, "entity_name": "Cuba", "entity_type": "Malware", "mentions": ["Cuba ransomware", "the strain X9"]}]}
    s = compare_with_annotations([("r", r)], {"Malware": "Malware"})
    assert (s["correct"], s["predicted"], s["gold"]) == (1, 1, 3)


def row(report="r1", relation="USES", confidence=0.95, **changes):
    s, o = TEXT.index("Cuba ransomware"), TEXT.index("Mimikatz")
    a, b = graph.evidence_span(TEXT, s, o + 8)
    return {"report_id": report, "split": "train", "subject": "Cuba ransomware", "subject_type": "Malware", "relation": relation, "object": "Mimikatz",
            "object_type": "Tool", "confidence": confidence, "subject_start": s, "subject_end": s + 15, "object_start": o, "object_end": o + 8,
            "evidence_start": a, "evidence_end": b, "evidence": TEXT[a:b], **changes}


def build(*rows):
    return graph.build_graph(list(rows), 0.7, 0.9, TEXTS, LABELS, USUAL)


def test_evidence_is_the_whole_sentence():
    assert row()["evidence"] == "Cuba ransomware uses Mimikatz."


def test_same_fact_in_two_reports_is_one_edge_with_two_sources():
    g, _, _, counts = build(row("r1"), row("r2", confidence=0.8))
    (s, o, relation, d), = g.edges(keys=True, data=True)
    assert (s, relation, o) == ("Malware:cuba", "USES", "Tool:mimikatz")
    assert [x["report_id"] for x in d["sources"]] == ["r1", "r2"] and d["confidence"] == 0.95 and not d["needs_review"]
    assert graph.validate_graph(g, TEXTS, LABELS) == []


@pytest.mark.parametrize("changes, reason", [
    ({"relation": "LIKES"}, "relation not allowed"), ({"subject": ""}, "missing field"),
    ({"object_type": "Person"}, "entity type not allowed"), ({"object_start": 0}, "offsets do not match the text")])
def test_bad_triples_are_rejected_with_a_reason(changes, reason):
    g, rejected, _, _ = build(row(**changes))
    assert len(g) == 0 and rejected[0]["reason"] == reason


def test_names_cut_inside_a_word_are_rejected():
    o = TEXT.index("Mimikatz")
    g, rejected, _, _ = build(row(object="imikatz", object_start=o + 1))
    assert len(g) == 0 and rejected[0]["reason"].startswith("broken name")
    assert graph.broken_name("a ) b", 2, 3) and not graph.broken_name("in U.S. now", 3, 7)


def test_every_claimed_triple_is_counted_once():
    rows = [row(), row(confidence=0.8), row(relation="TARGETS", confidence=0.75), row("r2"), row(relation="LIKES"), row(relation="LIKES", confidence=0.2)]
    g, rejected, _, c = build(*rows)
    assert c["claimed by the model"] == 5 and c["below the confidence threshold"] == 1
    assert c["claimed by the model"] == g.number_of_edges() + len(rejected) + c["repeats in the same report"] + c["same fact in another report"]


def test_low_confidence_and_unusual_types_are_flagged():
    _, _, review, _ = build(row(confidence=0.75))
    assert review[0]["reason"] == "low confidence"
    _, _, review, _ = build(row(relation="TARGETS"))
    assert "never seen" in review[0]["reason"]
    assert build(row(confidence=0.5))[0].number_of_edges() == 0


def test_validation_notices_damage():
    g = build(row())[0]
    for damage in ("sources", "evidence", "loop"):
        bad = copy.deepcopy(g)
        edge = next(iter(bad.edges(data=True)))[2]
        if damage == "sources":
            edge["sources"] = []
        elif damage == "evidence":
            edge["sources"][0]["evidence"] = "invented text"
        else:
            bad.add_edge("Malware:cuba", "Malware:cuba", "USES", sources=edge["sources"])
        assert graph.validate_graph(bad, TEXTS, LABELS)


def test_real_graph_file_is_valid_and_traceable():
    folder = data.ROOT / "outputs" / "graph"
    if not (folder / "graph.json").exists():
        pytest.skip("graph not built yet")
    examples, _ = pp.build_examples(data.load_config())
    g = graph.load_graph(folder)
    assert g.is_directed() and g.number_of_edges() > 0
    assert graph.validate_graph(g, {e["report_id"]: e["text"] for e in examples}, LABELS) == []
