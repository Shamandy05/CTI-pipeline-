import json

import pytest

from src import data, graph, report


def m(a, b, kind, entity=None, text=None):
    return {"start": a, "end": b, "type": kind, "entity_id": entity, "text": text or f"t{a}"}


GOLD = {"mentions": [m(0, 5, "Malware", 0), m(10, 15, "Tool", 1), m(20, 25, "Attacker", 2), m(30, 35, "Location", 3)],
        "triples": [[0, "USES", 1], [2, "USES", 0], [2, "LOCATED_IN", 3]], "unknown_pairs": []}


def test_every_annotated_name_gets_one_fate():
    p = {"mentions": [m(0, 5, "Malware"), m(10, 14, "Tool"), m(20, 25, "Malware")]}
    e = report.entity_errors([GOLD], [p])
    assert e["Malware"]["correct"] == e["Tool"]["wrong boundary"] == e["Attacker"]["wrong type"] == e["Location"]["missed"] == 1
    assert sum(sum(c.values()) for c in e.values()) == len(GOLD["mentions"])


def test_triple_errors_are_explained():
    p = {"mentions": [m(0, 5, "Malware"), m(10, 15, "Tool"), m(20, 25, "Attacker")],
         "relations": [{"subject": s, "relation": r, "object": o, "confidence": .9} for s, r, o in [(0, "DELIVERS", 1), (0, "USES", 2), (1, "USES", 2)]]}
    e = report.triple_errors([GOLD], [p], 0.5)
    assert e["predicted"] == {"right names, wrong relation": 1, "right names, wrong direction": 1, "right names, but no relation is annotated": 1}
    assert e["annotated"] == {"wrong relation": 1, "wrong direction": 1, "a name was missed or not exact": 1}
    assert e["confused"] == {"USES predicted as DELIVERS": 1}


def test_real_report_agrees_with_the_scores_and_guesses_stay_out_of_the_graph():
    base = data.ROOT / "outputs"
    if not (base / "report" / "report.json").exists():
        pytest.skip("report not built yet")
    r, scores = (json.loads((base / f).read_text(encoding="utf-8")) for f in ("report/report.json", "extraction/test_scores.json"))
    for key, e in r["errors_on_test"].items():
        s = scores[key]
        assert sum(c["correct"] for c in e["entities"].values()) == s["entity"]["correct"]
        assert e["triples"]["predicted"]["correct"] == e["triples"]["annotated"]["found"] == s["triple"]["correct"]
        assert sum(e["triples"]["predicted"].values()) == s["triple"]["predicted"]
        assert sum(e["triples"]["annotated"].values()) == s["triple"]["gold"]
    assert r["graph_quality"]["edges_with_valid_source"] == 1
    assert "HYPOTHESIS" not in (base / "graph" / "graph.json").read_text(encoding="utf-8")
    assert all(d["sources"] for *_, d in graph.load_graph(base / "graph").edges(data=True))
