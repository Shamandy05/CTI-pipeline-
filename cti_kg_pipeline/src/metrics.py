"""Strict micro scores for entities and end-to-end triples."""


def prf(tp, predicted, gold):
    p = tp / predicted if predicted else 0.0
    r = tp / gold if gold else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "correct": tp, "predicted": predicted, "gold": gold}


def entity_set(mentions):
    """An entity is correct only if start, end and type all match."""
    return {(m["start"], m["end"], m["type"]) for m in mentions}


def triple_set(predictions, example, threshold):
    """Predicted triples for one report, written with gold entity ids so they can be compared.

    A predicted name takes a gold entity's id only if its exact span AND type are correct.
    Any other name keeps its own text as its id, so it can never match a gold triple.
    One relation is kept per ordered pair of entities: the most confident one.
    """
    ids = {(m["start"], m["end"], m["type"]): m["entity_id"] for m in example["mentions"]}

    def key(m):
        return ids.get((m["start"], m["end"], m["type"]), ("wrong", m["text"].lower(), m["type"]))
    best = {}
    for r in predictions["relations"]:
        s, o = key(predictions["mentions"][r["subject"]]), key(predictions["mentions"][r["object"]])
        if s != o and r["confidence"] >= threshold and r["confidence"] > best.get((s, o), (None, -1))[1]:
            best[(s, o)] = (r["relation"], r["confidence"])
    return {(s, relation, o) for (s, o), (relation, _) in best.items()}


def score(examples, predictions, threshold):
    counts = {"entity": [0, 0, 0], "triple": [0, 0, 0]}
    for e, p in zip(examples, predictions, strict=True):
        for name, found, gold in [("entity", entity_set(p["mentions"]), entity_set(e["mentions"])),
                                  ("triple", triple_set(p, e, threshold), {tuple(t) for t in e["triples"]})]:
            for i, n in enumerate((len(found & gold), len(found), len(gold))):
                counts[name][i] += n
    return {name: prf(*c) for name, c in counts.items()}


def best_threshold(examples, predictions, thresholds):
    """Use on VALIDATION only. Ties go to the lower threshold."""
    scored = [(score(examples, predictions, t), t) for t in thresholds]
    return max(scored, key=lambda x: (x[0]["triple"]["f1"], -x[1]))
