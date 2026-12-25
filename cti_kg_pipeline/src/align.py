"""Find annotated entity names in the report text (CTINexus gives no character offsets)."""
import re

# One-to-one character replacements keep the text length, so offsets stay valid in the original.
CHARS = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-",
                       "\u2014": "-", "\u2011": "-", "\u00a0": " ", "\n": " ", "\t": " ", "\r": " "})
ARTICLE = re.compile(r"^(?:the|an|a)\s+", re.I)


def normalise(s):
    return re.sub(r"\s+", " ", str(s).translate(CHARS)).strip().lower()


def find_all(name, text, ignore_case=False):
    """All whole-word matches of `name`, as (start, end) offsets into `text`."""
    words = str(name).translate(CHARS).split()
    if not words:
        return []
    pattern = r"(?<!\w)" + r"\s+".join(map(re.escape, words)) + r"(?!\w)"
    return [m.span() for m in re.finditer(pattern, text.translate(CHARS), re.I if ignore_case else 0)]


def locate(name, text):
    """Try strict matching first, then looser rules. Returns (method, spans)."""
    spans = find_all(name, text)
    if spans:
        return "exact", spans
    if len(str(name).strip()) > 3:          # avoids matching 'US' to the word 'us'
        spans = find_all(name, text, ignore_case=True)
        if spans:
            return "ignore_case", spans
    short = ARTICLE.sub("", str(name).strip())
    if short != str(name).strip() and len(short) > 3:
        spans = find_all(short, text, ignore_case=True)
        if spans:
            return "without_article", spans
    return "failed", []


def align_report(report_id, report):
    """Return (mentions, log).

    mentions: non-overlapping spans {start, end, text, entity_id, raw_type}
    log: one row for EVERY annotated name or alias, including failures.
    """
    text, candidates, log = report["text"], [], []
    for e in report["entities"]:
        for is_alias, name in [(False, e["entity_name"])] + [(True, m) for m in e["mentions"]]:
            method, spans = locate(name, text)
            row = {"report_id": report_id, "entity_id": e["entity_id"], "name": str(name),
                   "raw_type": e["entity_type"], "is_alias": is_alias, "method": method,
                   "found": len(spans), "ambiguous": len(spans) > 1, "removed_by_overlap": 0}
            log.append(row)
            candidates += [(s, t, is_alias, e, row) for s, t in spans]
    # Overlaps: the longest span wins, then a main name beats an alias. Every loss is logged.
    candidates.sort(key=lambda c: (-(c[1] - c[0]), c[2], c[0]))
    kept = []
    for start, end, _, e, row in candidates:
        clash = [m for m in kept if start < m["end"] and m["start"] < end]
        if clash:
            same = len(clash) == 1 and (clash[0]["start"], clash[0]["end"], clash[0]["entity_id"]) == (start, end, e["entity_id"])
            row["removed_by_overlap"] += not same
            continue
        kept.append({"start": start, "end": end, "text": text[start:end],
                     "entity_id": e["entity_id"], "raw_type": e["entity_type"]})
    return sorted(kept, key=lambda m: m["start"]), log
