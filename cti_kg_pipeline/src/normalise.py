"""Rule-based name merging. Names are only ever merged inside the same entity type."""
import re
from collections import defaultdict

from src.align import ARTICLE, CHARS

CVE = re.compile(r"\bcve-\d{4}-\d{4,7}\b", re.I)
ACRONYM = re.compile(r"^(.{4,}?)\s*\(([A-Za-z0-9&.-]{2,10})\)$")
# Words that describe what something is, not which one it is: "Cuba ransomware" -> "Cuba".
DESCRIPTORS = {
    "Malware": {"ransomware", "malware", "backdoor", "trojan", "spyware", "botnet", "loader", "worm", "rat", "infostealer", "stealer"},
    "Attacker": {"group", "gang", "actor", "actors", "operators", "hackers", "apt"},
    "Tool": {"tool", "tools", "utility", "framework"},
}
# A name made ONLY of these words does not identify anyone, so it is never merged across reports.
GENERIC = set("""a an the this these its their other various multiple several many some new unknown malicious remote
attacker attackers actor actors threat hacker hackers group groups gang operator operators adversary adversaries criminal
criminals cybercriminals affiliate affiliates malware ransomware backdoor backdoors trojan spyware payload payloads variant
variants family tool tools script scripts file files document documents email emails attachment link website site server servers
system systems network networks device devices computer machine machines endpoint host hosts service services software
application applications app vulnerability vulnerabilities flaw flaws bug bugs exploit exploits zero day zero-day campaign
campaigns attack attacks activity operation operations user users victim victims target targets customer customers
organization organizations organisation organisations company companies government governments agency agencies entity entities
researcher researchers security expert experts data information credential credentials password passwords account accounts
code command commands execution access privilege privileges custom""".split()) | set().union(*DESCRIPTORS.values())


def clean(name):
    s = ARTICLE.sub("", str(name).translate(CHARS).strip()).lower()
    s = re.sub(r"'s\b", "", s)
    s = re.sub(r"(?<=\w)[-_/](?=\w)", " ", s)
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.$%:\\@&+#-]", " ", s)).strip(" .:-")


def is_generic(name):
    words = clean(name).split()
    return not words or all(w in GENERIC for w in words)


def basic_key(name, kind):
    """The rule that decides a name's merge key, and the key itself."""
    ids = {c.upper() for c in CVE.findall(str(name))}
    if kind == "Vulnerability" and len(ids) == 1:
        return ids.pop(), "cve"
    key = clean(name)
    words = key.split()
    while len(words) > 1 and words[-1] in DESCRIPTORS.get(kind, ()):
        words.pop()
    short = " ".join(words)
    if short != key and not is_generic(short):
        return short, "descriptor"
    return key, "spelling"


class Merger:
    """Learns acronyms from the names it is given, then assigns one canonical id per entity."""

    def __init__(self, names):
        """names: list of (report_id, entity type, name)."""
        long_forms = defaultdict(set)
        for report_id, kind, name in names:
            m = ACRONYM.match(str(name).strip())
            if m and not CVE.search(str(name)):
                long_forms[(report_id, kind, clean(m[2]))].add(clean(m[1]))
        # An acronym with two meanings in one report is not merged; it goes to review.
        self.acronyms = {k: next(iter(v)) for k, v in long_forms.items() if len(v) == 1}
        self.unclear_acronyms = {k: sorted(v) for k, v in long_forms.items() if len(v) > 1}

    def entity_id(self, report_id, kind, name):
        """Return (canonical id, rule)."""
        prefix = kind.replace(" ", "")
        if is_generic(name):
            key = re.sub(r"s$", "", clean(name)) or "unnamed"        # "threat actors" = "threat actor"
            return f"{prefix}:{key}@{report_id}", "generic"
        m = ACRONYM.match(str(name).strip())
        if m and not CVE.search(str(name)) and (report_id, kind, clean(m[2])) in self.acronyms:
            return f"{prefix}:{clean(m[1])}", "acronym"
        key, rule = basic_key(name, kind)
        if (report_id, kind, key) in self.acronyms:
            return f"{prefix}:{self.acronyms[(report_id, kind, key)]}", "acronym"
        return f"{prefix}:{key}", rule


def compare_with_annotations(reports, entity_types):
    """Pairs of different annotated names in one report: do our rules and CTINexus agree on merging?

    reports: list of (report_id, raw report). CTINexus only aligns names inside a report, so
    merges ACROSS reports cannot be checked this way.
    """
    both = ours_only = theirs_only = 0
    wrong, missed = [], []
    for report_id, r in reports:
        names = {}
        for e in r["entities"]:
            kind = entity_types.get(e["entity_type"])
            for n in [e["entity_name"]] + e["mentions"]:
                if kind:
                    names.setdefault((kind, str(n)), e["entity_id"])
        merger = Merger([(report_id, k, n) for k, n in names])
        items = [(k, n, g, merger.entity_id(report_id, k, n)[0]) for (k, n), g in names.items()]
        for i, a in enumerate(items):
            for b in items[i + 1:]:
                gold, ours = a[2] == b[2], a[3] == b[3]
                both += gold and ours
                if ours and not gold:
                    ours_only += 1
                    wrong.append((report_id, a[1], b[1]))
                if gold and not ours:
                    theirs_only += 1
                    missed.append((report_id, a[1], b[1]))
    from src.metrics import prf
    return {**prf(both, both + ours_only, both + theirs_only), "wrong_merges": wrong, "missed_merges": missed}
