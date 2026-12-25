"""Rules that turn CTINexus raw types and free-text relation phrases into a small label set.

The rules were refined by reading phrases from the TRAINING reports only.
"""
import re

from src.align import normalise


def map_entity_type(raw):
    """'Malware Characteristic:Behavior' -> 'Malware Characteristic'. Unusable types -> None."""
    parent = str(raw).split(":")[0].strip()
    return None if parent.lower().startswith("this entity cannot") else parent


# Checked in order; the first match wins. Opening verbs and clear phrases come before keywords,
# so "allows attackers to" is ENABLES and not TARGETS (it contains the word "attack").
RELATION_RULES = [
    ("USES", r"\b(?:via|through|using)$"),
    ("USES", r"^(?:(?:is|are|has|have|also|likely) )*(?:uses?|using|utiliz\w+|leverag\w+|employ\w*|relies|rely)\b"),
    ("USES", r"^used(?! (?:to|in|for|by|between|as)\b)"),
    ("ENABLES", r"^(?:allow\w*|enabl\w*|lets?|gives?|grant\w*)\b"),
    ("DELIVERS", r"^(?:deploy\w*|deliver\w*|drop\w*|install\w*|distribut\w*)\b"),
    ("IS_A", r"\b(?:described as|label+ed|categori[sz]ed|classified|(?:acts?|functions?|serves?) as)\b"),
    ("ALIAS_OF", r"\b(?:known as|aka|tracked as|detected as|dubbed|referred to as|called|named|identified as|calls itself|rebranded|branded themselves)\b"),
    ("PATCHES", r"\b(?:patch\w*|fix\w*|mitigat\w*|remediat\w*|address\w*|resolv\w*|prevent\w*|protect\w*|security updates?|workaround|hotfix)\b"),
    ("EXPLOITS", r"\b(?:exploit\w*|abus\w*|weaponi[sz]\w*|tak\w+ advantage)\b"),
    ("LOCATED_IN", r"\b(?:locat\w*|based in|resid\w*|headquarter\w*|originat\w*|(?:is|are) from)\b"),
    ("OCCURRED_AT", r"\b(?:since|occurr\w*|began|beginning|started|emerged|came to light|first (?:observed|seen|documented|identified|discovered|detected|appeared|reported|spotted)|(?:observed|discovered|released|published|disclosed|detected) (?:in|on))\b"),
    ("AFFECTS", r"\b(?:affect\w*|impact\w*|vulnerab\w*|present in|exists? in|found in|expos\w*)\b"),
    ("STEALS", r"\b(?:steal\w*|stole\w*|exfiltrat\w*|harvest\w*|collect\w*|gather\w*|leak\w*|captur\w*|extracts?|acquir\w*|access\w*|retriev\w*)\b"),
    ("DELIVERS", r"\b(?:deliver\w*|deploy\w*|drop\w*|distribut\w*|download\w*|install\w*|load\w*|spread\w*|propagat\w*|push\w*|inject\w*|launch\w*|execut\w*|sends?|sent|plant\w*)\b"),
    ("TARGETS", r"\b(?:target\w*|attack\w*|compromis\w*|breach\w*|infect\w*|victims?|encrypts?|encrypted|infiltrat\w*|impersonat\w*|pose as|hack\w*|disrupt\w*|threaten\w*|extort\w*|focus\w*|lur\w*|trick\w*)\b"),
    ("REPORTS", r"\b(?:report\w*|discover\w*|disclos\w*|observ\w*|identif\w*|uncover\w*|detect\w*|publish\w*|warn\w*|analy[sz]\w*|track\w*|document\w*|announc\w*|releas\w*|investigat\w*|notif\w*|urg\w*|monitor\w*)\b"),
    ("ASSOCIATED_WITH", r"\b(?:attribut\w*|link\w*|associat\w*|affiliat\w*|connect\w*|related|tied|belong\w*|supports?|supported|supporting|backed|behind|operated by|run by|owned|overlap\w*|shar(?:e|es|ed|ing)|part of|develop\w*|creat\w*|responsibility for)\b"),
    ("ENABLES", r"\b(?:allow\w*|enabl\w*|lead\w*|led|result\w*|caus\w*|grant\w*|gain\w*|bypass\w*|trigger\w*|provid\w*|offer\w*|used (?:to|for)|can|could|may|perform\w*|conduct\w*|carried out)\b"),
    ("USES", r"\b(?:use|uses|used|using|utiliz\w*|leverag\w*|employ\w*|relied|written in|switched to|runs on|combine)\b"),
    ("HAS_PART", r"\b(?:includ\w*|contain\w*|has|have|had|consists? of|compris\w*|features?|featured)\b"),
    ("IS_A", r"\b(?:is|are|was|were|variant|type|version)\b"),
]
RELATION_RULES = [(name, re.compile(rx)) for name, rx in RELATION_RULES]
NEGATED = re.compile(r"\b(?:not|never|separate from|unrelated)\b")
PASSIVE = re.compile(r"\b(?:is|are|was|were|been|being|^)\b.*\b(?:\w+ed|run|led|driven|stolen|sent) by$|^\w+ed by$")


def map_relation(phrase):
    """Return (class or None, inverted). Inverted means: swap subject and object.

    None means the phrase is outside our label set, or it denies a relation.
    """
    p = normalise(phrase)
    if NEGATED.search(p):
        return None, False
    for name, rx in RELATION_RULES:
        if rx.search(p):
            return name, bool(PASSIVE.search(p)) and name != "ALIAS_OF"
    return None, False
