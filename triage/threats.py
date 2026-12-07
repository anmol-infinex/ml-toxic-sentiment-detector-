"""Identify explicit, targeted cyber-threat statements and their immediate context."""
import re
from typing import NamedTuple


class Finding(NamedTuple):
    code: str
    title: str
    detail: str
    points: int


# Require a speaker, a verb and a recipient-owned digital asset. A keyword alone
# is too ambiguous: "hack night" and "hack together your website" are benign.
OWNER = r"(?:your|ur|the company's)\s+(?:(?:company|school|team)(?:'s)?\s+)?"
ASSET = r"(?:web\s?sites?|sites?|servers?|accounts?|networks?|systems?|databases?|devices?|laptops?|computers?|phones?|apps?|emails?|files?|data|records?|credentials?|passwords?|photos?|services?|domains?|backups?)"
TARGET = OWNER + ASSET + r"\b"
FUTURE = r"(?:i|we)(?:'ll|\s+(?:will|shall|wanna|want(?:\s+to)?|(?:plan|intend|promise)\s+to|(?:am|are)\s+(?:going\s+to|gonna)|gonna))"
FUTURE += r"|(?:i'm|we're)\s+(?:going\s+to|gonna)"
VERB = r"(?:hack|h4ck|breach|compromise|attack|ddos|disable|destroy|wipe|erase|delete|encrypt|leak|publish|steal|expose|dump|break\s+into|take\s+over|take\s+down|shut\s+down)"
PAST = r"(?:hacked|breached|compromised|attacked|disabled|wiped|deleted|encrypted|leaked|stole|stolen|broken\s+into|broke\s+into|taken\s+over|took\s+over)"
DIRECT = re.compile(rf"\b(?:{FUTURE})\s+(?:(?:definitely|actually|soon|just)\s+)?(?:{VERB}\s+{TARGET}|(?:take|bring|shut)\s+{TARGET}\s+(?:offline|down))", re.I)
ONGOING = re.compile(rf"\b(?:i(?:\s+am|'m)|we(?:\s+are|'re))\s+(?:currently\s+)?(?:hacking|breaching|attacking|wiping|encrypting|leaking|taking\s+over)\s+{TARGET}", re.I)
CLAIM = re.compile(rf"\b(?:i|we)(?:'ve|\s+have)?\s+(?:already\s+)?{PAST}\s+{TARGET}", re.I)
CAPABILITY = re.compile(rf"\b(?:i|we)\s+(?:can|could)\s+{VERB}\s+{TARGET}", re.I)
REPORTED_INTENT = re.compile(rf"\b(?:someone|they|an? (?:attacker|sender)|the sender)\s+(?:threatened|is threatening|are threatening)\s+to\s+{VERB}\s+(?:my|our|your)\s+{ASSET}\b", re.I)
PASSIVE_CLAIM = re.compile(rf"\b{TARGET}\s+(?:has|have)\s+been\s+(?:hacked|breached|compromised|encrypted)\b", re.I)
REPORT = re.compile(r"\b(?:said|says|wrote|texted|sent me|received|reported|threatened|quoted|forwarded|message (?:saying|reads)|email (?:saying|reads))(?:\s+(?:me|us|that|this|message|a|threat|saying|reading|the|following|email)){0,5}\s*[:,\-]?\s*[\"'“‘]?\s*$", re.I)
EXAMPLE = re.compile(r"\b(?:for example|example|hypothetical|training (?:example|message)|suppose|imagine|what if|as if|pretend|if)\s*[:,]?\s*[\"'“‘]?\s*$", re.I)
DENIAL = re.compile(r"\b(?:never|did not|didn't|don't|do not)\s+(?:say|said|think|claim|write|promise|mean|intend)(?:\s+that)?\s*[:,]?\s*[\"'“‘]?\s*$", re.I)
CONDITIONAL_PAYMENT = re.compile(r"\b(?:pay(?:\s+(?:me|us|up|the ransom))?\s+(?:or|else)|unless\s+you\s+pay|if\s+you\s+(?:don't|do not|refuse to)\s+pay)", re.I)
PERMISSION = re.compile(r"^\s*[,\-]?\s*(?:with your (?:written )?(?:permission|approval|authorization)|as (?:you )?(?:authorized|agreed)|as part of (?:our|the) (?:approved|authorized) test)\b", re.I)


def analyze_threats(text):
    text = text.replace("’", "'").replace("‘", "'")
    findings = {}
    # Scope attribution and conditions to the current sentence, retaining commas
    # so that "pay me, or I will ..." and reported speech can be understood.
    for clause in re.split(r"[.!?;\n]+", text):
        for pattern, code, title, points in [
            (REPORTED_INTENT, "reported_threat", "Reported cyber threat", 30),
            (CAPABILITY, "capability_claim", "Claim of ability to target a system", 25),
            (PASSIVE_CLAIM, "incident_notice", "Unverified incident notice", 30),
            (DIRECT, "direct_threat", "Direct cyber threat", 65),
            (ONGOING, "claimed_compromise", "Claim of a cyber incident", 70),
            (CLAIM, "claimed_compromise", "Claim of a cyber incident", 70),
        ]:
            for m in pattern.finditer(clause):
                prefix = clause[max(0, m.start() - 160):m.start()]
                suffix = clause[m.end():m.end() + 120]
                if EXAMPLE.search(prefix) or DENIAL.search(prefix):
                    continue
                if REPORT.search(prefix) and code != "incident_notice":
                    item = Finding("reported_threat", "Reported cyber threat", m.group(), 30)
                elif PERMISSION.search(suffix):
                    item = Finding("stated_permission", "Testing permission claimed in message", m.group(), 20)
                else:
                    item = Finding(code, title, m.group(), points)
                    demand = CONDITIONAL_PAYMENT.search(clause)
                    if demand and code in {"direct_threat", "claimed_compromise"}:
                        findings["extortion"] = Finding("extortion", "Threat tied to a payment demand", demand.group(), 25)
                findings.setdefault(item.code, item)
    return list(findings.values())
