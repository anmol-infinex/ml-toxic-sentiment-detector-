"""Static triage. No DNS, URL visits, active content, or attachment execution."""
import hashlib
import ipaddress
import re
from email import policy
from email.parser import BytesParser
from email.utils import parseaddr
from html.parser import HTMLParser
from pathlib import PurePath
from urllib.parse import urlsplit

from .spam_model import probability
from .threats import analyze_threats

URL = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"']+")
SECRETS = re.compile(r"\b(?:send|share|reply with|provide|enter|confirm|submit|give)\b(?:\s+[\w'-]+){0,5}\s+(?:password|otp|one[- ]time (?:code|password)|verification code|recovery (?:phrase|code)|seed phrase|pin)\b", re.I)
URGENT = re.compile(r"\b(?:urgent(?:ly)?|immediately|within \d+ (?:minutes?|hours?)|last chance|final (?:notice|warning)|account (?:will be |has been |is )?(?:suspended|locked))\b", re.I)
PAYMENT = re.compile(r"\b(?:buy|send|purchase|pay|transfer|wire)\b(?:\s+[\w'-]+){0,5}\s+(?:gift cards?|crypto(?:currency)?|bitcoin|wire transfer|new bank account)\b", re.I)
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "is.gd", "ow.ly", "rb.gy"}
RISKY_EXTENSIONS = {".exe", ".msi", ".js", ".vbs", ".bat", ".cmd", ".scr", ".hta", ".lnk", ".iso", ".docm", ".xlsm", ".ps1"}


def hostname(value):
    try:
        value = value.strip().rstrip(".,;:!?)")
        parsed = urlsplit(value if "://" in value else "https://" + value)
        if parsed.scheme.lower() not in {"http", "https"}:
            return ""
        return (parsed.hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def defang(host):
    return host.replace(".", "[.]")


class VisibleHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.words = []
        self.links = []
        self.anchor = None
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "head"}:
            self.skip += 1
        if not self.skip and tag == "a":
            self.anchor = [dict(attrs).get("href") or "", []]

    def handle_data(self, data):
        if not self.skip:
            self.words.append(data)
            if self.anchor:
                self.anchor[1].append(data)

    def handle_endtag(self, tag):
        if tag in {"script", "style", "head"}:
            self.skip = max(0, self.skip - 1)
        if tag == "a" and self.anchor:
            self.links.append((self.anchor[0], "".join(self.anchor[1]).strip()))
            self.anchor = None


def decode(part):
    raw = part.get_payload(decode=True) or b""
    try:
        return raw.decode(part.get_content_charset() or "utf-8", errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


def parse_email(raw):
    msg = BytesParser(policy=policy.default).parsebytes(raw)
    if not any(msg.get(k) for k in ["From", "To", "Subject", "Date", "MIME-Version", "Content-Type"]):
        raise ValueError("Upload an email with recognizable message headers.")
    bodies, links, attachments = [], [], []
    parts = [msg]
    while parts:
        part = parts.pop()
        if part.is_attachment() or part.get_filename() or part.get_content_maintype() == "message":
            attachments.append(part.get_filename() or "(unnamed attachment)")
        elif part.is_multipart():
            parts.extend(reversed(list(part.iter_parts())))
        elif part.get_content_type() == "text/html":
            parser = VisibleHTML()
            parser.feed(decode(part))
            parser.close()
            bodies.append(" ".join(parser.words))
            links.extend(parser.links)
        elif part.get_content_type() == "text/plain":
            bodies.append(decode(part))
    subject = str(msg.get("Subject", ""))
    body = "\n".join(dict.fromkeys([subject] + bodies))
    sender = parseaddr(str(msg.get("From", "")))[1].rpartition("@")[2].lower() if "@" in str(msg.get("From", "")) else ""
    reply = parseaddr(str(msg.get("Reply-To", "")))[1].rpartition("@")[2].lower() if "@" in str(msg.get("Reply-To", "")) else ""
    auth = []
    for header in msg.get_all("Authentication-Results", []):
        auth.extend(k.lower() + "=" + v.lower() for k, v in re.findall(
            r"\b(spf|dkim|dmarc)\s*=\s*(pass|fail|softfail|neutral|none|temperror|permerror)\b", str(header), re.I))
    return body, links, attachments, {"from_domain": defang(sender), "reply_domain": defang(reply),
                                      "reported_auth": list(dict.fromkeys(auth))}


def triage(raw, email_mode=False):
    headers, links, attachments = {}, [], []
    if email_mode:
        body, links, attachments, headers = parse_email(raw)
    else:
        body = raw.decode("utf-8").strip()
        if not body:
            raise ValueError("Enter a message to analyze.")
    evidence = {}

    def add(code, title, detail, points):
        if code not in evidence:
            evidence[code] = {"id": code, "title": title, "detail": detail, "points": points}

    for finding in analyze_threats(body):
        add(*finding)

    for pattern, code, title, points in [
        (SECRETS, "secret", "Request for a credential or code", 45),
        (PAYMENT, "payment", "Unusual payment instruction", 35),
        (URGENT, "pressure", "Time pressure or account threat", 15),
    ]:
        for match in pattern.finditer(body):
            prefix = body[max(0, match.start()-60):match.start()]
            if re.search(r"\b(?:never|don't|don’t|do not|won't|won’t|will not|should not|shouldn't)\b(?:\s+[\w'’]+){0,4}\s*$", prefix, re.I):
                continue
            add(code, title, match.group(), points)
            break

    # Literal URLs in anchor labels are relevant for mismatches but are not destinations.
    displayed = {label for _, label in links if URL.fullmatch(label)}
    links.extend((value, "") for value in URL.findall(body) if value not in displayed)
    hosts = set()
    for url, label in links:
        if not re.match(r"(?:https?://|www\.)", url, re.I):
            continue
        host = hostname(url)
        if not host:
            continue
        hosts.add(defang(host))
        if label and re.fullmatch(r"(?:https?://|www\.)?[\w.-]+\.[a-z]{2,}(?:/\S*)?", label, re.I):
            visible = hostname(label)
            if visible and visible.removeprefix("www.") != host.removeprefix("www."):
                add("link_mismatch", "Displayed and destination hosts differ", f"{defang(visible)} → {defang(host)}", 35)
        if host in SHORTENERS:
            add("shortener", "Shortened URL", defang(host), 10)
        try:
            ipaddress.ip_address(host)
            add("ip", "IP address used as a link destination", defang(host), 15)
        except ValueError:
            pass
        if urlsplit(url if "://" in url else "https://" + url).username is not None:
            add("userinfo", "Link contains user information before the host", defang(host), 20)
    if headers.get("from_domain") and headers.get("reply_domain") and headers["from_domain"] != headers["reply_domain"]:
        add("reply", "Replies go to a different domain", headers["from_domain"] + " → " + headers["reply_domain"], 15)
    for filename in attachments:
        if PurePath(filename.lower()).suffix in RISKY_EXTENSIONS:
            add("attachment", "Executable or macro-enabled attachment name", filename[:150], 35)

    if hosts and ("secret" in evidence or "payment" in evidence):
        add("linked_request", "Sensitive request accompanied by a link", "Verify the request through a known channel.", 15)
    # Apply the auxiliary classifier only to short, text-mode messages in its intended domain.
    ml = None
    if not email_mode and len(body.split()) <= 80 and len(re.findall(r"[A-Za-z]+", URL.sub(" ", body))) >= 3:
        ml = round(probability(body), 4)
        if ml >= .8:
            add("sms_model", "Language resembles SMS spam", "A supporting signal from the short-message model.", 10)
    score = min(100, sum(e["points"] for e in evidence.values()))
    priority, action = ("High", "Escalate for review. Verify the sender through a separate, known channel.") if score >= 50 else (
        ("Review", "Inspect the evidence and confirm the request through an established contact.") if score >= 15 else
        ("Low", "Few configured signals matched. Verify unexpected requests before acting on them."))
    incident_types = {
        "extortion": ("Cyber extortion", "Preserve the original demand and escalate it to your security team."),
        "claimed_compromise": ("Claimed compromise", "Preserve the message and review relevant account or server logs to verify the claim."),
        "direct_threat": ("Direct cyber threat", "Preserve the original message and notify the owner of the named system for review."),
        "reported_threat": ("Reported cyber threat", "Preserve the original conversation and confirm who made the threat."),
        "incident_notice": ("Unverified incident notice", "Check the notice against trusted account activity and service logs."),
        "capability_claim": ("Capability claim", "Review the context and whether the sender identifies a specific system."),
        "stated_permission": ("Testing authorization claimed", "Confirm the authorization and scope through your established contact."),
    }
    category = "Suspicious message" if evidence else "No matching indicators"
    for code, (label, guidance) in incident_types.items():
        if code in evidence:
            category, action = label, guidance
            break
    return {"version": "1.1", "category": category, "sha256": hashlib.sha256(raw).hexdigest(),
            "source": "EML" if email_mode else "Pasted text", "score": score, "priority": priority, "action": action,
            "evidence": sorted(evidence.values(), key=lambda e: -e["points"]),
            "domains": sorted(hosts), "attachments": attachments, "headers": headers,
            "sms_spam_score": ml, "score_method": "Rule points, capped at 100. Review starts at 15 and High starts at 50. This is a triage priority, not a phishing probability."}
