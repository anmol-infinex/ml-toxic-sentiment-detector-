"""Synthetic behavioral checks; these fixtures do not estimate field performance."""
import hashlib
import unittest
from email.message import EmailMessage

from triage.analyze import triage


def message(text):
    return triage(text.encode())


class TriageTests(unittest.TestCase):
    def test_requests_and_pressure(self):
        r = message("Final warning: enter your password at https://login.example immediately.")
        self.assertEqual(r["priority"], "High")
        self.assertEqual(r["domains"], ["login[.]example"])

    def test_training_reminder(self):
        r = message("Security reminder: never share your password or verification code.")
        self.assertEqual(r["priority"], "Low")
        self.assertNotIn("secret", [e["id"] for e in r["evidence"]])

    def test_gift_cards(self):
        r = message("Please buy gift cards immediately.")
        self.assertEqual(r["priority"], "High")

    def test_benign_meeting(self):
        self.assertEqual(message("Our meeting is on Tuesday at noon.")["priority"], "Low")

    def test_repetition_does_not_inflate_points(self):
        a = message("Please enter your password.")
        b = message("Please enter your password. Please enter your password.")
        self.assertEqual([e["id"] for e in a["evidence"]], [e["id"] for e in b["evidence"]])

    def test_literal_ip_and_shortener(self):
        r = message("Links: https://192.0.2.1 https://bit.ly/sample")
        self.assertEqual({e["id"] for e in r["evidence"]}, {"ip", "shortener"})

    def test_email_evidence(self):
        m = EmailMessage()
        m["From"] = "team@billing.example"
        m["Reply-To"] = "review@other.example"
        m["Authentication-Results"] = "mail.example; dmarc=pass"
        m.set_content("Use the help portal.")
        m.add_alternative('<a href="https://other.example/path?token=PRIVATE">https://billing.example</a>', subtype="html")
        m.add_attachment(b"inert sample", maintype="application", subtype="octet-stream", filename="invoice.pdf.exe")
        raw = m.as_bytes()
        r = triage(raw, email_mode=True)
        self.assertEqual(r["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(r["priority"], "High")
        self.assertEqual(r["headers"]["reported_auth"], ["dmarc=pass"])
        self.assertEqual({e["id"] for e in r["evidence"]}, {"reply", "link_mismatch", "attachment"})
        self.assertNotIn("PRIVATE", str(r))
        self.assertIsNone(r["sms_spam_score"])

    def test_equal_displayed_host(self):
        raw = b'Subject: meeting\nContent-Type: text/html\n\n<a href="https://team.example/help">https://team.example</a>'
        self.assertEqual(triage(raw, True)["score"], 0)

    def test_header_claim_alone_adds_no_points(self):
        raw = b"From: person@example.org\nAuthentication-Results: gateway; spf=fail\n\nMeeting tomorrow."
        r = triage(raw, True)
        self.assertEqual(r["score"], 0)
        self.assertEqual(r["headers"]["reported_auth"], ["spf=fail"])

    def test_invalid_email(self):
        with self.assertRaises(ValueError):
            triage(b"random plain text", True)

    def test_link_userinfo(self):
        self.assertIn("userinfo", [e["id"] for e in message("See https://team.example@other.example/")["evidence"]])

    def test_long_message_skips_sms(self):
        self.assertIsNone(message("meeting " * 81)["sms_spam_score"])


if __name__ == "__main__":
    unittest.main()
