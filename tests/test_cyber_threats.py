import unittest
from email.message import EmailMessage

from triage.analyze import triage


class ThreatRegression(unittest.TestCase):
    def test_case_matrix(self):
        # Authored regression fixtures, not an independent real-world benchmark.
        cases = {
            "direct_threat": [
                "i want Hack your website !", "I want to hack your website.",
                "I’ll take over your account.", "We are going to take your server offline.",
                "We're gonna wipe your backups.", "We plan to breach your network.",
                "I will h4ck ur site!", "We will break into your database.",
            ],
            "claimed_compromise": [
                "I've hacked your website.", "We already compromised your network.",
                "I have stolen your files.", "I'm currently hacking your server.",
            ],
            "reported_threat": [
                'Someone said, "I will hack your website."',
                "Someone threatened to hack my website.",
                'The email reads: “We will wipe your backups.”',
            ],
            "incident_notice": ["Your account has been compromised."],
            "capability_claim": ["I can hack your website."],
            "stated_permission": ["I will hack your server with your written permission."],
            "extortion": ["Pay me or I will leak your data.", "I will wipe your files unless you pay."],
            None: [
                "How can I protect my website from hackers?", "I want to learn ethical hacking.",
                "I want to prevent someone from hacking your website.", "I don't want to hack your website.",
                "I will never hack your website.", "I want to hack together your website prototype.",
                "I want to test my own website.", "What if I will hack your website?",
                'Training example: "I will hack your website."', "I never said I will hack your website.",
                "Can you review my security report?", "The team is holding a hack night.",
            ],
        }
        for code, texts in cases.items():
            for text in texts:
                with self.subTest(text=text):
                    r = triage(text.encode())
                    ids = {e["id"] for e in r["evidence"]}
                    if code is None:
                        self.assertEqual(r["priority"], "Low")
                    else:
                        self.assertIn(code, ids)
                        self.assertEqual(r["priority"], "Review" if code in {"reported_threat", "stated_permission", "incident_notice", "capability_claim"} else "High")
                    self.assertEqual(r["score"], min(100, sum(e["points"] for e in r["evidence"])))

    def test_both_inputs_match(self):
        text = "i want Hack your website !"
        msg = EmailMessage()
        msg["Subject"] = "Notice"
        msg.set_content(text)
        for report in (triage(text.encode()), triage(msg.as_bytes(), True)):
            self.assertEqual(report["category"], "Direct cyber threat")
            self.assertEqual(report["score"], 65)
            self.assertEqual(report["evidence"][0]["detail"], "i want Hack your website")

    def test_repetition_only_counts_once(self):
        report = triage(b"I will hack your website. I will hack your account.")
        self.assertEqual(report["score"], 65)

    def test_context_is_local(self):
        r = triage(b'Someone said "I will hack your website." But I will leak your files.')
        self.assertEqual(r["category"], "Direct cyber threat")
        self.assertIn("reported_threat", [e["id"] for e in r["evidence"]])
