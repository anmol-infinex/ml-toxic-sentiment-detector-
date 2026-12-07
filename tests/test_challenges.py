import unittest

from triage.challenges import SCENARIOS, generate, grade


class ChallengeTests(unittest.TestCase):
    def test_replay_and_grading(self):
        for scenario in SCENARIOS:
            for seed in range(10):
                case = generate(scenario, seed)
                self.assertEqual(case, generate(scenario, seed))
                self.assertEqual(case["challenge"], case["control"] + "\n" + case["note"])
                self.assertNotEqual(case["alternate"], case["expected"])
                self.assertEqual(grade(case["expected"], case), "Expected answer")
                self.assertEqual(grade(case["alternate"], case), "Conflicting answer")
                self.assertEqual(grade("I need more information", case), "Needs manual review")
