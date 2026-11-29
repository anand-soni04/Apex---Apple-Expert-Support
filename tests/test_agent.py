"""Unit and integration tests for the Apex Apple Support AI Agent."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.agent import AppleSupportAgent
from src.escalation import EscalationPolicyEngine
from src.extractor import extract_support_context
from src.utils import DEFAULT_GOLDEN_SET_PATH, load_excluded_tweet_ids, load_training_corpus


class TestExtractor(unittest.TestCase):
    def test_extracts_device_os_symptoms_and_steps(self) -> None:
        query = (
            "My iPhone 15 Pro battery drains fast after iOS 18.1 update "
            "and overheats when charging. I already restarted it."
        )
        ctx = extract_support_context(query)
        self.assertEqual(ctx.device, "iPhone 15 Pro")
        self.assertEqual(ctx.os_version, "iOS 18.1")
        self.assertIn("battery_drain", ctx.symptoms)
        self.assertIn("overheating", ctx.symptoms)
        self.assertIn("charging_issue", ctx.symptoms)
        self.assertIn("restarted", ctx.attempted_steps)

    def test_extracts_billing_amount(self) -> None:
        ctx = extract_support_context("I was charged $49.99 twice for iCloud+")
        self.assertEqual(ctx.amounts, ["$49.99"])


class TestEscalationPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = EscalationPolicyEngine(confidence_threshold=0.35)

    def test_hardware_takes_precedence_over_sentiment(self) -> None:
        res = self.engine.evaluate(
            "Worst phone ever, I dropped it in water and the screen cracked! Switching to Samsung",
            confidence=0.95,
        )
        self.assertTrue(res["should_escalate"])
        self.assertEqual(res["escalation_reason"], "HARDWARE_DAMAGE_OR_SAFETY")

    def test_activation_lock_and_implicit_exhaustion(self) -> None:
        lock_res = self.engine.evaluate(
            "Can't sign in because previous owner's Apple ID is still on it",
            confidence=0.90,
        )
        self.assertTrue(lock_res["should_escalate"])
        self.assertEqual(lock_res["escalation_reason"], "ACCOUNT_SECURITY_LOCKOUT")

        exhausted_res = self.engine.evaluate(
            "I have been through all the standard troubleshooting guides and nothing works",
            confidence=0.90,
        )
        self.assertTrue(exhausted_res["should_escalate"])
        self.assertEqual(
            exhausted_res["escalation_reason"], "REPEATED_FAILURE_EXHAUSTED_STEPS"
        )

    def test_low_confidence_escalates(self) -> None:
        res = self.engine.evaluate("weird random glitch happening", confidence=0.22)
        self.assertTrue(res["should_escalate"])
        self.assertEqual(res["escalation_reason"], "AMBIGUOUS_QUERY_LOW_CONFIDENCE")


class TestAgentAndLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.agent = AppleSupportAgent()
        cls.agent.initialize()

    def test_zero_data_leakage(self) -> None:
        excluded = load_excluded_tweet_ids(DEFAULT_GOLDEN_SET_PATH)
        self.assertGreater(len(excluded), 0)
        corpus_ids = {rec["customer_tweet_id"] for rec in load_training_corpus()}
        self.assertEqual(len(excluded & corpus_ids), 0)

    def test_dynamic_reply_respects_user_context(self) -> None:
        q_with_os = "My iPhone 15 Pro battery drains fast after iOS 18 update and overheats when charging"
        res = self.agent.process(q_with_os)
        reply = res["draft_reply"]
        self.assertTrue(reply.startswith("@customer"))
        self.assertLessEqual(len(reply), 280)
        self.assertIn("iPhone 15 Pro", reply)
        self.assertIn("iOS 18", reply)
        self.assertNotIn("Which iOS version", reply)

    def test_different_queries_produce_distinct_replies(self) -> None:
        r1 = self.agent.process("My iPhone 14 Pro camera is blurry in the Camera app")["draft_reply"]
        r2 = self.agent.process("My MacBook Air M2 Bluetooth keeps disconnecting from AirPods")["draft_reply"]
        self.assertNotEqual(r1, r2)
        self.assertIn("Camera", r1)
        self.assertIn("Bluetooth", r2)

    def test_credential_guardrail(self) -> None:
        sanitized = self.agent._apply_guardrails(
            "Please send us your password and credit card number right away."
        )
        self.assertNotIn("password", sanitized.lower())
        self.assertNotIn("credit card", sanitized.lower())
        self.assertLessEqual(len(sanitized), 280)


if __name__ == "__main__":
    unittest.main()
