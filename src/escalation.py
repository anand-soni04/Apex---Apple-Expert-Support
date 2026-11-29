"""Deterministic safety-precedence escalation policy engine."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

ESCALATION_REASONS: Dict[str, str] = {
    "HARDWARE_DAMAGE_OR_SAFETY": (
        "Physical hardware defect, battery swelling, or liquid damage requires Genius Bar or mail-in repair."
    ),
    "ACCOUNT_SECURITY_LOCKOUT": (
        "Apple ID lockout, Activation Lock, or 2FA verification failure requires secure human identity validation."
    ),
    "BILLING_FINANCIAL_DISPUTE": (
        "Monetary dispute, unauthorized charge, or refund request requires human billing specialist authority."
    ),
    "REPEATED_FAILURE_EXHAUSTED_STEPS": (
        "Customer already completed basic troubleshooting; repeating those steps degrades experience."
    ),
    "HIGH_NEGATIVE_SENTIMENT_OR_LEGAL": (
        "Severe frustration, legal mention, or churn risk requires senior advisor de-escalation."
    ),
    "AMBIGUOUS_QUERY_LOW_CONFIDENCE": (
        "Classifier confidence is below the safety threshold; escalating to avoid speculative advice."
    ),
    "NONE_AUTO_HANDLE": (
        "Eligible for automated diagnostic triage grounded in verified Apple Support steps."
    ),
}


def _compile_rules(patterns: List[str]) -> List[re.Pattern[str]]:
    return [re.compile(pat, re.IGNORECASE) for pat in patterns]


_POLICY_TIERS: List[Tuple[str, List[re.Pattern[str]]]] = [
    (
        "HARDWARE_DAMAGE_OR_SAFETY",
        _compile_rules(
            [
                r"\bcrack(?:ed)?\b",
                r"\bshatter(?:ed)?\b",
                r"(?:dropped|fell)\s+.*?(?:in|into)\s+(?:the\s+)?(?:water|toilet|pool|ocean|sink|liquid|puddle)",
                r"(?:water|liquid)\s+damag",
                r"\bswollen\b",
                r"expanding\s+battery",
                r"\bsmok(?:e|ing)\b",
                r"\bburn(?:ed|ing)\b",
                r"bent\s+(?:phone|iphone|ipad)",
                r"broken\s+(?:screen|glass|display|button|port|hardware)",
            ]
        ),
    ),
    (
        "ACCOUNT_SECURITY_LOCKOUT",
        _compile_rules(
            [
                r"apple\s+id\s+(?:is\s+)?(?:disabled|locked)",
                r"locked\s+out\s+of\s+(?:my\s+)?(?:account|iphone|ipad|apple\s+id)",
                r"\bhacked\b",
                r"unauthorized\s+access",
                r"forgot\s+(?:my\s+)?password\s+and\s+(?:security\s+questions|email)",
                r"lost\s+(?:my\s+)?trusted\s+(?:phone|device)",
                r"stolen\s+(?:iphone|device|phone)",
                r"activation\s+lock",
                r"previous\s+owner'?s?\s+(?:email|apple\s+id|account)",
            ]
        ),
    ),
    (
        "BILLING_FINANCIAL_DISPUTE",
        _compile_rules(
            [
                r"\brefund\b",
                r"double\s+charged",
                r"\bfraud\b",
                r"unauthorized\s+charge",
                r"cancel\s+(?:my\s+)?subscription",
                r"stole\s+(?:my\s+)?money",
                r"dispute\s+charge",
                r"bank\s+charge",
                r"charged\s+(?:me\s+)?without\s+permission",
            ]
        ),
    ),
    (
        "REPEATED_FAILURE_EXHAUSTED_STEPS",
        _compile_rules(
            [
                r"already\s+(?:restarted|rebooted|updated|restored)",
                r"tried\s+(?:restarting|updating|rebooting|restoring|everything)",
                r"factory\s+reset\s+and\s+still",
                r"still\s+not\s+working\s+after",
                r"rebooted\s+multiple\s+times",
                r"reset\s+all\s+settings\s+and\s+nothing",
                r"tried\s+all\s+(?:the\s+)?(?:steps|troubleshooting)",
                r"been\s+through\s+all\s+the\s+(?:standard\s+)?troubleshooting",
            ]
        ),
    ),
    (
        "HIGH_NEGATIVE_SENTIMENT_OR_LEGAL",
        _compile_rules(
            [
                r"(?:switching|switch|buying|buy|getting|get)\s+to\s+(?:samsung|android|pixel)",
                r"buying\s+a\s+(?:samsung|android|pixel|galaxy)",
                r"worst\s+(?:phone|device|company|customer\s+service|product)\s+(?:i(?:'ve|\s+have)?\s+)?ever",
                r"hate\s+apple",
                r"\blawsuit\b",
                r"\battorney\b",
                r"\bsue\b\s+apple",
                r"garbage\s+customer\s+service",
                r"fed\s+up\s+with\s+apple",
                r"unacceptable\s+service",
                r"\bpaperweight\b",
            ]
        ),
    ),
]


class EscalationPolicyEngine:
    """Evaluates customer inquiries against ordered safety and escalation rules."""

    def __init__(self, confidence_threshold: float = 0.35):
        self.confidence_threshold = confidence_threshold

    def evaluate(
        self,
        customer_text: str,
        intent: Optional[str] = None,
        confidence: float = 1.0,
    ) -> Dict[str, Any]:
        for reason, patterns in _POLICY_TIERS:
            for pat in patterns:
                if pat.search(customer_text):
                    return {
                        "should_escalate": True,
                        "escalation_reason": reason,
                        "stated_explanation": ESCALATION_REASONS[reason],
                        "matched_rule": pat.pattern,
                    }

        if confidence < self.confidence_threshold:
            return {
                "should_escalate": True,
                "escalation_reason": "AMBIGUOUS_QUERY_LOW_CONFIDENCE",
                "stated_explanation": ESCALATION_REASONS["AMBIGUOUS_QUERY_LOW_CONFIDENCE"],
                "matched_rule": f"confidence<{self.confidence_threshold}",
            }

        return {
            "should_escalate": False,
            "escalation_reason": "NONE_AUTO_HANDLE",
            "stated_explanation": ESCALATION_REASONS["NONE_AUTO_HANDLE"],
            "matched_rule": None,
        }
