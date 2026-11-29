"""End-to-end Apple Support AI agent with dynamic context-aware synthesis and guardrails."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

import requests

from src.classifier import IntentClassifier
from src.escalation import EscalationPolicyEngine
from src.extractor import SupportContext, extract_support_context
from src.retriever import HistoricalResolutionRetriever

APPLE_SUPPORT_CONTACT_LINK = "https://support.apple.com/contact"
APPLE_GENIUS_BAR_LINK = "https://locate.apple.com"

_CREDENTIAL_PATTERN = re.compile(
    r"(?:(?:send|provide|give|share)\s+(?:us\s+)?(?:your\s+)?)?"
    r"(?:your\s+)?(?:password|pin|passcode|credit\s+card(?:\s+number)?)",
    re.IGNORECASE,
)


class AppleSupportAgent:
    """Modular 4-stage support agent: classify -> policy triage -> hybrid RAG -> guarded reply."""

    def __init__(
        self,
        classifier: Optional[IntentClassifier] = None,
        retriever: Optional[HistoricalResolutionRetriever] = None,
        escalation_engine: Optional[EscalationPolicyEngine] = None,
        llm_provider: Optional[str] = None,
    ):
        self.classifier = classifier or IntentClassifier()
        self.retriever = retriever or HistoricalResolutionRetriever()
        self.escalation_engine = escalation_engine or EscalationPolicyEngine()
        self.llm_provider = (llm_provider or os.getenv("LLM_PROVIDER", "local")).lower()

    def initialize(self) -> None:
        if not self.classifier._is_trained:
            self.classifier._train_from_corpus()
        if not self.retriever._is_indexed:
            self.retriever.build_index()

    def process(self, customer_text: str) -> Dict[str, Any]:
        context = extract_support_context(customer_text)
        clf_result = self.classifier.predict(customer_text)
        intent = clf_result["predicted_intent"]
        confidence = clf_result["confidence"]

        esc_result = self.escalation_engine.evaluate(
            customer_text=customer_text,
            intent=intent,
            confidence=confidence,
        )
        should_escalate = esc_result["should_escalate"]
        escalation_reason = esc_result["escalation_reason"]

        exemplars = self.retriever.retrieve(customer_text, top_k=3)

        reply = self._generate_reply(
            customer_text=customer_text,
            intent=intent,
            should_escalate=should_escalate,
            escalation_reason=escalation_reason,
            context=context,
            exemplars=exemplars,
        )
        reply = self._apply_guardrails(reply)

        return {
            "predicted_intent": intent,
            "confidence": confidence,
            "probabilities": clf_result["probabilities"],
            "should_escalate": should_escalate,
            "escalation_reason": escalation_reason,
            "stated_explanation": esc_result["stated_explanation"],
            "extracted_context": context.to_dict(),
            "draft_reply": reply,
            "grounding_exemplars": exemplars,
        }

    def _generate_reply(
        self,
        customer_text: str,
        intent: str,
        should_escalate: bool,
        escalation_reason: str,
        context: SupportContext,
        exemplars: List[Dict[str, Any]],
    ) -> str:
        if self.llm_provider in {"openai", "gemini"}:
            llm_reply = self._call_llm_api(
                customer_text=customer_text,
                intent=intent,
                should_escalate=should_escalate,
                escalation_reason=escalation_reason,
                context=context,
                exemplars=exemplars,
            )
            if llm_reply:
                return llm_reply

        if should_escalate:
            return self._compose_escalation_reply(escalation_reason, context)

        return self._compose_diagnostic_reply(intent, context, exemplars)

    def _compose_escalation_reply(
        self, escalation_reason: str, context: SupportContext
    ) -> str:
        device_ref = f"your {context.device}" if context.device else "your device"

        if escalation_reason == "HARDWARE_DAMAGE_OR_SAFETY":
            return (
                f"@customer Physical or liquid damage to {device_ref} needs a hands-on inspection. "
                f"Book a Genius Bar or Authorized Service visit at {APPLE_GENIUS_BAR_LINK}, "
                f"or DM us for mail-in repair options: {APPLE_SUPPORT_CONTACT_LINK}"
            )

        if escalation_reason == "ACCOUNT_SECURITY_LOCKOUT":
            return (
                f"@customer We take account security seriously. To protect your privacy on {device_ref}, "
                f"please DM our security specialists so we can verify your identity safely: {APPLE_SUPPORT_CONTACT_LINK}"
            )

        if escalation_reason == "BILLING_FINANCIAL_DISPUTE":
            amount_note = f" regarding the {context.amounts[0]} charge" if context.amounts else ""
            return (
                f"@customer We understand your concern{amount_note} and want to help resolve this. "
                f"Please send us a secure DM so a billing specialist can review your account: {APPLE_SUPPORT_CONTACT_LINK}"
            )

        if escalation_reason == "REPEATED_FAILURE_EXHAUSTED_STEPS":
            steps_note = (
                f" ({', '.join(context.attempted_steps[:2])})"
                if context.attempted_steps
                else ""
            )
            os_note = f" on {context.os_version}" if context.os_version else ""
            return (
                f"@customer Thanks for trying those steps{steps_note} on {device_ref}{os_note}. "
                f"Since the issue persists, please DM us so we can investigate deeper: {APPLE_SUPPORT_CONTACT_LINK}"
            )

        if escalation_reason == "HIGH_NEGATIVE_SENTIMENT_OR_LEGAL":
            return (
                f"@customer We hear your frustration with {device_ref}, and this isn't the experience we want for you. "
                f"Please DM us right away so a senior advisor can prioritize your case: {APPLE_SUPPORT_CONTACT_LINK}"
            )

        return (
            f"@customer We'd like to take a closer look at what's happening with {device_ref}. "
            f"Please send us a DM with a few more details so we can help: {APPLE_SUPPORT_CONTACT_LINK}"
        )

    def _compose_diagnostic_reply(
        self,
        intent: str,
        context: SupportContext,
        exemplars: List[Dict[str, Any]],
    ) -> str:
        device_ref = context.device or "your device"
        os_known = context.os_version is not None
        scope_prefix = (
            f"@customer We'd like to help with {device_ref} on {context.os_version}."
            if os_known
            else f"@customer We'd like to help get {device_ref} working as expected."
        )

        # Use high-confidence historical exemplar only if we don't already know the OS/device it asks for
        if exemplars and exemplars[0]["similarity_score"] >= 0.52 and not os_known:
            top_reply = exemplars[0]["historical_apple_reply"]
            clean_ref = re.sub(r"^@\w+\s*", "", top_reply).strip()
            if "?" in clean_ref and "dm" not in clean_ref.lower():
                return f"@customer {clean_ref}"

        version_ask = "" if os_known else "Which iOS version is listed in Settings > General > About? "

        if intent == "BATTERY_POWER_HARDWARE":
            if "overheating" in context.symptoms or "charging_issue" in context.symptoms:
                return (
                    f"{scope_prefix} Remove any thick case while charging and confirm you're using an Apple-certified cable. "
                    f"Does Settings > Battery > Battery Health & Charging show any service alerts?"
                )
            return (
                f"{scope_prefix} {version_ask}"
                f"Check Settings > Battery to see which apps show the highest background usage over the last 24 hours."
            )

        if intent == "CONNECTIVITY_NETWORK":
            if "bluetooth_issue" in context.symptoms and "wifi_issue" not in context.symptoms:
                return (
                    f"{scope_prefix} {version_ask}"
                    f"Does Bluetooth drop with one specific accessory or all paired devices?"
                )
            return (
                f"{scope_prefix} {version_ask}"
                f"Does this happen on all Wi-Fi networks or just one? You can also try Settings > General > Transfer or Reset > Reset Network Settings."
            )

        if intent == "DEVICE_AUDIO_DISPLAY_CAMERA":
            if "audio_issue" in context.symptoms:
                return (
                    f"{scope_prefix} {version_ask}"
                    f"Does the audio issue happen on speakerphone, headphones, or across all apps?"
                )
            if "camera_issue" in context.symptoms:
                return (
                    f"{scope_prefix} {version_ask}"
                    f"Does the camera issue appear in the built-in Camera app or only third-party apps?"
                )
            return (
                f"{scope_prefix} {version_ask}"
                f"Does the display glitch appear across all apps or only specific screens?"
            )

        if intent == "ACCOUNT_SECURITY_ICLOUD":
            if "account_2fa" in context.symptoms:
                return (
                    f"{scope_prefix} Are you able to receive the verification code on another trusted device or via SMS? "
                    f"Check that your device has an active cellular or Wi-Fi connection."
                )
            return (
                f"{scope_prefix} What exact error message appears when you try to sign in to iCloud or your Apple ID?"
            )

        if intent == "BILLING_SUBSCRIPTIONS":
            return (
                f"{scope_prefix} You can review active plans and recent receipts in Settings > [Your Name] > Subscriptions. "
                f"Is this charge listed in your Apple purchase history?"
            )

        # OS_SOFTWARE_UPDATE default
        if "storage_issue" in context.symptoms:
            return (
                f"{scope_prefix} Check Settings > General > iPhone Storage to see how much free space is available before updating. "
                f"What exact message appears when you try to install?"
            )
        return (
            f"{scope_prefix} {version_ask}"
            f"Have you tried a force restart, and are you seeing a specific error message?"
        )

    def _apply_guardrails(self, text: str) -> str:
        text = _CREDENTIAL_PATTERN.sub("contact support securely", text)
        text = re.sub(r"\s+", " ", text).strip()
        if not text.startswith("@customer"):
            text = f"@customer {text}"
        if len(text) > 280:
            truncated = text[:276].rsplit(" ", 1)[0]
            text = f"{truncated}..."
        return text

    def _call_llm_api(
        self,
        customer_text: str,
        intent: str,
        should_escalate: bool,
        escalation_reason: str,
        context: SupportContext,
        exemplars: List[Dict[str, Any]],
    ) -> Optional[str]:
        """Optional live LLM synthesis when API credentials are configured; returns None on fallback."""
        exemplar_block = "\n".join(
            f"- Customer: {ex['historical_customer_query']} | Apple: {ex['historical_apple_reply']}"
            for ex in exemplars[:2]
        )
        system_prompt = (
            "You are an Apple Support specialist replying on Twitter (max 275 chars). "
            "Start with @customer. Never ask for passwords, PINs, or card numbers. "
            "Do not ask for device/OS info if the customer already stated it."
        )
        user_prompt = (
            f"Customer inquiry: {customer_text}\n"
            f"Predicted intent: {intent}\n"
            f"Escalate: {should_escalate} ({escalation_reason})\n"
            f"Extracted context: {context.to_dict()}\n"
            f"Historical examples:\n{exemplar_block}"
        )

        try:
            if self.llm_provider == "openai" and os.getenv("OPENAI_API_KEY"):
                resp = requests.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "max_tokens": 120,
                        "temperature": 0.3,
                    },
                    timeout=10,
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()

            if self.llm_provider == "gemini" and os.getenv("GEMINI_API_KEY"):
                api_key = os.getenv("GEMINI_API_KEY")
                model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
                resp = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
                    json={
                        "contents": [{"parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}]}],
                        "generationConfig": {"maxOutputTokens": 120, "temperature": 0.3},
                    },
                    timeout=10,
                )
                resp.raise_for_status()
                return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception:
            return None
        return None

    def batch_process(self, texts: List[str]) -> List[Dict[str, Any]]:
        return [self.process(t) for t in texts]
