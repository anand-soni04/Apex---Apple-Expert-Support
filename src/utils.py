"""Shared text normalization, corpus loading, and weak-supervision helpers."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Dict, List, Set

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS_PATH = PROJECT_ROOT / "data" / "twcs_apple_support_corpus.jsonl"
DEFAULT_GOLDEN_SET_PATH = PROJECT_ROOT / "data" / "golden_eval_set.json"

INTENT_TAXONOMY = [
    "OS_SOFTWARE_UPDATE",
    "BATTERY_POWER_HARDWARE",
    "CONNECTIVITY_NETWORK",
    "ACCOUNT_SECURITY_ICLOUD",
    "BILLING_SUBSCRIPTIONS",
    "DEVICE_AUDIO_DISPLAY_CAMERA",
]

_INTENT_KEYWORDS: List[tuple[str, tuple[str, ...]]] = [
    (
        "BILLING_SUBSCRIPTIONS",
        (
            "refund", "charge", "charged", "billing", "subscription",
            "purchase", "receipt", "unauthorized payment", "bought an app", "itunes order",
        ),
    ),
    (
        "ACCOUNT_SECURITY_ICLOUD",
        (
            "apple id", "icloud", "passcode", "password", "locked out",
            "disabled account", "2fa", "verification code", "two-factor",
            "hacked", "sign in to id", "activation lock",
        ),
    ),
    (
        "BATTERY_POWER_HARDWARE",
        (
            "battery", "drain", "draining", "charging", "charger",
            "overheat", "overheating", "hot to touch", "swollen", "percentage drops",
        ),
    ),
    (
        "CONNECTIVITY_NETWORK",
        (
            "wifi", "wi-fi", "bluetooth", "cellular", "no service",
            "carrier", "lte", "5g", "signal", "airdrop", "hotspot", "pairing",
        ),
    ),
    (
        "DEVICE_AUDIO_DISPLAY_CAMERA",
        (
            "speaker", "microphone", "mic", "sound", "volume", "camera",
            "black screen", "touch screen", "unresponsive screen", "glitch",
            "lines on screen", "crack", "shattered", "water damage",
        ),
    ),
]


def clean_text(text: str) -> str:
    """Normalize tweet text by removing URLs, handles, and redundant whitespace."""
    if not text:
        return ""
    normalized = html.unescape(text).lower()
    normalized = re.sub(r"https?://\S+", "", normalized)
    normalized = re.sub(r"@\w+", "", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def infer_weak_intent(text: str) -> str:
    """Assign a weak-supervision domain label from keyword cues."""
    lowered = text.lower()
    for intent, keywords in _INTENT_KEYWORDS:
        if any(kw in lowered for kw in keywords):
            return intent
    # Handle generic "charge" only when not paired with money/card contexts
    if "charge" in lowered and not any(w in lowered for w in ("card", "bank", "money", "$")):
        return "BATTERY_POWER_HARDWARE"
    return "OS_SOFTWARE_UPDATE"


def load_excluded_tweet_ids(golden_set_path: Path) -> Set[str]:
    """Load tweet IDs from the evaluation set so training and retrieval never leak test data."""
    if not golden_set_path.exists():
        return set()
    with open(golden_set_path, "r", encoding="utf-8") as handle:
        golden_data = json.load(handle)
    return {str(item["tweet_id"]) for item in golden_data}


def load_training_corpus(
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    golden_set_path: Path = DEFAULT_GOLDEN_SET_PATH,
    min_words: int = 3,
) -> List[Dict[str, str]]:
    """Stream non-evaluation conversation pairs from the JSONL corpus."""
    excluded_ids = load_excluded_tweet_ids(golden_set_path)
    records: List[Dict[str, str]] = []

    with open(corpus_path, "r", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            tweet_id = str(item.get("customer_tweet_id", ""))
            if tweet_id in excluded_ids:
                continue

            raw_customer = item.get("clean_customer_text", "")
            cleaned_customer = clean_text(raw_customer)
            if len(cleaned_customer.split()) < min_words:
                continue

            records.append(
                {
                    "customer_tweet_id": tweet_id,
                    "raw_customer_text": raw_customer,
                    "clean_customer_text": cleaned_customer,
                    "clean_agent_text": item.get("clean_agent_text", "").strip(),
                    "created_at": item.get("created_at", ""),
                }
            )
    return records
