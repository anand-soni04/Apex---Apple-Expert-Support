"""Structured entity, OS version, symptom, and troubleshooting-state extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional


_DEVICE_PATTERN = re.compile(
    r"\b("
    r"iphone\s*(?:se|xr|xs\s*max|xs|x|\d{1,2}(?:\s*(?:pro\s*max|pro|plus|mini))?)"
    r"|ipad\s*(?:pro|air|mini|\d{1,2})?"
    r"|macbook\s*(?:pro|air)?(?:\s*m\d)?"
    r"|imac|mac\s*mini|mac\s*studio"
    r"|apple\s*watch(?:\s*(?:ultra|se|series\s*\d{1,2}))?"
    r"|airpods(?:\s*(?:pro|max|\d))?"
    r"|homepod(?:\s*mini)?|apple\s*tv"
    r")\b",
    re.IGNORECASE,
)

_OS_PATTERN = re.compile(
    r"\b((?:ios|ipados|macos|watchos|tvos)\s*\d{1,2}(?:\.\d{1,2}){0,2})\b",
    re.IGNORECASE,
)

_AMOUNT_PATTERN = re.compile(r"\$\d+(?:\.\d{2})?")

_SYMPTOM_RULES: Dict[str, re.Pattern[str]] = {
    "battery_drain": re.compile(r"\b(drain(?:s|ing)?|drops?\s+from|battery\s+life|dies?\s+(?:in|fast|quickly))\b", re.I),
    "overheating": re.compile(r"\b(overheat(?:s|ing)?|hot\s+to\s+touch|getting\s+hot|runs?\s+hot)\b", re.I),
    "charging_issue": re.compile(r"\b(won'?t\s+charge|not\s+charging|when\s+charging|charger|lightning|usb-c)\b", re.I),
    "wifi_issue": re.compile(r"\b(wi-?fi|wireless)\b.*\b(drop|disconnect|greyed\s+out|slow|won'?t\s+connect|off)\b|\b(wi-?fi)\b", re.I),
    "bluetooth_issue": re.compile(r"\b(bluetooth|airdrop|pairing|disconnects?)\b", re.I),
    "cellular_issue": re.compile(r"\b(no\s+service|cellular|lte|5g|sim\s+card|carrier)\b", re.I),
    "boot_or_freeze": re.compile(r"\b(boot\s*loop|freez(?:e|ing)|froze|crash(?:es|ing)?|stuck\s+on\s+(?:apple\s+logo|update))\b", re.I),
    "storage_issue": re.compile(r"\b(storage|full|space|icloud\s+storage)\b", re.I),
    "audio_issue": re.compile(r"\b(speaker|mic(?:rophone)?|crackling|no\s+sound|volume|earpiece)\b", re.I),
    "display_issue": re.compile(r"\b(black\s+screen|touch\s+screen|unresponsive|flicker(?:ing)?|green\s+screen|lines\s+on\s+screen)\b", re.I),
    "camera_issue": re.compile(r"\b(camera|blurry|focus|flash|face\s*id)\b", re.I),
    "account_2fa": re.compile(r"\b(2fa|verification\s+code|two-?factor|apple\s+id|sign\s*in)\b", re.I),
}

_STEP_RULES: List[tuple[str, re.Pattern[str]]] = [
    ("restarted", re.compile(r"\b(restart(?:ed|ing)?|reboot(?:ed|ing)?|turned\s+(?:it\s+)?off\s+and\s+on)\b", re.I)),
    ("reset network settings", re.compile(r"\breset\s+(?:all\s+)?network\s+settings\b", re.I)),
    ("reset all settings", re.compile(r"\breset\s+all\s+settings\b", re.I)),
    ("factory reset / restored", re.compile(r"\b(factory\s+reset|restored?(?:\s+from\s+backup)?)\b", re.I)),
    ("updated OS", re.compile(r"\b(already\s+updated|updated\s+to)\b", re.I)),
]


@dataclass
class SupportContext:
    device: Optional[str]
    os_version: Optional[str]
    symptoms: List[str]
    attempted_steps: List[str]
    amounts: List[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _normalize_device_name(raw: str) -> str:
    tokens = raw.strip().split()
    formatted = []
    for tok in tokens:
        low = tok.lower()
        if low == "iphone":
            formatted.append("iPhone")
        elif low == "ipad":
            formatted.append("iPad")
        elif low == "macbook":
            formatted.append("MacBook")
        elif low == "imac":
            formatted.append("iMac")
        elif low == "airpods":
            formatted.append("AirPods")
        elif low == "homepod":
            formatted.append("HomePod")
        elif low in {"se", "xr", "xs", "tv"} or re.match(r"^m\d$", low):
            formatted.append(low.upper())
        else:
            formatted.append(tok.capitalize())
    return " ".join(formatted)


def _normalize_os_version(raw: str) -> str:
    match = re.match(r"^(ios|ipados|macos|watchos|tvos)\s*(.+)$", raw.strip(), re.IGNORECASE)
    if not match:
        return raw.strip()
    prefix_map = {
        "ios": "iOS",
        "ipados": "iPadOS",
        "macos": "macOS",
        "watchos": "watchOS",
        "tvos": "tvOS",
    }
    prefix = prefix_map.get(match.group(1).lower(), match.group(1))
    return f"{prefix} {match.group(2)}"


def extract_support_context(text: str) -> SupportContext:
    """Extract device, OS version, symptoms, attempted steps, and amounts from customer text."""
    if not text:
        return SupportContext(device=None, os_version=None, symptoms=[], attempted_steps=[], amounts=[])

    dev_match = _DEVICE_PATTERN.search(text)
    device = _normalize_device_name(dev_match.group(1)) if dev_match else None

    os_match = _OS_PATTERN.search(text)
    os_version = _normalize_os_version(os_match.group(1)) if os_match else None

    symptoms = [name for name, pat in _SYMPTOM_RULES.items() if pat.search(text)]
    attempted_steps = [label for label, pat in _STEP_RULES if pat.search(text)]
    amounts = _AMOUNT_PATTERN.findall(text)

    return SupportContext(
        device=device,
        os_version=os_version,
        symptoms=symptoms,
        attempted_steps=attempted_steps,
        amounts=amounts,
    )
