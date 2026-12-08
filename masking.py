"""Kenyan PII masking middleware for AfyaPlus compliance (DPA 2019)."""
import re
from typing import Tuple, Dict

# Kenyan mobile: accepts +254, 254, or 0 prefix, then 7xx or 1xx
KE_PHONE_PATTERN = re.compile(
    r'(?:\+?254|0)(?:7|1)\d{8}'
)

EMAIL_PATTERN = re.compile(
    r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
)

# Optional: KRA PIN format (A123456789Z)
KRA_PIN_PATTERN = re.compile(r'\b[A-Z]\d{9}[A-Z]\b')


def mask_pii(text: str) -> Tuple[str, Dict[str, str]]:
    """
    Mask Kenyan PII in text, returning (masked_text, placeholder_map).
    
    Placeholders are restored later via unmask_pii() before display.
    Raw PII never reaches the LLM.
    """
    mapping: Dict[str, str] = {}
    
    def _replace(match: re.Match, label: str) -> str:
        key = f"[{label}_{len(mapping) + 1}]"
        mapping[key] = match.group()
        return key
    
    masked = KE_PHONE_PATTERN.sub(
        lambda m: _replace(m, "KE_PHONE"), text
    )
    masked = EMAIL_PATTERN.sub(
        lambda m: _replace(m, "EMAIL"), masked
    )
    masked = KRA_PIN_PATTERN.sub(
        lambda m: _replace(m, "KRA_PIN"), masked
    )
    
    return masked, mapping


def unmask_pii(text: str, mapping: Dict[str, str]) -> str:
    """Restore original PII from placeholders for final display."""
    for placeholder, original in mapping.items():
        text = text.replace(placeholder, original)
    return text