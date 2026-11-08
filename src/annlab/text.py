"""Tokenizer for the keyword index."""

from __future__ import annotations

import re
import unicodedata

_WORD = re.compile(r"\w+")


def normalize(text: str) -> str:
    """NFKC normalisation then case folding, so ``"Ｃａｆé"`` and ``"café"`` agree."""
    return unicodedata.normalize("NFKC", text).casefold()


def tokenize(text: str) -> list[str]:
    """Split normalised text into word tokens. Empty or punctuation-only text gives ``[]``."""
    if not text:
        return []
    return _WORD.findall(normalize(text))
