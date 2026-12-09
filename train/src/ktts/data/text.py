"""Text normalization rules for KazakhTTS2 training data.

The Rust inference engine must mirror these steps in exact order:
  1. Unicode NFC normalization.
  2. Reject ("disfluency") if any of '(', ')', '[', ']' is present.
  3. Lowercase.
  4. Character replacements:
     - U+0259 'ə' -> U+04D9 'ә'
     - U+2013 '–', U+2014 '—', U+2212 '−', U+FF0D '－' -> '-'
     - U+2026 '…' -> '.'
     - Remove quotes: « » “ ” " '
  5. Collapse all whitespace runs into a single ASCII space and strip edges.
  6. Remove a space immediately preceding any of . , : ; ! ?
  7. Reject ("bad_chars") if any character outside ALLOWED remains.
  8. Reject ("empty_text") if empty or contains no Kazakh letter.
"""

from __future__ import annotations

import re
import unicodedata

KAZAKH_LETTERS = "аәбвгғдеёжзийкқлмнңоөпрстуұүфхһцчшщъыіьэюя"
PUNCT = ".,-:;!?"
ALLOWED = KAZAKH_LETTERS + PUNCT + " "

_ALLOWED_SET = frozenset(ALLOWED)
_LETTER_SET = frozenset(KAZAKH_LETTERS)
_DISFLUENCY_CHARS = frozenset("()[]")

_REPLACE_TABLE = str.maketrans(
    {
        "\u0259": "\u04d9",  # Latin schwa -> Cyrillic schwa
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2212": "-",  # minus sign
        "\uff0d": "-",  # fullwidth hyphen-minus
        "\u2026": ".",  # horizontal ellipsis
        "«": "",
        "»": "",
        "“": "",
        "”": "",
        '"': "",
        "'": "",
    }
)

_WHITESPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r" ([.,:;!?])")


def clean_raw_text(text: str) -> str:
    """NFC-normalize and collapse whitespace for storing raw_text in manifests."""
    text = unicodedata.normalize("NFC", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_text(text: str) -> tuple[str | None, str | None]:
    """Normalize text for training; return (normalized_text, None) or (None, drop_reason)."""
    text = unicodedata.normalize("NFC", text)

    if any(ch in _DISFLUENCY_CHARS for ch in text):
        return None, "disfluency"

    text = text.lower()
    text = text.translate(_REPLACE_TABLE)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)

    if any(ch not in _ALLOWED_SET for ch in text):
        return None, "bad_chars"

    if not text or not any(ch in _LETTER_SET for ch in text):
        return None, "empty_text"

    return text, None
