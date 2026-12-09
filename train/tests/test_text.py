"""Tests for Kazakh text normalization rules and fixed default alphabet."""

from __future__ import annotations

import pytest

from ktts.data.prepare import Alphabet
from ktts.data.text import ALLOWED, KAZAKH_LETTERS, PUNCT, normalize_text


def test_constants_sizes() -> None:
    assert len(KAZAKH_LETTERS) == 42
    assert len(PUNCT) == 7
    assert len(ALLOWED) == 42 + 7 + 1


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Сондай-Ақ «Қазақпарат» хабарлайды .", "сондай-ақ қазақпарат хабарлайды."),
        ("дерек — маңызды", "дерек - маңызды"),
        ("дерек – маңызды", "дерек - маңызды"),
        ("дерек − маңызды", "дерек - маңызды"),
        ("дерек － маңызды", "дерек - маңызды"),
        ("\u018fлем", "әлем"),  # Latin capital schwa Ə
        ("\u0259лем", "әлем"),  # Latin small schwa ə
        ("и\u0306", "й"),  # NFC combines и + combining breve -> й
        ("Сәлем…  әлем !", "сәлем. әлем!"),
        ("“Қазақ” «тілі» \"жақсы\" 'болсын'", "қазақ тілі жақсы болсын"),
    ],
)
def test_normalize_text_valid(raw: str, expected: str) -> None:
    norm, reason = normalize_text(raw)
    assert reason is None
    assert norm == expected


@pytest.mark.parametrize(
    ("raw", "expected_reason"),
    [
        ("Кіші (көк) көкбұлақ.", "disfluency"),
        ("[noise] сөз", "disfluency"),
        ("1 мың", "bad_chars"),
        ("covid жағдайы", "bad_chars"),
        ("а/б", "bad_chars"),
        ("а\u0306", "bad_chars"),
        ("« »", "empty_text"),
        ("   ...  ", "empty_text"),
    ],
)
def test_normalize_text_rejected(raw: str, expected_reason: str) -> None:
    norm, reason = normalize_text(raw)
    assert norm is None
    assert reason == expected_reason


def test_alphabet_default() -> None:
    alphabet = Alphabet.default()
    assert len(alphabet.tokens) == 2 + 1 + 42 + 7
    assert alphabet.tokens[0] == Alphabet.PAD_TOKEN
    assert alphabet.tokens[1] == Alphabet.UNK_TOKEN
    assert alphabet.tokens[2] == " "
    assert "".join(alphabet.tokens[3:45]) == KAZAKH_LETTERS
    assert "".join(alphabet.tokens[45:]) == PUNCT

    samples = [
        "Сондай-Ақ «Қазақпарат» хабарлайды .",
        "дерек — маңызды",
        "\u018fлем… и\u0306: қалайсың? иә, жақсы!",
    ]
    for raw in samples:
        norm, reason = normalize_text(raw)
        assert reason is None and norm is not None
        ids = alphabet.encode(norm)
        assert alphabet.unk_id not in ids
        assert alphabet.decode(ids) == norm
