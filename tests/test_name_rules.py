"""Repair of broken encodings and the shared validity rule (scripts/name_rules.py)."""
import pytest

from name_rules import fix_mojibake, is_valid_name, normalize


@pytest.mark.parametrize("broken, repaired", [
    ("AyÅŸegül", "Ayşegül"),   # two-byte character, the rest of the name is correct
    ("Leí³n", "León"),          # "Ã" written as "í", second byte in U+00A0-U+00BF
    ("Ngá»‡", "Ngệ"),           # three-byte character
    ("í–mer", "Ömer"),          # "Ã" written as "í", second byte 0x96 shown as the cp1252 symbol "–"
    ("í‡aÄŸla", "Çağla"),       # second byte 0x87 = "‡"
    ("í‰milie", "Émilie"),      # second byte 0x89 = "‰"
    ("í„nne", "Änne"),          # second byte 0x84 = "„"
])
def test_fix_mojibake_repairs(broken, repaired):
    assert fix_mojibake(broken) == repaired


@pytest.mark.parametrize("name", ["René", "Jasmín", "Zoë", "Müller", "Martínez"])
def test_fix_mojibake_keeps_correct_names(name):
    # e.g. "é" + "n" is not a broken pair: the bytes are not valid UTF-8, so nothing changes
    assert fix_mojibake(name) == name


def test_normalize_escaped_code_point_and_apostrophe():
    assert normalize("H<U+1ED3>ng") == "Hồng"
    assert normalize("D’Angelo ") == "D'Angelo"


@pytest.mark.parametrize("name, valid", [
    ("Anna-Lena", True), ("D'Angelo", True), ("Groß Kreutz", True), ("Ömer", True),
    ("í–mer", False), ("Yi?it", False), ("+", False), ("Anna--Lena", False), ("Фёдор", False), ("R.", False),
])
def test_is_valid_name(name, valid):
    assert is_valid_name(name) == valid
