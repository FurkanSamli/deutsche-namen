"""Shared rule for which name strings are kept.

Only broken records are removed (placeholders like "+", broken encodings like
"Yi?it", stray characters). There is no filtering by origin: any name written
in Latin letters is kept, whatever language it comes from. German civil
registries write every name in Latin script, so a label in another script
(e.g. Cyrillic on Wikidata) means the Latin spelling is missing, not that the
name is "foreign".
"""
import re
import unicodedata
import zlib

# Letters, optionally joined by single hyphens, apostrophes or spaces:
# "Anna-Lena", "D'Angelo", "Groß Kreutz". [^\W\d_] means "any Unicode letter".
SHAPE = re.compile(r"[^\W\d_]+(?:[-' ][^\W\d_]+)*")

# Some files write characters as escaped code points: "H<U+1ED3>ng" means "Hồng".
ESCAPED = re.compile(r"<U\+([0-9A-Fa-f]{4,6})>")


def fix_mojibake(name):
    """'AyÅŸegül' -> 'Ayşegül': repair UTF-8 characters that were once read as Windows-1252.

    Found in the Köln 2010-2018 file. A two-byte UTF-8 character read as
    Windows-1252 becomes two characters, the first one between "Â" and "ß".
    Each such pair is repaired on its own, because some names are only partly
    broken (the "ü" above is correct). For a correct pair like "é" + "n" the
    round trip fails (the bytes are not valid UTF-8), so it stays unchanged.
    """
    def repair(match):
        try:
            return match.group().encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return match.group()
    return re.sub(r"[Â-ß].", repair, name)


def normalize(name):
    """Repair and unify spellings before validation."""
    name = fix_mojibake(name)
    name = ESCAPED.sub(lambda m: chr(int(m.group(1), 16)), name)
    # NFC turns a letter + combining accent into one character ("c" + "̧" -> "ç"),
    # so the same name is always the same sequence of characters for the model.
    name = unicodedata.normalize("NFC", name)
    return name.strip().replace("’", "'")  # typographic apostrophe -> plain one


def is_valid_name(name):
    if not isinstance(name, str) or not SHAPE.fullmatch(name):
        return False
    # Every letter must be a Latin letter: "ß", "ğ", "ș", "ạ" pass; Cyrillic or Greek letters do not.
    return all(unicodedata.name(c, "").startswith("LATIN") for c in name if c.isalpha())


def split_of(name):
    """Deterministic 80/10/10 train/val/test split from a hash of the lowercased name.

    The same name always lands in the same split, also when it occurs in several
    states or with different capitalization ("Sinning" / "sinning"), so no test
    name is ever seen in training.
    """
    bucket = zlib.crc32(name.lower().encode("utf-8")) % 10
    return "train" if bucket < 8 else ("val" if bucket == 8 else "test")
