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

# Letters, optionally joined by single hyphens, apostrophes or spaces:
# "Anna-Lena", "D'Angelo", "Groß Kreutz". [^\W\d_] means "any Unicode letter".
SHAPE = re.compile(r"[^\W\d_]+(?:[-' ][^\W\d_]+)*")

# Some files write characters as escaped code points: "H<U+1ED3>ng" means "Hồng".
ESCAPED = re.compile(r"<U\+([0-9A-Fa-f]{4,6})>")


def normalize(name):
    """Repair and unify spellings before validation."""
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
