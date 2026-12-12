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


# The characters that the second byte (0x80-0xBF) of a two-byte UTF-8 character becomes when the
# text is read as Windows-1252 (one per byte; the 5 undefined bytes as control characters, see to_byte).
SECOND_BYTE = re.escape("".join(bytes([b]).decode("cp1252", errors="ignore") or chr(b)
                                for b in range(0x80, 0xC0)))


def to_byte(ch):
    """The byte that ch stands for in a UTF-8 text that was read as Windows-1252."""
    try:
        return ch.encode("cp1252")
    except UnicodeEncodeError:
        # Windows-1252 leaves 5 bytes undefined (0x81, 0x8D, 0x8F, 0x90, 0x9D). Such files
        # show them as the control characters U+0081, ...; latin-1 maps these back to the byte.
        return ch.encode("latin-1")


def fix_mojibake(name):
    """'AyÅŸegül' -> 'Ayşegül': repair UTF-8 characters that were once read as Windows-1252.

    Found in the Köln 2010-2018 file. A UTF-8 character read as Windows-1252
    becomes two characters (first one between "Â" and "ß") or three characters
    (first one between "à" and "ï", e.g. Vietnamese "ệ" -> "á»‡"). Each group is
    repaired on its own, because some names are only partly broken (the "ü"
    above is correct). For a correct pair like "é" + "n" the round trip fails
    (the bytes are not valid UTF-8), so it stays unchanged.
    """
    # The same file also writes the first byte "Ã" (0xC3) as "í": "Leí³n" = "León".
    # The second byte can be 0x80-0xBF. 0xA0-0xBF show as U+00A0-U+00BF; 0x80-0x9F show as
    # the Windows-1252 symbols ("–" in "í–mer" = "Ömer", "‡" in "í‡aÄŸla" = "Çağla") or as
    # control characters. "í" followed by any of these never occurs in a real name.
    name = re.sub(f"í(?=[{SECOND_BYTE}])", "Ã", name)

    def repair(match):
        try:
            return b"".join(to_byte(c) for c in match.group()).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return match.group()
    name = re.sub(r"[à-ï]..", repair, name)  # three-byte characters
    return re.sub(r"[Â-ß].", repair, name)   # two-byte characters


def normalize(name):
    """Repair and unify spellings before validation."""
    name = fix_mojibake(name)
    name = ESCAPED.sub(lambda m: chr(int(m.group(1), 16)), name)
    # NFC turns a letter + combining accent into one character ("c" + "̧" -> "ç"),
    # so the same name is always the same sequence of characters for the model.
    name = unicodedata.normalize("NFC", name)
    return name.strip().replace("’", "'")  # typographic apostrophe -> plain one


def is_valid_name(name):
    """True if the name is Latin letters only, with single '-', "'" or ' ' allowed between letter runs."""
    if not isinstance(name, str) or not SHAPE.fullmatch(name):
        return False
    # Every character except the separators must be a Latin letter: "ß", "ğ", "ș", "ạ" pass;
    # Cyrillic or Greek letters do not, and neither does "²" (SHAPE accepts it: it counts as
    # alphanumeric, but it is not a letter).
    return all(c.isalpha() and unicodedata.name(c, "").startswith("LATIN")
               for c in name if c not in "-' ")


def split_of(name):
    """Deterministic 80/10/10 train/val/test split from a hash of the lowercased name.

    The same name always lands in the same split, also when it occurs in several
    states or with different capitalization ("Sinning" / "sinning"), so no test
    name is ever seen in training.
    """
    # Same lowercasing as src/dataset.py (to_lower): Turkish "İ" -> "i", because
    # plain .lower() turns "İ" into "i" + a combining dot.
    bucket = zlib.crc32(name.replace("İ", "i").lower().encode("utf-8")) % 10
    return "train" if bucket < 8 else ("val" if bucket == 8 else "test")
