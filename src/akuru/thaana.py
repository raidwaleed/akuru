"""Unicode Thaana (U+0780..U+07BF) script analyzer and syllable cluster utilities.

Thaana is the right-to-left abugida used to write Dhivehi (Maldivian).
Every consonant (akuru, Unicode category Lo) normally carries a mandatory
vowel or sukun diacritic (fili, Unicode category Mn), except bare noonu
(U+0782) in prenasalized clusters (e.g. ރަނގަޅު).

Every Thaana codepoint encodes to exactly 2 bytes in UTF-8 (lead byte 0xDE,
trail byte 0x80..0xBF). A consonant+fili syllable therefore occupies 2 Unicode
codepoints and 4 UTF-8 bytes.
"""

from __future__ import annotations

from dataclasses import dataclass

THAANA_START = 0x0780
THAANA_END = 0x07BF

FILI_START = 0x07A6
FILI_END = 0x07B0

NAA_CP = 0x07B1


def is_thaana(ch: str) -> bool:
    """Return True if ch is a single character in the Unicode Thaana block."""
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return THAANA_START <= cp <= THAANA_END


def is_thaana_consonant(ch: str) -> bool:
    """Return True if ch is a Thaana base consonant (akuru, U+0780..U+07A5 or U+07B1)."""
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return (0x0780 <= cp <= 0x07A5) or cp == NAA_CP


def is_thaana_fili(ch: str) -> bool:
    """Return True if ch is a Thaana vowel sign or sukun (fili, U+07A6..U+07B0, category Mn)."""
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return FILI_START <= cp <= FILI_END


@dataclass(frozen=True)
class ThaanaSpans:
    """UTF-8 byte spans of every Thaana codepoint and consonant+fili pair in a string."""

    codepoint_byte_spans: list[tuple[int, int]]
    syllable_byte_spans: list[tuple[int, int]]  # exact (consonant + fili) 4-byte spans
    bare_consonant_count: int
    fili_count: int


def extract_thaana_spans(text: str) -> ThaanaSpans:
    """Locate UTF-8 byte offsets of all Thaana codepoints and consonant+fili pairs."""
    codepoint_spans: list[tuple[int, int]] = []
    syllable_spans: list[tuple[int, int]] = []
    bare_consonants = 0
    fili_count = 0

    byte_pos = 0
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        ch_len = len(ch.encode("utf-8"))
        if is_thaana(ch):
            codepoint_spans.append((byte_pos, byte_pos + ch_len))
            if is_thaana_consonant(ch):
                if i + 1 < n and is_thaana_fili(text[i + 1]):
                    fili_len = len(text[i + 1].encode("utf-8"))
                    syllable_spans.append((byte_pos, byte_pos + ch_len + fili_len))
                    codepoint_spans.append((byte_pos + ch_len, byte_pos + ch_len + fili_len))
                    fili_count += 1
                    byte_pos += ch_len + fili_len
                    i += 2
                    continue
                else:
                    bare_consonants += 1
            elif is_thaana_fili(ch):
                fili_count += 1
        byte_pos += ch_len
        i += 1

    return ThaanaSpans(
        codepoint_byte_spans=codepoint_spans,
        syllable_byte_spans=syllable_spans,
        bare_consonant_count=bare_consonants,
        fili_count=fili_count,
    )


def count_splits(token_byte_lengths: list[int], spans: ThaanaSpans) -> dict[str, int]:
    """Given per-token UTF-8 byte lengths covering a string, count Thaana structural splits.

    A span (start, end) is intact iff it falls entirely inside a single token's byte interval
    [tok_start, tok_end). Otherwise it is split across 2+ tokens.

    Also distinguishes:
      - byte_splits: Thaana 2-byte codepoints split across tokens (partial invalid UTF-8)
      - syllable_splits_total: consonant+fili pairs not contained in a single token
      - syllable_splits_clean_cp: consonant+fili pairs where both codepoints are intact
        individually, yet consonant and fili landed in different tokens
    """
    # Map each byte index to its owning token index
    total_bytes = sum(token_byte_lengths)
    byte_to_tok: list[int] = [0] * total_bytes
    pos = 0
    for tok_idx, length in enumerate(token_byte_lengths):
        end = pos + length
        for b in range(pos, end):
            byte_to_tok[b] = tok_idx
        pos = end

    byte_splits = 0
    for s, e in spans.codepoint_byte_spans:
        if e <= total_bytes and byte_to_tok[s] != byte_to_tok[e - 1]:
            byte_splits += 1

    syllable_splits_total = 0
    syllable_splits_clean_cp = 0
    for s, e in spans.syllable_byte_spans:
        if e <= total_bytes:
            # consonant is [s, s+2), fili is [s+2, e)
            if byte_to_tok[s] != byte_to_tok[e - 1]:
                syllable_splits_total += 1
                cons_intact = byte_to_tok[s] == byte_to_tok[s + 1]
                fili_intact = byte_to_tok[s + 2] == byte_to_tok[e - 1]
                if cons_intact and fili_intact:
                    syllable_splits_clean_cp += 1

    return {
        "thaana_codepoints": len(spans.codepoint_byte_spans),
        "utf8_byte_splits": byte_splits,
        "thaana_syllables": len(spans.syllable_byte_spans),
        "syllable_splits_total": syllable_splits_total,
        "syllable_splits_clean_cp": syllable_splits_clean_cp,
    }


def segment_thaana_clusters(text: str) -> list[str]:
    """Segment text into atomic units keeping every Thaana consonant+fili pair intact."""
    units: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if is_thaana_consonant(ch) and i + 1 < n and is_thaana_fili(text[i + 1]):
            units.append(text[i : i + 2])
            i += 2
        else:
            units.append(ch)
            i += 1
    return units
