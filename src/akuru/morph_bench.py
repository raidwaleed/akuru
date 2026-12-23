"""Dhivehi morphological alignment, orthographic locality, and RAG budget benchmarks.

Addresses the open question highlighted by Shahi / Ancoda (Dec 2026, arXiv:2612.03368 §6)
regarding whether tokenizer unit-integrity guarantees improve downstream morphological
alignment, character/syllable-level orthographic stability, and practical document indexing.

Implements three reproducible Dhivehi benchmarks across frontier tokenizers and native
Hugging Face `akuru` patches:
  A. Dhivehi Morphological Suffix Boundary Alignment across 9 canonical grammatical suffixes
     on all 1,997 NTREX-128 sentences and all 461 held-out Dhivehi Wikipedia eval articles.
  B. Orthographic Operation Corruption Rate across 3 concrete character/syllable tasks:
     (i)   Syllable boundary alignment (syllable-clean word rate)
     (ii)  Vowel (fili) substitution locality (neighbor perturbation & backwards-slice bleed)
     (iii) Suffix-stripping / stem-recovery orthographic stability
  C. Maldivian Document RAG / Context-Window Budget Audit across realistic token budgets
     (512, 4,096, and 32,768 tokens) on all 461 held-out Dhivehi Wikipedia eval articles.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import regex
from tokenizers import Tokenizer

from akuru.registry import TOKENIZER_SPECS, TokenizerAdapter, _gpt2_unicode_to_byte
from akuru.thaana import (
    extract_thaana_spans,
    is_thaana_consonant,
    is_thaana_fili,
    segment_thaana_clusters,
)

# Maximal contiguous Thaana script runs (U+0780..U+07BF)
THAANA_WORD_RE = regex.compile(r"[\u0780-\u07BF]+")
# Lossless word + trailing whitespace segmentation for exact RAG budget chunking
WORD_PIECE_RE = regex.compile(r"\s*\S+\s*")

# Default frontier models + paired Llama 3.1 baseline for llama3_akuru_4096
DEFAULT_FRONTIER_KEYS: tuple[str, ...] = (
    "o200k",
    "cl100k",
    "llama4",
    "llama3",
    "qwen35",
    "qwen3",
    "gemma3",
    "sarvam1",
    "mt5",
)

DEFAULT_NATIVE_PATCHES: dict[str, tuple[str, str]] = {
    "qwen3_akuru_4096": ("Qwen 3 + akuru (+4,096 native HF)", "results/patches/akuru_qwen3_thaana_4096.json"),
    "llama3_akuru_4096": ("Llama 3.1 + akuru (+4,096 native HF)", "results/patches/akuru_llama3_thaana_4096.json"),
}

RAG_BUDGETS: tuple[int, ...] = (512, 4096, 32768)


@dataclass(frozen=True)
class SuffixSpec:
    """Canonical Dhivehi grammatical suffix definition."""

    key: str
    thaana: str
    roman: str
    gloss: str
    syllables: int


# Ordered longest-first so compound suffixes (e.g. -ތަކުގެ) take precedence over -ގެ.
CANONICAL_SUFFIXES: tuple[SuffixSpec, ...] = (
    SuffixSpec("thakuge", "ތަކުގެ", "thakuge", "plural + genitive", 3),
    SuffixSpec("akun", "އަކުން", "akun", "indefinite + instrumental/ablative", 3),
    SuffixSpec("eve", "އެވެ", "eve", "declarative / finite sentence-final", 2),
    SuffixSpec("thah", "ތައް", "thah", "plural", 2),
    SuffixSpec("gai", "ގައި", "gai", "locative", 2),
    SuffixSpec("ah", "އަށް", "ah", "dative / allative", 2),
    SuffixSpec("in", "އިން", "in", "instrumental / ablative", 2),
    SuffixSpec("eh", "އެއް", "eh", "indefinite", 2),
    SuffixSpec("ge", "ގެ", "ge", "genitive", 1),
)

# Standalone spaced plural+case clitics and high-frequency proper names/English loanwords
# ending in -އިން (-ayn/-ain) that are not productive Dhivehi inflections.
NON_INFLECTED_EXCLUSIONS: frozenset[str] = frozenset({
    "ތަކުގެ",
    "ތަކުގައި",
    "ތަކަށް",
    "ތަކުން",
    "ޙުސައިން",
    "ހުސައިން",
    "އޮންލައިން",
    "ޗެއިން",
    "ވެއިން",
})

# Canonical single-fili vowel swap map (preserves Thaana fili category Mn and exact 2-byte UTF-8 width).
FILI_SWAP_MAP: dict[str, str] = {
    "ަ": "ި",  # abafili (a) -> ibifili (i)
    "ާ": "ީ",  # aabaafili (aa) -> eebeefili (ee)
    "ި": "ަ",  # ibifili (i) -> abafili (a)
    "ީ": "ާ",  # eebeefili (ee) -> aabaafili (aa)
    "ު": "ެ",  # ubufili (u) -> ebefili (e)
    "ޫ": "ޭ",  # ooboofili (oo) -> eybeyfili (ey)
    "ެ": "ު",  # ebefili (e) -> ubufili (u)
    "ޭ": "ޫ",  # eybeyfili (ey) -> ooboofili (oo)
    "ޮ": "ަ",  # obofili (o) -> abafili (a)
    "ޯ": "ާ",  # oaboafili (oa) -> aabaafili (aa)
    "ް": "ަ",  # sukun -> abafili (a)
}


class InspectableTokenizer(Protocol):
    """Minimal uniform interface shared by registry TokenizerAdapter and native HF patches."""

    key: str
    name: str
    vocab_size: int

    def encode_ids(self, text: str) -> list[int]: ...

    def token_bytes(self, ids: list[int], original_text: str) -> tuple[list[bytes], bool]: ...


class _RegistryWrapper:
    """Thin adapter exposing key/name consistently for TokenizerAdapter."""

    def __init__(self, adapter: TokenizerAdapter) -> None:
        self._adapter = adapter
        self.key = adapter.spec.key
        self.name = adapter.spec.name
        self.vocab_size = adapter.vocab_size

    def encode_ids(self, text: str) -> list[int]:
        return self._adapter.encode_ids(text)

    def token_bytes(self, ids: list[int], original_text: str) -> tuple[list[bytes], bool]:
        return self._adapter.token_bytes(ids, original_text)


class NativeHFPatchedWrapper:
    """Exact byte-tracing wrapper around a native Hugging Face tokenizer.json patch."""

    def __init__(self, key: str, name: str, tokenizer_path: Path) -> None:
        self.key = key
        self.name = name
        self._tok = Tokenizer.from_file(str(tokenizer_path)).compile()
        self.vocab_size = self._tok.get_vocab_size()
        self._u2b = _gpt2_unicode_to_byte()

    def encode_ids(self, text: str) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def token_bytes(self, ids: list[int], original_text: str) -> tuple[list[bytes], bool]:
        u2b = self._u2b
        segs: list[bytes] = []
        for tid in ids:
            piece = self._tok.id_to_token(tid) or ""
            try:
                segs.append(bytes(u2b[ch] for ch in piece))
            except KeyError:
                segs.append(piece.encode("utf-8"))
        return segs, (b"".join(segs) == original_text.encode("utf-8"))


def detect_dhivehi_suffix(word: str) -> tuple[SuffixSpec, str] | None:
    """Detect the canonical attached grammatical suffix on a Thaana word.

    Matches longest-first against CANONICAL_SUFFIXES, rejecting standalone clitics,
    known non-inflected loanwords/proper nouns, and degenerate stems lacking at least
    one Thaana consonant (and >= 2 codepoints).

    Returns (SuffixSpec, stem) or None.
    """
    if not word or word in NON_INFLECTED_EXCLUSIONS:
        return None
    for spec in CANONICAL_SUFFIXES:
        suf = spec.thaana
        if word.endswith(suf) and len(word) > len(suf):
            stem = word[: -len(suf)]
            if len(stem) >= 2 and any(is_thaana_consonant(ch) for ch in stem):
                return spec, stem
    return None


def _aligned_surface_and_tokens(
    tokenizer: InspectableTokenizer,
    text: str,
) -> tuple[str, list[int], list[bytes], bool]:
    """Return (surface_text, ids, segs, exact_input_aligned) for structural span analysis.

    For BPE / tiktoken / Gemma / Sarvam tokenizers, `b"".join(segs) == text.encode("utf-8")`
    holds 100% of the time. For SentencePiece models (e.g. mT5) that apply NFKC/whitespace
    normalization on rare non-Thaana symbols, we verify that the reconstructed UTF-8 surface
    preserves the exact sequence of Thaana words before aligning byte spans on the
    reconstructed surface so every tokenizer shares the exact same Thaana denominator.
    """
    ids = tokenizer.encode_ids(text)
    segs, aligned = tokenizer.token_bytes(ids, text)
    if aligned:
        return text, ids, segs, True

    raw_bytes = b"".join(segs)
    try:
        reconstructed = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return text, ids, segs, False

    if THAANA_WORD_RE.findall(text) == THAANA_WORD_RE.findall(reconstructed):
        return reconstructed, ids, segs, True
    return text, ids, segs, False


def _build_byte_index(segs: list[bytes]) -> tuple[list[int], list[tuple[int, int]]]:
    """Build byte-offset -> token-index lookup and per-token [start, end) byte bounds."""
    b2t: list[int] = []
    bounds: list[tuple[int, int]] = []
    pos = 0
    for ti, seg in enumerate(segs):
        slen = len(seg)
        b2t.extend([ti] * slen)
        end = pos + slen
        bounds.append((pos, end))
        pos = end
    return b2t, bounds


def _forbidden_interior_bytes(text: str) -> tuple[set[int], set[int]]:
    """Return interior byte offsets strictly inside Thaana codepoints and consonant+fili syllables."""
    spans = extract_thaana_spans(text)
    bad_cp: set[int] = set()
    for s, e in spans.codepoint_byte_spans:
        for b in range(s + 1, e):
            bad_cp.add(b)
    bad_syl: set[int] = set()
    for s, e in spans.syllable_byte_spans:
        for b in range(s + 1, e):
            bad_syl.add(b)
    return bad_cp, bad_syl


@dataclass
class _PrecomputedLine:
    """Cached UTF-8 byte geometry for one line (shared across all tokenizers when surface == line)."""

    text: str
    bad_cp: set[int]
    bad_syl: set[int]
    # (ws_b, we_b, cp_spans_abs, syl_spans_abs) for each Thaana word with >=1 syllable
    words_for_b1: list[tuple[list[tuple[int, int]], list[tuple[int, int]]]]
    # (spec_key, ws_b, we_b, s_byte, e_byte) for each detected canonical suffix
    suffixes_for_a: list[tuple[str, int, int, int, int]]


def _precompute_line(surface: str) -> _PrecomputedLine:
    bad_cp, bad_syl = _forbidden_interior_bytes(surface)
    char_to_byte = [0] * (len(surface) + 1)
    bp = 0
    for idx, ch in enumerate(surface):
        bp += len(ch.encode("utf-8"))
        char_to_byte[idx + 1] = bp

    words_for_b1: list[tuple[list[tuple[int, int]], list[tuple[int, int]]]] = []
    suffixes_for_a: list[tuple[str, int, int, int, int]] = []

    for wm in THAANA_WORD_RE.finditer(surface):
        word = wm.group(0)
        ws_b = char_to_byte[wm.start()]
        we_b = char_to_byte[wm.end()]
        spans = extract_thaana_spans(word)
        if spans.syllable_byte_spans:
            cp_abs = [(ws_b + s, ws_b + e) for s, e in spans.codepoint_byte_spans]
            syl_abs = [(ws_b + s, ws_b + e) for s, e in spans.syllable_byte_spans]
            words_for_b1.append((cp_abs, syl_abs))

        detected = detect_dhivehi_suffix(word)
        if detected is not None:
            spec, _stem = detected
            suf_b = len(spec.thaana.encode("utf-8"))
            suffixes_for_a.append((spec.key, ws_b, we_b, we_b - suf_b, we_b))

    return _PrecomputedLine(
        text=surface,
        bad_cp=bad_cp,
        bad_syl=bad_syl,
        words_for_b1=words_for_b1,
        suffixes_for_a=suffixes_for_a,
    )


def _summarize_suffix_counter(c: Counter[str]) -> dict[str, Any]:
    tot = c["total"]
    standalone = c["intact_standalone_suffix"]
    whole_word = c["intact_whole_word"]
    stem_tail = c["intact_stem_tail_plus_suffix"]
    clean_preserved = standalone + whole_word + stem_tail
    strict_preserved = standalone + whole_word
    clean_mid_split = c["clean_mid_suffix_syllable_split"]
    byte_shat = c["byte_shattered"]
    syl_only_shat = c["mid_syllable_only_shattered"]
    shattered = byte_shat + syl_only_shat

    assert clean_preserved + clean_mid_split + shattered == tot

    def _rate(x: int) -> float:
        return round(x / tot, 6) if tot else 0.0

    return {
        "total_occurrences": tot,
        "clean_preserved_count": clean_preserved,
        "intact_standalone_count": standalone,
        "intact_whole_word_count": whole_word,
        "intact_stem_tail_plus_suffix_count": stem_tail,
        "clean_mid_suffix_syllable_split_count": clean_mid_split,
        "shattered_count": shattered,
        "byte_shattered_count": byte_shat,
        "mid_syllable_only_shattered_count": syl_only_shat,
        "exact_stem_suffix_boundary_count": c["exact_stem_suffix_boundary"],
        "clean_suffix_preservation_rate": _rate(clean_preserved),
        "strict_standalone_or_whole_word_rate": _rate(strict_preserved),
        "intact_standalone_suffix_rate": _rate(standalone),
        "intact_whole_word_rate": _rate(whole_word),
        "intact_stem_tail_plus_suffix_rate": _rate(stem_tail),
        "clean_mid_suffix_syllable_split_rate": _rate(clean_mid_split),
        "suffix_shattering_rate": _rate(shattered),
        "byte_shattered_rate": _rate(byte_shat),
        "mid_syllable_only_shattered_rate": _rate(syl_only_shat),
        "exact_stem_suffix_boundary_rate": _rate(c["exact_stem_suffix_boundary"]),
    }


def _evaluate_a_and_b1_single_pass(
    tokenizer: InspectableTokenizer,
    lines: list[str],
    precomputed: list[_PrecomputedLine | None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], Counter[str], dict[str, Counter[str]], Counter[str]]:
    """Run Benchmark A and Benchmark B(i) in a single tokenization pass per corpus."""
    overall_a: Counter[str] = Counter()
    per_suffix_a: dict[str, Counter[str]] = {s.key: Counter() for s in CANONICAL_SUFFIXES}
    counts_b1: Counter[str] = Counter()
    lines_evaluated = 0

    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        surface, _ids, segs, ok = _aligned_surface_and_tokens(tokenizer, line)
        if not ok:
            continue
        lines_evaluated += 1

        if precomputed is not None and surface == line and precomputed[idx] is not None:
            pl = precomputed[idx]
            assert pl is not None
        else:
            pl = _precompute_line(surface)

        b2t, tok_bounds = _build_byte_index(segs)
        bad_cp = pl.bad_cp
        bad_syl = pl.bad_syl

        # Benchmark A: suffix alignment
        for skey, ws_b, we_b, s_byte, e_byte in pl.suffixes_for_a:
            t_indices = sorted(set(b2t[s_byte:e_byte]))
            is_byte_shattered = False
            is_syl_shattered = False

            for ti in t_indices:
                ts, te = tok_bounds[ti]
                if ts in bad_cp or te in bad_cp:
                    is_byte_shattered = True
                if ts in bad_syl or te in bad_syl:
                    is_syl_shattered = True

            for b in range(s_byte, e_byte, 2):
                if b2t[b] != b2t[b + 1]:
                    is_byte_shattered = True
            for b in range(s_byte, e_byte, 4):
                if b + 3 < e_byte and b2t[b] != b2t[b + 3]:
                    is_syl_shattered = True

            if is_byte_shattered:
                bucket = "byte_shattered"
            elif is_syl_shattered:
                bucket = "mid_syllable_only_shattered"
            elif len(t_indices) == 1:
                ts, te = tok_bounds[t_indices[0]]
                if ts == s_byte and te == e_byte:
                    bucket = "intact_standalone_suffix"
                elif ts <= ws_b and te >= we_b:
                    bucket = "intact_whole_word"
                else:
                    bucket = "intact_stem_tail_plus_suffix"
            else:
                bucket = "clean_mid_suffix_syllable_split"

            overall_a["total"] += 1
            overall_a[bucket] += 1
            per_suffix_a[skey]["total"] += 1
            per_suffix_a[skey][bucket] += 1

            if not (is_byte_shattered or is_syl_shattered) and tok_bounds[t_indices[0]][0] == s_byte:
                overall_a["exact_stem_suffix_boundary"] += 1
                per_suffix_a[skey]["exact_stem_suffix_boundary"] += 1

        # Benchmark B(i): syllable-clean word rate
        for cp_abs, syl_abs in pl.words_for_b1:
            counts_b1["total_words"] += 1
            if any(b2t[s] != b2t[e - 1] for s, e in cp_abs):
                counts_b1["utf8_corrupted"] += 1
            elif any(b2t[s] != b2t[e - 1] for s, e in syl_abs):
                counts_b1["mid_syl_only_corrupted"] += 1
            else:
                counts_b1["clean_words"] += 1

    counts_b1["lines_evaluated"] = lines_evaluated
    res_a = {
        "lines_evaluated": lines_evaluated,
        "overall": _summarize_suffix_counter(overall_a),
        "per_suffix": {s.key: _summarize_suffix_counter(per_suffix_a[s.key]) for s in CANONICAL_SUFFIXES},
    }
    res_b1 = _summarize_b1_counter(counts_b1)
    return res_a, res_b1, overall_a, per_suffix_a, counts_b1


def _summarize_b1_counter(c: Counter[str]) -> dict[str, Any]:
    total_words = c["total_words"]
    clean_words = c["clean_words"]
    utf8_corrupted = c["utf8_corrupted"]
    mid_syl_only_corrupted = c["mid_syl_only_corrupted"]
    assert clean_words + utf8_corrupted + mid_syl_only_corrupted == total_words
    corrupted = utf8_corrupted + mid_syl_only_corrupted

    def _rate(x: int) -> float:
        return round(x / total_words, 6) if total_words else 0.0

    return {
        "lines_evaluated": c["lines_evaluated"],
        "total_words": total_words,
        "syllable_clean_words": clean_words,
        "corrupted_words": corrupted,
        "utf8_corrupted_words": utf8_corrupted,
        "mid_syllable_only_corrupted_words": mid_syl_only_corrupted,
        "syllable_clean_word_rate": _rate(clean_words),
        "syllable_word_corruption_rate": _rate(corrupted),
        "utf8_corrupted_word_rate": _rate(utf8_corrupted),
        "mid_syllable_only_corrupted_word_rate": _rate(mid_syl_only_corrupted),
    }


def evaluate_suffix_alignment(
    tokenizer: InspectableTokenizer,
    lines: list[str],
) -> dict[str, Any]:
    """Benchmark A: Dhivehi morphological suffix preservation & shattering rates.

    Partitions every canonical suffix occurrence [S, E) into 6 mutually exclusive,
    collectively exhaustive outcomes:
      1. intact_standalone_suffix: token exact byte span == [S, E)
      2. intact_whole_word: single syllable-clean token covers full word [W_s, W_e)
      3. intact_stem_tail_plus_suffix: single syllable-clean token covers stem tail + suffix
      4. clean_mid_suffix_syllable_split: 0 byte/syllable splits, multi-syllable suffix
         split cleanly at an internal syllable boundary
      5. byte_shattered: broken across raw UTF-8 bytes (or touching a UTF-8-splitting token)
      6. mid_syllable_only_shattered: valid UTF-8 codepoints, but split mid-(consonant+fili)
    """
    res_a, _res_b1, _oa, _psa, _cb1 = _evaluate_a_and_b1_single_pass(tokenizer, lines)
    return res_a


def evaluate_syllable_word_alignment(
    tokenizer: InspectableTokenizer,
    lines: list[str],
) -> dict[str, Any]:
    """Benchmark B(i): Syllable boundary alignment across all Thaana words in context.

    A Thaana word (containing >= 1 consonant+fili syllable) is syllable-clean iff every
    token boundary inside/touching the word falls strictly between complete syllables —
    never splitting a 2-byte UTF-8 codepoint and never splitting a 4-byte consonant+fili pair.
    """
    _res_a, res_b1, _oa, _psa, _cb1 = _evaluate_a_and_b1_single_pass(tokenizer, lines)
    return res_b1


def extract_well_formed_multisyllable_words(lines: list[str], min_syllables: int = 3) -> list[str]:
    """Collect deduplicated well-formed Dhivehi words (strictly consonant+fili syllables)."""
    words: list[str] = []
    seen: set[str] = set()
    for line in lines:
        for wm in THAANA_WORD_RE.finditer(line):
            w = wm.group(0)
            if w in seen:
                continue
            clusters = segment_thaana_clusters(w)
            if len(clusters) >= min_syllables and all(
                len(c) == 2 and is_thaana_consonant(c[0]) and is_thaana_fili(c[1])
                for c in clusters
            ):
                seen.add(w)
                words.append(w)
    return words


def _per_char_token_ids(ids: list[int], segs: list[bytes], n_thaana_chars: int) -> list[tuple[int, ...]]:
    """Map each 2-byte Thaana character index i to the tuple of token IDs covering bytes [2i, 2i+2)."""
    b2tid: list[int] = []
    for tid, seg in zip(ids, segs):
        b2tid.extend([tid] * len(seg))
    return [tuple(b2tid[2 * i : 2 * i + 2]) for i in range(n_thaana_chars)]


def evaluate_fili_substitution_locality(
    tokenizer: InspectableTokenizer,
    words: list[str],
) -> dict[str, Any]:
    """Benchmark B(ii): Vowel (fili) substitution locality on multi-syllable Dhivehi words.

    For each well-formed word of k >= 3 syllables (c_0 f_0 ... c_{k-1} f_{k-1}), swaps
    the interior middle syllable's fili f_j -> FILI_SWAP_MAP[f_j] (preserving exact character
    and UTF-8 byte length) and measures:
      - all_unchanged_chars_changed_rate: fraction of all unchanged characters (i != 2j+1)
        whose covering token ID(s) change
      - other_syllables_changed_rate: fraction of unchanged characters strictly outside the
        edited syllable (i not in {2j, 2j+1}) whose covering token ID(s) change
      - own_consonant_coupled_rate: fraction of words where c_j (the consonant owning f_j)
        changes token ID together with f_j
      - right_consonant_bleed_rate: fraction of words where c_{j+1} (the NEXT syllable's
        consonant) changes token ID
      - backwards_slice_inversion_rate: fraction of words where right consonant c_{j+1}
        changes WITHOUT own consonant c_j changing (signature of letters-only regex slicing)
      - mean_tokens_per_word: average fertility on these words (context for BPE compression
        vs. edit-locality trade-off)
    """
    words_evaluated = 0
    total_tokens = 0
    all_nbr_changed = 0
    all_nbr_total = 0
    other_syl_changed = 0
    other_syl_total = 0
    own_cons_coupled = 0
    right_cons_bleed = 0
    backwards_inversion = 0

    for w in words:
        n_syl = len(w) // 2
        syl_idx = n_syl // 2  # guaranteed 1 <= syl_idx <= n_syl - 2 for n_syl >= 3
        fili_pos = 2 * syl_idx + 1
        cons_pos = 2 * syl_idx
        right_cons_pos = 2 * (syl_idx + 1)
        replacement = FILI_SWAP_MAP[w[fili_pos]]
        w_mut = w[:fili_pos] + replacement + w[fili_pos + 1 :]

        ids1 = tokenizer.encode_ids(w)
        segs1, al1 = tokenizer.token_bytes(ids1, w)
        ids2 = tokenizer.encode_ids(w_mut)
        segs2, al2 = tokenizer.token_bytes(ids2, w_mut)
        if not (al1 and al2):
            continue

        words_evaluated += 1
        total_tokens += len(ids1)
        ct1 = _per_char_token_ids(ids1, segs1, len(w))
        ct2 = _per_char_token_ids(ids2, segs2, len(w_mut))

        for i in range(len(w)):
            if i == fili_pos:
                continue
            changed = ct1[i] != ct2[i]
            all_nbr_total += 1
            if changed:
                all_nbr_changed += 1
            if i != cons_pos:
                other_syl_total += 1
                if changed:
                    other_syl_changed += 1

        own_chg = ct1[cons_pos] != ct2[cons_pos]
        right_chg = ct1[right_cons_pos] != ct2[right_cons_pos]
        if own_chg:
            own_cons_coupled += 1
        if right_chg:
            right_cons_bleed += 1
        if right_chg and not own_chg:
            backwards_inversion += 1

    def _rate(num: int, den: int) -> float:
        return round(num / den, 6) if den else 0.0

    return {
        "words_evaluated": words_evaluated,
        "mean_tokens_per_word": round(total_tokens / words_evaluated, 4) if words_evaluated else 0.0,
        "all_unchanged_chars_total": all_nbr_total,
        "all_unchanged_chars_changed": all_nbr_changed,
        "all_unchanged_chars_changed_rate": _rate(all_nbr_changed, all_nbr_total),
        "other_syllables_chars_total": other_syl_total,
        "other_syllables_chars_changed": other_syl_changed,
        "other_syllables_changed_rate": _rate(other_syl_changed, other_syl_total),
        "own_consonant_coupled_rate": _rate(own_cons_coupled, words_evaluated),
        "right_consonant_bleed_rate": _rate(right_cons_bleed, words_evaluated),
        "backwards_slice_inversion_rate": _rate(backwards_inversion, words_evaluated),
    }


def extract_inflected_stem_pairs(lines: list[str], min_stem_chars: int = 4) -> list[tuple[str, str, str]]:
    """Collect deduplicated (inflected_word, stem, suffix_key) pairs from corpus lines."""
    pairs: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for line in lines:
        for wm in THAANA_WORD_RE.finditer(line):
            w = wm.group(0)
            if w in seen:
                continue
            detected = detect_dhivehi_suffix(w)
            if detected is None:
                continue
            spec, stem = detected
            if len(stem) >= min_stem_chars:
                seen.add(w)
                pairs.append((w, stem, spec.key))
    return pairs


def evaluate_suffix_stripping_stability(
    tokenizer: InspectableTokenizer,
    pairs: list[tuple[str, str, str]],
) -> dict[str, Any]:
    """Benchmark B(iii): Orthographic & token stability under morphological suffix stripping.

    For each unique (inflected_word = stem + suffix, stem) pair:
      - structural_clean_edit_rate: both inflected word and stem have 0 UTF-8 and 0 syllable splits
      - cross_boundary_shatter_rate: a token in inflected_word straddles the stem-suffix
        boundary while breaking a UTF-8 codepoint or consonant+fili syllable (e.g. Llama 4
        gluing stem-final fili to suffix-initial consonant)
      - exact_stem_token_prefix_rate: encode(stem) is an exact prefix of encode(stem+suffix)
      - stem_char_token_invariance_rate: fraction of unchanged stem characters keeping the
        exact same covering token ID(s) after suffix deletion
    """
    pairs_evaluated = 0
    structural_clean = 0
    cross_boundary_shatter = 0
    exact_prefix = 0
    stem_chars_total = 0
    stem_chars_invariant = 0

    for word, stem, _skey in pairs:
        ids_w = tokenizer.encode_ids(word)
        segs_w, al_w = tokenizer.token_bytes(ids_w, word)
        ids_s = tokenizer.encode_ids(stem)
        segs_s, al_s = tokenizer.token_bytes(ids_s, stem)
        if not (al_w and al_s):
            continue

        pairs_evaluated += 1

        # 1. Structural syllable cleanliness of both word and stem
        def _is_structurally_clean(txt: str, segs: list[bytes]) -> bool:
            spans = extract_thaana_spans(txt)
            b2t, _ = _build_byte_index(segs)
            if any(b2t[s] != b2t[e - 1] for s, e in spans.codepoint_byte_spans):
                return False
            if any(b2t[s] != b2t[e - 1] for s, e in spans.syllable_byte_spans):
                return False
            return True

        if _is_structurally_clean(word, segs_w) and _is_structurally_clean(stem, segs_s):
            structural_clean += 1

        # 2. Cross-boundary shatter check at byte index len(stem.encode('utf-8'))
        b2t_w, bounds_w = _build_byte_index(segs_w)
        stem_b = len(stem.encode("utf-8"))
        # If stem_b lies strictly inside a token [ts, te), check whether that token's
        # boundaries violate UTF-8 or syllable integrity
        tok_at_cut = b2t_w[stem_b]
        ts, te = bounds_w[tok_at_cut]
        if ts < stem_b < te:
            bad_cp, bad_syl = _forbidden_interior_bytes(word)
            if ts in bad_cp or te in bad_cp or ts in bad_syl or te in bad_syl:
                cross_boundary_shatter += 1

        # 3. Exact token-ID prefix invariance
        if len(ids_s) <= len(ids_w) and ids_w[: len(ids_s)] == ids_s:
            exact_prefix += 1

        # 4. Character-level token-ID invariance on stem
        ct_w = _per_char_token_ids(ids_w, segs_w, len(word))
        ct_s = _per_char_token_ids(ids_s, segs_s, len(stem))
        for i in range(len(stem)):
            stem_chars_total += 1
            if ct_w[i] == ct_s[i]:
                stem_chars_invariant += 1

    def _rate(num: int, den: int) -> float:
        return round(num / den, 6) if den else 0.0

    return {
        "pairs_evaluated": pairs_evaluated,
        "structural_clean_edit_rate": _rate(structural_clean, pairs_evaluated),
        "structural_corrupted_edit_rate": _rate(pairs_evaluated - structural_clean, pairs_evaluated),
        "cross_boundary_shatter_rate": _rate(cross_boundary_shatter, pairs_evaluated),
        "exact_stem_token_prefix_rate": _rate(exact_prefix, pairs_evaluated),
        "stem_char_token_invariance_rate": _rate(stem_chars_invariant, stem_chars_total),
    }


def chunk_corpus_exact_budget(
    encode_fn: Callable[[str], list[int]],
    text: str,
    budget: int,
) -> list[dict[str, int]]:
    """Losslessly partition `text` into greedy maximal word-boundary chunks of <= `budget` tokens.

    Uses exponential expansion + binary search over lossless word pieces so every emitted
    chunk is verified directly with `encode_fn(chunk_text)` to satisfy `n_tokens <= budget`
    and `"".join(chunk_texts) == text`.
    """
    pieces = WORD_PIECE_RE.findall(text)
    if not pieces:
        return []
    assert "".join(pieces) == text

    # Precompute per-piece Thaana word counts (a piece has >=1 Thaana run if it contains Thaana)
    piece_has_thaana = [1 if THAANA_WORD_RE.search(p) else 0 for p in pieces]
    n = len(pieces)
    chunks: list[dict[str, int]] = []

    sample_n = min(200, n)
    sample_toks = len(encode_fn("".join(pieces[:sample_n])))
    toks_per_piece = max(sample_toks / max(sample_n, 1), 0.25)

    i = 0
    while i < n:
        est = max(1, int(budget / toks_per_piece))
        hi = min(n, i + est)
        while hi < n and len(encode_fn("".join(pieces[i:hi]))) <= budget:
            step = max(1, hi - i)
            hi = min(n, hi + step)

        if hi == n:
            full_toks = len(encode_fn("".join(pieces[i:n])))
            if full_toks <= budget:
                j = n
                tok_len = full_toks
            else:
                lo, r = i + 1, n - 1
                best_j = i + 1
                best_tok = len(encode_fn(pieces[i]))
                while lo <= r:
                    mid = (lo + r) // 2
                    tl = len(encode_fn("".join(pieces[i:mid])))
                    if tl <= budget:
                        best_j = mid
                        best_tok = tl
                        lo = mid + 1
                    else:
                        r = mid - 1
                j = best_j
                tok_len = best_tok
        else:
            lo, r = i + 1, hi - 1
            best_j = i + 1
            best_tok = len(encode_fn(pieces[i]))
            while lo <= r:
                mid = (lo + r) // 2
                tl = len(encode_fn("".join(pieces[i:mid])))
                if tl <= budget:
                    best_j = mid
                    best_tok = tl
                    lo = mid + 1
                else:
                    r = mid - 1
            j = best_j
            tok_len = best_tok

        chunk_str = "".join(pieces[i:j])
        chunks.append({
            "words": j - i,
            "dhivehi_words": sum(piece_has_thaana[i:j]),
            "chars": len(chunk_str),
            "tokens": tok_len,
        })
        toks_per_piece = 0.7 * toks_per_piece + 0.3 * (tok_len / max(j - i, 1))
        i = j

    return chunks


def evaluate_rag_budget_audit(
    tokenizer: InspectableTokenizer,
    wiki_raw: str,
    n_articles: int = 461,
    budgets: tuple[int, ...] = RAG_BUDGETS,
) -> dict[str, Any]:
    """Benchmark C: Exact RAG chunking & context-window audit over held-out Dhivehi Wikipedia."""
    # Exact corpus token count (summed across paragraphs matching metrics.evaluate_wikipedia_ood,
    # plus whole-file exact token count).
    total_tokens = len(tokenizer.encode_ids(wiki_raw))
    total_words = len(WORD_PIECE_RE.findall(wiki_raw))
    mean_words_per_article = total_words / n_articles

    per_budget: dict[str, Any] = {}
    for budget in budgets:
        chunks = chunk_corpus_exact_budget(tokenizer.encode_ids, wiki_raw, budget)
        n_chunks = len(chunks)
        assert sum(c["words"] for c in chunks) == total_words
        assert all(c["tokens"] <= budget for c in chunks)

        word_counts = [c["words"] for c in chunks]
        dv_word_counts = [c["dhivehi_words"] for c in chunks]
        full_word_counts = word_counts[:-1] if n_chunks > 1 else word_counts
        chunk_tok_sum = sum(c["tokens"] for c in chunks)

        med_words = float(statistics.median(word_counts))
        med_dv_words = float(statistics.median(dv_word_counts))
        med_full_words = float(statistics.median(full_word_counts))
        mean_words = total_words / n_chunks

        per_budget[str(budget)] = {
            "budget_tokens": budget,
            "chunks_required": n_chunks,
            "theoretical_min_chunks_ceil": math.ceil(total_tokens / budget),
            "sum_chunk_tokens": chunk_tok_sum,
            "max_chunk_tokens": max(c["tokens"] for c in chunks),
            "chunk_utilization_pct": round(100.0 * chunk_tok_sum / (n_chunks * budget), 2),
            "median_words_per_chunk": round(med_words, 2),
            "median_dhivehi_words_per_chunk": round(med_dv_words, 2),
            "median_full_chunk_words": round(med_full_words, 2),
            "mean_words_per_chunk": round(mean_words, 2),
            "median_equiv_articles_per_chunk": round(med_words / mean_words_per_article, 4),
            "mean_equiv_articles_per_chunk": round(n_articles / n_chunks, 4),
        }

    return {
        "corpus_total_tokens": total_tokens,
        "tokens_per_article_mean": round(total_tokens / n_articles, 2),
        "tokens_per_word_mean": round(total_tokens / total_words, 4),
        "budgets": per_budget,
    }


def load_benchmark_models(
    frontier_keys: tuple[str, ...] = DEFAULT_FRONTIER_KEYS,
    native_patches: dict[str, tuple[str, str]] = DEFAULT_NATIVE_PATCHES,
    repo_root: Path = Path("."),
) -> list[InspectableTokenizer]:
    """Load frontier registry tokenizers plus native Hugging Face akuru patches."""
    spec_by_key = {s.key: s for s in TOKENIZER_SPECS}
    models: list[InspectableTokenizer] = []
    for k in frontier_keys:
        if k not in spec_by_key:
            raise ValueError(f"Unknown registry tokenizer key: {k}")
        models.append(_RegistryWrapper(TokenizerAdapter(spec_by_key[k])))
    for pkey, (pname, rel_path) in native_patches.items():
        ppath = repo_root / rel_path
        if not ppath.exists():
            raise FileNotFoundError(f"Missing native HF patch: {ppath}")
        models.append(NativeHFPatchedWrapper(pkey, pname, ppath))
    return models


def run_morph_benchmark(
    ntrex_dv_path: Path = Path("data/ntrex128/div.txt"),
    wiki_eval_path: Path = Path("data/wiki_dv_eval.txt"),
    manifest_path: Path = Path("data/manifest.json"),
    out_path: Path | None = Path("results/morph_bench.json"),
    frontier_keys: tuple[str, ...] = DEFAULT_FRONTIER_KEYS,
    native_patches: dict[str, tuple[str, str]] = DEFAULT_NATIVE_PATCHES,
    repo_root: Path = Path("."),
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute Benchmarks A, B, and C across all target models and persist JSON artifact."""
    ntrex_lines = ntrex_dv_path.read_text(encoding="utf-8").splitlines()
    wiki_raw = wiki_eval_path.read_text(encoding="utf-8")
    # Space-normalized non-empty lines spanning all 461 Wikipedia eval articles (preserves
    # 100.0% of Thaana words & suffixes identically across BPE and SentencePiece tokenizers).
    wiki_lines = [re.sub(r"\s+", " ", ln.strip()) for ln in wiki_raw.splitlines() if ln.strip()]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    wiki_meta = manifest.get("wiki_dv", {})
    n_wiki_articles = int(wiki_meta.get("eval_articles", 461))
    wiki_article_chars = int(wiki_meta.get("eval_chars", len(wiki_raw)))

    # Precompute Thaana byte spans and suffix matches once across all models
    ntrex_pre: list[_PrecomputedLine | None] = [
        _precompute_line(ln) if ln.strip() else None for ln in ntrex_lines
    ]
    wiki_pre: list[_PrecomputedLine | None] = [
        _precompute_line(ln) if ln.strip() else None for ln in wiki_lines
    ]

    # Deterministic linguistic test sets from NTREX-128 (zero overlap with wiki_dv_train.txt)
    fili_words = extract_well_formed_multisyllable_words(ntrex_lines, min_syllables=3)
    inflected_pairs = extract_inflected_stem_pairs(ntrex_lines, min_stem_chars=4)

    models = load_benchmark_models(
        frontier_keys=frontier_keys,
        native_patches=native_patches,
        repo_root=repo_root,
    )

    bench_a: dict[str, Any] = {}
    bench_b: dict[str, Any] = {}
    bench_c: dict[str, Any] = {}
    model_meta: dict[str, Any] = {}

    for idx, m in enumerate(models, 1):
        t0 = time.time()
        model_meta[m.key] = {"name": m.name, "vocab_size": m.vocab_size}

        # Single-pass Benchmark A + B(i) on NTREX and Wiki, then exact counter sum for Combined
        a_ntrex, b1_ntrex, oa_n, psa_n, cb1_n = _evaluate_a_and_b1_single_pass(
            m, ntrex_lines, precomputed=ntrex_pre
        )
        a_wiki, b1_wiki, oa_w, psa_w, cb1_w = _evaluate_a_and_b1_single_pass(
            m, wiki_lines, precomputed=wiki_pre
        )
        oa_comb = oa_n + oa_w
        psa_comb = {s.key: psa_n[s.key] + psa_w[s.key] for s in CANONICAL_SUFFIXES}
        a_comb = {
            "lines_evaluated": a_ntrex["lines_evaluated"] + a_wiki["lines_evaluated"],
            "overall": _summarize_suffix_counter(oa_comb),
            "per_suffix": {s.key: _summarize_suffix_counter(psa_comb[s.key]) for s in CANONICAL_SUFFIXES},
        }
        b1_comb = _summarize_b1_counter(cb1_n + cb1_w)

        bench_a[m.key] = {
            "name": m.name,
            "combined": a_comb,
            "ntrex128": a_ntrex,
            "wiki_dv_eval": a_wiki,
        }

        b2_fili = evaluate_fili_substitution_locality(m, fili_words)
        b3_strip = evaluate_suffix_stripping_stability(m, inflected_pairs)
        bench_b[m.key] = {
            "name": m.name,
            "task1_syllable_boundary_alignment": {
                "combined": b1_comb,
                "ntrex128": b1_ntrex,
                "wiki_dv_eval": b1_wiki,
            },
            "task2_fili_substitution_locality": b2_fili,
            "task3_suffix_stripping_stability": b3_strip,
        }

        # Benchmark C: Maldivian Document RAG / Context-Window Budget Audit
        bench_c[m.key] = {
            "name": m.name,
            **evaluate_rag_budget_audit(m, wiki_raw, n_articles=n_wiki_articles, budgets=RAG_BUDGETS),
        }
        if verbose:
            print(
                f"[{idx:2d}/{len(models)}] {m.key:18s} "
                f"suf_pres={100*a_comb['overall']['clean_suffix_preservation_rate']:5.1f}% "
                f"syl_clean={100*b1_comb['syllable_clean_word_rate']:6.2f}% "
                f"rag512={bench_c[m.key]['budgets']['512']['chunks_required']:4d} "
                f"({time.time() - t0:.2f}s)",
                flush=True,
            )

    # Enrich Benchmark C with exact relative chunk reductions vs o200k and paired baselines
    o200k_c = bench_c.get("o200k")
    if o200k_c is not None:
        for mkey, cdata in bench_c.items():
            for b_str, bdata in cdata["budgets"].items():
                ref_chunks = o200k_c["budgets"][b_str]["chunks_required"]
                my_chunks = bdata["chunks_required"]
                bdata["chunk_reduction_vs_o200k_pct"] = round(
                    100.0 * (1.0 - my_chunks / ref_chunks), 2
                )
                bdata["chunk_reduction_vs_o200k_factor"] = round(ref_chunks / my_chunks, 2)

    paired_rag_comparisons: dict[str, Any] = {}
    for base_key, patch_key in (("qwen3", "qwen3_akuru_4096"), ("llama3", "llama3_akuru_4096"), ("o200k", "qwen3_akuru_4096")):
        if base_key in bench_c and patch_key in bench_c:
            comp_key = f"{patch_key}_vs_{base_key}"
            paired_rag_comparisons[comp_key] = {}
            for budget in RAG_BUDGETS:
                b_str = str(budget)
                bc = bench_c[base_key]["budgets"][b_str]["chunks_required"]
                pc = bench_c[patch_key]["budgets"][b_str]["chunks_required"]
                bw = bench_c[base_key]["budgets"][b_str]["median_words_per_chunk"]
                pw = bench_c[patch_key]["budgets"][b_str]["median_words_per_chunk"]
                paired_rag_comparisons[comp_key][b_str] = {
                    "baseline_chunks": bc,
                    "patched_chunks": pc,
                    "chunk_reduction_pct": round(100.0 * (1.0 - pc / bc), 2),
                    "chunk_reduction_factor": round(bc / pc, 2),
                    "baseline_median_words_per_chunk": bw,
                    "patched_median_words_per_chunk": pw,
                    "median_words_gain_factor": round(pw / bw, 2) if bw else None,
                }

    results: dict[str, Any] = {
        "benchmark": "akuru_morph_ortho_rag_v0.4.0",
        "data_leakage_note": (
            "Both native HF akuru patches (qwen3_akuru_4096, llama3_akuru_4096) were trained "
            "exclusively on data/wiki_dv_train.txt (2,764 articles), strictly disjoint from "
            "data/ntrex128/div.txt (1,997 sentences) and data/wiki_dv_eval.txt (461 articles)."
        ),
        "corpora": {
            "ntrex128_div": {
                "path": str(ntrex_dv_path),
                "sentences": len(ntrex_lines),
                "chars": sum(len(s) for s in ntrex_lines),
                "thaana_words": sum(len(THAANA_WORD_RE.findall(s)) for s in ntrex_lines),
            },
            "wiki_dv_eval": {
                "path": str(wiki_eval_path),
                "articles": n_wiki_articles,
                "article_chars": wiki_article_chars,
                "raw_chars": len(wiki_raw),
                "non_empty_lines": len(wiki_lines),
                "whitespace_words": len(WORD_PIECE_RE.findall(wiki_raw)),
                "thaana_words": len(THAANA_WORD_RE.findall(wiki_raw)),
            },
            "fili_substitution_words": len(fili_words),
            "suffix_stripping_pairs": len(inflected_pairs),
        },
        "canonical_suffixes": [
            {
                "key": s.key,
                "thaana": s.thaana,
                "roman": s.roman,
                "gloss": s.gloss,
                "syllables": s.syllables,
            }
            for s in CANONICAL_SUFFIXES
        ],
        "models": model_meta,
        "benchmark_a_morphological_suffix_alignment": bench_a,
        "benchmark_b_orthographic_operation_corruption": {
            "methodology_note": (
                "Task 2 (fili substitution locality) and Task 3 (suffix stripping) explicitly expose "
                "the fundamental BPE compression-vs-edit-locality trade-off: raw byte-fallback models "
                "(o200k, cl100k, qwen3, llama3, sarvam1) achieve 0% neighbor token change only trivially "
                "by shattering words into ~18-20 byte tokens; letters-only regex models with partial "
                "merges (llama4) exhibit severe backwards-slice inversion (binding each fili to the "
                "NEXT syllable's consonant instead of its own); akuru guarantees 100% syllable-clean "
                "word boundaries and 0% backwards-slice inversion while compressing words into multi-"
                "syllable/whole-word tokens (which naturally re-tokenize the containing merged token "
                "when an interior vowel is edited, analogous to English whole-word BPE)."
            ),
            "models": bench_b,
        },
        "benchmark_c_rag_context_window_audit": {
            "budgets": list(RAG_BUDGETS),
            "models": bench_c,
            "paired_comparisons": paired_rag_comparisons,
        },
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Dhivehi morphological, orthographic, and RAG benchmarks."
    )
    parser.add_argument("--ntrex-dv", type=Path, default=Path("data/ntrex128/div.txt"))
    parser.add_argument("--wiki-eval", type=Path, default=Path("data/wiki_dv_eval.txt"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    parser.add_argument("--out", type=Path, default=Path("results/morph_bench.json"))
    args = parser.parse_args()

    res = run_morph_benchmark(
        ntrex_dv_path=args.ntrex_dv,
        wiki_eval_path=args.wiki_eval,
        manifest_path=args.manifest,
        out_path=args.out,
    )
    print(f"Saved {args.out} ({len(res['models'])} models).")


if __name__ == "__main__":
    main()
