"""Verification test suite for akuru: Thaana analysis, pre-tokenizer bug, and lossless BPE fix."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from akuru.fix import O200kThaanaPatchedTokenizer, ThaanaSyllableBPE, _all_canonical_thaana_atoms
from akuru.metrics import CL100K_PRETOK_RE, O200K_PRETOK_RE
from akuru.registry import TokenizerAdapter, TOKENIZER_SPECS
from akuru.thaana import (
    count_splits,
    extract_thaana_spans,
    is_thaana,
    is_thaana_consonant,
    is_thaana_fili,
    segment_thaana_clusters,
)


def test_thaana_unicode_classification() -> None:
    # Core consonants + Arabic dotted consonants + Addu naa
    assert is_thaana_consonant("ދ")
    assert is_thaana_consonant("ހ")
    assert is_thaana_consonant("ޱ")  # U+07B1
    assert not is_thaana_consonant("ި")
    assert not is_thaana_consonant("A")

    # Fili marks (U+07A6..U+07B0)
    for fili in ("ަ", "ާ", "ި", "ީ", "ު", "ޫ", "ެ", "ޭ", "ޮ", "ޯ", "ް"):
        assert is_thaana(fili)
        assert is_thaana_fili(fili)
        assert not is_thaana_consonant(fili)


def test_thaana_span_extraction_and_prenasal_noonu() -> None:
    # "ދިވެހިރާއްޖެ" = 6 consonant+fili syllables = 12 codepoints = 24 UTF-8 bytes
    word = "ދިވެހިރާއްޖެ"
    spans = extract_thaana_spans(word)
    assert len(spans.codepoint_byte_spans) == 12
    assert len(spans.syllable_byte_spans) == 6
    assert spans.bare_consonant_count == 0
    assert spans.fili_count == 6

    # Prenasalized word "ރަނގަޅު" has bare noonu (ނ without fili): 3 syllables + 1 bare consonant
    prenasal = "ރަނގަޅު"
    sp2 = extract_thaana_spans(prenasal)
    assert len(sp2.syllable_byte_spans) == 3
    assert sp2.bare_consonant_count == 1
    assert len(sp2.codepoint_byte_spans) == 7
    assert segment_thaana_clusters(prenasal) == ["ރަ", "ނ", "ގަ", "ޅު"]


def test_split_counting_exactness() -> None:
    word = "ދިވެހިރާއްޖެ"  # 24 bytes, 12 codepoints, 6 syllables
    spans = extract_thaana_spans(word)

    # Case 1: 24 single-byte tokens -> 100% byte split, 100% syllable split, 0 clean-cp syllable splits
    st_bytes = count_splits([1] * 24, spans)
    assert st_bytes["utf8_byte_splits"] == 12
    assert st_bytes["syllable_splits_total"] == 6
    assert st_bytes["syllable_splits_clean_cp"] == 0

    # Case 2: 12 single-codepoint tokens (2 bytes each) -> 0 byte splits, 6 clean-cp syllable splits
    st_cp = count_splits([2] * 12, spans)
    assert st_cp["utf8_byte_splits"] == 0
    assert st_cp["syllable_splits_total"] == 6
    assert st_cp["syllable_splits_clean_cp"] == 6

    # Case 3: 6 syllable tokens (4 bytes each) -> 0 byte splits, 0 syllable splits
    st_syl = count_splits([4] * 6, spans)
    assert st_syl["utf8_byte_splits"] == 0
    assert st_syl["syllable_splits_total"] == 0
    assert st_syl["syllable_splits_clean_cp"] == 0


def test_cl100k_pretokenizer_backwards_slice_bug() -> None:
    """Prove that cl100k/Qwen/Llama-3 regex slices every Thaana word backwards across fili."""
    word = "ދިވެހިރާއްޖެ"
    cl_pieces = CL100K_PRETOK_RE.findall(word)
    o2_pieces = O200K_PRETOK_RE.findall(word)

    # o200k keeps the entire Dhivehi word intact as 1 pre-token
    assert o2_pieces == [word]

    # cl100k shatters it into 7 pieces, gluing each fili onto the NEXT consonant!
    assert len(cl_pieces) == 7
    assert cl_pieces == ["ދ", "ިވ", "ެހ", "ިރ", "ާއ", "ްޖ", "ެ"]


def test_thaana_syllable_bpe_guarantees_on_adversarial_inputs() -> None:
    sample_train = (
        "ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ. "
        "ރަނގަޅު ތައުލީމީ ނިޒާމެއް ބިނާކުރަން ޖެހެއެވެ. "
        "މާލޭގައި ގިނަ އަދަދެއްގެ މީހުން ދިރިއުޅެއެވެ. "
    ) * 20

    bpe = ThaanaSyllableBPE.train(sample_train, total_budget=530)
    patched = O200kThaanaPatchedTokenizer(bpe)

    adversarial_cases = [
        "",
        "Hello, world! 12345",
        "ދިވެހިރާއްޖެ",
        "ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ.",
        "ރަނގަޅު",  # bare prenasal noonu
        "Code-switching: Malé (މާލެ) is 4.1755° N, 73.5093° E — މަރުޙަބާ!",
        "Unseen OOV gibberish: ޱޫޡޭޥޯޘީޗް",  # includes Addu naa U+07B1 + Arabic dotted consonants
        "Punctuation: ، ؛ ؟ «ދިވެހި»\n\t  trailing  ",
        "Emoji + Thaana: 🇲🇻 ދިވެހި 🌊",
    ]

    # Verify 100% lossless round-trip, 0% UTF-8 byte splits, 0% syllable splits on ALL cases
    for text in adversarial_cases:
        ids = patched.encode_ids(text)
        assert patched.decode_ids(ids) == text
        segs = patched.token_bytes(ids)
        assert b"".join(segs) == text.encode("utf-8")
        spans = extract_thaana_spans(text)
        st = count_splits([len(b) for b in segs], spans)
        assert st["utf8_byte_splits"] == 0, f"Byte split on {text!r}"
        assert st["syllable_splits_total"] == 0, f"Syllable split on {text!r}"

    # Verify 0% English regression against unmodified o200k_base
    en_text = "The Maldives is an archipelagic state in South Asia, situated in the Indian Ocean."
    assert patched.encode_ids(en_text) == patched.base.encode(en_text)


def test_canonical_thaana_atom_count() -> None:
    atoms = _all_canonical_thaana_atoms()
    # 1 space + 64 Thaana block codepoints + 39*11 canonical consonant+fili syllables = 494
    assert len(atoms) == 1 + 64 + 39 * 11


def test_benchmark_artifacts_exist_and_consistent() -> None:
    """Verify generated results/benchmark.json invariants once benchmark has run."""
    res_path = Path("results/benchmark.json")
    if not res_path.exists():
        pytest.skip("results/benchmark.json not generated yet")

    data = json.loads(res_path.read_text(encoding="utf-8"))
    assert data["corpus_summary"]["ntrex128_sentences"] == 1997
    assert len(data["leaderboard"]) == len(TOKENIZER_SPECS)

    by_key = {r["key"]: r for r in data["leaderboard"]}
    # Verify key empirical findings hold strictly
    assert by_key["o200k"]["utf8_byte_split_rate"] > 0.99
    assert by_key["cl100k"]["vocab_audit"]["regex_has_pM"] is False
    assert by_key["o200k"]["vocab_audit"]["regex_has_pM"] is True
    assert by_key["xlmr"]["unk_sentence_rate"] > 0.95
    assert by_key["nllb200"]["unk_sentence_rate"] > 0.95

    # Verify akuru +4096 patch beats every production tokenizer with 0% splits and 100% roundtrip
    ab = data["fix_study"]["ablation_4096"]
    ak = ab["akuru_syllable_aligned_bpe"]
    assert ak["roundtrip_exact_rate"] == 1.0
    assert ak["utf8_byte_split_rate"] == 0.0
    assert ak["syllable_split_rate"] == 0.0
    assert ak["english_zero_regression"] is True
    assert ak["token_tax"] < by_key["gemma3"]["token_tax"]
    # And cl100k regex ablation proves missing \p{M} traps syllable splits near 100%
    assert ab["cl100k_regex_no_pM_byte_bpe"]["syllable_split_rate"] > 0.90
