"""Verification tests for Dhivehi morphological, orthographic, and RAG benchmarks."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from akuru.morph_bench import (
    CANONICAL_SUFFIXES,
    chunk_corpus_exact_budget,
    detect_dhivehi_suffix,
    evaluate_fili_substitution_locality,
    evaluate_suffix_alignment,
    evaluate_suffix_stripping_stability,
    evaluate_syllable_word_alignment,
)
from akuru.thaana import is_thaana_consonant, is_thaana_fili, segment_thaana_clusters


class _MockTokenizer:
    """Deterministic toy tokenizer for verifying exact metric definitions."""

    def __init__(self, key: str, mode: str) -> None:
        self.key = key
        self.name = key
        self.mode = mode
        self._vocab: dict[bytes, int] = {}
        self.vocab_size = 10000

    def _id_for(self, raw: bytes) -> int:
        if raw not in self._vocab:
            self._vocab[raw] = len(self._vocab) + 1
        return self._vocab[raw]

    def _segment_bytes(self, text: str) -> list[bytes]:
        if self.mode == "raw_byte":
            return [bytes([b]) for b in text.encode("utf-8")]
        if self.mode == "codepoint":
            return [ch.encode("utf-8") for ch in text]
        if self.mode == "syllable":
            return [u.encode("utf-8") for u in segment_thaana_clusters(text)]
        if self.mode == "backwards_slice":
            # Simulates cl100k/Llama-4 backwards slicing: groups (fili + next consonant)
            segs: list[bytes] = []
            i = 0
            n = len(text)
            while i < n:
                if is_thaana_fili(text[i]) and i + 1 < n and is_thaana_consonant(text[i + 1]):
                    segs.append(text[i : i + 2].encode("utf-8"))
                    i += 2
                else:
                    segs.append(text[i].encode("utf-8"))
                    i += 1
            return segs
        if self.mode == "morpheme_exact":
            # Emits standalone canonical suffix if word has one, whole word otherwise
            segs = []
            for part in text.split(" "):
                if segs:
                    segs.append(b" ")
                det = detect_dhivehi_suffix(part)
                if det is not None:
                    spec, stem = det
                    segs.append(stem.encode("utf-8"))
                    segs.append(spec.thaana.encode("utf-8"))
                else:
                    segs.append(part.encode("utf-8"))
            return segs
        if self.mode == "whole_word":
            segs = []
            for part in text.split(" "):
                if segs:
                    segs.append(b" ")
                segs.append(part.encode("utf-8"))
            return segs
        raise ValueError(f"Unknown mode: {self.mode}")

    def encode_ids(self, text: str) -> list[int]:
        return [self._id_for(b) for b in self._segment_bytes(text)]

    def token_bytes(self, ids: list[int], original_text: str) -> tuple[list[bytes], bool]:
        segs = self._segment_bytes(original_text)
        assert len(segs) == len(ids)
        return segs, (b"".join(segs) == original_text.encode("utf-8"))


def test_suffix_detector_canonical_accuracy_and_priority() -> None:
    cases = [
        ("ޤައުމުތަކުގެ", "thakuge", "ޤައުމު"),     # longest-match beats -ގެ
        ("ދިރާސާއަކުން", "akun", "ދިރާސާ"),
        ("ދިވެހިރާއްޖޭގެ", "ge", "ދިވެހިރާއްޖޭ"),
        ("މާލޭގައި", "gai", "މާލޭ"),
        ("ރާއްޖެއަށް", "ah", "ރާއްޖެ"),
        ("ބަލިތައް", "thah", "ބަލި"),
        ("ތެރެއިން", "in", "ތެރެ"),
        ("ހުރެއެވެ", "eve", "ހުރެ"),
        ("މައްސަލައެއް", "eh", "މައްސަލަ"),
    ]
    for word, expected_key, expected_stem in cases:
        det = detect_dhivehi_suffix(word)
        assert det is not None, f"Failed to detect suffix in {word}"
        spec, stem = det
        assert spec.key == expected_key
        assert stem == expected_stem

    # Every canonical suffix key is covered
    assert len(CANONICAL_SUFFIXES) == 9

    # Exclusions and degenerate inputs
    for non_inflected in ("", "ގެ", "ގައި", "ތަކުގެ", "ތަކުގައި", "ޙުސައިން", "އޮންލައިން", "ޗެއިން", "ަގެ"):
        assert detect_dhivehi_suffix(non_inflected) is None


def test_suffix_alignment_mock_tokenizers_exact_buckets() -> None:
    lines = ["ޤައުމުތަކުގެ މާލޭގައި ހުރެއެވެ"]  # 3 canonical suffixes: thakuge, gai, eve

    # 1. Raw byte -> 100% byte shattered
    res_byte = evaluate_suffix_alignment(_MockTokenizer("byte", "raw_byte"), lines)["overall"]
    assert res_byte["total_occurrences"] == 3
    assert res_byte["clean_suffix_preservation_rate"] == 0.0
    assert res_byte["suffix_shattering_rate"] == 1.0
    assert res_byte["byte_shattered_rate"] == 1.0
    assert res_byte["mid_syllable_only_shattered_rate"] == 0.0

    # 2. Codepoint -> 100% mid-syllable shattered (0% byte shattered)
    res_cp = evaluate_suffix_alignment(_MockTokenizer("cp", "codepoint"), lines)["overall"]
    assert res_cp["total_occurrences"] == 3
    assert res_cp["clean_suffix_preservation_rate"] == 0.0
    assert res_cp["suffix_shattering_rate"] == 1.0
    assert res_cp["byte_shattered_rate"] == 0.0
    assert res_cp["mid_syllable_only_shattered_rate"] == 1.0

    # 3. Backwards-sliced -> 100% shattered
    res_bs = evaluate_suffix_alignment(_MockTokenizer("bs", "backwards_slice"), lines)["overall"]
    assert res_bs["suffix_shattering_rate"] == 1.0
    assert res_bs["clean_suffix_preservation_rate"] == 0.0

    # 4. Syllable-atomic -> 0% shattered, 100% clean mid-suffix syllable split (all 3 are multi-syllable!)
    res_syl = evaluate_suffix_alignment(_MockTokenizer("syl", "syllable"), lines)["overall"]
    assert res_syl["suffix_shattering_rate"] == 0.0
    assert res_syl["clean_mid_suffix_syllable_split_rate"] == 1.0
    assert res_syl["exact_stem_suffix_boundary_rate"] == 1.0

    # 5. Exact morpheme splitter -> 100% intact standalone suffix
    res_m = evaluate_suffix_alignment(_MockTokenizer("m", "morpheme_exact"), lines)["overall"]
    assert res_m["clean_suffix_preservation_rate"] == 1.0
    assert res_m["intact_standalone_suffix_rate"] == 1.0
    assert res_m["suffix_shattering_rate"] == 0.0

    # 6. Whole-word tokenizer -> 100% intact whole word
    res_w = evaluate_suffix_alignment(_MockTokenizer("w", "whole_word"), lines)["overall"]
    assert res_w["clean_suffix_preservation_rate"] == 1.0
    assert res_w["intact_whole_word_rate"] == 1.0
    assert res_w["suffix_shattering_rate"] == 0.0


def test_orthographic_locality_and_backwards_slice_inversion() -> None:
    words = ["ދިވެހިރާއްޖެ", "ރަށުގައި", "މަޒުމޫނު"]
    pairs = [("މާލޭގައި", "މާލޭ", "gai"), ("ޤައުމުތަކުގެ", "ޤައުމު", "thakuge")]

    # Syllable-atomic tokenizer: 100% clean words, 100% own-consonant coupling, 0% other-syllable bleed, 0% inversion
    syl = _MockTokenizer("syl", "syllable")
    b1 = evaluate_syllable_word_alignment(syl, [" ".join(words)])
    assert b1["syllable_clean_word_rate"] == 1.0
    assert b1["syllable_word_corruption_rate"] == 0.0

    b2 = evaluate_fili_substitution_locality(syl, words)
    assert b2["own_consonant_coupled_rate"] == 1.0
    assert b2["other_syllables_changed_rate"] == 0.0
    assert b2["right_consonant_bleed_rate"] == 0.0
    assert b2["backwards_slice_inversion_rate"] == 0.0

    b3 = evaluate_suffix_stripping_stability(syl, pairs)
    assert b3["structural_clean_edit_rate"] == 1.0
    assert b3["cross_boundary_shatter_rate"] == 0.0
    assert b3["exact_stem_token_prefix_rate"] == 1.0
    assert b3["stem_char_token_invariance_rate"] == 1.0

    # Backwards-sliced tokenizer: 0% clean words, 100% right-consonant bleed, 100% backwards-slice inversion!
    bs = _MockTokenizer("bs", "backwards_slice")
    bs1 = evaluate_syllable_word_alignment(bs, [" ".join(words)])
    assert bs1["syllable_clean_word_rate"] == 0.0
    assert bs1["mid_syllable_only_corrupted_word_rate"] == 1.0

    bs2 = evaluate_fili_substitution_locality(bs, words)
    assert bs2["own_consonant_coupled_rate"] == 0.0
    assert bs2["right_consonant_bleed_rate"] == 1.0
    assert bs2["backwards_slice_inversion_rate"] == 1.0

    bs3 = evaluate_suffix_stripping_stability(bs, pairs)
    assert bs3["structural_clean_edit_rate"] == 0.0
    assert bs3["cross_boundary_shatter_rate"] == 1.0


def test_rag_chunker_lossless_and_budget_compliant() -> None:
    sample = ("ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ. " * 40).strip()
    syl = _MockTokenizer("syl", "syllable")
    chunks_small = chunk_corpus_exact_budget(syl.encode_ids, sample, budget=25)
    chunks_large = chunk_corpus_exact_budget(syl.encode_ids, sample, budget=100)

    assert sum(c["words"] for c in chunks_small) == len(sample.split())
    assert sum(c["words"] for c in chunks_large) == len(sample.split())
    assert sum(c["chars"] for c in chunks_small) == len(sample)
    assert all(c["tokens"] <= 25 for c in chunks_small)
    assert all(c["tokens"] <= 100 for c in chunks_large)
    assert len(chunks_small) > len(chunks_large)


def test_morph_bench_json_artifact_invariants() -> None:
    res_path = Path("results/morph_bench.json")
    if not res_path.exists():
        pytest.skip("results/morph_bench.json not generated yet")

    data = json.loads(res_path.read_text(encoding="utf-8"))

    # 1. All required frontier + paired + patched models present
    expected_models = {
        "o200k",
        "cl100k",
        "llama4",
        "llama3",
        "qwen35",
        "qwen3",
        "gemma3",
        "sarvam1",
        "mt5",
        "qwen3_akuru_4096",
        "llama3_akuru_4096",
    }
    assert expected_models.issubset(set(data["models"].keys()))

    # 2. Corpus metadata exactness
    assert data["corpora"]["ntrex128_div"]["sentences"] == 1997
    assert data["corpora"]["wiki_dv_eval"]["articles"] == 461
    assert data["corpora"]["wiki_dv_eval"]["article_chars"] == 952846

    # 3. Benchmark A exact denominators, exhaustive partitions, and scientific invariants
    ba = data["benchmark_a_morphological_suffix_alignment"]
    a_totals = {ba[m]["combined"]["overall"]["total_occurrences"] for m in expected_models}
    assert len(a_totals) == 1, f"Mismatched Benchmark A denominators across models: {a_totals}"
    total_suf = next(iter(a_totals))
    assert total_suf > 25000

    for m in expected_models:
        ov = ba[m]["combined"]["overall"]
        assert (
            ov["clean_preserved_count"]
            + ov["clean_mid_suffix_syllable_split_count"]
            + ov["shattered_count"]
            == ov["total_occurrences"]
        )
        assert (
            ov["intact_standalone_count"]
            + ov["intact_whole_word_count"]
            + ov["intact_stem_tail_plus_suffix_count"]
            == ov["clean_preserved_count"]
        )
        assert ov["byte_shattered_count"] + ov["mid_syllable_only_shattered_count"] == ov["shattered_count"]

    for m in ("o200k", "cl100k", "llama4", "llama3", "qwen3", "sarvam1"):
        assert ba[m]["combined"]["overall"]["suffix_shattering_rate"] > 0.99
        assert ba[m]["combined"]["overall"]["clean_suffix_preservation_rate"] < 0.01

    for m in ("qwen3_akuru_4096", "llama3_akuru_4096"):
        assert ba[m]["combined"]["overall"]["suffix_shattering_rate"] == 0.0
        assert ba[m]["combined"]["overall"]["clean_suffix_preservation_rate"] > 0.98

    # 4. Benchmark B exact denominators, partitions, and findings
    bb = data["benchmark_b_orthographic_operation_corruption"]["models"]
    b1_totals = {bb[m]["task1_syllable_boundary_alignment"]["combined"]["total_words"] for m in expected_models}
    b2_totals = {bb[m]["task2_fili_substitution_locality"]["words_evaluated"] for m in expected_models}
    b3_totals = {bb[m]["task3_suffix_stripping_stability"]["pairs_evaluated"] for m in expected_models}
    assert len(b1_totals) == 1 and next(iter(b1_totals)) > 120000
    assert len(b2_totals) == 1 and next(iter(b2_totals)) > 5000
    assert len(b3_totals) == 1 and next(iter(b3_totals)) > 2500

    for m in expected_models:
        t1 = bb[m]["task1_syllable_boundary_alignment"]["combined"]
        assert (
            t1["syllable_clean_words"]
            + t1["utf8_corrupted_words"]
            + t1["mid_syllable_only_corrupted_words"]
            == t1["total_words"]
        )

    for m in ("qwen3_akuru_4096", "llama3_akuru_4096"):
        assert bb[m]["task1_syllable_boundary_alignment"]["combined"]["syllable_clean_word_rate"] == 1.0
        assert bb[m]["task2_fili_substitution_locality"]["own_consonant_coupled_rate"] == 1.0
        assert bb[m]["task2_fili_substitution_locality"]["backwards_slice_inversion_rate"] == 0.0
        assert bb[m]["task3_suffix_stripping_stability"]["structural_clean_edit_rate"] == 1.0
        assert bb[m]["task3_suffix_stripping_stability"]["cross_boundary_shatter_rate"] == 0.0

    # Frontier baselines fail syllable alignment; Llama 4 shows severe backwards-slice inversion
    for m in ("o200k", "cl100k", "llama4", "llama3", "qwen3", "sarvam1"):
        assert bb[m]["task1_syllable_boundary_alignment"]["combined"]["syllable_clean_word_rate"] < 0.01
    assert bb["llama4"]["task2_fili_substitution_locality"]["backwards_slice_inversion_rate"] > 0.85

    # 5. Benchmark C RAG budget invariants
    bc = data["benchmark_c_rag_context_window_audit"]["models"]
    for m in expected_models:
        tot_toks = bc[m]["corpus_total_tokens"]
        prev_chunks = None
        for b in (512, 4096, 32768):
            bd = bc[m]["budgets"][str(b)]
            assert bd["max_chunk_tokens"] <= b
            assert bd["theoretical_min_chunks_ceil"] == math.ceil(tot_toks / b)
            assert bd["chunks_required"] >= bd["theoretical_min_chunks_ceil"]
            if prev_chunks is not None:
                assert bd["chunks_required"] < prev_chunks
            prev_chunks = bd["chunks_required"]

    # Major RAG chunk reduction for akuru patches vs o200k / unpatched baselines
    for patch_key in ("qwen3_akuru_4096", "llama3_akuru_4096"):
        b512 = bc[patch_key]["budgets"]["512"]
        assert b512["chunk_reduction_vs_o200k_pct"] > 80.0
        assert b512["chunk_reduction_vs_o200k_factor"] > 6.5
        assert b512["median_words_per_chunk"] > 200.0
