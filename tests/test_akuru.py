"""Verification test suite for akuru v0.2.0: Thaana analysis, 2026 metrics, native HF patch, and invariants."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from akuru.fix import O200kThaanaPatchedTokenizer, ThaanaSyllableBPE, _all_canonical_thaana_atoms
from akuru.metrics import (
    CL100K_PRETOK_RE,
    O200K_PRETOK_RE,
    gini_coefficient,
    renyi_efficiency,
)
from akuru.registry import TOKENIZER_SPECS
from akuru.thaana import (
    count_splits,
    extract_thaana_spans,
    is_thaana,
    is_thaana_consonant,
    is_thaana_fili,
    segment_thaana_clusters,
)


def test_thaana_unicode_classification() -> None:
    assert is_thaana_consonant("ދ")
    assert is_thaana_consonant("ހ")
    assert is_thaana_consonant("ޱ")  # U+07B1
    assert not is_thaana_consonant("ި")
    assert not is_thaana_consonant("A")

    for fili in ("ަ", "ާ", "ި", "ީ", "ު", "ޫ", "ެ", "ޭ", "ޮ", "ޯ", "ް"):
        assert is_thaana(fili)
        assert is_thaana_fili(fili)
        assert not is_thaana_consonant(fili)


def test_thaana_span_extraction_and_prenasal_noonu() -> None:
    word = "ދިވެހިރާއްޖެ"
    spans = extract_thaana_spans(word)
    assert len(spans.codepoint_byte_spans) == 12
    assert len(spans.syllable_byte_spans) == 6
    assert spans.bare_consonant_count == 0
    assert spans.fili_count == 6

    prenasal = "ރަނގަޅު"
    sp2 = extract_thaana_spans(prenasal)
    assert len(sp2.syllable_byte_spans) == 3
    assert sp2.bare_consonant_count == 1
    assert len(sp2.codepoint_byte_spans) == 7
    assert segment_thaana_clusters(prenasal) == ["ރަ", "ނ", "ގަ", "ޅު"]


def test_split_counting_exactness() -> None:
    word = "ދިވެހިރާއްޖެ"
    spans = extract_thaana_spans(word)

    st_bytes = count_splits([1] * 24, spans)
    assert st_bytes["utf8_byte_splits"] == 12
    assert st_bytes["syllable_splits_total"] == 6
    assert st_bytes["syllable_splits_clean_cp"] == 0

    st_cp = count_splits([2] * 12, spans)
    assert st_cp["utf8_byte_splits"] == 0
    assert st_cp["syllable_splits_total"] == 6
    assert st_cp["syllable_splits_clean_cp"] == 6

    st_syl = count_splits([4] * 6, spans)
    assert st_syl["utf8_byte_splits"] == 0
    assert st_syl["syllable_splits_total"] == 0
    assert st_syl["syllable_splits_clean_cp"] == 0


def test_cl100k_pretokenizer_backwards_slice_bug() -> None:
    word = "ދިވެހިރާއްޖެ"
    cl_pieces = CL100K_PRETOK_RE.findall(word)
    o2_pieces = O200K_PRETOK_RE.findall(word)

    assert o2_pieces == [word]
    assert len(cl_pieces) == 7
    assert cl_pieces == ["ދ", "ިވ", "ެހ", "ިރ", "ާއ", "ްޖ", "ެ"]


def test_renyi_and_gini_metrics() -> None:
    # Uniform distribution -> Rényi efficiency = 1.0
    uniform = Counter({i: 100 for i in range(16)})
    assert renyi_efficiency(uniform, alpha=2.5) == pytest.approx(1.0, abs=1e-9)

    # Skewed distribution -> strictly lower efficiency
    skewed = Counter({0: 1000, 1: 1, 2: 1, 3: 1})
    assert 0.0 < renyi_efficiency(skewed, alpha=2.5) < 0.2

    # Equal values -> Gini = 0.0
    assert gini_coefficient([1.0, 1.0, 1.0, 1.0]) == pytest.approx(0.0, abs=1e-9)
    # Unequal values -> Gini > 0
    assert gini_coefficient([1.0, 1.0, 1.0, 10.0]) > 0.4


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
        "ރަނގަޅު",
        "Code-switching: Malé (މާލެ) is 4.1755° N, 73.5093° E — މަރުޙަބާ!",
        "Unseen OOV gibberish: ޱޫޡޭޥޯޘީޗް",
        "Punctuation: ، ؛ ؟ «ދިވެހި»\n\t  trailing  ",
        "Emoji + Thaana: 🇲🇻 ދިވެހި 🌊",
    ]

    for text in adversarial_cases:
        ids = patched.encode_ids(text)
        assert patched.decode_ids(ids) == text
        segs = patched.token_bytes(ids)
        assert b"".join(segs) == text.encode("utf-8")
        spans = extract_thaana_spans(text)
        st = count_splits([len(b) for b in segs], spans)
        assert st["utf8_byte_splits"] == 0, f"Byte split on {text!r}"
        assert st["syllable_splits_total"] == 0, f"Syllable split on {text!r}"

    en_text = "The Maldives is an archipelagic state in South Asia, situated in the Indian Ocean."
    assert patched.encode_ids(en_text) == patched.base.encode(en_text)


def test_canonical_thaana_atom_count() -> None:
    atoms = _all_canonical_thaana_atoms()
    assert len(atoms) == 1 + 64 + 39 * 11


def test_v02_benchmark_artifacts_and_2026_findings() -> None:
    res_path = Path("results/benchmark.json")
    if not res_path.exists():
        pytest.skip("results/benchmark.json not generated yet")

    data = json.loads(res_path.read_text(encoding="utf-8"))
    assert data["version"] == "0.2.0"
    assert data["corpus_summary"]["ntrex128_sentences"] == 1997
    assert data["corpus_summary"]["ntrex128_languages"] == 13
    assert len(data["leaderboard"]) == len(TOKENIZER_SPECS)

    # 1. Regmi et al. (2026) training-free shatter bound: Dhivehi beats Malayalam (#1 whitespace script)
    bounds_by_lang = {r["lang"]: r for r in data["pretoken_shatter_bounds"]}
    assert bounds_by_lang["div"]["gpt2_shatter_ratio"] > bounds_by_lang["mal"]["gpt2_shatter_ratio"]
    assert bounds_by_lang["div"]["gpt2_bound_tok_per_word"] > bounds_by_lang["mal"]["gpt2_bound_tok_per_word"]

    # 2. Core leaderboard invariants across 24 models
    by_key = {r["key"]: r for r in data["leaderboard"]}
    assert by_key["o200k"]["utf8_byte_split_rate"] > 0.99
    assert by_key["qwen35"]["vocab_audit"]["regex_has_pM"] is True
    assert by_key["qwen3"]["vocab_audit"]["regex_has_pM"] is False
    assert by_key["qwen35"]["token_tax"] < by_key["qwen3"]["token_tax"]
    assert by_key["xlmr"]["unk_sentence_rate"] > 0.95
    assert by_key["nllb200"]["unk_sentence_rate"] > 0.95

    # 3. Native Hugging Face Qwen3 patch (Chaudhary regex + Ancoda ranked blocks)
    qv = data["native_qwen3_hf_patch"]["verification"]
    assert qv["roundtrip_exact_rate"] == 1.0
    assert qv["utf8_byte_split_rate"] == 0.0
    assert qv["syllable_split_rate"] == 0.0
    # Only the 70 orphaned-fili typos present in source NTREX-128 div.txt remain (70/78,935 = 0.089%)
    assert qv["mark_initial_token_rate"] < 0.001
    assert qv["non_thaana_invariance"]["total_mismatches"] == 0
    assert qv["non_thaana_invariance"]["languages_checked"] == 12
    assert qv["token_tax"] < 1.55

    # 4. SuperBPE two-phase extension stays lossless with 0% splits (and shows tight-budget OOD trade-off)
    sb = data["superbpe_study"]
    assert sb["roundtrip_exact_rate"] == 1.0
    assert sb["utf8_byte_split_rate"] == 0.0
    assert sb["syllable_split_rate"] == 0.0
    assert sb["token_tax"] < 1.65

    # 5. Regmi mixture sweep: letters-only stays trapped near floor while mark-aware drops sharply
    sw = data["regmi_mixture_sweep"]
    cl_drop = sw[0]["letters_only_fertility"] - sw[-1]["letters_only_fertility"]
    lm_drop = sw[0]["mark_aware_fertility"] - sw[-1]["mark_aware_fertility"]
    assert lm_drop > cl_drop * 1.5


def test_v03_census_llama3_robustness_and_lm_bpb() -> None:
    # 1. Native HF Llama 3.1 patch
    lp = Path("results/llama3_hf_patch.json")
    if lp.exists():
        ld = json.loads(lp.read_text(encoding="utf-8"))["verification"]
        assert ld["roundtrip_exact_rate"] == 1.0
        assert ld["utf8_byte_split_rate"] == 0.0
        assert ld["syllable_split_rate"] == 0.0
        assert ld["non_thaana_invariance"]["total_mismatches"] == 0
        assert ld["non_thaana_invariance"]["sentences_checked"] == 23964
        assert ld["token_tax"] < 1.55

    # 2. Hugging Face ecosystem census
    cp = Path("results/hf_census.json")
    if cp.exists():
        cd = json.loads(cp.read_text(encoding="utf-8"))
        assert cd["deployed_dhivehi_models"]["models_with_tokenizer_json"] >= 20
        assert cd["top_textgen_models"]["letters_only_repo_pct"] > 50.0

    # 3. 5-category orthographic stress-test suite
    rp = Path("results/robustness.json")
    if rp.exists():
        rd = json.loads(rp.read_text(encoding="utf-8"))
        for suite in ("code_switching", "arabic_tiki_jehi", "addu_southern_naa", "punctuation_and_numerals", "misspelled_10pct_dropped_fili"):
            assert rd[suite]["qwen3_akuru_4096"]["syllable_split_pct"] == 0.0
            assert rd[suite]["llama3_akuru_4096"]["syllable_split_pct"] == 0.0
            assert rd[suite]["qwen3_akuru_4096"]["roundtrip_pct"] == 100.0
            assert rd[suite]["llama3_akuru_4096"]["roundtrip_pct"] == 100.0

    # 4. From-scratch 3-arm x 3-seed neural causal LM BPB validation
    bp = Path("results/lm_bpb.json")
    if bp.exists():
        bd = json.loads(bp.read_text(encoding="utf-8"))
        assert bd["arms"]["arm_a_no_pM"]["learned_vocab_size"] < 2000  # merge exhaustion
        assert bd["arms"]["arm_c_akuru"]["learned_vocab_size"] == 4096
        comps = bd["comparisons"]
        assert comps["akuru_vs_no_pM_equal_tokens_ntrex"]["verdict"] == "arm_c_akuru_better"
        assert comps["akuru_vs_with_pM_equal_tokens_ntrex"]["verdict"] == "arm_c_akuru_better"
        assert comps["akuru_vs_with_pM_equal_bytes_ntrex"]["verdict"] == "arm_c_akuru_better"

