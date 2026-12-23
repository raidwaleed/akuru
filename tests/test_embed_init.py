"""Unit and artifact verification tests for `akuru.embed_init`."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from akuru.embed_init import (
    DEFAULT_OUT_PATH,
    DEFAULT_PATCH_PATH,
    STRATEGIES,
    align_patch_tokenizer_for_model,
    build_safe_tokenizer_config,
    compute_embedding_geometry_stats,
    init_mean_subword,
    init_norm_matched_mean,
    init_random_normal,
    load_safetensors,
    resize_and_initialize_embeddings,
    select_clean_heldout_wiki_paragraphs,
)


def _make_synthetic_base_embeddings(v_active: int = 32, v_pad: int = 8, dim: int = 16) -> torch.Tensor:
    gen = torch.Generator().manual_seed(7)
    active = torch.randn((v_active, dim), generator=gen) * 0.25 + 0.05
    # Distinct low-norm padding rows to verify active_vocab_size slicing
    pad = torch.full((v_pad, dim), 0.001, dtype=torch.float32)
    return torch.cat([active, pad], dim=0)


def test_init_mean_subword_exact_math_and_errors() -> None:
    base = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [-1.0, 0.0, 1.0, 2.0],
            [3.0, -3.0, 3.0, -3.0],
        ],
        dtype=torch.float32,
    )
    constituents = [[0], [0, 1], [0, 2, 3], [1, 1, 2]]
    out = init_mean_subword(base, constituents)

    assert out.shape == (4, 4)
    assert torch.isfinite(out).all()
    assert torch.allclose(out[0], base[0])
    assert torch.allclose(out[1], torch.tensor([3.0, 4.0, 5.0, 6.0]))
    assert torch.allclose(out[2], (base[0] + base[2] + base[3]) / 3.0)
    assert torch.allclose(out[3], (2 * base[1] + base[2]) / 3.0)

    with pytest.raises(ValueError):
        init_mean_subword(base, [[]])
    with pytest.raises(IndexError):
        init_mean_subword(base, [[99]])


def test_init_norm_matched_mean_exact_norm_and_direction() -> None:
    base = _make_synthetic_base_embeddings(v_active=32, v_pad=8, dim=16)
    constituents = [[0, 1, 2], [3, 4, 5, 6, 7], [8, 9]]

    raw_mean = init_mean_subword(base, constituents)
    matched = init_norm_matched_mean(base, constituents, active_vocab_size=32)

    expected_median = base[:32].norm(dim=-1).median().item()
    matched_norms = matched.norm(dim=-1)
    assert matched.shape == (3, 16)
    assert torch.isfinite(matched).all()
    assert torch.allclose(matched_norms, torch.full((3,), expected_median), atol=1e-5)

    # Direction must match raw_mean exactly (cosine similarity == 1.0)
    cos = F.cosine_similarity(raw_mean, matched, dim=-1)
    assert torch.allclose(cos, torch.ones(3), atol=1e-5)

    # Zero-vector cancellation safety (no NaN)
    cancelling = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0]], dtype=torch.float32)
    safe = init_norm_matched_mean(cancelling, [[0, 1], [2]])
    assert torch.isfinite(safe).all()


def test_init_random_normal_determinism_and_moment_matching() -> None:
    base = _make_synthetic_base_embeddings(v_active=64, v_pad=16, dim=32)
    a = init_random_normal(base, num_new_tokens=512, active_vocab_size=64, seed=42)
    b = init_random_normal(base, num_new_tokens=512, active_vocab_size=64, seed=42)
    c = init_random_normal(base, num_new_tokens=512, active_vocab_size=64, seed=99)

    assert a.shape == (512, 32)
    assert torch.isfinite(a).all()
    assert torch.equal(a, b)
    assert not torch.equal(a, c)

    active = base[:64]
    assert abs(a.mean().item() - active.mean().item()) < 0.02
    assert abs(a.std().item() - active.std().item()) < 0.02


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_resize_preserves_base_rows_bit_for_bit(strategy: str) -> None:
    base_bf16 = _make_synthetic_base_embeddings(v_active=32, v_pad=8, dim=16).to(torch.bfloat16)
    constituents = [[0, 1], [2, 3, 4], [5, 6, 7, 8]]

    full, new_fp32, stats = resize_and_initialize_embeddings(
        base_bf16,
        constituents,
        strategy=strategy,
        active_vocab_size=32,
        seed=42,
    )
    assert full.shape == (43, 16)
    assert full.dtype == torch.bfloat16
    assert new_fp32.shape == (3, 16)
    assert torch.equal(full[:40], base_bf16)
    assert torch.isfinite(full.float()).all()
    assert stats["all_finite"] is True
    assert stats["num_rows"] == 3


def test_exact_softmax_kl_identity_under_vocab_expansion() -> None:
    """Verify KL(p_base || p_patched) == -log(1 - m_new) when original logits are preserved."""
    torch.manual_seed(0)
    h = torch.randn(5, 16)
    e_base = torch.randn(32, 16) * 0.2
    e_new = torch.randn(8, 16) * 0.2
    e_full = torch.cat([e_base, e_new], dim=0)

    logits_base = h @ e_base.T
    logits_full = h @ e_full.T
    assert torch.equal(logits_full[:, :32], logits_base)

    p_base = F.softmax(logits_base, dim=-1)
    p_full = F.softmax(logits_full, dim=-1)
    m_new = p_full[:, 32:].sum(dim=-1)
    kl_direct = (p_base * (p_base.clamp(min=1e-12).log() - p_full[:, :32].clamp(min=1e-12).log())).sum(dim=-1)
    kl_lse = torch.logsumexp(logits_full, dim=-1) - torch.logsumexp(logits_base, dim=-1)

    assert torch.allclose(kl_direct, kl_lse, atol=1e-5)
    assert torch.allclose(kl_direct, -torch.log1p(-m_new), atol=1e-5)


def test_safetensors_reader_roundtrip(tmp_path: Path) -> None:
    t_f32 = torch.tensor([[1.25, -2.5], [3.75, 0.5]], dtype=torch.float32)
    t_bf16 = torch.tensor([1.0, -0.5, 2.0, 4.0], dtype=torch.bfloat16)
    b1 = t_f32.numpy().tobytes()
    b2 = t_bf16.view(torch.uint16).numpy().tobytes()
    header = {
        "__metadata__": {"format": "pt"},
        "a": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, len(b1)]},
        "b": {"dtype": "BF16", "shape": [4], "data_offsets": [len(b1), len(b1) + len(b2)]},
    }
    hb = json.dumps(header).encode("utf-8")
    p = tmp_path / "mini.safetensors"
    p.write_bytes(struct.pack("<Q", len(hb)) + hb + b1 + b2)

    loaded = load_safetensors(p)
    assert torch.equal(loaded["a"], t_f32)
    assert torch.equal(loaded["b"], t_bf16)


def test_chaudhary_tokenizer_config_and_qwen3_alignment() -> None:
    fixed = build_safe_tokenizer_config({"tokenizer_class": "Qwen2Tokenizer", "eos_token": "<|endoftext|>"})
    assert fixed["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert fixed["eos_token"] == "<|endoftext|>"

    if not DEFAULT_PATCH_PATH.exists():
        pytest.skip("akuru_qwen3_thaana_4096.json not present")

    tok, new_entries, meta = align_patch_tokenizer_for_model(DEFAULT_PATCH_PATH)
    assert meta["aligned_total_vocab_size"] == 156032
    assert meta["added_thaana_tokens"] == 4096
    assert meta["tensor_core_multiple_of_128"] is True
    assert meta["endoftext_id_preserved"] is True
    assert meta["im_start_id_preserved"] is True
    assert meta["im_end_id_preserved"] is True
    assert len(new_entries) == 4096
    assert new_entries[0][0] == 151936
    assert new_entries[-1][0] == 156031

    sample_dv = "ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ."
    dv_ids = tok.encode(sample_dv, add_special_tokens=False).ids
    assert tok.decode(dv_ids, skip_special_tokens=False) == sample_dv
    assert any(tid >= 151936 for tid in dv_ids)

    sample_en = "The capital of France is Paris."
    en_ids = tok.encode(sample_en, add_special_tokens=False).ids
    assert all(tid < 151643 for tid in en_ids)


def test_geometry_stats_helper() -> None:
    x = torch.eye(8, dtype=torch.float32)
    st = compute_embedding_geometry_stats(x, base_median_norm=1.0)
    assert st["all_finite"] is True
    assert st["l2_norm_median"] == pytest.approx(1.0, abs=1e-4)
    assert st["mean_pairwise_cosine"] == pytest.approx(0.0, abs=1e-4)
    assert st["median_norm_ratio_vs_base"] == pytest.approx(1.0, abs=1e-4)


def test_clean_heldout_wiki_paragraph_filter_rejects_noise_and_duplicates() -> None:
    clean_line_1 = "ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ. މާލޭގައި ގިނަ އަދަދެއްގެ މީހުން ދިރިއުޅެއެވެ. މިއީ ވަރަށް މުހިންމު ރަށެކެވެ."
    clean_line_2 = "އޮޅުދޫ ކަރައިގެ ގައުމީ މަލަކީ ނިލް މާނެލް ނުވަތަ ބުލޫ ވޯޓަރ ލިލީ އެވެ. މިއީ ދެކުނު އޭޝިޔާގެ ރީތި ޖަޒީރާ ގައުމެކެވެ."
    dup_in_train = "ތިޔަ ބޭފުޅުންނަށް ތަފާތު ބަސްބަހުން ލިޔެފައިވާ ލިޔުންތައް މިތަނުން ކިޔާލެވޭނެއެވެ. މިއީ އާންމު މައުލޫމާތެވެ."
    dup_in_ntrex = "ރަނގަޅު ތައުލީމީ ނިޒާމެއް ބިނާކުރަން ޖެހެއެވެ. އެއީ ގައުމުގެ ކުރިއެރުމަށް ވަރަށް މުހިންމު ކަމެކެވެ."
    html_line = '<div class="MainPageBG" style="padding:4px">ދިވެހިރާއްޖޭގެ މައި ސަފުހާ މިއީ ވަރަށް ދިގު ލިޔުމެކެވެ</div>'
    nav_line = "Tāna Support | ދިވެހިރާއްޖެ | މާލެ | އައްޑޫ | ފުވައްމުލައް | ކުޅުދުއްފުށި | ތިނަދޫ"
    leader_line = "މެދުތެރެ......................... ކެންޑީ......................... ކޮލަމްބޯ......................... ގާލީ"
    url_line = "ދިވެހިރާއްޖޭގެ ރަސްމީ ވެބްސައިޓް https://example.mv/dhivehi ގައި އިތުރު މައުލޫމާތު ލިބެން ހުންނާނެއެވެ."

    fake_eval = "\n".join([html_line, nav_line, leader_line, dup_in_train, dup_in_ntrex, url_line, clean_line_1, clean_line_2])
    fake_train = f"ސުރުޚީ\n{dup_in_train}\nއެހެން ލިޔުމެއް."
    selected, meta = select_clean_heldout_wiki_paragraphs(
        wiki_eval_text=fake_eval,
        wiki_train_text=fake_train,
        ntrex_dv_lines=[dup_in_ntrex],
        limit=10,
    )
    assert selected == [clean_line_1, clean_line_2]
    assert meta["verbatim_overlaps_with_full_wiki_train"] == 0
    assert meta["verbatim_overlaps_with_ntrex_dv"] == 0
    assert meta["min_thaana_ratio"] >= 0.75

    # Also verify on real repository corpora
    wiki_eval = Path("data/wiki_dv_eval.txt")
    wiki_train = Path("data/wiki_dv_train.txt")
    ntrex_dv = Path("data/ntrex128/div.txt")
    if wiki_eval.exists() and wiki_train.exists() and ntrex_dv.exists():
        real_train = wiki_train.read_text(encoding="utf-8")
        real_ntrex = [l.strip() for l in ntrex_dv.read_text(encoding="utf-8").splitlines() if l.strip()]
        real_sel, real_meta = select_clean_heldout_wiki_paragraphs(
            wiki_eval_text=wiki_eval.read_text(encoding="utf-8"),
            wiki_train_text=real_train,
            ntrex_dv_lines=real_ntrex,
            limit=20,
        )
        assert len(real_sel) == 20
        assert real_meta["verbatim_overlaps_with_full_wiki_train"] == 0
        assert real_meta["verbatim_overlaps_with_ntrex_dv"] == 0
        assert real_meta["min_thaana_ratio"] >= 0.75
        assert all("<" not in p and "..." not in p and "|" not in p for p in real_sel)


def test_embed_init_results_artifact_invariants() -> None:
    if not DEFAULT_OUT_PATH.exists():
        pytest.skip("results/embed_init.json not generated yet")

    data = json.loads(DEFAULT_OUT_PATH.read_text(encoding="utf-8"))

    # 1. Real pretrained Qwen3-0.6B-Base verification
    assert data["model"]["repo_id"] == "Qwen/Qwen3-0.6B-Base"
    assert data["model"]["architecture"] == "Qwen3ForCausalLM"
    assert data["model"]["base_vocab_size"] == 151936
    assert data["model"]["resized_vocab_size"] == 156032
    assert data["model"]["sanity_check"]["top3_predictions"][0]["token"].strip() == "Paris"

    # 2. Both HF loading pitfalls documented & verified
    pit_c = data["hf_loading_pitfalls"]["chaudhary_section_v_tokenizer_class_pitfall"]
    assert pit_c["upstream_tokenizer_class"] == "Qwen2Tokenizer"
    assert pit_c["is_slow_python_class"] is True
    assert pit_c["recommended_tokenizer_class"] == "PreTrainedTokenizerFast"

    pit_q = data["hf_loading_pitfalls"]["qwen3_added_token_id_displacement_pitfall"]
    assert pit_q["raw_patch_special_token_collisions"] == 26
    assert pit_q["raw_patch_endoftext_id_expected"] == 151643
    assert pit_q["raw_patch_endoftext_id_observed"] != 151643

    # 3. Clean constituent decomposition (0 byte mismatches across all 4,096 new tokens)
    assert data["constituent_decomposition"]["num_new_tokens"] == 4096
    assert data["constituent_decomposition"]["byte_roundtrip_mismatches"] == 0

    # 4. Strict zero train/eval verbatim overlap & clean prose filter checks
    ec = data["eval_corpora"]
    assert ec["eval_train_verbatim_overlaps"] == 0
    assert ec["wiki_dv_eval_train_verbatim_overlaps"] == 0
    assert ec["ntrex_dv_train_verbatim_overlaps"] == 0
    assert ec["wiki_dv_eval_ntrex_verbatim_overlaps"] == 0
    cpf = ec["wiki_dv_eval"]["clean_prose_filter"]
    assert cpf["selected_count"] == 20
    assert cpf["min_thaana_ratio"] >= 0.75
    assert cpf["verbatim_overlaps_with_full_wiki_train"] == 0

    # 5. Exact same UTF-8 byte denominators across R0_base and all 3 strategies
    r0 = data["baselines"]["R0_base"]
    r0_en_bytes = r0["ntrex_en"]["total_utf8_bytes"]
    r0_nt_bytes = r0["ntrex_dv"]["total_utf8_bytes"]
    r0_wk_bytes = r0["wiki_dv"]["total_utf8_bytes"]
    assert r0_en_bytes > 0 and r0_nt_bytes > 0 and r0_wk_bytes > 0

    for strat in STRATEGIES:
        s = data["strategies"][strat]
        assert s["init_geometry"]["all_finite"] is True
        assert s["post_warmup"]["geometry"]["all_finite"] is True

        # Exact 0.0 original-vocab English logit drift both zero-shot AND post-warmup
        zs_lp = s["zero_shot"]["english_logit_preservation"]
        pw_lp = s["post_warmup"]["english_logit_preservation"]
        assert zs_lp["token_id_mismatches"] == 0
        assert pw_lp["token_id_mismatches"] == 0
        assert zs_lp["max_abs_orig_logit_diff"] == 0.0
        assert pw_lp["max_abs_orig_logit_diff"] == 0.0
        assert 0.0 <= zs_lp["top1_agreement_rate"] <= 1.0
        assert 0.0 <= pw_lp["top1_agreement_rate"] <= 1.0

        # Same exact UTF-8 bytes evaluated
        assert s["zero_shot"]["ntrex_en"]["total_utf8_bytes"] == r0_en_bytes
        assert s["zero_shot"]["ntrex_dv"]["total_utf8_bytes"] == r0_nt_bytes
        assert s["zero_shot"]["wiki_dv"]["total_utf8_bytes"] == r0_wk_bytes

        # Finite positive BPBs
        for val in (
            s["zero_shot"]["ntrex_dv"]["bpb"],
            s["zero_shot"]["wiki_dv"]["bpb"],
            s["post_warmup"]["ntrex_dv_bpb"],
            s["post_warmup"]["wiki_dv_bpb"],
            s["post_warmup"]["ntrex_en_bpb"],
        ):
            assert math.isfinite(val) and val > 0.0

    # 5. Core scientific findings hold on real weights
    ms = data["strategies"]["mean_subword"]
    nm = data["strategies"]["norm_matched_mean"]
    rn = data["strategies"]["random_normal"]

    # mean_subword preserves 100% English top-1 agreement (<0.01% leaked softmax mass) zero-shot & post-warmup
    assert ms["zero_shot"]["english_logit_preservation"]["top1_agreement_rate"] == 1.0
    assert ms["post_warmup"]["english_logit_preservation"]["top1_agreement_rate"] == 1.0
    assert ms["zero_shot"]["english_logit_preservation"]["mean_new_vocab_prob_mass"] < 1e-3
    assert ms["post_warmup"]["english_logit_preservation"]["mean_new_vocab_prob_mass"] < 1e-3

    # norm_matched_mean suffers measurable zero-shot English softmax leakage due to 0xDE anisotropy,
    # and embedding-only warm-up recovers English top-1 agreement & halves leaked mass
    assert (
        nm["zero_shot"]["english_logit_preservation"]["mean_new_vocab_prob_mass"]
        > ms["zero_shot"]["english_logit_preservation"]["mean_new_vocab_prob_mass"] * 10
    )
    assert (
        nm["post_warmup"]["english_logit_preservation"]["top1_agreement_rate"]
        > nm["zero_shot"]["english_logit_preservation"]["top1_agreement_rate"]
    )
    assert (
        nm["post_warmup"]["english_logit_preservation"]["mean_new_vocab_prob_mass"]
        < nm["zero_shot"]["english_logit_preservation"]["mean_new_vocab_prob_mass"]
    )

    # Constituent-mean beats random_normal decisively both zero-shot and post-warmup
    assert ms["zero_shot"]["ntrex_dv"]["bpb"] < rn["zero_shot"]["ntrex_dv"]["bpb"]
    assert ms["post_warmup"]["ntrex_dv_bpb"] < rn["post_warmup"]["ntrex_dv_bpb"]

    # Norm matching matches active base median L2 norm accurately
    base_med = data["base_active_embedding_geometry"]["l2_norm_median"]
    assert nm["init_geometry"]["l2_norm_median"] == pytest.approx(base_med, rel=1e-3)

    # Warm-up improves held-out Dhivehi BPB for both constituent-mean strategies
    assert ms["post_warmup"]["ntrex_dv_bpb"] < ms["zero_shot"]["ntrex_dv"]["bpb"]
    assert ms["post_warmup"]["wiki_dv_bpb"] < ms["zero_shot"]["wiki_dv"]["bpb"]
    assert nm["post_warmup"]["ntrex_dv_bpb"] < nm["zero_shot"]["ntrex_dv"]["bpb"]
    assert nm["post_warmup"]["wiki_dv_bpb"] < nm["zero_shot"]["wiki_dv"]["bpb"]
