"""Native Hugging Face tokenizer.json repair (Qwen3), SuperBPE two-phase study, and Regmi mixture sweep.

Combines three 2026 tokenization advances for Dhivehi (Thaana):
1. Thaana-only English/multilingual-preserving regex repair (Chaudhary, arXiv:2610.33016):
   Admits only Thaana fili marks [\\u07A6-\\u07B0] into Qwen3's word class, provably preserving
   identical token IDs on all text without Thaana characters (verified across 12 languages).
2. Ranked Protected Blocks inside native BPE merges (Shahi / Ancoda, arXiv:2612.03368):
   Block 0 (64 Thaana codepoints) + Block 1 (all 429 canonical consonant+fili syllables)
   + Block 2 (learned merges with UTF-8 & mark-initial bans), exported as a standard
   Hugging Face `tokenizer.json` loadable with zero custom wrapper code.
3. Two-phase Superword BPE (Liu et al., COLM 2025; arXiv:2604.05192, COLM 2026):
   Evaluates cross-whitespace Dhivehi superword merges on compression and Rényi efficiency.
4. Data-mixture ceiling sweep (Regmi et al., arXiv:2608.26449):
   Sweeps Dhivehi share 5%->95% under \\p{L}+ vs [\\p{L}\\p{M}]+.
"""

from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import regex
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from akuru.fix import THAANA_WORD_RE, ThaanaSyllableBPE, _train_bpe_over_sequences
from akuru.metrics import (
    CL100K_PRETOK_RE,
    CL100K_REPAIRED_RE,
    paired_bootstrap_ratio_ci,
    renyi_efficiency,
)
from akuru.registry import _gpt2_unicode_to_byte
from akuru.thaana import count_splits, extract_thaana_spans, is_thaana, segment_thaana_clusters


@lru_cache(maxsize=1)
def _gpt2_byte_to_unicode() -> dict[int, str]:
    u2b = _gpt2_unicode_to_byte()
    return {b: u for u, b in u2b.items()}


def _utf8_to_gpt2_piece(s: str) -> str:
    b2u = _gpt2_byte_to_unicode()
    return "".join(b2u[b] for b in s.encode("utf-8"))


def _gpt2_piece_to_bytes(piece: str) -> bytes:
    u2b = _gpt2_unicode_to_byte()
    return bytes(u2b[ch] for ch in piece)


def _patch_qwen3_regex_thaana_only(pat: str) -> str:
    """Edit Qwen3's regex to admit ONLY Thaana fili marks [\\u07A6-\\u07B0] in the word class.

    Preserves identical pre-tokenization on EVERY string without a Thaana fili mark
    (English, code, math, and all other 200+ non-Thaana languages).
    """
    patched = pat.replace(
        r"[^\r\n\p{L}\p{N}]?\p{L}+",
        r"[^\r\n\p{L}\p{N}\u07A6-\u07B0]?[\p{L}\u07A6-\u07B0]+",
    )
    patched = patched.replace(
        r"[^\s\p{L}\p{N}]+",
        r"[^\s\p{L}\p{N}\u07A6-\u07B0]+",
    )
    if patched == pat:
        raise RuntimeError("Failed to patch Qwen3 regex pattern — unexpected base pattern.")
    return patched


def build_native_hf_thaana_tokenizer(
    wiki_train_path: Path,
    out_path: Path,
    added_budget: int = 4096,
    base_repo: str = "Qwen/Qwen3-8B",
) -> dict[str, Any]:
    """Build a 100% standard Hugging Face tokenizer.json extending Qwen3 or Llama 3.1 with Ranked Thaana Blocks.

    Architecture inside native BPE merges:
      - Base vocab & merges kept untouched (IDs 0..N-1)
      - Thaana-only regex repair (zero change to non-Thaana languages)
      - Block 0: all missing Thaana single-codepoint merges (0xDE + 0x80..0xBF)
      - Block 1: ALL 429 canonical (consonant + fili) syllable merges (100% coverage guarantee)
      - Block 2: learned syllable-aligned Thaana word/subword merges up to added_budget
    """
    base_file = hf_hub_download(repo_id=base_repo, filename="tokenizer.json")
    cfg = json.loads(Path(base_file).read_text(encoding="utf-8"))

    # 1. Patch pre-tokenizer regex in-place (Thaana-only)
    patched_regex_count = 0

    def _walk_patch(obj: Any) -> None:
        nonlocal patched_regex_count
        if isinstance(obj, dict):
            if "Regex" in obj and r"\p{L}+" in obj["Regex"]:
                obj["Regex"] = _patch_qwen3_regex_thaana_only(obj["Regex"])
                patched_regex_count += 1
            for v in obj.values():
                _walk_patch(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk_patch(v)

    _walk_patch(cfg.get("pre_tokenizer"))
    assert patched_regex_count >= 1

    vocab: dict[str, int] = cfg["model"]["vocab"]
    merges: list[Any] = cfg["model"]["merges"]
    # Normalize merge format: Qwen3 uses list-of-2-strings or space-separated strings
    uses_list_merges = bool(merges) and isinstance(merges[0], list)

    def _add_merge(a_piece: str, b_piece: str) -> bool:
        merged = a_piece + b_piece
        if merged in vocab:
            return False
        assert a_piece in vocab and b_piece in vocab, f"Missing constituent piece for {merged!r}"
        vocab[merged] = len(vocab)
        merges.append([a_piece, b_piece] if uses_list_merges else f"{a_piece} {b_piece}")
        return True

    base_vocab_size = len(vocab)
    b2u = _gpt2_byte_to_unicode()

    # 2. Block 0: all 64 Thaana codepoints U+0780..U+07BF (2 UTF-8 bytes each)
    block0_added = 0
    for cp in range(0x0780, 0x07C0):
        raw = chr(cp).encode("utf-8")
        assert len(raw) == 2
        if _add_merge(b2u[raw[0]], b2u[raw[1]]):
            block0_added += 1

    # 3. Block 1: ALL 39 * 11 = 429 canonical (consonant + fili) syllables
    consonants = [chr(cp) for cp in range(0x0780, 0x07A6)] + [chr(0x07B1)]
    filis = [chr(cp) for cp in range(0x07A6, 0x07B1)]
    block1_added = 0
    for c in consonants:
        for f in filis:
            if _add_merge(_utf8_to_gpt2_piece(c), _utf8_to_gpt2_piece(f)):
                block1_added += 1

    # 4. Block 2: learned syllable-aligned merges from Wikipedia train
    remaining = added_budget - (block0_added + block1_added)
    assert remaining > 0
    train_text = wiki_train_path.read_text(encoding="utf-8")

    # Note: we must match Qwen3's exact pre-tokenization of Thaana words (optional leading space + Thaana)
    word_freq: Counter[tuple[str, ...]] = Counter()
    for m in THAANA_WORD_RE.finditer(train_text):
        word = m.group(0)
        units = tuple(segment_thaana_clusters(word))
        word_freq[units] += 1

    learned_merges = _train_bpe_over_sequences(word_freq, num_merges=remaining)

    block2_added = 0
    for a_str, b_str in learned_merges:
        # Safety merge ban: every merged token must contain a Thaana character
        # (guarantees zero merges can ever fire on non-Thaana text)
        merged_str = a_str + b_str
        if not any(is_thaana(ch) for ch in merged_str):
            continue
        if _add_merge(_utf8_to_gpt2_piece(a_str), _utf8_to_gpt2_piece(b_str)):
            block2_added += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")

    return {
        "base_repo": base_repo,
        "output_path": str(out_path),
        "base_vocab_size": base_vocab_size,
        "new_vocab_size": len(vocab),
        "total_added_tokens": len(vocab) - base_vocab_size,
        "block0_codepoint_merges": block0_added,
        "block1_syllable_merges": block1_added,
        "block2_learned_merges": block2_added,
    }


def build_native_qwen3_thaana_tokenizer(
    wiki_train_path: Path,
    out_path: Path,
    added_budget: int = 4096,
) -> dict[str, Any]:
    return build_native_hf_thaana_tokenizer(
        wiki_train_path=wiki_train_path,
        out_path=out_path,
        added_budget=added_budget,
        base_repo="Qwen/Qwen3-8B",
    )


def build_native_llama3_thaana_tokenizer(
    wiki_train_path: Path,
    out_path: Path,
    added_budget: int = 4096,
) -> dict[str, Any]:
    return build_native_hf_thaana_tokenizer(
        wiki_train_path=wiki_train_path,
        out_path=out_path,
        added_budget=added_budget,
        base_repo="unsloth/Meta-Llama-3.1-8B",
    )


def verify_native_qwen3_patch(
    patch_path: Path,
    ntrex_dir: Path,
    wiki_eval_path: Path,
    all_langs: list[str],
    base_repo: str = "Qwen/Qwen3-8B",
) -> dict[str, Any]:
    """Verify the native HF Qwen3 Thaana patch directly via stock tokenizers.Tokenizer.from_file."""
    base_tok = Tokenizer.from_file(hf_hub_download(base_repo, "tokenizer.json")).compile()
    patched_tok = Tokenizer.from_file(str(patch_path)).compile()

    dv_lines = (ntrex_dir / "div.txt").read_text(encoding="utf-8").splitlines()
    en_lines = (ntrex_dir / "eng.txt").read_text(encoding="utf-8").splitlines()

    # 1. Verify exact 12-language non-Thaana token-ID invariance (Chaudhary Proposition 1)
    non_thaana_langs = [l for l in all_langs if l != "div"]
    invariance_checked = 0
    invariance_exact = 0
    per_lang_diffs: dict[str, int] = {}
    for lang in non_thaana_langs:
        lines = (ntrex_dir / f"{lang}.txt").read_text(encoding="utf-8").splitlines()
        diffs = 0
        for s in lines:
            if any(is_thaana(ch) for ch in s):
                continue
            invariance_checked += 1
            if base_tok.encode(s, add_special_tokens=False).ids == patched_tok.encode(s, add_special_tokens=False).ids:
                invariance_exact += 1
            else:
                diffs += 1
        per_lang_diffs[lang] = diffs

    # 2. Evaluate patched Qwen3 on 1,997 NTREX-128 Dhivehi sentences
    n = len(dv_lines)
    dv_counts = np.zeros(n, dtype=np.int64)
    en_counts = np.zeros(n, dtype=np.int64)
    dv_freq: Counter[int] = Counter()

    total_cp = 0
    total_byte_splits = 0
    total_syl = 0
    total_syl_splits = 0
    total_mark_initial = 0
    total_invalid_utf8 = 0
    total_tokens = 0
    exact_rt = 0
    total_dv_words = 0

    for i, (dv, en) in enumerate(zip(dv_lines, en_lines)):
        dv_ids = list(patched_tok.encode(dv, add_special_tokens=False).ids)
        en_ids = list(patched_tok.encode(en, add_special_tokens=False).ids)
        dv_counts[i] = len(dv_ids)
        en_counts[i] = len(en_ids)
        dv_freq.update(dv_ids)
        total_dv_words += len(dv.split())
        total_tokens += len(dv_ids)

        if patched_tok.decode(dv_ids, skip_special_tokens=False) == dv:
            exact_rt += 1

        segs = [_gpt2_piece_to_bytes(patched_tok.id_to_token(tid) or "") for tid in dv_ids]
        assert b"".join(segs) == dv.encode("utf-8"), f"Byte mismatch on sentence {i}"
        spans = extract_thaana_spans(dv)
        st = count_splits([len(b) for b in segs], spans)
        total_cp += st["thaana_codepoints"]
        total_byte_splits += st["utf8_byte_splits"]
        total_syl += st["thaana_syllables"]
        total_syl_splits += st["syllable_splits_total"]
        for b in segs:
            try:
                dec = b.decode("utf-8")
                if dec and 0x07A6 <= ord(dec[0]) <= 0x07B0:
                    total_mark_initial += 1
            except UnicodeDecodeError:
                total_invalid_utf8 += 1

    tax = float(dv_counts.sum() / en_counts.sum())
    lo, hi = paired_bootstrap_ratio_ci(dv_counts, en_counts)

    # 3. Held-out Wikipedia OOD check
    wiki_docs = [d for d in wiki_eval_path.read_text(encoding="utf-8").split("\n\n") if d.strip()]
    wiki_chars = sum(len(d) for d in wiki_docs)
    wiki_toks = sum(len(patched_tok.encode(d, add_special_tokens=False).ids) for d in wiki_docs)

    return {
        "loader": "stock tokenizers.Tokenizer.from_file (zero custom wrapper)",
        "vocab_size": patched_tok.get_vocab_size(),
        "dv_tokens_total": int(dv_counts.sum()),
        "en_tokens_total": int(en_counts.sum()),
        "dv_fertility": round(float(dv_counts.sum() / total_dv_words), 4),
        "token_tax": round(tax, 4),
        "token_tax_ci95": [round(lo, 4), round(hi, 4)],
        "renyi_efficiency_25": round(renyi_efficiency(dv_freq, alpha=2.5), 4),
        "roundtrip_exact_rate": round(exact_rt / n, 6),
        "utf8_byte_split_rate": round(total_byte_splits / total_cp, 6),
        "syllable_split_rate": round(total_syl_splits / total_syl, 6),
        "mark_initial_token_rate": round(total_mark_initial / total_tokens, 6),
        "invalid_utf8_token_rate": round(total_invalid_utf8 / total_tokens, 6),
        "wiki_eval_chars_per_token": round(wiki_chars / wiki_toks, 4),
        "non_thaana_invariance": {
            "languages_checked": len(non_thaana_langs),
            "sentences_checked": invariance_checked,
            "exact_token_id_matches": invariance_exact,
            "total_mismatches": invariance_checked - invariance_exact,
            "per_lang_diffs": per_lang_diffs,
        },
    }


def run_superbpe_two_phase_study(
    wiki_train_path: Path,
    dv_sentences: list[str],
    en_sentences: list[str],
    total_budget: int = 4096,
    superword_merges: int = 512,
) -> dict[str, Any]:
    """Compare Phase-1 within-word ThaanaSyllableBPE vs Phase-2 SuperBPE (cross-whitespace superwords).

    Inspired by Liu et al. (COLM 2025) & Faster Superword Tokenization (arXiv:2604.05192, COLM 2026):
    Phase 1 learns (total_budget - superword_merges) within-word syllable-aligned merges;
    Phase 2 aggregates maximal runs of adjacent whole-word Thaana tokens across spaces and
    learns superword merges (e.g. 'ދިވެހި ރާއްޖޭގެ'), keeping total vocabulary budget identical.
    """
    import tiktoken

    base = tiktoken.get_encoding("o200k_base")
    en_counts = np.array([len(base.encode(s, disallowed_special=())) for s in en_sentences], dtype=np.int64)
    train_text = wiki_train_path.read_text(encoding="utf-8")

    # Phase 1: within-word BPE of size (total_budget - superword_merges)
    phase1 = ThaanaSyllableBPE.train(train_text, total_budget=total_budget - superword_merges)

    # Encode contiguous runs of Thaana words in train_text into Phase-1 token strings
    thaana_run_re = regex.compile(r"[\u0780-\u07BF]+(?: [\u0780-\u07BF]+)*")
    run_freq: Counter[tuple[str, ...]] = Counter()
    # Cache per-word Phase-1 encoding for speed
    word_cache: dict[str, list[str]] = {}

    def _p1_word(w: str) -> list[str]:
        res = word_cache.get(w)
        if res is None:
            ids = phase1.encode_thaana_word(w)
            res = [phase1.vocab[i] for i in ids]
            word_cache[w] = res
        return res

    for m in thaana_run_re.finditer(train_text):
        run = m.group(0)
        words = run.split(" ")
        if len(words) < 2:
            continue
        seq: list[str] = []
        for idx, w in enumerate(words):
            tok_w = w if idx == 0 else " " + w
            seq.extend(_p1_word(tok_w))
        if len(seq) >= 2:
            run_freq[tuple(seq)] += 1

    # Phase 2: supermerges across whitespace boundaries
    super_merges = _train_bpe_over_sequences(run_freq, num_merges=superword_merges)
    super_rank = {pair: idx for idx, pair in enumerate(super_merges)}

    # Build combined vocabulary for ID accounting & Rényi efficiency
    vocab = list(phase1.vocab)
    seen = set(vocab)
    for a, b in super_merges:
        tok = a + b
        if tok not in seen:
            vocab.append(tok)
            seen.add(tok)
    tok2id = {t: i for i, t in enumerate(vocab)}

    def _encode_super_sentence(s: str) -> list[tuple[int, bytes]]:
        out: list[tuple[int, bytes]] = []
        pos = 0
        for m in thaana_run_re.finditer(s):
            st, en = m.span()
            if st > pos:
                for tid in base.encode(s[pos:st], disallowed_special=()):
                    out.append((tid, base.decode_single_token_bytes(tid)))
            words = m.group(0).split(" ")
            syms: list[str] = []
            for idx, w in enumerate(words):
                tok_w = w if idx == 0 else " " + w
                syms.extend(_p1_word(tok_w))
            while len(syms) > 1:
                best_r = None
                best_p = None
                for i in range(len(syms) - 1):
                    p = (syms[i], syms[i + 1])
                    r = super_rank.get(p)
                    if r is not None and (best_r is None or r < best_r):
                        best_r = r
                        best_p = p
                if best_p is None:
                    break
                a, b = best_p
                merged = a + b
                ns: list[str] = []
                i = 0
                ln = len(syms)
                while i < ln:
                    if i + 1 < ln and syms[i] == a and syms[i + 1] == b:
                        ns.append(merged)
                        i += 2
                    else:
                        ns.append(syms[i])
                        i += 1
                syms = ns
            for sym in syms:
                out.append((base.n_vocab + tok2id[sym], sym.encode("utf-8")))
            pos = en
        if pos < len(s):
            for tid in base.encode(s[pos:], disallowed_special=()):
                out.append((tid, base.decode_single_token_bytes(tid)))
        return out

    n = len(dv_sentences)
    dv_counts = np.zeros(n, dtype=np.int64)
    freq: Counter[int] = Counter()
    total_cp = 0
    total_byte_splits = 0
    total_syl = 0
    total_syl_splits = 0
    exact_rt = 0
    dv_words = sum(len(s.split()) for s in dv_sentences)

    for i, s in enumerate(dv_sentences):
        toks = _encode_super_sentence(s)
        ids = [t[0] for t in toks]
        segs = [t[1] for t in toks]
        dv_counts[i] = len(ids)
        freq.update(ids)
        if b"".join(segs).decode("utf-8") == s:
            exact_rt += 1
        spans = extract_thaana_spans(s)
        st = count_splits([len(b) for b in segs], spans)
        total_cp += st["thaana_codepoints"]
        total_byte_splits += st["utf8_byte_splits"]
        total_syl += st["thaana_syllables"]
        total_syl_splits += st["syllable_splits_total"]

    tax = float(dv_counts.sum() / en_counts.sum())
    lo, hi = paired_bootstrap_ratio_ci(dv_counts, en_counts)
    top_superwords = [a + b for a, b in super_merges[:15]]

    return {
        "total_added_budget": len(vocab),
        "phase1_within_word_budget": len(phase1.vocab),
        "phase2_superword_merges": len(super_merges),
        "dv_tokens_total": int(dv_counts.sum()),
        "dv_fertility": round(float(dv_counts.sum() / dv_words), 4),
        "token_tax": round(tax, 4),
        "token_tax_ci95": [round(lo, 4), round(hi, 4)],
        "renyi_efficiency_25": round(renyi_efficiency(freq, alpha=2.5), 4),
        "roundtrip_exact_rate": round(exact_rt / n, 6),
        "utf8_byte_split_rate": round(total_byte_splits / total_cp, 6),
        "syllable_split_rate": round(total_syl_splits / total_syl, 6),
        "top_15_superwords": top_superwords,
    }


def run_regmi_data_mixture_sweep(
    wiki_train_path: Path,
    ntrex_dir: Path,
    shares: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95),
    num_merges: int = 4096,
) -> list[dict[str, Any]]:
    """Replicate Regmi et al. (§4, arXiv:2608.26449) diagnostic sweep on Dhivehi + English.

    Sweeps Dhivehi share of a matched Dhivehi+English training pool from 5% to 95%
    at identical merge budget under letters-only (cl100k) vs mark-aware (repaired) regex.
    """
    dv_pool = wiki_train_path.read_text(encoding="utf-8")[:1_500_000]
    # Use NTREX non-eval or repeat English prose from other sources? Wait: never leak NTREX eval!
    # Build a clean English reference pool from Python stdlib docstrings/files on disk (zero NTREX overlap)
    import inspect, json as _j, email, http, pathlib, re as _r, urllib, unittest, logging, asyncio, argparse
    en_chunks = []
    for mod in (email, http, pathlib, _r, urllib, unittest, logging, asyncio, argparse, _j):
        src_p = Path(inspect.getfile(mod))
        base_d = src_p.parent if src_p.name == "__init__.py" else src_p
        if base_d.is_dir():
            for pyf in sorted(base_d.glob("*.py"))[:20]:
                en_chunks.append(pyf.read_text(encoding="utf-8", errors="ignore"))
        else:
            en_chunks.append(src_p.read_text(encoding="utf-8", errors="ignore"))
    en_pool = "\n".join(en_chunks)[:1_500_000]

    dv_eval = (ntrex_dir / "div.txt").read_text(encoding="utf-8").splitlines()
    dv_words = sum(len(s.split()) for s in dv_eval)

    # Pre-compute word frequencies separately for dv_pool and en_pool under both regexes
    def _count_pretokens(text: str, pretok_re: Any) -> Counter[tuple[str, ...]]:
        c: Counter[tuple[str, ...]] = Counter()
        for m in pretok_re.finditer(text):
            raw = m.group(0).encode("utf-8")
            if raw:
                c[tuple(chr(b) for b in raw)] += 1
        return c

    dv_cl_base = _count_pretokens(dv_pool, CL100K_PRETOK_RE)
    en_cl_base = _count_pretokens(en_pool, CL100K_PRETOK_RE)
    dv_lm_base = _count_pretokens(dv_pool, CL100K_REPAIRED_RE)
    en_lm_base = _count_pretokens(en_pool, CL100K_REPAIRED_RE)

    def _eval_fertility(pretok_re: Any, merge_rank: dict[tuple[str, str], int]) -> float:
        total = 0
        cache: dict[str, int] = {}
        for s in dv_eval:
            for m in pretok_re.finditer(s):
                chunk = m.group(0)
                cnt = cache.get(chunk)
                if cnt is None:
                    syms = [chr(b) for b in chunk.encode("utf-8")]
                    while len(syms) > 1:
                        br = None
                        bp = None
                        for i in range(len(syms) - 1):
                            p = (syms[i], syms[i + 1])
                            r = merge_rank.get(p)
                            if r is not None and (br is None or r < br):
                                br = r
                                bp = p
                        if bp is None:
                            break
                        a, b = bp
                        mg = a + b
                        ns: list[str] = []
                        i = 0
                        ln = len(syms)
                        while i < ln:
                            if i + 1 < ln and syms[i] == a and syms[i + 1] == b:
                                ns.append(mg)
                                i += 2
                            else:
                                ns.append(syms[i])
                                i += 1
                        syms = ns
                    cnt = len(syms)
                    cache[chunk] = cnt
                total += cnt
        return total / dv_words

    # Theoretical floor under cl100k letters-only vs repaired
    cl_floor = sum(len(CL100K_PRETOK_RE.findall(s)) for s in dv_eval) / dv_words
    lm_floor = sum(len(CL100K_REPAIRED_RE.findall(s)) for s in dv_eval) / dv_words

    results: list[dict[str, Any]] = []
    for share in shares:
        w_dv = int(round(share * 100))
        w_en = 100 - w_dv

        def _mix(dc: Counter[tuple[str, ...]], ec: Counter[tuple[str, ...]]) -> dict[tuple[str, ...], int]:
            out: dict[tuple[str, ...], int] = {}
            for k, v in dc.items():
                out[k] = v * w_dv
            for k, v in ec.items():
                out[k] = out.get(k, 0) + v * w_en
            return out

        m_cl = _train_bpe_over_sequences(_mix(dv_cl_base, en_cl_base), num_merges=num_merges)
        m_lm = _train_bpe_over_sequences(_mix(dv_lm_base, en_lm_base), num_merges=num_merges)

        fert_cl = _eval_fertility(CL100K_PRETOK_RE, {p: i for i, p in enumerate(m_cl)})
        fert_lm = _eval_fertility(CL100K_REPAIRED_RE, {p: i for i, p in enumerate(m_lm)})
        results.append({
            "dhivehi_share": share,
            "letters_only_fertility": round(fert_cl, 3),
            "mark_aware_fertility": round(fert_lm, 3),
            "letters_only_floor": round(cl_floor, 3),
            "mark_aware_floor": round(lm_floor, 3),
        })

    return results
