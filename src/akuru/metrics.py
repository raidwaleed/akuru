"""Core benchmark metrics (v0.2.0): Token Tax, structural splits, 2026 literature metrics & bounds.

Implements:
- Token Tax with paired 95% bootstrap CI (Petrov et al., 2023)
- Training-free pre-tokenization shatter ratio & fertility floor (Regmi et al., arXiv:2608.26449)
- 3-factor premium decomposition: Base x Regex x Vocab (Chaudhary, arXiv:2610.33016)
- Mark-initial token rate & lossless round-trip fidelity (Shahi / Ancoda, arXiv:2612.03368)
- Rényi efficiency at alpha=2.5 (Zouhar et al., ACL 2023; EMNLP 2026 Findings)
- Cross-lingual Gini inequality across 13 NTREX-128 languages (Foroutan et al., 2025; arXiv:2606.15044)
"""

from __future__ import annotations

import math
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import regex

from akuru.registry import TokenizerAdapter
from akuru.thaana import count_splits, extract_thaana_spans

# Canonical regexes for pre-tokenization bounds
GPT2_LETTERS_RE = regex.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)
GPT2_MARKS_RE = regex.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{N}\p{M}]+|\s+(?!\S)|\s+"
)
CL100K_PRETOK_RE = regex.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
CL100K_REPAIRED_RE = regex.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}\p{M}]?[\p{L}\p{M}]+|\p{N}{1,3}| ?[^\s\p{L}\p{N}\p{M}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
O200K_PRETOK_RE = regex.compile(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def paired_bootstrap_ratio_ci(
    num: np.ndarray,
    den: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute paired bootstrap percentile CI for sum(num) / sum(den)."""
    rng = np.random.default_rng(seed)
    n = len(num)
    idx = rng.integers(0, n, size=(n_resamples, n))
    ratios = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    lo = float(np.quantile(ratios, alpha / 2))
    hi = float(np.quantile(ratios, 1.0 - alpha / 2))
    return lo, hi


def renyi_efficiency(token_counts: Counter[int], alpha: float = 2.5) -> float:
    """Normalized Rényi entropy efficiency H_alpha / log2(|V_used|) (Zouhar et al., ACL 2023).

    Returns a score in [0, 1]; higher indicates a more balanced token distribution.
    """
    n_types = len(token_counts)
    if n_types <= 1:
        return 0.0
    total = sum(token_counts.values())
    if total == 0:
        return 0.0
    probs = np.fromiter(token_counts.values(), dtype=np.float64) / total
    h_alpha = (1.0 / (1.0 - alpha)) * math.log2(float(np.sum(probs ** alpha)))
    return float(h_alpha / math.log2(n_types))


def gini_coefficient(values: list[float]) -> float:
    """Compute Gini inequality coefficient in [0, 1] across per-language token premiums."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    if n == 0 or arr.sum() == 0:
        return 0.0
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)


def _is_valid_utf8(b: bytes) -> bool:
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def _starts_with_combining_mark(b: bytes) -> bool:
    """Return True if b is valid UTF-8 whose first non-space character is a combining mark (Mn/Mc)."""
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return False
    if not s:
        return False
    ch = s[0]
    return unicodedata.category(ch) in ("Mn", "Mc")


def classify_failure_mode(row: dict[str, Any]) -> str:
    """Assign a mechanistic failure mode from measured structural rates."""
    if row["unk_sentence_rate"] > 0.05:
        return "unk_erasure"
    if row["utf8_byte_split_rate"] > 0.90:
        return "byte_fallback_explosion"
    if row["utf8_byte_split_rate"] > 0.20:
        if row["vocab_audit"]["straddling_0xde_tokens"] > 5:
            return "utf8_boundary_straddling"
        return "consonant_fili_asymmetry"
    if row["syllable_split_rate"] > 0.50:
        return "syllable_splitting"
    return "syllable_aware"


def compute_pretoken_shatter_bounds(
    ntrex_dir: Path,
    langs: list[str],
) -> list[dict[str, Any]]:
    """Compute Regmi et al. (Aug 2026) training-free shatter ratios & fertility bounds on NTREX-128."""
    en_lines = (ntrex_dir / "eng.txt").read_text(encoding="utf-8").splitlines()
    en_cl_repaired = sum(len(CL100K_REPAIRED_RE.findall(s)) for s in en_lines)

    no_space_langs = {"jpn", "zho"}
    rows: list[dict[str, Any]] = []
    for lang in langs:
        lines = (ntrex_dir / f"{lang}.txt").read_text(encoding="utf-8").splitlines()
        words = sum(len(s.split()) for s in lines)
        chars = sum(len(s) for s in lines)
        g_l = sum(len(GPT2_LETTERS_RE.findall(s)) for s in lines)
        g_lm = sum(len(GPT2_MARKS_RE.findall(s)) for s in lines)
        c_l = sum(len(CL100K_PRETOK_RE.findall(s)) for s in lines)
        c_lm = sum(len(CL100K_REPAIRED_RE.findall(s)) for s in lines)

        # Combining mark density among letters+marks
        n_letters = 0
        n_marks = 0
        for s in lines:
            for ch in s:
                cat = unicodedata.category(ch)
                if cat.startswith("L"):
                    n_letters += 1
                elif cat in ("Mn", "Mc"):
                    n_marks += 1
        mark_share = n_marks / (n_letters + n_marks) if (n_letters + n_marks) else 0.0

        rows.append({
            "lang": lang,
            "whitespace_delimited": lang not in no_space_langs,
            "combining_mark_share": round(mark_share, 4),
            "gpt2_shatter_ratio": round(g_l / g_lm, 3),
            "gpt2_bound_tok_per_word": None if lang in no_space_langs else round(g_l / words, 3),
            "gpt2_fixed_tok_per_word": None if lang in no_space_langs else round(g_lm / words, 3),
            "gpt2_bound_tok_per_100c": round(100.0 * g_l / chars, 2),
            "cl100k_shatter_ratio": round(c_l / c_lm, 3),
            "cl100k_floor_vs_en": round(c_l / en_cl_repaired, 3),
            "cl100k_repaired_floor_vs_en": round(c_lm / en_cl_repaired, 3),
        })

    rows.sort(key=lambda r: r["gpt2_shatter_ratio"], reverse=True)
    return rows


def evaluate_tokenizer_on_parallel(
    adapter: TokenizerAdapter,
    dv_sentences: list[str],
    en_sentences: list[str],
    dv_spans_cache: list[Any] | None = None,
) -> dict[str, Any]:
    """Benchmark one tokenizer on parallel Dhivehi / English sentences."""
    assert len(dv_sentences) == len(en_sentences)
    n = len(dv_sentences)
    if dv_spans_cache is None:
        dv_spans_cache = [extract_thaana_spans(s) for s in dv_sentences]

    dv_counts = np.zeros(n, dtype=np.int64)
    en_counts = np.zeros(n, dtype=np.int64)
    dv_token_freq: Counter[int] = Counter()

    total_dv_chars = 0
    total_dv_bytes = 0
    total_dv_words = 0
    total_en_words = 0

    exact_roundtrip = 0
    unk_tokens_total = 0
    unk_sentences = 0

    aligned_sentences = 0
    total_thaana_cp = 0
    total_utf8_byte_splits = 0
    total_syllables = 0
    total_syllable_splits = 0
    total_syllable_clean_cp_splits = 0

    total_emitted_tokens_aligned = 0
    invalid_utf8_tokens = 0
    straddling_multi_byte_tokens = 0
    mark_initial_tokens = 0

    # Pre-token floor accounting (Chaudhary Oct 2026)
    repaired_pretok_total = sum(len(CL100K_REPAIRED_RE.findall(s)) for s in dv_sentences)
    letters_only_pretok_total = sum(len(CL100K_PRETOK_RE.findall(s)) for s in dv_sentences)

    for i, (dv, en) in enumerate(zip(dv_sentences, en_sentences)):
        dv_ids = adapter.encode_ids(dv)
        en_ids = adapter.encode_ids(en)
        dv_counts[i] = len(dv_ids)
        en_counts[i] = len(en_ids)
        dv_token_freq.update(dv_ids)

        total_dv_chars += len(dv)
        total_dv_bytes += len(dv.encode("utf-8"))
        total_dv_words += len(dv.split())
        total_en_words += len(en.split())

        unks = adapter.count_unks(dv_ids)
        unk_tokens_total += unks
        if unks > 0:
            unk_sentences += 1

        decoded = adapter.decode_ids(dv_ids)
        if decoded == dv or decoded.strip() == dv.strip():
            exact_roundtrip += 1

        segs, aligned = adapter.token_bytes(dv_ids, dv)
        if aligned:
            aligned_sentences += 1
            lengths = [len(b) for b in segs]
            stats = count_splits(lengths, dv_spans_cache[i])
            total_thaana_cp += stats["thaana_codepoints"]
            total_utf8_byte_splits += stats["utf8_byte_splits"]
            total_syllables += stats["thaana_syllables"]
            total_syllable_splits += stats["syllable_splits_total"]
            total_syllable_clean_cp_splits += stats["syllable_splits_clean_cp"]

            total_emitted_tokens_aligned += len(segs)
            for b in segs:
                if b and not _is_valid_utf8(b):
                    invalid_utf8_tokens += 1
                    if len(b) >= 2:
                        straddling_multi_byte_tokens += 1
                elif _starts_with_combining_mark(b):
                    mark_initial_tokens += 1

    dv_total = int(dv_counts.sum())
    en_total = int(en_counts.sum())
    tax = dv_total / en_total
    ci_lo, ci_hi = paired_bootstrap_ratio_ci(dv_counts, en_counts)
    med_tax = float(np.median(dv_counts / np.maximum(en_counts, 1)))

    en_words_per_128k = 128_000.0 * (total_en_words / en_total)
    dv_equiv_en_words_per_128k = 128_000.0 * (total_en_words / dv_total)

    vocab_audit = adapter.audit_thaana_vocab()

    # Chaudhary (Oct 2026) 3-factor decomposition for regex-based tokenizers
    base_term = repaired_pretok_total / en_total
    if vocab_audit["pretokenizer_type"] == "regex" and vocab_audit["regex_has_pM"] is False:
        model_pretok = letters_only_pretok_total
        pretoken_floor: float | None = round(model_pretok / en_total, 4)
        regex_factor = model_pretok / repaired_pretok_total
        vocab_factor = dv_total / model_pretok
    elif vocab_audit["pretokenizer_type"] == "regex" and vocab_audit["regex_has_pM"] is True:
        model_pretok = repaired_pretok_total
        pretoken_floor = round(model_pretok / en_total, 4)
        regex_factor = 1.0
        vocab_factor = dv_total / model_pretok
    else:
        pretoken_floor = None
        regex_factor = 1.0
        vocab_factor = dv_total / repaired_pretok_total

    row: dict[str, Any] = {
        "key": adapter.spec.key,
        "name": adapter.spec.name,
        "org": adapter.spec.org,
        "backend": adapter.spec.backend,
        "source": adapter.spec.source,
        "notes": adapter.spec.notes,
        "vocab_size": adapter.vocab_size,
        "sentences": n,
        "dv_tokens_total": dv_total,
        "en_tokens_total": en_total,
        "dv_fertility": round(dv_total / total_dv_words, 4),
        "token_tax": round(tax, 4),
        "token_tax_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "median_sentence_tax": round(med_tax, 4),
        "pretoken_floor": pretoken_floor,
        "premium_decomposition": {
            "base_term": round(base_term, 4),
            "regex_factor": round(regex_factor, 4),
            "vocab_factor": round(vocab_factor, 4),
        },
        "renyi_efficiency_25": round(renyi_efficiency(dv_token_freq, alpha=2.5), 4),
        "dv_active_vocab_types": len(dv_token_freq),
        "roundtrip_exact_rate": round(exact_roundtrip / n, 6),
        "unk_tokens_total": unk_tokens_total,
        "unk_sentence_rate": round(unk_sentences / n, 6),
        "byte_aligned_sentences": aligned_sentences,
        "utf8_byte_split_rate": round(
            total_utf8_byte_splits / total_thaana_cp if total_thaana_cp else 0.0, 6
        ),
        "syllable_split_rate": round(
            total_syllable_splits / total_syllables if total_syllables else 0.0, 6
        ),
        "syllable_clean_cp_split_rate": round(
            total_syllable_clean_cp_splits / total_syllables if total_syllables else 0.0, 6
        ),
        "mark_initial_token_rate": round(
            mark_initial_tokens / total_emitted_tokens_aligned if total_emitted_tokens_aligned else 0.0, 6
        ),
        "invalid_utf8_token_rate": round(
            invalid_utf8_tokens / total_emitted_tokens_aligned if total_emitted_tokens_aligned else 0.0, 6
        ),
        "straddling_multibyte_token_rate": round(
            straddling_multi_byte_tokens / total_emitted_tokens_aligned if total_emitted_tokens_aligned else 0.0, 6
        ),
        "dv_chars_per_token": round(total_dv_chars / dv_total, 4),
        "dv_bytes_per_token": round(total_dv_bytes / dv_total, 4),
        "dv_syllables_per_token": round(total_syllables / dv_total, 4) if total_syllables else 0.0,
        "en_words_per_128k_ctx": round(en_words_per_128k),
        "dv_equiv_en_words_per_128k_ctx": round(dv_equiv_en_words_per_128k),
        "vocab_audit": vocab_audit,
    }
    row["failure_mode"] = classify_failure_mode(row)
    return row


def evaluate_multilingual_parity(
    adapters: list[TokenizerAdapter],
    ntrex_dir: Path,
    langs: list[str],
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Compute token tax relative to English across all NTREX-128 peer languages + Gini inequality."""
    corpora = {
        lang: (ntrex_dir / f"{lang}.txt").read_text(encoding="utf-8").splitlines()
        for lang in langs
    }
    matrix: dict[str, dict[str, float]] = {}
    ginis: dict[str, float] = {}
    for adapter in adapters:
        en_total = sum(len(adapter.encode_ids(s)) for s in corpora["eng"])
        row: dict[str, float] = {}
        for lang in langs:
            lang_total = sum(len(adapter.encode_ids(s)) for s in corpora[lang])
            row[lang] = round(lang_total / en_total, 3)
        matrix[adapter.spec.key] = row
        ginis[adapter.spec.key] = round(gini_coefficient(list(row.values())), 4)
    return matrix, ginis


def evaluate_wikipedia_ood(
    adapters: list[TokenizerAdapter],
    wiki_eval_path: Path,
) -> dict[str, dict[str, Any]]:
    """Evaluate tokenizers on 461 held-out Dhivehi Wikipedia articles (out-of-domain)."""
    text = wiki_eval_path.read_text(encoding="utf-8")
    docs = [d for d in text.split("\n\n") if d.strip()]
    total_chars = sum(len(d) for d in docs)
    total_bytes = sum(len(d.encode("utf-8")) for d in docs)

    out: dict[str, dict[str, Any]] = {}
    for adapter in adapters:
        total_toks = 0
        total_unks = 0
        for d in docs:
            ids = adapter.encode_ids(d)
            total_toks += len(ids)
            total_unks += adapter.count_unks(ids)
        out[adapter.spec.key] = {
            "docs": len(docs),
            "tokens_total": total_toks,
            "chars_per_token": round(total_chars / total_toks, 4),
            "bytes_per_token": round(total_bytes / total_toks, 4),
            "unk_tokens": total_unks,
        }
    return out


def trace_sentence_anatomy(
    adapters: list[TokenizerAdapter],
    sentence: str,
) -> dict[str, Any]:
    """Produce a detailed per-token byte/character trace for visualization."""
    spans = extract_thaana_spans(sentence)
    traces = {}
    for adapter in adapters:
        ids = adapter.encode_ids(sentence)
        segs, aligned = adapter.token_bytes(ids, sentence)
        tokens_info = []
        for tid, raw in zip(ids, segs):
            valid = _is_valid_utf8(raw)
            is_unk = adapter._unk_id is not None and tid == adapter._unk_id
            tokens_info.append({
                "id": tid,
                "piece": adapter.id_to_piece(tid),
                "hex": raw.hex(" "),
                "n_bytes": len(raw),
                "valid_utf8": valid and not is_unk,
                "is_unk": is_unk,
                "mark_initial": _starts_with_combining_mark(raw) if valid and not is_unk else False,
                "decoded": "<unk>" if is_unk else raw.decode("utf-8", errors="replace"),
            })
        splits = count_splits([len(b) for b in segs], spans) if aligned else None
        traces[adapter.spec.key] = {
            "name": adapter.spec.name,
            "n_tokens": len(ids),
            "aligned": aligned,
            "splits": splits,
            "tokens": tokens_info,
        }

    return {
        "text": sentence,
        "n_chars": len(sentence),
        "n_bytes": len(sentence.encode("utf-8")),
        "n_syllables": len(spans.syllable_byte_spans),
        "pretok_cl100k_no_pM": CL100K_PRETOK_RE.findall(sentence),
        "pretok_o200k_with_pM": O200K_PRETOK_RE.findall(sentence),
        "traces": traces,
    }
