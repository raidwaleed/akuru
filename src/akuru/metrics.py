"""Core benchmark metrics: Token Tax, UTF-8 byte splits, consonant+fili splits, and multilingual parity."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import regex

from akuru.registry import TokenizerAdapter
from akuru.thaana import count_splits, extract_thaana_spans

# Canonical regexes illustrating the Unicode \p{M} pre-tokenizer bug
CL100K_PRETOK_RE = regex.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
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


def _is_valid_utf8(b: bytes) -> bool:
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def classify_failure_mode(row: dict[str, Any]) -> str:
    """Assign a clear mechanistic failure mode from measured structural rates."""
    if row["unk_sentence_rate"] > 0.05:
        return "unk_erasure"
    if row["utf8_byte_split_rate"] > 0.90:
        return "byte_fallback_explosion"
    if row["utf8_byte_split_rate"] > 0.20:
        # Distinguish Qwen (regex splits fili from consonant) vs Llama 4 (0xDE straddling)
        if row["vocab_audit"]["straddling_0xde_tokens"] > 5:
            return "utf8_boundary_straddling"
        return "consonant_fili_asymmetry"
    if row["syllable_split_rate"] > 0.50:
        return "syllable_splitting"
    return "syllable_aware"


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

    total_dv_chars = 0
    total_dv_bytes = 0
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

    for i, (dv, en) in enumerate(zip(dv_sentences, en_sentences)):
        dv_ids = adapter.encode_ids(dv)
        en_ids = adapter.encode_ids(en)
        dv_counts[i] = len(dv_ids)
        en_counts[i] = len(en_ids)

        total_dv_chars += len(dv)
        total_dv_bytes += len(dv.encode("utf-8"))
        total_en_words += len(en.split())

        unks = adapter.count_unks(dv_ids)
        unk_tokens_total += unks
        if unks > 0:
            unk_sentences += 1

        decoded = adapter.decode_ids(dv_ids)
        # SentencePiece may insert/normalize leading space when decoding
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

    dv_total = int(dv_counts.sum())
    en_total = int(en_counts.sum())
    tax = dv_total / en_total
    ci_lo, ci_hi = paired_bootstrap_ratio_ci(dv_counts, en_counts)
    med_tax = float(np.median(dv_counts / np.maximum(en_counts, 1)))

    # Equivalent English words fitting in a 128k-token context window
    en_words_per_128k = 128_000.0 * (total_en_words / en_total)
    dv_equiv_en_words_per_128k = 128_000.0 * (total_en_words / dv_total)

    vocab_audit = adapter.audit_thaana_vocab()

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
        "token_tax": round(tax, 4),
        "token_tax_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "median_sentence_tax": round(med_tax, 4),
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
) -> dict[str, dict[str, float]]:
    """Compute token tax relative to English across all NTREX-128 peer languages."""
    corpora = {
        lang: (ntrex_dir / f"{lang}.txt").read_text(encoding="utf-8").splitlines()
        for lang in langs
    }
    matrix: dict[str, dict[str, float]] = {}
    for adapter in adapters:
        en_total = sum(len(adapter.encode_ids(s)) for s in corpora["eng"])
        row: dict[str, float] = {}
        for lang in langs:
            lang_total = sum(len(adapter.encode_ids(s)) for s in corpora[lang])
            row[lang] = round(lang_total / en_total, 3)
        matrix[adapter.spec.key] = row
    return matrix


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
