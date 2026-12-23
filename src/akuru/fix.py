"""Constructive fix: Thaana Syllable-Aligned BPE vocabulary extension & controlled ablation.

Demonstrates:
1. Pre-tokenizer ablation at fixed +4,096 budget (trained strictly on Wikipedia train,
   evaluated strictly held-out on NTREX-128 Dhivehi):
   - cl100k regex (missing \\p{M}) + byte-level BPE
   - o200k regex (with \\p{M}) + byte-level BPE
   - akuru Syllable-Aligned BPE (atomic consonant+fili base alphabet, no byte splits)
2. Drop-in vocabulary extension grafted onto OpenAI o200k_base at budgets
   +512, +1,024, +2,048, +4,096, and +8,192 tokens with 0% English regression
   and 100% lossless round-trip verification.
"""

from __future__ import annotations

import heapq
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import regex
import tiktoken

from akuru.metrics import CL100K_PRETOK_RE, O200K_PRETOK_RE, paired_bootstrap_ratio_ci
from akuru.thaana import (
    count_splits,
    extract_thaana_spans,
    is_thaana,
    is_thaana_consonant,
    is_thaana_fili,
    segment_thaana_clusters,
)

# Matches an optional leading space followed by a contiguous Thaana word (letters + fili)
THAANA_WORD_RE = regex.compile(r" ?[\u0780-\u07BF]+")
# Matches spans of Thaana words (and single spaces between them) for hybrid routing
THAANA_SPAN_RE = regex.compile(r"(?: ?[\u0780-\u07BF]+)+")


def _all_canonical_thaana_atoms() -> list[str]:
    """Build the complete finite Thaana atomic base alphabet:
    - All 64 codepoints U+0780..U+07BF (39 consonants, 11 fili, reserved/punctuation safety)
    - Leading space ' '
    - All 39 * 11 = 429 canonical (consonant + fili) syllables
    Total = 494 base atoms, guaranteeing 0% UTF-8 byte splits and 0% consonant+fili splits
    even on unseen / out-of-vocabulary Dhivehi words.
    """
    atoms: list[str] = [" "]
    consonants = [chr(cp) for cp in range(0x0780, 0x07A6)] + [chr(0x07B1)]
    filis = [chr(cp) for cp in range(0x07A6, 0x07B1)]
    for cp in range(0x0780, 0x07C0):
        atoms.append(chr(cp))
    for c in consonants:
        for f in filis:
            atoms.append(c + f)
    return atoms


def _train_bpe_over_sequences(
    word_freq: dict[tuple[str, ...], int],
    num_merges: int,
) -> list[tuple[str, str]]:
    """Fast heap-indexed BPE trainer over pre-segmented symbol tuples.

    Deterministic tie-breaking by lexicographic pair order.
    """
    # Represent each unique word as a mutable list of symbols + frequency
    words: list[list[str]] = []
    freqs: list[int] = []
    pair_counts: dict[tuple[str, str], int] = defaultdict(int)
    pair_to_words: dict[tuple[str, str], set[int]] = defaultdict(set)

    for seq, freq in word_freq.items():
        if len(seq) < 2:
            continue
        wid = len(words)
        syms = list(seq)
        words.append(syms)
        freqs.append(freq)
        for i in range(len(syms) - 1):
            pair = (syms[i], syms[i + 1])
            pair_counts[pair] += freq
            pair_to_words[pair].add(wid)

    # Max-heap via negative count; tie-break deterministically by pair tuple
    heap: list[tuple[int, tuple[str, str]]] = [
        (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= 2
    ]
    heapq.heapify(heap)

    merges: list[tuple[str, str]] = []
    while len(merges) < num_merges and heap:
        neg_cnt, best_pair = heapq.heappop(heap)
        cur_cnt = pair_counts.get(best_pair, 0)
        if cur_cnt != -neg_cnt or cur_cnt < 2:
            continue

        merges.append(best_pair)
        merged_sym = best_pair[0] + best_pair[1]
        affected = list(pair_to_words.pop(best_pair, ()))
        pair_counts[best_pair] = 0
        dirty_pairs: set[tuple[str, str]] = set()

        a, b = best_pair
        for wid in affected:
            syms = words[wid]
            f = freqs[wid]
            # First check if pair still occurs in syms
            n = len(syms)
            if n < 2:
                continue
            new_syms: list[str] = []
            i = 0
            changed = False
            while i < n:
                if i + 1 < n and syms[i] == a and syms[i + 1] == b:
                    new_syms.append(merged_sym)
                    i += 2
                    changed = True
                else:
                    new_syms.append(syms[i])
                    i += 1
            if not changed:
                continue

            # Decrement old adjacent pairs for this word
            for j in range(n - 1):
                p = (syms[j], syms[j + 1])
                if p != best_pair:
                    pair_counts[p] -= f
                    dirty_pairs.add(p)

            words[wid] = new_syms
            # Increment new adjacent pairs
            m = len(new_syms)
            for j in range(m - 1):
                p = (new_syms[j], new_syms[j + 1])
                pair_counts[p] += f
                pair_to_words[p].add(wid)
                dirty_pairs.add(p)

        for p in dirty_pairs:
            c = pair_counts.get(p, 0)
            if c >= 2:
                heapq.heappush(heap, (-c, p))

    return merges


@dataclass
class ThaanaSyllableBPE:
    """Lossless syllable-aligned BPE tokenizer for Thaana spans."""

    vocab: list[str]
    token_to_id: dict[str, int]
    merge_rank: dict[tuple[str, str], int]

    @classmethod
    def train(cls, train_text: str, total_budget: int) -> "ThaanaSyllableBPE":
        """Train a Thaana syllable-aligned BPE with exact vocabulary size <= total_budget."""
        base_atoms = _all_canonical_thaana_atoms()
        if total_budget <= len(base_atoms):
            raise ValueError(f"total_budget ({total_budget}) must exceed base atoms ({len(base_atoms)})")
        num_merges = total_budget - len(base_atoms)

        # Count pre-tokenized Thaana words segmented into atomic consonant+fili clusters
        word_freq: Counter[tuple[str, ...]] = Counter()
        for m in THAANA_WORD_RE.finditer(train_text):
            word = m.group(0)
            units = tuple(segment_thaana_clusters(word))
            word_freq[units] += 1

        merges = _train_bpe_over_sequences(word_freq, num_merges=num_merges)

        vocab = list(base_atoms)
        seen = set(vocab)
        for a, b in merges:
            tok = a + b
            if tok not in seen:
                vocab.append(tok)
                seen.add(tok)

        token_to_id = {tok: i for i, tok in enumerate(vocab)}
        merge_rank = {pair: idx for idx, pair in enumerate(merges)}
        return cls(vocab=vocab, token_to_id=token_to_id, merge_rank=merge_rank)

    def encode_thaana_word(self, word: str) -> list[int]:
        """Encode a single optional-space + Thaana word losslessly."""
        syms = segment_thaana_clusters(word)
        if len(syms) > 1:
            while len(syms) > 1:
                best_rank = None
                best_pair = None
                for i in range(len(syms) - 1):
                    pair = (syms[i], syms[i + 1])
                    r = self.merge_rank.get(pair)
                    if r is not None and (best_rank is None or r < best_rank):
                        best_rank = r
                        best_pair = pair
                if best_pair is None:
                    break
                a, b = best_pair
                merged = a + b
                new_syms: list[str] = []
                i = 0
                n = len(syms)
                while i < n:
                    if i + 1 < n and syms[i] == a and syms[i + 1] == b:
                        new_syms.append(merged)
                        i += 2
                    else:
                        new_syms.append(syms[i])
                        i += 1
                syms = new_syms
        return [self.token_to_id[s] for s in syms]

    def decode_ids(self, ids: list[int]) -> str:
        return "".join(self.vocab[i] for i in ids)

    def save(self, path: Path) -> None:
        data = {
            "version": "1.0",
            "vocab_size": len(self.vocab),
            "vocab": self.vocab,
            "merges": [[a, b] for (a, b), _ in sorted(self.merge_rank.items(), key=lambda kv: kv[1])],
        }
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ThaanaSyllableBPE":
        data = json.loads(path.read_text(encoding="utf-8"))
        vocab = data["vocab"]
        merges = [tuple(m) for m in data["merges"]]
        return cls(
            vocab=vocab,
            token_to_id={tok: i for i, tok in enumerate(vocab)},
            merge_rank={pair: idx for idx, pair in enumerate(merges)},
        )


class O200kThaanaPatchedTokenizer:
    """Drop-in extension of OpenAI o200k_base with a Thaana syllable-aligned vocabulary patch.

    - Non-Thaana text is delegated verbatim to o200k_base (0% English/code regression).
    - Thaana words (with optional single leading space) are encoded by ThaanaSyllableBPE
      with IDs offset by +base.n_vocab.
    - Guaranteed 100% lossless round-trip, 0% UTF-8 byte splits, 0% consonant+fili splits.
    """

    def __init__(self, thaana_bpe: ThaanaSyllableBPE, base_name: str = "o200k_base") -> None:
        self.base = tiktoken.get_encoding(base_name)
        self.thaana = thaana_bpe
        self.offset = self.base.n_vocab

    @property
    def vocab_size(self) -> int:
        return self.offset + len(self.thaana.vocab)

    @property
    def added_tokens(self) -> int:
        return len(self.thaana.vocab)

    def encode_ids(self, text: str) -> list[int]:
        ids: list[int] = []
        pos = 0
        for m in THAANA_WORD_RE.finditer(text):
            start, end = m.span()
            if start > pos:
                ids.extend(self.base.encode(text[pos:start], disallowed_special=()))
            ids.extend(self.offset + tid for tid in self.thaana.encode_thaana_word(m.group(0)))
            pos = end
        if pos < len(text):
            ids.extend(self.base.encode(text[pos:], disallowed_special=()))
        return ids

    def decode_ids(self, ids: list[int]) -> str:
        parts: list[str] = []
        base_buf: list[int] = []
        for tid in ids:
            if tid >= self.offset:
                if base_buf:
                    parts.append(self.base.decode(base_buf))
                    base_buf.clear()
                parts.append(self.thaana.vocab[tid - self.offset])
            else:
                base_buf.append(tid)
        if base_buf:
            parts.append(self.base.decode(base_buf))
        return "".join(parts)

    def token_bytes(self, ids: list[int]) -> list[bytes]:
        segs: list[bytes] = []
        for tid in ids:
            if tid >= self.offset:
                segs.append(self.thaana.vocab[tid - self.offset].encode("utf-8"))
            else:
                segs.append(self.base.decode_single_token_bytes(tid))
        return segs


def _train_byte_bpe_ablation(
    train_text: str,
    pretok_re: Any,
    num_merges: int,
) -> tuple[dict[tuple[bytes, bytes], int], list[bytes]]:
    """Train a raw byte-level BPE with a given regex pre-tokenizer (for controlled ablation)."""
    word_freq: Counter[tuple[str, ...]] = Counter()
    # Represent each byte as a 2-char hex string for uniform _train_bpe_over_sequences
    # Actually use latin-1 single chars (1 char == 1 byte) for maximum speed!
    for m in pretok_re.finditer(train_text):
        chunk = m.group(0)
        if not any(is_thaana(ch) for ch in chunk):
            continue
        raw = chunk.encode("utf-8")
        syms = tuple(chr(b) for b in raw)
        word_freq[syms] += 1

    merges_str = _train_bpe_over_sequences(word_freq, num_merges=num_merges)
    merge_rank = {
        (a.encode("latin-1"), b.encode("latin-1")): idx
        for idx, (a, b) in enumerate(merges_str)
    }
    vocab = [bytes([b]) for b in range(256)] + [a + b for a, b in merge_rank.keys()]
    return merge_rank, vocab


def _encode_byte_bpe_ablation(
    text: str,
    pretok_re: Any,
    merge_rank: dict[tuple[bytes, bytes], int],
    base_o200k: Any,
) -> list[bytes]:
    """Encode text using the ablation byte-level BPE on Thaana chunks and o200k elsewhere."""
    segs: list[bytes] = []
    for m in pretok_re.finditer(text):
        chunk = m.group(0)
        if not any(is_thaana(ch) for ch in chunk):
            for tid in base_o200k.encode(chunk, disallowed_special=()):
                segs.append(base_o200k.decode_single_token_bytes(tid))
            continue
        syms = [bytes([b]) for b in chunk.encode("utf-8")]
        while len(syms) > 1:
            best_rank = None
            best_pair = None
            for i in range(len(syms) - 1):
                pair = (syms[i], syms[i + 1])
                r = merge_rank.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged = a + b
            new_syms: list[bytes] = []
            i = 0
            n = len(syms)
            while i < n:
                if i + 1 < n and syms[i] == a and syms[i + 1] == b:
                    new_syms.append(merged)
                    i += 2
                else:
                    new_syms.append(syms[i])
                    i += 1
            syms = new_syms
        segs.extend(syms)
    return segs


def _evaluate_byte_segments(
    dv_sentences: list[str],
    en_counts: np.ndarray,
    encode_fn: Any,
) -> dict[str, Any]:
    """Compute exact Token Tax, UTF-8 byte-split rate, and syllable-split rate from byte segments."""
    n = len(dv_sentences)
    dv_counts = np.zeros(n, dtype=np.int64)
    total_cp = 0
    total_byte_splits = 0
    total_syl = 0
    total_syl_splits = 0
    total_invalid_utf8 = 0
    total_tokens = 0
    exact_rt = 0

    for i, s in enumerate(dv_sentences):
        segs: list[bytes] = encode_fn(s)
        dv_counts[i] = len(segs)
        total_tokens += len(segs)
        if b"".join(segs).decode("utf-8", errors="strict") == s:
            exact_rt += 1
        spans = extract_thaana_spans(s)
        st = count_splits([len(b) for b in segs], spans)
        total_cp += st["thaana_codepoints"]
        total_byte_splits += st["utf8_byte_splits"]
        total_syl += st["thaana_syllables"]
        total_syl_splits += st["syllable_splits_total"]
        for b in segs:
            try:
                b.decode("utf-8")
            except UnicodeDecodeError:
                total_invalid_utf8 += 1

    tax = float(dv_counts.sum() / en_counts.sum())
    lo, hi = paired_bootstrap_ratio_ci(dv_counts, en_counts)
    return {
        "dv_tokens_total": int(dv_counts.sum()),
        "en_tokens_total": int(en_counts.sum()),
        "token_tax": round(tax, 4),
        "token_tax_ci95": [round(lo, 4), round(hi, 4)],
        "roundtrip_exact_rate": round(exact_rt / n, 6),
        "utf8_byte_split_rate": round(total_byte_splits / total_cp if total_cp else 0.0, 6),
        "syllable_split_rate": round(total_syl_splits / total_syl if total_syl else 0.0, 6),
        "invalid_utf8_token_rate": round(total_invalid_utf8 / total_tokens if total_tokens else 0.0, 6),
    }


def run_ablation_and_budget_study(
    wiki_train_path: Path,
    wiki_eval_path: Path,
    dv_sentences: list[str],
    en_sentences: list[str],
    budgets: tuple[int, ...] = (512, 1024, 2048, 4096, 8192),
    save_patch_dir: Path | None = None,
) -> dict[str, Any]:
    """Run controlled pre-tokenizer ablation (+4,096) and vocabulary budget curve (+512..+8,192)."""
    train_text = wiki_train_path.read_text(encoding="utf-8")
    eval_docs = [d for d in wiki_eval_path.read_text(encoding="utf-8").split("\n\n") if d.strip()]
    eval_chars = sum(len(d) for d in eval_docs)

    base = tiktoken.get_encoding("o200k_base")
    en_counts = np.array([len(base.encode(s, disallowed_special=())) for s in en_sentences], dtype=np.int64)

    # 1. Baseline: unmodified o200k_base
    baseline_res = _evaluate_byte_segments(
        dv_sentences,
        en_counts,
        lambda s: [base.decode_single_token_bytes(t) for t in base.encode(s, disallowed_special=())],
    )

    # 2. Controlled ablation at +4,096 tokens:
    #    (a) cl100k regex (missing \p{M}) + byte-level BPE
    #    (b) o200k regex (with \p{M}) + byte-level BPE
    #    (c) akuru Syllable-Aligned BPE
    cl100k_merges, _ = _train_byte_bpe_ablation(train_text, CL100K_PRETOK_RE, num_merges=4096 - 256)
    ablation_cl100k = _evaluate_byte_segments(
        dv_sentences,
        en_counts,
        lambda s: _encode_byte_bpe_ablation(s, CL100K_PRETOK_RE, cl100k_merges, base),
    )

    o200k_merges, _ = _train_byte_bpe_ablation(train_text, O200K_PRETOK_RE, num_merges=4096 - 256)
    ablation_o200k_byte = _evaluate_byte_segments(
        dv_sentences,
        en_counts,
        lambda s: _encode_byte_bpe_ablation(s, O200K_PRETOK_RE, o200k_merges, base),
    )

    # 3. Budget curve for akuru Syllable-Aligned BPE grafted onto o200k_base
    budget_curve: list[dict[str, Any]] = []
    ablation_akuru_4096: dict[str, Any] | None = None

    for budget in budgets:
        thaana_bpe = ThaanaSyllableBPE.train(train_text, total_budget=budget)
        patched = O200kThaanaPatchedTokenizer(thaana_bpe)

        ntrex_metrics = _evaluate_byte_segments(
            dv_sentences,
            en_counts,
            lambda s, p=patched: p.token_bytes(p.encode_ids(s)),
        )
        # Verify 0% English regression on all 1,997 English sentences
        en_patched_counts = np.array([len(patched.encode_ids(s)) for s in en_sentences], dtype=np.int64)
        en_exact_match = bool(np.array_equal(en_counts, en_patched_counts))

        # Held-out Wikipedia OOD check
        wiki_toks = sum(len(patched.encode_ids(d)) for d in eval_docs)

        entry = {
            "added_tokens": patched.added_tokens,
            "vocab_overhead_pct": round(100.0 * patched.added_tokens / base.n_vocab, 3),
            "english_zero_regression": en_exact_match,
            "wiki_eval_tokens": wiki_toks,
            "wiki_eval_chars_per_token": round(eval_chars / wiki_toks, 4),
            **ntrex_metrics,
        }
        budget_curve.append(entry)

        if budget == 4096:
            ablation_akuru_4096 = entry
            if save_patch_dir is not None:
                save_patch_dir.mkdir(parents=True, exist_ok=True)
                thaana_bpe.save(save_patch_dir / "akuru_thaana_bpe_4096.json")

    return {
        "train_corpus": str(wiki_train_path),
        "eval_parallel_corpus": "NTREX-128 (1,997 parallel sentences, zero leakage)",
        "eval_ood_corpus": str(wiki_eval_path),
        "baseline_o200k": baseline_res,
        "ablation_4096": {
            "cl100k_regex_no_pM_byte_bpe": ablation_cl100k,
            "o200k_regex_with_pM_byte_bpe": ablation_o200k_byte,
            "akuru_syllable_aligned_bpe": ablation_akuru_4096,
        },
        "budget_curve": budget_curve,
    }
