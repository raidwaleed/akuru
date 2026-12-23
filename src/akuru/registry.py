"""Unified registry and exact byte-level inspection adapters for 20 LLM tokenizers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import sentencepiece as spm
import tiktoken
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from akuru.thaana import is_thaana, is_thaana_consonant, is_thaana_fili


@lru_cache(maxsize=1)
def _gpt2_unicode_to_byte() -> dict[str, int]:
    """Invert GPT-2's reversible byte-to-unicode mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_HEX_BYTE_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


@dataclass(frozen=True)
class TokenizerSpec:
    """Metadata describing a benchmarked production tokenizer."""

    key: str
    name: str
    org: str
    backend: str  # "tiktoken" | "hf_bpe" | "hf_sp" | "spm"
    source: str   # tiktoken encoding name or HF repo id
    notes: str = ""


TOKENIZER_SPECS: list[TokenizerSpec] = [
    TokenizerSpec("o200k", "GPT-4o / o3 (o200k)", "OpenAI", "tiktoken", "o200k_base"),
    TokenizerSpec("gpt_oss", "OpenAI gpt-oss", "OpenAI", "hf_bpe", "openai/gpt-oss-20b"),
    TokenizerSpec("cl100k", "GPT-4 (cl100k)", "OpenAI", "tiktoken", "cl100k_base"),
    TokenizerSpec("r50k", "GPT-2 (r50k)", "OpenAI", "tiktoken", "r50k_base"),
    TokenizerSpec("llama4", "Llama 4", "Meta", "hf_bpe", "unsloth/Llama-4-Scout-17B-16E", "Unsloth mirror of gated Meta tokenizer"),
    TokenizerSpec("llama3", "Llama 3.1", "Meta", "hf_bpe", "unsloth/Meta-Llama-3.1-8B", "Unsloth mirror of gated Meta tokenizer"),
    TokenizerSpec("qwen35", "Qwen 3.5", "Alibaba", "hf_bpe", "Qwen/Qwen3.5-4B", "2026 release with mark-aware \\p{M} regex"),
    TokenizerSpec("qwen3", "Qwen 3", "Alibaba", "hf_bpe", "Qwen/Qwen3-8B"),
    TokenizerSpec("qwen25", "Qwen 2.5", "Alibaba", "hf_bpe", "Qwen/Qwen2.5-7B"),
    TokenizerSpec("deepseek_v3", "DeepSeek-V3", "DeepSeek", "hf_bpe", "deepseek-ai/DeepSeek-V3"),
    TokenizerSpec("glm53", "GLM-5.3", "Z.ai", "hf_bpe", "zai-org/GLM-5.3-Flash"),
    TokenizerSpec("gemma3", "Gemma 3", "Google", "hf_sp", "unsloth/gemma-3-12b-it", "Unsloth mirror of gated Google tokenizer"),
    TokenizerSpec("gemma2", "Gemma 2", "Google", "hf_sp", "unsloth/gemma-2-9b", "Unsloth mirror of gated Google tokenizer"),
    TokenizerSpec("mistral_nemo", "Mistral Nemo (Tekken)", "Mistral", "hf_bpe", "unsloth/Mistral-Nemo-Base-2407", "Unsloth mirror"),
    TokenizerSpec("mistral_v03", "Mistral v0.3", "Mistral", "hf_sp", "unsloth/mistral-7b-v0.3", "Unsloth mirror"),
    TokenizerSpec("phi4", "Phi-4", "Microsoft", "hf_bpe", "microsoft/phi-4"),
    TokenizerSpec("olmo2", "OLMo 2", "AllenAI", "hf_bpe", "allenai/OLMo-2-1124-7B"),
    TokenizerSpec("lfm25", "LFM2.5", "Liquid AI", "hf_bpe", "LiquidAI/LFM2.5-1.2B-Instruct"),
    TokenizerSpec("sarvam1", "Sarvam-1 (Indic)", "Sarvam AI", "hf_sp", "sarvamai/sarvam-1"),
    TokenizerSpec("smollm2", "SmolLM2", "Hugging Face", "hf_bpe", "HuggingFaceTB/SmolLM2-1.7B"),
    TokenizerSpec("bloom", "BLOOM", "BigScience", "hf_bpe", "bigscience/bloom-560m"),
    TokenizerSpec("mt5", "mT5", "Google", "spm", "google/mt5-base"),
    TokenizerSpec("nllb200", "NLLB-200", "Meta", "hf_sp", "facebook/nllb-200-distilled-600M", "Omits Dhivehi; uses <unk> without byte fallback"),
    TokenizerSpec("xlmr", "XLM-RoBERTa", "Meta", "hf_sp", "FacebookAI/xlm-roberta-base", "No byte fallback; maps Thaana to <unk>"),
]


class TokenizerAdapter:
    """Uniform interface for encoding, decoding, exact byte tracing, and vocab auditing."""

    def __init__(self, spec: TokenizerSpec) -> None:
        self.spec = spec
        self._tiktoken = None
        self._hf_compiled = None
        self._hf_json: dict[str, Any] | None = None
        self._spm = None
        self._unk_id: int | None = None
        self._load()

    def _load(self) -> None:
        if self.spec.backend == "tiktoken":
            self._tiktoken = tiktoken.get_encoding(self.spec.source)
        elif self.spec.backend in ("hf_bpe", "hf_sp"):
            path = hf_hub_download(repo_id=self.spec.source, filename="tokenizer.json")
            self._hf_json = json.loads(Path(path).read_text(encoding="utf-8"))
            self._hf_compiled = Tokenizer.from_file(path).compile()
            # Detect <unk> token ID if present
            for candidate in ("<unk>", "[UNK]", "<UNK>"):
                tid = self._hf_compiled.token_to_id(candidate)
                if tid is not None:
                    self._unk_id = tid
                    break
        elif self.spec.backend == "spm":
            path = hf_hub_download(repo_id=self.spec.source, filename="spiece.model")
            self._spm = spm.SentencePieceProcessor(model_file=path)
            self._unk_id = self._spm.unk_id()
        else:
            raise ValueError(f"Unknown backend: {self.spec.backend}")

    @property
    def vocab_size(self) -> int:
        if self._tiktoken is not None:
            return self._tiktoken.n_vocab
        if self._hf_compiled is not None:
            return self._hf_compiled.get_vocab_size()
        assert self._spm is not None
        return self._spm.get_piece_size()

    def encode_ids(self, text: str) -> list[int]:
        if self._tiktoken is not None:
            return self._tiktoken.encode(text, disallowed_special=())
        if self._hf_compiled is not None:
            return list(self._hf_compiled.encode(text, add_special_tokens=False).ids)
        assert self._spm is not None
        return list(self._spm.encode(text))

    def decode_ids(self, ids: list[int]) -> str:
        if self._tiktoken is not None:
            return self._tiktoken.decode(ids)
        if self._hf_compiled is not None:
            return self._hf_compiled.decode(ids, skip_special_tokens=False)
        assert self._spm is not None
        return self._spm.decode(ids)

    def id_to_piece(self, tid: int) -> str:
        if self._tiktoken is not None:
            return self._tiktoken.decode_single_token_bytes(tid).decode("utf-8", errors="replace")
        if self._hf_compiled is not None:
            return self._hf_compiled.id_to_token(tid) or ""
        assert self._spm is not None
        return self._spm.id_to_piece(tid)

    def token_bytes(self, ids: list[int], original_text: str) -> tuple[list[bytes], bool]:
        """Return exact per-token UTF-8 byte segments and whether concatenation matches original_text.

        Returns (list_of_byte_segments, exact_byte_match).
        """
        if self._tiktoken is not None:
            segs = [self._tiktoken.decode_single_token_bytes(tid) for tid in ids]
            return segs, (b"".join(segs) == original_text.encode("utf-8"))

        if self.spec.backend == "hf_bpe":
            u2b = _gpt2_unicode_to_byte()
            assert self._hf_compiled is not None
            segs = []
            for tid in ids:
                piece = self._hf_compiled.id_to_token(tid) or ""
                try:
                    segs.append(bytes(u2b[ch] for ch in piece))
                except KeyError:
                    segs.append(piece.encode("utf-8"))
            return segs, (b"".join(segs) == original_text.encode("utf-8"))

        # SentencePiece-style (hf_sp or spm)
        segs = []
        has_unk = False
        for idx, tid in enumerate(ids):
            if self._unk_id is not None and tid == self._unk_id:
                has_unk = True
                segs.append(b"")
                continue
            piece = self.id_to_piece(tid)
            m = _HEX_BYTE_RE.match(piece)
            if m:
                segs.append(bytes([int(m.group(1), 16)]))
            else:
                # Replace metaspace ▁ (U+2581) with space; strip SentencePiece dummy prefix if added
                txt = piece.replace("\u2581", " ")
                if idx == 0 and txt.startswith(" ") and not original_text.startswith(" "):
                    txt = txt[1:]
                segs.append(txt.encode("utf-8"))

        if has_unk:
            return segs, False
        target = original_text.encode("utf-8")
        return segs, (b"".join(segs) == target)

    def count_unks(self, ids: list[int]) -> int:
        if self._unk_id is None:
            return 0
        return sum(1 for tid in ids if tid == self._unk_id)

    def audit_thaana_vocab(self) -> dict[str, Any]:
        """Inspect vocabulary entries for Thaana coverage and pre-tokenizer \\p{M} handling."""
        valid_thaana_tokens = 0
        thaana_syllable_tokens = 0
        thaana_multi_syllable_tokens = 0
        straddling_0xde_tokens = 0

        if self._tiktoken is not None:
            for tid in range(self._tiktoken.n_vocab):
                try:
                    raw = self._tiktoken.decode_single_token_bytes(tid)
                except KeyError:
                    continue
                if 0xDE in raw:
                    try:
                        decoded = raw.decode("utf-8")
                    except UnicodeDecodeError:
                        if len(raw) >= 2:
                            straddling_0xde_tokens += 1
                        continue
                    if any(is_thaana(ch) for ch in decoded):
                        valid_thaana_tokens += 1
                        syls = _count_complete_syllables(decoded)
                        if syls >= 1:
                            thaana_syllable_tokens += 1
                        if syls >= 2:
                            thaana_multi_syllable_tokens += 1
        elif self.spec.backend == "hf_bpe":
            u2b = _gpt2_unicode_to_byte()
            assert self._hf_compiled is not None
            for piece in self._hf_compiled.get_vocab().keys():
                try:
                    raw = bytes(u2b[ch] for ch in piece)
                except KeyError:
                    raw = piece.encode("utf-8")
                if 0xDE in raw:
                    try:
                        decoded = raw.decode("utf-8")
                    except UnicodeDecodeError:
                        if len(raw) >= 2:
                            straddling_0xde_tokens += 1
                        continue
                    if any(is_thaana(ch) for ch in decoded):
                        valid_thaana_tokens += 1
                        syls = _count_complete_syllables(decoded)
                        if syls >= 1:
                            thaana_syllable_tokens += 1
                        if syls >= 2:
                            thaana_multi_syllable_tokens += 1
        else:
            # hf_sp or spm
            if self._hf_compiled is not None:
                pieces = list(self._hf_compiled.get_vocab().keys())
            else:
                assert self._spm is not None
                pieces = [self._spm.id_to_piece(i) for i in range(self._spm.get_piece_size())]
            for piece in pieces:
                decoded = piece.replace("\u2581", " ")
                if any(is_thaana(ch) for ch in decoded):
                    valid_thaana_tokens += 1
                    syls = _count_complete_syllables(decoded)
                    if syls >= 1:
                        thaana_syllable_tokens += 1
                    if syls >= 2:
                        thaana_multi_syllable_tokens += 1

        pretok_info = self.audit_pretokenizer()
        return {
            "vocab_size": self.vocab_size,
            "valid_thaana_tokens": valid_thaana_tokens,
            "thaana_syllable_tokens": thaana_syllable_tokens,
            "thaana_multi_syllable_tokens": thaana_multi_syllable_tokens,
            "straddling_0xde_tokens": straddling_0xde_tokens,
            **pretok_info,
        }

    def audit_pretokenizer(self) -> dict[str, Any]:
        """Check whether the tokenizer's regex pre-tokenizer includes Unicode Marks (\\p{M})."""
        if self._tiktoken is not None:
            pat = self._tiktoken._pat_str
            return {
                "pretokenizer_type": "regex",
                "regex_has_pM": "\\p{M}" in pat,
                "regex_preview": pat[:120],
            }
        if self._hf_json is not None:
            pt = self._hf_json.get("pre_tokenizer")
            pats: list[str] = []

            def _walk(obj: Any) -> None:
                if isinstance(obj, dict):
                    if "Regex" in obj:
                        pats.append(str(obj["Regex"]))
                    for v in obj.values():
                        _walk(v)
                elif isinstance(obj, list):
                    for v in obj:
                        _walk(v)

            _walk(pt)
            if pats:
                joined = " | ".join(pats)
                return {
                    "pretokenizer_type": "regex",
                    "regex_has_pM": "\\p{M}" in joined,
                    "regex_preview": pats[0][:120],
                }
            return {
                "pretokenizer_type": "metaspace_or_none",
                "regex_has_pM": None,
                "regex_preview": "",
            }
        return {
            "pretokenizer_type": "sentencepiece",
            "regex_has_pM": None,
            "regex_preview": "",
        }


def _count_complete_syllables(s: str) -> int:
    count = 0
    i = 0
    n = len(s)
    while i < n - 1:
        if is_thaana_consonant(s[i]) and is_thaana_fili(s[i + 1]):
            count += 1
            i += 2
        else:
            i += 1
    return count


def load_all_tokenizers(keys: list[str] | None = None) -> list[TokenizerAdapter]:
    """Load all (or selected) benchmark tokenizers."""
    specs = TOKENIZER_SPECS if keys is None else [s for s in TOKENIZER_SPECS if s.key in keys]
    return [TokenizerAdapter(s) for s in specs]
