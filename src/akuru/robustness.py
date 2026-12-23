"""Dhivehi orthographic stress-test & perturbation robustness suite.

Inspired by Shahi / Ancoda (§4.3 & §5.3, arXiv:2612.03368):
Evaluates tokenizer compression, lossless round-trip, and structural split rates on
five realistic Maldivian edge cases absent from clean translated newswire:
  1. Code-switching (Maldivian English + Dhivehi mixed prose)
  2. Arabic loanwords with tiki-jehi dotted consonants (U+0798..U+07A5)
  3. Addu / Southern dialect with retroflex naa (ޱ, U+07B1)
  4. 10% misspelled / dropped fili diacritic noise (deterministic seed=42)
  5. Thaana & RTL punctuation (، ؛ ؟ « ») and mixed numerals
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from akuru.registry import TokenizerAdapter, _gpt2_unicode_to_byte
from akuru.thaana import count_splits, extract_thaana_spans, is_thaana_fili

STRESS_CORPUS: dict[str, list[str]] = {
    "code_switching": [
        "Malé (މާލެ) ގައި AI startup އެއް ފަށާއިރު API cost ވަރަށް ބޮޑު.",
        "Python 3.12 އަދި PyTorch ބޭނުންކޮށްގެން ދިވެހި LLM އެއް train ކުރުން.",
        "Hulhumalé Phase 2 ގެ bridge ހުޅުވީ 2018 ވަނަ އަހަރު، Sinamalé Bridge.",
        "ResortLife Travel ގެ Esoru MCP server އިން 1,100+ resorts ބަލާލެވޭނެ!",
        "JSON payload ގައި UTF-8 encoding (0xDE 0x80..0xBF) ރަނގަޅަށް handle ކުރޭ.",
    ],
    "arabic_tiki_jehi": [
        "ޙަޤީޤަތުގައި ޤައުމީ ޚިދުމަތަކީ ޝަރަފުވެރި ވާޖިބެކެވެ.",
        "ޞިއްޙީ ޚިދުމަތްތައް ޒަމާނީ ފެންވަރަށް ތަރައްޤީކުރުން.",
        "ޤާނޫނުއަސާސީގެ ޙުކުމްތަކަށް ޢަމަލުކުރުމަކީ ޟަރޫރީ ކަމެކެވެ.",
        "ޢިލްމީ ޙަޤީޤަތްތަކާއި ޠަބީޢީ ޤާނޫނުތައް ދިރާސާކުރުން.",
        "ޘަޤާފީ ޙަފްލާގައި ޛިކުރުކުރެވުނު ޚާއްޞަ ވާހަކަތައް.",
    ],
    "addu_southern_naa": [
        "އައްޑޫ ބަހުން ޱާ އަކުރު ބޭނުންކޮށްގެން ލިޔެފައިވާ ޖުމްލަތައް.",
        "ފުވައްމުލަކާއި އައްޑޫ ސިޓީގެ ޱޫނު އަޑު ޤަދީމީ ތާނައިގައި ލިޔެއެވެ.",
        "މަޱާ، ކަޱާ، ފަޱާ، ޱީ، ޱޫ، ޱޭ، ޱޯ — ޱ (U+07B1) އަކީ ޚާއްޞަ އަކުރެކެވެ.",
    ],
    "punctuation_and_numerals": [
        "ދިވެހިރާއްޖޭގައި 1,192 ރަށް އޮވޭ؛ އޭގެ ތެރެއިން 187 ރަށުގައި މީހުން ދިރިއުޅޭ، ތެދެއްތަ؟",
        "«އަކުރު» (2026): 10.95× → 1.49× — 90.9% ގެ ގެއްލުން ކުޑަކުރުން!",
        "މާލެ: 4.1755° N، 73.5093° E؛ އާބާދީ ~250,000 (2026).",
    ],
}


def make_misspelled_fili_slice(ntrex_dv_lines: list[str], drop_prob: float = 0.10, seed: int = 42) -> list[str]:
    """Deterministically drop 10% of Thaana fili marks to simulate real-world noisy typing."""
    rng = random.Random(seed)
    out: list[str] = []
    for s in ntrex_dv_lines[:200]:
        chars = []
        for ch in s:
            if is_thaana_fili(ch) and rng.random() < drop_prob:
                continue
            chars.append(ch)
        out.append("".join(chars))
    return out


def _eval_hf_bpe_native(tok: Any, texts: list[str]) -> dict[str, Any]:
    u2b = _gpt2_unicode_to_byte()
    tot_toks = 0
    tot_bytes = 0
    tot_cp = 0
    tot_bs = 0
    tot_syl = 0
    tot_ss = 0
    rt = 0
    for s in texts:
        ids = list(tok.encode(s, add_special_tokens=False).ids)
        tot_toks += len(ids)
        tot_bytes += len(s.encode("utf-8"))
        if tok.decode(ids, skip_special_tokens=False) == s:
            rt += 1
        segs = [bytes(u2b[ch] for ch in (tok.id_to_token(i) or "")) for i in ids]
        st = count_splits([len(b) for b in segs], extract_thaana_spans(s))
        tot_cp += st["thaana_codepoints"]
        tot_bs += st["utf8_byte_splits"]
        tot_syl += st["thaana_syllables"]
        tot_ss += st["syllable_splits_total"]
    return {
        "tokens": tot_toks,
        "bytes_per_token": round(tot_bytes / max(tot_toks, 1), 3),
        "utf8_split_pct": round(100.0 * tot_bs / max(tot_cp, 1), 2),
        "syllable_split_pct": round(100.0 * tot_ss / max(tot_syl, 1), 2),
        "roundtrip_pct": round(100.0 * rt / max(len(texts), 1), 2),
    }


def _eval_adapter(adapter: TokenizerAdapter, texts: list[str]) -> dict[str, Any]:
    tot_toks = 0
    tot_bytes = 0
    tot_cp = 0
    tot_bs = 0
    tot_syl = 0
    tot_ss = 0
    rt = 0
    for s in texts:
        ids = adapter.encode_ids(s)
        tot_toks += len(ids)
        tot_bytes += len(s.encode("utf-8"))
        dec = adapter.decode_ids(ids)
        if dec == s or dec.strip() == s.strip():
            rt += 1
        segs, aligned = adapter.token_bytes(ids, s)
        if aligned:
            st = count_splits([len(b) for b in segs], extract_thaana_spans(s))
            tot_cp += st["thaana_codepoints"]
            tot_bs += st["utf8_byte_splits"]
            tot_syl += st["thaana_syllables"]
            tot_ss += st["syllable_splits_total"]
    return {
        "tokens": tot_toks,
        "bytes_per_token": round(tot_bytes / max(tot_toks, 1), 3),
        "utf8_split_pct": round(100.0 * tot_bs / max(tot_cp, 1), 2) if tot_cp else None,
        "syllable_split_pct": round(100.0 * tot_ss / max(tot_syl, 1), 2) if tot_syl else None,
        "roundtrip_pct": round(100.0 * rt / max(len(texts), 1), 2),
    }


def run_robustness_suite(
    adapters: list[TokenizerAdapter],
    ntrex_dv_path: Path,
    native_patches: dict[str, Path],
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run all 5 Dhivehi orthographic stress tests across frontier models & native HF patches."""
    dv_lines = ntrex_dv_path.read_text(encoding="utf-8").splitlines()
    suites = dict(STRESS_CORPUS)
    suites["misspelled_10pct_dropped_fili"] = make_misspelled_fili_slice(dv_lines)

    results: dict[str, dict[str, Any]] = {}
    for suite_name, texts in suites.items():
        suite_res: dict[str, Any] = {}
        for ad in adapters:
            suite_res[ad.spec.key] = _eval_adapter(ad, texts)
        for pkey, ppath in native_patches.items():
            tok = Tokenizer.from_file(str(ppath)).compile()
            suite_res[pkey] = _eval_hf_bpe_native(tok, texts)
        results[suite_name] = suite_res

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results
