"""Live Hugging Face Hub census for Dhivehi/Thaana models & top text-generation models.

Extends Regmi et al. (§7, arXiv:2608.26449) specifically to:
1. All ungated Dhivehi/Thaana NLP models deployed on Hugging Face Hub
2. Top 100 most-downloaded text-generation models on Hugging Face Hub

Uses lightweight HTTP Range requests (first 512 KB of tokenizer.json) plus small
probes on real Dhivehi tokenizers to measure deployed ecosystem exposure to:
- Letters-only pre-tokenizers (missing \\p{M})
- Zero Thaana vocabulary / raw byte fallback
- Silent <unk> erasure
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

from akuru.thaana import is_thaana

PROBE_SENTENCE = "ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ."
PROBE_BYTES = len(PROBE_SENTENCE.encode("utf-8"))  # 67 bytes


def _classify_pretok_from_prefix(prefix_text: str) -> str:
    """Classify pre-tokenizer word class from the first 512 KB of tokenizer.json."""
    if '"pre_tokenizer"' not in prefix_text:
        return "unknown"
    # Slice up to model vocab to avoid false matches in vocab strings
    cut = prefix_text.find('"model"')
    head = prefix_text[:cut] if cut > 0 else prefix_text[:65536]
    if "Metaspace" in head and "Regex" not in head and "ByteLevel" not in head:
        return "sentencepiece_metaspace"
    if r"\\p{M}" in head or r"\p{M}" in head or "07A6" in head:
        return "mark_aware_regex"
    if r"\\p{L}" in head or r"\p{L}" in head:
        return "letters_only_regex"
    if "ByteLevel" in head:
        # HuggingFace ByteLevel defaults use_regex=True (GPT-2 letters-only pattern!)
        if '"use_regex":false' in head.replace(" ", ""):
            return "bytelevel_no_regex"
        return "letters_only_bytelevel_default"
    return "other"


def _range_fetch_tokenizer_prefix(repo_id: str, max_bytes: int = 524288) -> str | None:
    url = f"https://huggingface.co/{repo_id}/resolve/main/tokenizer.json"
    req = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes=0-{max_bytes - 1}",
            "User-Agent": "akuru-census/0.3",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            return r.read().decode("utf-8", errors="ignore")
    except Exception:
        return None


def audit_top_textgen_ecosystem(limit: int = 100) -> dict[str, Any]:
    """Audit the top-N most-downloaded ungated text-generation models on Hugging Face Hub."""
    api = HfApi()
    models = list(api.list_models(pipeline_tag="text-generation", sort="downloads", limit=limit + 40))
    checked: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    downloads_by_class: dict[str, int] = {}

    for m in models:
        if len(checked) >= limit:
            break
        if m.gated:
            continue
        prefix = _range_fetch_tokenizer_prefix(m.id)
        if prefix is None:
            continue
        cls = _classify_pretok_from_prefix(prefix)
        dl = int(getattr(m, "downloads", 0) or 0)
        checked.append({"repo": m.id, "downloads_30d": dl, "pretokenizer_class": cls})
        counts[cls] = counts.get(cls, 0) + 1
        downloads_by_class[cls] = downloads_by_class.get(cls, 0) + dl

    total = len(checked)
    total_dl = sum(downloads_by_class.values()) or 1
    letters_only_repos = counts.get("letters_only_regex", 0) + counts.get("letters_only_bytelevel_default", 0)
    letters_only_dl = downloads_by_class.get("letters_only_regex", 0) + downloads_by_class.get("letters_only_bytelevel_default", 0)

    return {
        "models_classified": total,
        "counts_by_class": counts,
        "letters_only_repo_pct": round(100.0 * letters_only_repos / max(total, 1), 1),
        "letters_only_download_pct": round(100.0 * letters_only_dl / total_dl, 1),
        "mark_aware_repo_pct": round(100.0 * counts.get("mark_aware_regex", 0) / max(total, 1), 1),
        "sample_models": checked[:25],
    }


def audit_deployed_dhivehi_models(max_models: int = 60) -> dict[str, Any]:
    """Audit actual deployed Dhivehi/Thaana text models on Hugging Face Hub."""
    api = HfApi()
    cands = (
        list(api.list_models(filter="dv", sort="downloads", limit=80))
        + list(api.list_models(search="dhivehi", sort="downloads", limit=80))
        + list(api.list_models(search="thaana", sort="downloads", limit=30))
    )
    seen: set[str] = set()
    unique = []
    for m in cands:
        if m.gated or m.id in seen:
            continue
        # Skip GGUF / audio / ASR / TTS / OCR repos without text tokenizers
        lid = m.id.lower()
        tag = (getattr(m, "pipeline_tag", None) or "").lower()
        if any(skip in lid for skip in ("gguf", "wav2vec", "whisper", "tts", "mms-", "ct2", "ocr")):
            continue
        if tag in ("automatic-speech-recognition", "text-to-speech", "audio-classification", "image-to-text"):
            continue
        seen.add(m.id)
        unique.append(m)

    audited: list[dict[str, Any]] = []
    for m in unique[:max_models]:
        prefix = _range_fetch_tokenizer_prefix(m.id, max_bytes=131072)
        if prefix is None:
            continue
        pretok_cls = _classify_pretok_from_prefix(prefix)
        # Also run a real encode/decode probe on PROBE_SENTENCE if tokenizer.json downloads cleanly
        try:
            p = hf_hub_download(repo_id=m.id, filename="tokenizer.json")
            tok = Tokenizer.from_file(p).compile()
            ids = list(tok.encode(PROBE_SENTENCE, add_special_tokens=False).ids)
            dec = tok.decode(ids, skip_special_tokens=False)
            rt_ok = (dec.strip() == PROBE_SENTENCE)
            unk_id = None
            for cand_u in ("<unk>", "[UNK]", "<UNK>"):
                tid = tok.token_to_id(cand_u)
                if tid is not None:
                    unk_id = tid
                    break
            unks = sum(1 for i in ids if unk_id is not None and i == unk_id)
            vocab = tok.get_vocab()
            thaana_vocab = sum(1 for piece in vocab if any(is_thaana(ch) for ch in piece.replace("\u2581", " ")))
            status = "unk_erasure" if unks > 0 or not rt_ok else (
                "byte_fallback" if len(ids) >= PROBE_BYTES - 5 else (
                    "efficient_thaana" if len(ids) <= 18 else "fragmented_thaana"
                )
            )
            audited.append({
                "repo": m.id,
                "pipeline_tag": getattr(m, "pipeline_tag", None),
                "downloads_30d": int(getattr(m, "downloads", 0) or 0),
                "vocab_size": tok.get_vocab_size(),
                "pretokenizer_class": pretok_cls,
                "probe_tokens": len(ids),
                "probe_unks": unks,
                "roundtrip_ok": rt_ok,
                "thaana_vocab_direct": thaana_vocab,
                "status": status,
            })
        except Exception:
            continue

    status_counts: dict[str, int] = {}
    pretok_counts: dict[str, int] = {}
    for row in audited:
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
        pretok_counts[row["pretokenizer_class"]] = pretok_counts.get(row["pretokenizer_class"], 0) + 1

    return {
        "candidate_text_repos_scanned": len(unique[:max_models]),
        "models_with_tokenizer_json": len(audited),
        "status_breakdown": status_counts,
        "pretokenizer_breakdown": pretok_counts,
        "models": audited,
    }


def run_hf_census(out_path: Path | None = None) -> dict[str, Any]:
    """Run both the deployed Dhivehi model audit and top-100 text-generation census."""
    res = {
        "probe_sentence": PROBE_SENTENCE,
        "probe_utf8_bytes": PROBE_BYTES,
        "deployed_dhivehi_models": audit_deployed_dhivehi_models(max_models=50),
        "top_textgen_models": audit_top_textgen_ecosystem(limit=100),
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res
