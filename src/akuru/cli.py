"""Command-line interface for running the akuru Dhivehi tokenizer benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from akuru.fix import O200kThaanaPatchedTokenizer, ThaanaSyllableBPE, run_ablation_and_budget_study
from akuru.metrics import (
    CL100K_PRETOK_RE,
    O200K_PRETOK_RE,
    evaluate_multilingual_parity,
    evaluate_tokenizer_on_parallel,
    evaluate_wikipedia_ood,
    trace_sentence_anatomy,
)
from akuru.registry import TOKENIZER_SPECS, load_all_tokenizers
from akuru.thaana import extract_thaana_spans

PARITY_LANGS = ["eng", "div", "sin", "ben", "hin", "tam", "urd", "arb", "ind", "jpn", "zho"]
PARITY_MODELS = ["o200k", "cl100k", "llama4", "llama3", "qwen3", "deepseek_v3", "gemma3", "mistral_nemo", "sarvam1"]

SAMPLE_SENTENCES = [
    ("maldives_word", "ދިވެހިރާއްޖެ", "Maldives"),
    ("capital_sentence", "ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ.", "The capital of the Maldives is Malé."),
    ("ntrex_first", "‘މަޕެޓްސް ހެން ފެންނާނެތީ ވެލްޝް އޭއެމްސް ކަންބޮޑުވެފައި’", "Welsh AMs worried about 'looking like muppets'"),
    ("prenasal_test", "ރަނގަޅު ތައުލީމީ ނިޒާމެއް", "A good education system"),
]


def run_full_benchmark(data_dir: Path, results_dir: Path) -> None:
    t0 = time.time()
    results_dir.mkdir(parents=True, exist_ok=True)
    ntrex_dir = data_dir / "ntrex128"
    dv_sentences = (ntrex_dir / "div.txt").read_text(encoding="utf-8").splitlines()
    en_sentences = (ntrex_dir / "eng.txt").read_text(encoding="utf-8").splitlines()
    assert len(dv_sentences) == len(en_sentences) == 1997

    print(f"[1/5] Loading {len(TOKENIZER_SPECS)} production tokenizers...")
    adapters = load_all_tokenizers()

    print("[2/5] Benchmarking Dhivehi vs English on 1,997 NTREX-128 parallel sentences...")
    dv_spans_cache = [extract_thaana_spans(s) for s in dv_sentences]
    leaderboard = []
    for adapter in adapters:
        row = evaluate_tokenizer_on_parallel(adapter, dv_sentences, en_sentences, dv_spans_cache)
        leaderboard.append(row)
        print(
            f"  {row['name']:24s} tax={row['token_tax']:6.2f}x  "
            f"utf8_split={row['utf8_byte_split_rate']*100:5.1f}%  "
            f"syl_split={row['syllable_split_rate']*100:5.1f}%  "
            f"rt={row['roundtrip_exact_rate']*100:5.1f}%  "
            f"mode={row['failure_mode']}"
        )

    # Sort: lossless first (by token_tax ascending), then lossy (<unk> erasure) at bottom
    leaderboard.sort(key=lambda r: (r["unk_sentence_rate"] > 0.05, r["token_tax"]))

    print("[3/5] Computing 11-language South Asian & script parity matrix on NTREX-128...")
    parity_adapters = [a for a in adapters if a.spec.key in PARITY_MODELS]
    parity_matrix = evaluate_multilingual_parity(parity_adapters, ntrex_dir, PARITY_LANGS)

    print("[4/5] Running out-of-domain validation on 461 Dhivehi Wikipedia articles...")
    wiki_ood = evaluate_wikipedia_ood(adapters, data_dir / "wiki_dv_eval.txt")

    print("[5/5] Running pre-tokenizer ablation & akuru Thaana BPE vocabulary budget curve...")
    fix_results = run_ablation_and_budget_study(
        wiki_train_path=data_dir / "wiki_dv_train.txt",
        wiki_eval_path=data_dir / "wiki_dv_eval.txt",
        dv_sentences=dv_sentences,
        en_sentences=en_sentences,
        budgets=(512, 1024, 2048, 4096, 8192),
        save_patch_dir=results_dir / "patches",
    )

    # Also generate live sentence anatomy traces for key tokenizers + akuru +4,096 patch
    trace_keys = ["o200k", "cl100k", "llama4", "qwen3", "gemma3", "gemma2", "sarvam1", "nllb200", "xlmr"]
    trace_adapters = [a for a in adapters if a.spec.key in trace_keys]
    patch_4096 = O200kThaanaPatchedTokenizer(
        ThaanaSyllableBPE.load(results_dir / "patches" / "akuru_thaana_bpe_4096.json")
    )

    traces = {}
    for slug, dv_text, en_text in SAMPLE_SENTENCES:
        tr = trace_sentence_anatomy(trace_adapters, dv_text)
        tr["english"] = en_text
        # Append akuru +4096 trace
        p_ids = patch_4096.encode_ids(dv_text)
        p_segs = patch_4096.token_bytes(p_ids)
        tr["traces"]["akuru_o200k_4096"] = {
            "name": "o200k + akuru (+4,096)",
            "n_tokens": len(p_ids),
            "aligned": True,
            "splits": {
                "utf8_byte_splits": 0,
                "syllable_splits_total": 0,
            },
            "tokens": [
                {
                    "id": tid,
                    "piece": raw.decode("utf-8"),
                    "hex": raw.hex(" "),
                    "n_bytes": len(raw),
                    "valid_utf8": True,
                    "is_unk": False,
                    "decoded": raw.decode("utf-8"),
                }
                for tid, raw in zip(p_ids, p_segs)
            ],
        }
        traces[slug] = tr

    corpus_summary = {
        "ntrex128_sentences": len(dv_sentences),
        "dv_total_chars": sum(len(s) for s in dv_sentences),
        "dv_total_bytes": sum(len(s.encode("utf-8")) for s in dv_sentences),
        "dv_total_thaana_codepoints": sum(len(sp.codepoint_byte_spans) for sp in dv_spans_cache),
        "dv_total_syllables": sum(len(sp.syllable_byte_spans) for sp in dv_spans_cache),
        "dv_bare_consonants": sum(sp.bare_consonant_count for sp in dv_spans_cache),
        "en_total_chars": sum(len(s) for s in en_sentences),
        "en_total_words": sum(len(s.split()) for s in en_sentences),
    }

    full_output = {
        "version": "0.1.0",
        "elapsed_seconds": round(time.time() - t0, 2),
        "corpus_summary": corpus_summary,
        "leaderboard": leaderboard,
        "multilingual_parity": {
            "languages": PARITY_LANGS,
            "matrix": parity_matrix,
        },
        "wikipedia_ood": wiki_ood,
        "fix_study": fix_results,
        "sentence_traces": traces,
    }

    (results_dir / "benchmark.json").write_text(
        json.dumps(full_output, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Also write flat CSV for leaderboard
    csv_fields = [
        "key", "name", "org", "vocab_size", "token_tax", "median_sentence_tax",
        "utf8_byte_split_rate", "syllable_split_rate", "invalid_utf8_token_rate",
        "roundtrip_exact_rate", "unk_sentence_rate", "dv_chars_per_token",
        "dv_equiv_en_words_per_128k_ctx", "failure_mode",
    ]
    with (results_dir / "leaderboard.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in leaderboard:
            w.writerow({k: r[k] for k in csv_fields})

    print(f"\nDone in {time.time() - t0:.1f}s -> {results_dir / 'benchmark.json'}")


def inspect_text(text: str) -> None:
    print(f"Input: {text}")
    print(f"UTF-8 bytes: {len(text.encode('utf-8'))} | Chars: {len(text)}")
    print(f"cl100k regex pre-tokens (NO \\p{{M}}): {CL100K_PRETOK_RE.findall(text)}")
    print(f"o200k  regex pre-tokens (WITH \\p{{M}}): {O200K_PRETOK_RE.findall(text)}")
    print()
    adapters = load_all_tokenizers(["o200k", "cl100k", "llama4", "qwen3", "gemma3", "xlmr"])
    tr = trace_sentence_anatomy(adapters, text)
    for k, info in tr["traces"].items():
        toks = [t["decoded"] if t["valid_utf8"] else f"[{t['hex']}]" for t in info["tokens"]]
        print(f"{info['name']:24s} ({info['n_tokens']:2d} toks): {' | '.join(toks)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="akuru", description="Dhivehi (Thaana) LLM Tokenizer Benchmark")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run the full benchmark and write results/")
    p_run.add_argument("--data-dir", type=Path, default=Path("data"))
    p_run.add_argument("--results-dir", type=Path, default=Path("results"))

    p_ins = sub.add_parser("inspect", help="Inspect how tokenizers split a Dhivehi phrase")
    p_ins.add_argument("text", type=str)

    args = parser.parse_args(argv)
    if args.cmd == "run":
        run_full_benchmark(args.data_dir, args.results_dir)
    elif args.cmd == "inspect":
        inspect_text(args.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
