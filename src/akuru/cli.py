"""Command-line interface for running the akuru (v0.4.0) Dhivehi tokenizer benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from akuru.fix import O200kThaanaPatchedTokenizer, ThaanaSyllableBPE, run_ablation_and_budget_study
from akuru.hf_patch import (
    build_native_qwen3_thaana_tokenizer,
    run_regmi_data_mixture_sweep,
    run_superbpe_two_phase_study,
    verify_native_qwen3_patch,
)
from akuru.metrics import (
    CL100K_PRETOK_RE,
    O200K_PRETOK_RE,
    compute_pretoken_shatter_bounds,
    evaluate_multilingual_parity,
    evaluate_tokenizer_on_parallel,
    evaluate_wikipedia_ood,
    trace_sentence_anatomy,
)
from akuru.registry import TOKENIZER_SPECS, load_all_tokenizers
from akuru.thaana import extract_thaana_spans

PARITY_LANGS = ["eng", "div", "mal", "tam", "ben", "nep", "sin", "hin", "urd", "arb", "ind", "jpn", "zho"]
PARITY_MODELS = [
    "o200k", "cl100k", "llama4", "llama3", "qwen35", "qwen3",
    "deepseek_v3", "glm53", "gemma3", "mistral_nemo", "sarvam1",
]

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

    print(f"[1/8] Loading {len(TOKENIZER_SPECS)} production tokenizers...")
    adapters = load_all_tokenizers()

    print("[2/8] Computing Regmi et al. (2026) training-free shatter bounds across 13 NTREX-128 languages...")
    shatter_bounds = compute_pretoken_shatter_bounds(ntrex_dir, PARITY_LANGS)
    for row in shatter_bounds[:6]:
        print(
            f"  {row['lang']:4s} | GPT2 shatter={row['gpt2_shatter_ratio']:5.2f}x  "
            f"bound={row['gpt2_bound_tok_per_word']} tok/w  mark_share={row['combining_mark_share']*100:4.1f}%"
        )

    print("[3/8] Benchmarking 24 tokenizers on 1,997 NTREX-128 Dhivehi/English parallel sentences...")
    dv_spans_cache = [extract_thaana_spans(s) for s in dv_sentences]
    leaderboard = []
    for adapter in adapters:
        row = evaluate_tokenizer_on_parallel(adapter, dv_sentences, en_sentences, dv_spans_cache)
        leaderboard.append(row)
        print(
            f"  {row['name']:24s} tax={row['token_tax']:6.2f}x  fert={row['dv_fertility']:5.2f}  "
            f"utf8={row['utf8_byte_split_rate']*100:5.1f}%  syl={row['syllable_split_rate']*100:5.1f}%  "
            f"mk_init={row['mark_initial_token_rate']*100:4.1f}%  renyi={row['renyi_efficiency_25']:.3f}  "
            f"mode={row['failure_mode']}"
        )

    leaderboard.sort(key=lambda r: (r["unk_sentence_rate"] > 0.05, r["token_tax"]))

    print("[4/8] Computing 13-language parity matrix & Gini inequality across 11 frontier models...")
    parity_adapters = [a for a in adapters if a.spec.key in PARITY_MODELS]
    parity_matrix, parity_gini = evaluate_multilingual_parity(parity_adapters, ntrex_dir, PARITY_LANGS)

    print("[5/8] Running out-of-domain validation on 461 held-out Dhivehi Wikipedia articles...")
    wiki_ood = evaluate_wikipedia_ood(adapters, data_dir / "wiki_dv_eval.txt")

    print("[6/8] Running pre-tokenizer ablation & o200k + akuru vocabulary budget curve...")
    fix_results = run_ablation_and_budget_study(
        wiki_train_path=data_dir / "wiki_dv_train.txt",
        wiki_eval_path=data_dir / "wiki_dv_eval.txt",
        dv_sentences=dv_sentences,
        en_sentences=en_sentences,
        budgets=(512, 1024, 2048, 4096, 8192),
        save_patch_dir=results_dir / "patches",
    )

    print("[7/8] Building & verifying native Hugging Face Qwen3 Thaana-Only + Ranked Blocks tokenizer.json...")
    qwen3_patch_path = results_dir / "patches" / "akuru_qwen3_thaana_4096.json"
    qwen3_build = build_native_qwen3_thaana_tokenizer(
        wiki_train_path=data_dir / "wiki_dv_train.txt",
        out_path=qwen3_patch_path,
        added_budget=4096,
    )
    qwen3_verify = verify_native_qwen3_patch(
        patch_path=qwen3_patch_path,
        ntrex_dir=ntrex_dir,
        wiki_eval_path=data_dir / "wiki_dv_eval.txt",
        all_langs=PARITY_LANGS,
    )
    print(
        f"  Native HF Qwen3+akuru: tax={qwen3_verify['token_tax']:.2f}x  "
        f"utf8={qwen3_verify['utf8_byte_split_rate']*100:.2f}%  "
        f"syl={qwen3_verify['syllable_split_rate']*100:.2f}%  "
        f"mk_init={qwen3_verify['mark_initial_token_rate']*100:.2f}%  "
        f"renyi={qwen3_verify['renyi_efficiency_25']:.3f}  "
        f"12-lang invariance mismatches={qwen3_verify['non_thaana_invariance']['total_mismatches']}/"
        f"{qwen3_verify['non_thaana_invariance']['sentences_checked']}"
    )

    print("[8/8] Running SuperBPE two-phase study & Regmi et al. (2026) data-mixture ceiling sweep...")
    superbpe_res = run_superbpe_two_phase_study(
        wiki_train_path=data_dir / "wiki_dv_train.txt",
        dv_sentences=dv_sentences,
        en_sentences=en_sentences,
        total_budget=4096,
        superword_merges=512,
    )
    print(
        f"  SuperBPE (+3584 within-word + 512 superwords): tax={superbpe_res['token_tax']:.2f}x  "
        f"renyi={superbpe_res['renyi_efficiency_25']:.3f}  "
        f"utf8={superbpe_res['utf8_byte_split_rate']*100:.2f}%  "
        f"syl={superbpe_res['syllable_split_rate']*100:.2f}%"
    )
    mixture_sweep = run_regmi_data_mixture_sweep(
        wiki_train_path=data_dir / "wiki_dv_train.txt",
        ntrex_dir=ntrex_dir,
        shares=(0.05, 0.25, 0.50, 0.75, 0.95),
        num_merges=4096,
    )
    for pt in mixture_sweep:
        print(
            f"  Mix {int(pt['dhivehi_share']*100):2d}% DV: "
            f"letters-only={pt['letters_only_fertility']:.2f} (floor {pt['letters_only_floor']:.2f})  "
            f"mark-aware={pt['mark_aware_fertility']:.2f} (floor {pt['mark_aware_floor']:.2f})"
        )

    # Live sentence traces including Qwen 3.5 & native HF Qwen3+akuru
    trace_keys = ["o200k", "cl100k", "llama4", "qwen35", "qwen3", "gemma3", "sarvam1", "xlmr"]
    trace_adapters = [a for a in adapters if a.spec.key in trace_keys]
    patch_4096 = O200kThaanaPatchedTokenizer(
        ThaanaSyllableBPE.load(results_dir / "patches" / "akuru_thaana_bpe_4096.json")
    )

    traces = {}
    for slug, dv_text, en_text in SAMPLE_SENTENCES:
        tr = trace_sentence_anatomy(trace_adapters, dv_text)
        tr["english"] = en_text
        p_ids = patch_4096.encode_ids(dv_text)
        p_segs = patch_4096.token_bytes(p_ids)
        tr["traces"]["akuru_o200k_4096"] = {
            "name": "o200k + akuru (+4,096)",
            "n_tokens": len(p_ids),
            "aligned": True,
            "splits": {"utf8_byte_splits": 0, "syllable_splits_total": 0},
            "tokens": [
                {
                    "id": tid,
                    "piece": raw.decode("utf-8"),
                    "hex": raw.hex(" "),
                    "n_bytes": len(raw),
                    "valid_utf8": True,
                    "is_unk": False,
                    "mark_initial": False,
                    "decoded": raw.decode("utf-8"),
                }
                for tid, raw in zip(p_ids, p_segs)
            ],
        }
        traces[slug] = tr

    corpus_summary = {
        "ntrex128_sentences": len(dv_sentences),
        "ntrex128_languages": len(PARITY_LANGS),
        "dv_total_chars": sum(len(s) for s in dv_sentences),
        "dv_total_bytes": sum(len(s.encode("utf-8")) for s in dv_sentences),
        "dv_total_words": sum(len(s.split()) for s in dv_sentences),
        "dv_total_thaana_codepoints": sum(len(sp.codepoint_byte_spans) for sp in dv_spans_cache),
        "dv_total_syllables": sum(len(sp.syllable_byte_spans) for sp in dv_spans_cache),
        "dv_bare_consonants": sum(sp.bare_consonant_count for sp in dv_spans_cache),
        "en_total_chars": sum(len(s) for s in en_sentences),
        "en_total_words": sum(len(s.split()) for s in en_sentences),
    }

    full_output = {
        "version": "0.2.0",
        "elapsed_seconds": round(time.time() - t0, 2),
        "corpus_summary": corpus_summary,
        "pretoken_shatter_bounds": shatter_bounds,
        "leaderboard": leaderboard,
        "multilingual_parity": {
            "languages": PARITY_LANGS,
            "matrix": parity_matrix,
            "gini_coefficient": parity_gini,
        },
        "wikipedia_ood": wiki_ood,
        "fix_study": fix_results,
        "native_qwen3_hf_patch": {
            "build": qwen3_build,
            "verification": qwen3_verify,
        },
        "superbpe_study": superbpe_res,
        "regmi_mixture_sweep": mixture_sweep,
        "sentence_traces": traces,
    }

    (results_dir / "benchmark.json").write_text(
        json.dumps(full_output, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    csv_fields = [
        "key", "name", "org", "vocab_size", "token_tax", "dv_fertility", "pretoken_floor",
        "renyi_efficiency_25", "utf8_byte_split_rate", "syllable_split_rate",
        "mark_initial_token_rate", "invalid_utf8_token_rate", "roundtrip_exact_rate",
        "unk_sentence_rate", "dv_chars_per_token", "dv_equiv_en_words_per_128k_ctx", "failure_mode",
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
    adapters = load_all_tokenizers(["o200k", "qwen35", "qwen3", "llama4", "gemma3", "xlmr"])
    tr = trace_sentence_anatomy(adapters, text)
    for _, info in tr["traces"].items():
        toks = [t["decoded"] if t["valid_utf8"] else f"[{t['hex']}]" for t in info["tokens"]]
        print(f"{info['name']:24s} ({info['n_tokens']:2d} toks): {' | '.join(toks)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="akuru", description="Dhivehi (Thaana) LLM Tokenizer Benchmark")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run the full tokenizer benchmark and write results/")
    p_run.add_argument("--data-dir", type=Path, default=Path("data"))
    p_run.add_argument("--results-dir", type=Path, default=Path("results"))

    p_ins = sub.add_parser("inspect", help="Inspect how tokenizers split a Dhivehi phrase")
    p_ins.add_argument("text", type=str)

    p_patch = sub.add_parser("patch", help="Build a native Hugging Face tokenizer.json with Thaana Ranked Blocks")
    p_patch.add_argument("--base", choices=["qwen3", "llama3"], default="qwen3")
    p_patch.add_argument("--train-file", type=Path, default=Path("data/wiki_dv_train.txt"))
    p_patch.add_argument("--out", type=Path, default=None)
    p_patch.add_argument("--budget", type=int, default=4096)

    p_cen = sub.add_parser("census", help="Audit deployed Dhivehi models & top text-gen models on Hugging Face Hub")
    p_cen.add_argument("--out", type=Path, default=Path("results/hf_census.json"))

    p_lm = sub.add_parser("eval-lm", help="Run 3-arm x 3-seed from-scratch causal LM Bits-Per-Byte validation")
    p_lm.add_argument("--data-dir", type=Path, default=Path("data"))
    p_lm.add_argument("--out", type=Path, default=Path("results/lm_bpb.json"))
    p_lm.add_argument("--steps", type=int, default=350)

    p_a128 = sub.add_parser("atlas128", help="Build full 128-language NTREX-128 pre-tokenization shatter atlas")
    p_a128.add_argument("--cache-dir", type=Path, default=Path("/tmp/ntrex128_all"))
    p_a128.add_argument("--json-out", type=Path, default=Path("results/ntrex_shatter_atlas_128.json"))
    p_a128.add_argument("--csv-out", type=Path, default=Path("results/ntrex_shatter_atlas_128.csv"))
    p_a128.add_argument("--force-download", action="store_true")

    p_mb = sub.add_parser("morph-bench", help="Run Dhivehi morphological alignment, orthographic & RAG budget benchmarks")
    p_mb.add_argument("--ntrex-dv", type=Path, default=Path("data/ntrex128/div.txt"))
    p_mb.add_argument("--wiki-eval", type=Path, default=Path("data/wiki_dv_eval.txt"))
    p_mb.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    p_mb.add_argument("--out", type=Path, default=Path("results/morph_bench.json"))

    p_ei = sub.add_parser("embed-init", help="Run pretrained Qwen3-0.6B-Base embedding surgery & logit-preservation benchmark")
    p_ei.add_argument("--model-repo", type=str, default="Qwen/Qwen3-0.6B-Base")
    p_ei.add_argument("--patch", type=Path, default=Path("results/patches/akuru_qwen3_thaana_4096.json"))
    p_ei.add_argument("--out", type=Path, default=Path("results/embed_init.json"))
    p_ei.add_argument("--warmup-steps", type=int, default=20)
    p_ei.add_argument("--seed", type=int, default=42)

    p_sb = sub.add_parser("build-sandbox", help="Build zero-backend live client-side Dhivehi tokenizer sandbox (docs/sandbox.html)")
    p_sb.add_argument("--patch", type=Path, default=Path("results/patches/akuru_thaana_bpe_4096.json"))
    p_sb.add_argument("--out", type=Path, default=Path("docs/sandbox.html"))

    args = parser.parse_args(argv)
    if args.cmd == "run":
        run_full_benchmark(args.data_dir, args.results_dir)
    elif args.cmd == "inspect":
        inspect_text(args.text)
    elif args.cmd == "patch":
        from akuru.hf_patch import build_native_llama3_thaana_tokenizer, build_native_qwen3_thaana_tokenizer

        out_p = args.out or Path(f"results/patches/akuru_{args.base}_thaana_{args.budget}.json")
        fn = build_native_qwen3_thaana_tokenizer if args.base == "qwen3" else build_native_llama3_thaana_tokenizer
        info = fn(args.train_file, out_p, added_budget=args.budget)
        print(json.dumps(info, indent=2))
    elif args.cmd == "census":
        from akuru.census import run_hf_census

        res = run_hf_census(args.out)
        print(json.dumps({
            "deployed_dhivehi": res["deployed_dhivehi_models"]["status_breakdown"],
            "top_textgen_letters_only_pct": res["top_textgen_models"]["letters_only_repo_pct"],
        }, indent=2))
    elif args.cmd == "eval-lm":
        from akuru.lm_eval import run_model_level_bpb_experiment

        res = run_model_level_bpb_experiment(
            wiki_train_path=args.data_dir / "wiki_dv_train.txt",
            wiki_eval_path=args.data_dir / "wiki_dv_eval.txt",
            ntrex_dv_path=args.data_dir / "ntrex128/div.txt",
            out_path=args.out,
            total_steps=args.steps,
        )
        print(json.dumps(res["comparisons"], indent=2))
    elif args.cmd == "atlas128":
        from akuru.atlas128 import build_atlas

        atlas = build_atlas(
            cache_dir=args.cache_dir,
            json_out=args.json_out,
            csv_out=args.csv_out,
            force_download=args.force_download,
        )
        print(json.dumps(atlas["dhivehi_summary"], indent=2))
    elif args.cmd == "morph-bench":
        from akuru.morph_bench import run_morph_benchmark

        res = run_morph_benchmark(
            ntrex_dv_path=args.ntrex_dv,
            wiki_eval_path=args.wiki_eval,
            manifest_path=args.manifest,
            out_path=args.out,
        )
        print(json.dumps({
            "out": str(args.out),
            "models": len(res["models"]),
            "paired_rag": res["benchmark_c_rag_context_window_audit"]["paired_comparisons"],
        }, indent=2))
    elif args.cmd == "embed-init":
        from akuru.embed_init import run_embedding_init_benchmark

        res = run_embedding_init_benchmark(
            model_repo=args.model_repo,
            patch_path=args.patch,
            out_path=args.out,
            warmup_steps=args.warmup_steps,
            seed=args.seed,
        )
        print(json.dumps(res["summary"], indent=2))
    elif args.cmd == "build-sandbox":
        import importlib.util

        repo_root = Path(__file__).resolve().parents[2]
        script_path = repo_root / "scripts" / "build_live_sandbox.py"
        if not script_path.exists():
            script_path = Path("scripts/build_live_sandbox.py")
        spec = importlib.util.spec_from_file_location("akuru_build_live_sandbox", script_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load sandbox builder script from {script_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        meta = mod.build_sandbox(patch_path=args.patch, output_path=args.out)
        print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
