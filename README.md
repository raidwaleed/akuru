# akuru · އަކުރު

**Measuring and fixing how large-language-model tokenizers treat Dhivehi (ދިވެހި / Thaana script).**

**Live interactive explorer:** https://raidwaleed.github.io/akuru/ · **Live Dhivehi tokenizer sandbox (zero-backend):** https://raidwaleed.github.io/akuru/sandbox.html  
**Preprint manuscript:** [`paper/akuru_preprint.md`](paper/akuru_preprint.md) · **Citation:** [`CITATION.cff`](CITATION.cff)

Dhivehi is the national language of the Maldives, written right-to-left in **Thaana** (`U+0780–U+07BF`), an abugida with **no inherent vowel**: nearly every consonant (*akuru*, Unicode category `Lo`) carries a mandatory vowel or *sukun* combining mark (*fili*, Unicode category `Mn`). Every Thaana codepoint encodes to 2 UTF-8 bytes (`0xDE 0x80..0xBF`), so every syllable occupies 4 UTF-8 bytes.

`akuru` (**v0.4.0**) benchmarks **24 production LLM tokenizers** (including 2026 releases `Qwen 3.5`, `OpenAI gpt-oss`, `GLM-5.3`, and `LFM2.5`) across **1,997 human-translated parallel sentences** from Microsoft Research's [NTREX-128](https://github.com/MicrosoftTranslator/NTREX) — mapping the **full 128-language pre-tokenization shatter atlas** plus **461 held-out Dhivehi Wikipedia articles** (952,846 chars) — audits **deployed Dhivehi models on Hugging Face Hub**, ships **zero-wrapper native Hugging Face `tokenizer.json` repairs for `Qwen3` and `Llama 3.1`** plus a **zero-backend browser sandbox**, and validates gains across **from-scratch 3-seed causal Transformers**, **real pretrained `Qwen/Qwen3-0.6B-Base` embedding surgery**, and **Dhivehi morphology, orthographic corruption & Wikipedia RAG chunking**.

*(Meta's 204-language FLORES-200 benchmark omits Dhivehi entirely, which is why recent multi-script audits missed Thaana and why NTREX-128 is used here.)*

---

## Headline findings

1. **Full 128-language NTREX-128 Shatter Atlas: Dhivehi is #1 / 118 whitespace-delimited and #2 / 128 globally** *(extending Regmi et al., [arXiv:2608.26449](https://arxiv.org/abs/2608.26449), Aug 2026; `results/ntrex_shatter_atlas_128.json`)*.
   Across all **128 distinct NTREX-128 languages** (118 whitespace-delimited + 10 non-whitespace, 128/128 script-vs-empirical agreement), under GPT-2 / HuggingFace `ByteLevel`'s letters-only regex (`\p{L}+`, missing `\p{M}`), **Dhivehi (`div`, Thaana)** ranks **#1 / 118** whitespace-delimited (**6.891×** shatter, **7.847** tok/word floor), **#2 / 128** globally behind only no-space Khmer (`khm`, `11.000×`), **#1 / 128** on `cl100k` floor vs English (**3.417×**), and **#1 / 128** on `Mn` combining-mark share (**49.70%**). In a controlled 10-sentence Semitic vocalization probe (`10/10` exact `strip_Mn` identity), everyday unedited Dhivehi (**7.281×**, 49.6% `Mn`) still exceeds fully vocalized Arabic (`arb_tashkeel`, **6.648×**, 44.7% `Mn`) and pointed Hebrew (`heb_niqqud`, **5.981×**, 44.2% `Mn`).
2. **A 10.95× Token Tax on GPT-4o / o3 (`o200k_base`) and `OpenAI gpt-oss` — worsening cross-lingual Gini inequality.**
   When OpenAI doubled its vocabulary from `cl100k_base` (100k) to `o200k_base` (200k), it cut Malayalam (`9.45× → 2.03×`), Sinhala (`8.91× → 2.72×`), Tamil (`7.97× → 2.09×`), Bengali (`5.65× → 1.67×`), and Hindi (`4.91× → 1.62×`) — while leaving Dhivehi with **0 Thaana tokens** at **`10.95×`** (`[10.85, 11.05]`), actually *increasing* 13-language Gini inequality from **`0.3441 → 0.3587`** and leaving only **9.1%** of a 128k context window (`9,475` vs `103,750` English-equivalent words). **15 of 22 lossless production tokenizers** (including 2026 releases `OpenAI gpt-oss`, `GLM-5.3`, `LFM2.5`, and Indic `Sarvam-1`) have **0 valid Thaana tokens** and **100.0% UTF-8 byte splits**.
3. **The `Qwen 3 → Qwen 3.5` natural experiment (2025 → 2026) & Llama 4's `0xDE` backwards-slice trap.**
   `Qwen 3` (`\p{M}` missing) spends **9.99×** (`15.65` tok/word, `85.4%` UTF-8 splits, `100.0%` syllable splits, Rényi `0.287`). `Qwen 3.5` (2026, mark-aware regex) more than halves the tax to **4.78×** (`7.45` tok/word, `5.4%` UTF-8 splits, Rényi `0.681`), yet still splits **76.6%** of syllables and emits **39.1%** mark-initial tokens (alongside `44.1%` for `Gemma 3` and `39.2%` for `mT5`). `Llama 4` (`4.96×`) fixes `\p{M}`, but raw byte-level BPE greedily merges `[fili_bytes + 0xDE]` across character boundaries, emitting **73.4% invalid partial UTF-8 tokens**, splitting **98.0%** of syllables, and exhibiting **91.4% backwards-slice inversion** on interior vowel edits. Meanwhile `XLM-RoBERTa` (`1.20×`) and `NLLB-200` (`1.77×`) erase Dhivehi into `<unk>` (`0.0%` round-trip).
4. **Native Hugging Face `Qwen3` & `Llama 3.1` repairs with 0/23,964 cross-lingual regressions & real `Qwen/Qwen3-0.6B-Base` embedding surgery.**
   Combining Chaudhary's ([arXiv:2610.33016](https://arxiv.org/abs/2610.33016), Oct 2026) script-specific regex repair (`[\u07A6-\u07B0]` only) with Shahi / Ancoda's ([arXiv:2612.03368](https://arxiv.org/abs/2612.03368), Dec 2026) Ranked Protected Blocks (Block 0: missing codepoints; Block 1: **all 429 canonical `consonant + fili` syllables** — 100.00% coverage; Block 2: learned syllable merges) cuts `Qwen 3` from **`9.99× → 1.49×`** and `Llama 3.1` from **`10.87× → 1.50×`** with **0.00% UTF-8/syllable splits** and **0 / 23,964 token-ID diffs** across 12 non-Dhivehi languages. Performing real embedding surgery on pretrained **`Qwen/Qwen3-0.6B-Base`** (`results/embed_init.json`, fixing both Chaudhary §V's `tokenizer_class` trap and Qwen3's 26 `added_tokens` ID collisions) with **`mean_subword`** initialization achieves **exact `0.0`** English original-vocab logit diff, **100.0%** English top-1 agreement, and cuts held-out Dhivehi BPB from **`2.1448 → 1.7338 (−19.2%) → 1.6746 (−21.9%)`** on NTREX-128 and **`2.0702 → 1.5935 (−23.0%) → 1.5409 (−25.6%)`** on clean held-out Wikipedia (`0/20` train overlap) with just 2,560 warm-up tokens.
5. **Dhivehi morphological alignment, syllable-clean word rate & −86.9% Wikipedia RAG chunking** (`results/morph_bench.json`).
   Across **9 canonical Dhivehi suffixes (`N = 26,944`)**, `akuru` patches achieve **99.91%** clean preservation (vs **0.00%–70.60%** across all 9 frontier tokenizers) and **100.00%** syllable-clean words (`N = 128,183`, vs **0.00%–3.92%**), while cutting lossless 512-token RAG chunks across 461 Dhivehi Wikipedia articles from **`3,363 → 451`** (**−86.6% / 7.46×**, `qwen3_akuru_4096`) and **`3,363 → 440`** (**−86.9% / 7.64×**, `llama3_akuru_4096`).
6. **Zero-backend live browser sandbox (`docs/sandbox.html`) + honest tight-budget SuperBPE & `0xDE` anisotropy findings.**
   Users can test the real trained `+4,096` `akuru` BPE live in any browser at [raidwaleed.github.io/akuru/sandbox.html](https://raidwaleed.github.io/akuru/sandbox.html) (78.6 KB self-contained HTML; 72,097/72,097 token IDs bit-for-bit cross-validated against Python across all 1,997 NTREX-128 sentences). We also report two honest negative/trade-off findings: (a) under Qwen3's tied LM head, `norm_matched_mean` amplifies `0xDE` constituent anisotropy (`cos = 0.6786`) and leaks `7.99%` English softmax mass zero-shot (unlike unscaled `mean_subword` at `0.0078%`), and (b) reallocating 512 of `+4,096` slots to cross-space `SuperBPE` superwords slightly worsens cross-domain news tax (`1.51× → 1.56×`).

---

## Full 128-language NTREX-128 pre-tokenization shatter atlas

Extending **Regmi et al. (Aug 2026)** across all **128 distinct NTREX-128 languages** (1,997 parallel sentences each; `results/ntrex_shatter_atlas_128.json` & `.csv`), cleanly partitioned into **118 whitespace-delimited** and **10 non-whitespace** languages (`128/128` script-vs-empirical agreement). Top 10 globally by GPT-2 `\p{L}+` shatter ratio:

| All | WS | Code | Language | Script | WS? | GPT-2 Shatter | GPT-2 tok/w | `cl100k` Shatter | `cl100k`/EN | Mark% (`Mn` / `Mc`) |
|---:|---:|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | — | `khm` | Khmer | Khmer | N | 11.000× | — | 6.218× | 2.408× | 37.3% (20.8 / 16.5) |
| **2** | **1** | **`div`** | **Dhivehi (Divehi)** | **Thaana** | **Y** | **6.891×** | **7.847** | **4.299×** | **3.417×** | **49.7% (49.7 / 0.0)** |
| 3 | — | `tha` | Thai | Thai | N | 6.703× | — | 4.381× | 1.192× | 20.3% (20.3 / 0.0) |
| 4 | 2 | `mal` | Malayalam | Malayalam | Y | 6.064× | 7.394 | 3.815× | 2.873× | 40.9% (21.3 / 19.6) |
| 5 | 3 | `tam` | Tamil | Tamil | Y | 5.799× | 6.969 | 3.671× | 2.995× | 41.2% (17.3 / 23.8) |
| 6 | — | `mya` | Myanmar | Myanmar | N | 5.599× | — | 4.423× | 3.126× | 51.8% (30.2 / 21.5) |
| 7 | 4 | `kan` | Kannada | Kannada | Y | 4.865× | 5.999 | 3.301× | 2.605× | 40.7% (22.6 / 18.1) |
| 8 | 5 | `tel` | Telugu | Telugu | Y | 4.521× | 5.710 | 3.229× | 2.569× | 43.4% (32.2 / 11.3) |
| 9 | 6 | `mar` | Marathi | Devanagari | Y | 4.296× | 4.944 | 2.942× | 2.589× | 39.7% (18.6 / 21.0) |
| 10 | 7 | `ben` | Bengali | Bengali | Y | 4.008× | 4.589 | 2.708× | 2.376× | 37.6% (10.2 / 27.5) |

*(Whitespace ranks #8–#10: Nepali `nep` `3.933×`, Gujarati `guj` `3.533×`, Sinhala `sin` `3.416×`.)*

**Controlled Semitic Vocalization Probe** (10 parallel NTREX-128 sentences, exact `strip_Mn` identity verified `10/10`): everyday unedited **`div`** (`49.6% Mn`, **`7.281×`** GPT-2 shatter, `8.738` tok/w) still shatters worse than fully vocalized Arabic (`arb_tashkeel`: `44.7% Mn`, **`6.648×`**, `7.638` tok/w; everyday `arb` `1.000×`) and pointed Hebrew (`heb_niqqud`: `44.2% Mn`, **`5.981×`**, `7.000` tok/w; everyday `heb` `1.000×`).

---

## Full 24-tokenizer leaderboard (NTREX-128, 1,997 parallel sentences)

| Tokenizer | Org | Vocab | Token Tax (95% CI) | Fertility (tok/w) | UTF-8 Split | Syllable Split | Mark-Initial | Rényi ($H_{2.5}$) | Round-Trip | Failure Mode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Qwen 3 + akuru (+4,096)** *(native HF)* | Alibaba + akuru | 155,765 | **1.49×** `[1.48, 1.50]` | **2.33** | **0.0%** | **0.0%** | **0.09%** ¹ | **0.713** | **100.0%** | `syllable_aware` |
| **o200k + akuru (+4,096)** *(wrapper)* | OpenAI + akuru | 204,115 | **1.51×** `[1.49, 1.52]` | **2.31** | **0.0%** | **0.0%** | **0.09%** ¹ | — | **100.0%** | `syllable_aware` |
| mT5 | Google | 250,100 | **3.18×** `[3.15, 3.21]` | 6.10 | 0.0% | 61.3% | 39.2% | 0.593 | 100.0% | `syllable_splitting` |
| Gemma 3 ² | Google | 262,145 | **3.63×** `[3.60, 3.67]` | 5.69 | 0.0% | 64.4% | 44.1% | 0.769 | 100.0% | `syllable_splitting` |
| **Qwen 3.5** *(2026)* | Alibaba | 248,070 | **4.78×** `[4.74, 4.83]` | 7.45 | 5.4% | 76.6% | 39.1% | 0.681 | 100.0% | `syllable_splitting` |
| Llama 4 ² | Meta | 201,135 | **4.96×** `[4.92, 5.01]` | 7.67 | 36.7% | 98.0% | 18.6% | 0.629 | 100.0% | `utf8_boundary_straddling` |
| Gemma 2 ² | Google | 256,000 | **5.73×** `[5.68, 5.79]` | 8.95 | 0.0% | 100.0% | 43.5% | 0.580 | 100.0% | `syllable_splitting` |
| Sarvam-1 (Indic) | Sarvam AI | 68,096 | **9.13×** `[9.04, 9.22]` | 16.86 | 100.0% | 100.0% | 0.0% | 0.261 | 100.0% | `byte_fallback_explosion` |
| Mistral v0.3 ² | Mistral | 32,768 | **9.76×** `[9.66, 9.85]` | 16.85 | 100.0% | 100.0% | 0.0% | 0.261 | 100.0% | `byte_fallback_explosion` |
| Qwen 3 | Alibaba | 151,669 | **9.99×** `[9.89, 10.09]` | 15.65 | 85.4% | 100.0% | 0.0% | 0.287 | 100.0% | `consonant_fili_asymmetry` |
| Qwen 2.5 | Alibaba | 151,665 | **9.99×** `[9.89, 10.09]` | 15.65 | 85.4% | 100.0% | 0.0% | 0.287 | 100.0% | `consonant_fili_asymmetry` |
| BLOOM | BigScience | 250,680 | **10.10×** `[10.01, 10.19]` | 15.84 | 100.0% | 100.0% | 0.0% | 0.228 | 100.0% | `byte_fallback_explosion` |
| SmolLM2 | Hugging Face | 49,152 | **10.41×** `[10.31, 10.51]` | 16.81 | 100.0% | 100.0% | 0.0% | 0.260 | 100.0% | `byte_fallback_explosion` |
| **LFM2.5** *(2026)* | Liquid AI | 64,402 | **10.46×** `[10.36, 10.56]` | 16.77 | 100.0% | 100.0% | 0.0% | 0.224 | 100.0% | `byte_fallback_explosion` |
| Mistral Nemo (Tekken) ² | Mistral | 131,072 | **10.54×** `[10.44, 10.64]` | 16.79 | 100.0% | 100.0% | 0.0% | 0.258 | 100.0% | `byte_fallback_explosion` |
| DeepSeek-V3 | DeepSeek | 128,818 | **10.82×** `[10.72, 10.92]` | 16.77 | 100.0% | 100.0% | 0.0% | 0.224 | 100.0% | `byte_fallback_explosion` |
| **GLM-5.3** *(2026)* | Z.ai | 154,856 | **10.87×** `[10.77, 10.98]` | 16.77 | 100.0% | 100.0% | 0.0% | 0.228 | 100.0% | `byte_fallback_explosion` |
| GPT-4 (`cl100k`) / Phi-4 / OLMo 2 / Llama 3.1 ² | 4 labs | 100k–128k | **10.87×** `[10.77, 10.98]` | 16.77 | 100.0% | 100.0% | 0.0% | 0.224 | 100.0% | `byte_fallback_explosion` |
| GPT-2 (`r50k`) | OpenAI | 50,257 | **10.89×** `[10.79, 11.00]` | 16.77 | 100.0% | 100.0% | 0.0% | 0.214 | 100.0% | `byte_fallback_explosion` |
| **GPT-4o / o3 (`o200k`) & `OpenAI gpt-oss`** *(2026)* | OpenAI | 200,019 | **10.95×** `[10.85, 11.05]` | 16.77 | 100.0% | 100.0% | 0.0% | 0.224 | 100.0% | `byte_fallback_explosion` |
| *XLM-RoBERTa* *(lossy)* | Meta | 250,002 | *1.20×* *(erased)* | *2.10* | — | — | — | *0.140* | **0.0%** | `unk_erasure` |
| *NLLB-200* *(lossy)* | Meta | 256,204 | *1.77×* *(erased)* | *3.10* | — | — | — | *0.180* | **0.0%** | `unk_erasure` |

¹ Exact `70 / 78,935` tokens = the 70 orphaned-*fili* typos in source NTREX-128 `div.txt`; **0.000%** on well-formed Thaana syllables.
² Gated on Hugging Face; exact tokenizer copies published under `unsloth/*` were used.

---

## 13-language parity & Gini inequality (NTREX-128, English = 1.00×)

Sorted by 13-language Gini coefficient (`0 = perfect equality`, `1 = maximal inequality`):

| Model | Gini ↓ | EN | **DV** | ML | TA | BN | NE | SI | HI | UR | AR | ID | JA | ZH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gemma 3** | **0.1982** | 1.00 | **3.63** | 1.91 | 1.55 | 1.18 | 1.57 | 2.33 | 1.34 | 1.48 | 1.52 | 1.15 | 1.22 | 1.09 |
| **Llama 4** | **0.2737** | 1.00 | **4.96** | 2.93 | 3.92 | 2.04 | 1.89 | 2.78 | 1.70 | 1.86 | 1.65 | 1.15 | 1.31 | 1.10 |
| **Qwen 3.5** *(2026)* | **0.2806** | 1.00 | **4.78** | 3.23 | 2.74 | 2.16 | 2.24 | 3.78 | 2.07 | 1.96 | 1.36 | 1.11 | 1.19 | 0.93 |
| GPT-4 (`cl100k`) | 0.3441 | 1.00 | **10.87** | 9.45 | 7.97 | 5.65 | 4.78 | 8.91 | 4.91 | 4.29 | 3.15 | 1.57 | 2.29 | 1.90 |
| GPT-4o (`o200k`) | 0.3587 | 1.00 | **10.95** | 2.03 | 2.09 | 1.67 | 1.65 | 2.72 | 1.62 | 1.62 | 1.43 | 1.27 | 1.70 | 1.26 |
| Qwen 3 | 0.3704 | 1.00 | **9.99** | 7.67 | 6.41 | 4.92 | 4.43 | 7.05 | 4.56 | 3.13 | 1.66 | 1.56 | 1.45 | 1.02 |
| DeepSeek-V3 | 0.3807 | 1.00 | **10.82** | 4.62 | 3.20 | 2.00 | 2.97 | 4.62 | 2.91 | 2.34 | 1.70 | 1.38 | 1.47 | 0.95 |
| GLM-5.3 *(2026)* | 0.4018 | 1.00 | **10.87** | 9.45 | 7.97 | 4.64 | 4.40 | 8.87 | 4.46 | 2.73 | 1.85 | 1.56 | 1.54 | 0.97 |
| Llama 3.1 | 0.4141 | 1.00 | **10.87** | 9.45 | 7.97 | 5.61 | 2.63 | 8.87 | 2.63 | 3.10 | 1.73 | 1.56 | 1.52 | 1.31 |
| Sarvam-1 (Indic) | 0.4383 | 1.00 | **9.13** | 1.39 | 1.21 | 1.23 | 1.51 | 10.88 | 1.17 | 7.03 | 6.72 | 1.96 | 5.19 | 3.74 |
| Mistral Nemo | 0.4544 | 1.00 | **10.54** | 2.70 | 2.34 | 2.04 | 2.18 | 12.57 | 1.85 | 1.74 | 1.30 | 1.34 | 1.52 | 1.40 |

---

## Controlled ablations, native HF repair & vocabulary budget curve

All extensions are trained strictly on `data/wiki_dv_train.txt` (2,764 Dhivehi Wikipedia articles, 6.07M chars) and evaluated strictly held-out on NTREX-128 (1,997 sentences) and `data/wiki_dv_eval.txt` (461 articles):

| Variant (+4,096 tokens unless noted) | Held-out Tax | UTF-8 Splits | Syllable Splits | Invalid UTF-8 | Non-Thaana Invariance |
|---|---:|---:|---:|---:|---|
| Baseline `o200k_base` (+0) | 10.95× | 100.00% | 100.00% | 93.50% | — |
| `cl100k` regex (no `\p{M}`) + byte BPE | 3.24× | 0.00% | **100.00%** | 0.00% | — |
| `o200k` regex (with `\p{M}`) + byte BPE | 1.66× | 1.03% | 33.82% | **6.29%** | — |
| Two-phase `SuperBPE` (+3,584 word + 512 super) | 1.56× | 0.00% | 0.00% | 0.00% | 0% EN regression |
| `o200k` + `akuru` Syllable-Aligned BPE (+512 / +2k / +4k / +8k) | **2.97 / 1.74 / 1.51 / 1.33×** | **0.00%** | **0.00%** | **0.00%** | **0% EN regression** |
| **Native HF `Qwen3` + `akuru` Ranked Blocks (+4,096)** | **1.49×** | **0.00%** | **0.00%** | **0.00%** | **0 / 23,964 diffs (12 langs)** |
| **Native HF `Llama 3.1` + `akuru` Ranked Blocks (+4,096)** | **1.50×** | **0.00%** | **0.00%** | **0.00%** | **0 / 23,964 diffs (12 langs)** |

Both zero-wrapper native `tokenizer.json` patches load directly via `tokenizers.Tokenizer.from_file(...)` and reproduce deterministically in seconds via `akuru patch --base qwen3` and `akuru patch --base llama3`.

---

## From-scratch causal LM validation (3 arms × 3 seeds, Bits Per Byte)

Training identical **2.0M-parameter** Llama-style causal Transformers (`MiniLlamaLM`: RMSNorm, SwiGLU, tied embeddings, `vocab_size = 4,096`) from scratch across **3 random seeds (`42, 43, 44`)** on `wiki_dv_train.txt` and evaluating exact UTF-8 **Bits Per Byte (BPB)** on held-out `wiki_dv_eval.txt` and out-of-domain NTREX-128 news (`results/lm_bpb.json`):

| Arm (all 2.0M params, 3-seed mean ± std) | Learned $\|V\|$ | B/tok | Eq-Tokens Wiki BPB ↓ | Eq-Tokens NTREX BPB ↓ | Eq-Bytes Wiki BPB ↓ | Eq-Bytes NTREX BPB ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **Arm A**: `cl100k` (no `\p{M}`) byte BPE | **1,645** *(exhausted!)* | 3.27 | `2.1040 ± 0.1537` | `1.5484 ± 0.0890` | `2.1040 ± 0.1537` *(s=250)* | `1.5484 ± 0.0890` *(s=250)* |
| **Arm B**: `o200k` (`+\p{M}`) byte BPE | 4,096 | 6.50 | `1.8745 ± 0.0040` | `1.3972 ± 0.0069` | `1.9817 ± 0.0102` *(s=126)* | `1.4702 ± 0.0113` *(s=126)* |
| **Arm C**: **`akuru` Protected BPE** | **4,096** | **6.83** | **`1.8341 ± 0.0154`** | **`1.3579 ± 0.0057`** | **`1.9651 ± 0.0143`** *(s=120)* | **`1.4358 ± 0.0028`** *(s=120)* |

- **`akuru` vs `cl100k` (no `\p{M}`)**: **−12.83%** Wiki BPB and **−12.31%** NTREX BPB at equal compute (**−7.27%** NTREX BPB at equal bytes read using **48%** of Arm A's compute). Note that Arm A exhausts every possible merge inside Dhivehi pre-tokens at only **1,645 / 4,096** tokens!
- **`akuru` vs `o200k` (`+\p{M}`) raw byte BPE**: **−2.16%** Wiki BPB and **−2.82%** NTREX BPB at equal compute, AND **−0.84%** Wiki BPB / **−2.34%** NTREX BPB at equal bytes read — winning on **every single seed** (12/12 pairings), showing that protecting Thaana's 429 canonical syllables improves model likelihood even beyond fixing `\p{M}` alone.

---

## Real pretrained `Qwen/Qwen3-0.6B-Base` embedding surgery (`results/embed_init.json`)

Resizing real pretrained **`Qwen/Qwen3-0.6B-Base`** (`Qwen3ForCausalLM`, 28 layers, `d=1024`, tied embeddings, `151,936 → 156,032 = 1219×128`) by attaching our `+4,096` Thaana patch and comparing three embedding initializations zero-shot (ZS) and after just **2,560 warm-up tokens** (20 steps, frozen 28-layer backbone + frozen rows `0..151935`, sampled strictly from `data/wiki_dv_train.txt`, `0/20` verbatim overlap with held-out eval):

| Strategy (exact same UTF-8 bytes) | EN Orig-Logit Diff | EN Top-1 (ZS → PW) | EN BPB (ZS → PW) | NTREX DV BPB (ZS → PW) | Clean Wiki DV BPB (ZS → PW) | Init L2 / Cos |
|---|---:|---:|---:|---:|---:|---:|
| `R0_base` (unpatched Qwen3-0.6B) | — | 100.0% | `1.2575` | `2.1448` | `2.0702` | `0.9677` / `0.0342` |
| **`mean_subword`** | **`0.0`** | **`100.0% → 100.0%`** | **`1.2575 → 1.2575`** | **`1.7338 (−19.2%) → 1.6746 (−21.9%)`** | **`1.5935 (−23.0%) → 1.5409 (−25.6%)`** | `0.5005` / `0.6786` |
| `norm_matched_mean` (1.93×) | `0.0` | `87.4% → 92.9%` | `1.2915 → 1.2736` | `2.1388 (−0.3%) → 2.0446 (−4.7%)` | `2.1248 (+2.6%) → 2.0203 (−2.4%)` | `0.9677` / `0.6786` |
| `random_normal` | `0.0` | `99.4% → 99.4%` | `1.2599 → 1.2598` | `3.1176 (+45.4%) → 3.1611 (+47.4%)` | `2.8254 (+36.5%) → 2.8254 (+36.5%)` | `0.9663` / `0.0002` |

- **Two production HF loading pitfalls audited & fixed**: (1) Chaudhary §V `tokenizer_class` trap — upstream `Qwen/Qwen3-0.6B-Base` ships `"tokenizer_class": "Qwen2Tokenizer"` (slow Python class), which bypasses patched `tokenizer.json` unless overridden to `"PreTrainedTokenizerFast"`; (2) Qwen3 `added_tokens` ID displacement — raw BPE append collides with 26 special tokens (`151643..151668`, shifting `<|endoftext|>`), resolved by pinning special + pad slots and placing the `+4,096` Thaana tokens at `151936..156031`.
- **Honest `0xDE` tied-head anisotropy finding**: Because 50% of Thaana UTF-8 bytes are shared lead byte `0xDE`, constituent means shrink 48.3% in L2 norm (`0.5005` vs `0.9677`) with high pairwise cosine (`0.6786` vs `0.0342`). Rescaling up 1.93× under Qwen3's tied LM head (`norm_matched_mean`) inflates the shared softmax denominator zero-shot (7.99% leaked English mass, halved to 4.17% after warm-up), whereas unscaled **`mean_subword`** preserves **100.0% English top-1** (`0.0078%` leaked mass, exact `0.0` original-vocab logit drift) and cuts held-out Dhivehi BPB immediately zero-shot and further after warm-up.

---

## Dhivehi morphology, orthographic corruption & Wikipedia RAG audit (`results/morph_bench.json`)

Evaluated with identical denominators across 11 tokenizers (9 frontier models + native HF `qwen3_akuru_4096` & `llama3_akuru_4096`):

| Model | Suffix Preserved (`N=26,944`) | Syllable-Clean Words (`N=128,183`) | Backwards Inversion (`N=10,792`) | 512-tok RAG Chunks (med w) | 4,096-tok Chunks | 32,768-tok Chunks |
|---|---:|---:|---:|---:|---:|---:|
| `o200k` / `cl100k` / `llama3` | 0.00% | 0.00% | 0.0% *(20.5 tok/w)* | 3,363 (30.0w) | 414 | 52 |
| `qwen3` | 0.00% | 0.00% | 0.0% *(19.1 tok/w)* | 3,137 (32.0w) | 386 | 49 |
| `llama4` | 0.00% | 0.00% | **91.4%** *(9.99 tok/w)* | 1,550 (66.0w) | 192 | 24 |
| `qwen35` (2026) | 44.07% | 2.16% | 28.9% *(8.84 tok/w)* | 1,534 (67.0w) | 191 | 24 |
| `gemma3` | 39.07% | 3.92% | 44.8% *(7.03 tok/w)* | 1,179 (87.0w) | 147 | 19 |
| `mt5` | 70.60% | 3.67% | 30.1% *(7.64 tok/w)* | 1,245 (82.0w) | 155 | 20 |
| **`qwen3_akuru_4096`** | **99.91%** | **100.00%** | **0.0%** *(3.28 tok/w)* | **451 (236.0w · −86.6%)** | **57** | **8** |
| **`llama3_akuru_4096`** | **99.91%** | **100.00%** | **0.0%** *(3.28 tok/w)* | **440 (242.0w · −86.9%)** | **55** | **7** |

- **Morphology (`N = 26,944` across 9 canonical suffixes `-ތަކުގެ`, `-އަކުން`, `-އެވެ`, `-ތައް`, `-ގައި`, `-އަށް`, `-އިން`, `-އެއް`, `-ގެ`)**: `akuru` preserves **99.91%** cleanly (`0.00%` shattered), whereas 6 frontier models shatter **100.00%** (`qwen35` preserves only `-ގެ`, 0.0% on all 8 multi-syllable suffixes).
- **Llama 4 backwards-slice inversion**: On interior *fili* edits (`N = 10,792`), `llama4` flips the *next* syllable's consonant **97.3%** of the time while coupling to its own consonant only **5.9%** of the time (**91.4%** backwards-slice inversion, plus **96.1%** cross-boundary shatter on suffix stripping). `akuru` achieves **0.0%** backwards-slice inversion and **100.0%** own-consonant coupling (while honestly documenting BPE's compression-vs-locality trade-off: `28.0%` other-syllable re-tokenization at `3.28` tok/word).
- **Wikipedia RAG chunking (461 articles, 105,916 words)**: Lossless 512-token chunks drop by **−86.6% (7.46×)** for `qwen3_akuru_4096` (`3,363 → 451`) and **−86.9% (7.64×)** for `llama3_akuru_4096` (`3,363 → 440`), lifting median words per 512-token chunk from **30.0 → 236–242 words** (`~1.05` full articles vs `0.14`).

---

## Live Hugging Face ecosystem census & orthographic stress tests

- **Deployed Dhivehi models on Hugging Face Hub (`results/hf_census.json`)**: Out of **34** deployed Dhivehi text models with `tokenizer.json`, **67.6% (23/34)** are broken or fragmented — **20.6% (7/34)** silently erase Dhivehi into `<unk>` (including `nomic-ai/nomic-embed-text-v2-moe`), **41.2% (14/34)** heavily fragment words (`27–34` tokens on a 3-word sentence, including `shahukareem/dhivehi-roberta-base`), and **5.9% (2/34)** fall back to raw UTF-8 bytes. Across **70** top text-generation models on HF Hub, **65.7%** of repositories (**72.7%** of 30-day downloads) still ship a letters-only `\p{L}+` pre-tokenizer.
- **5-Category Orthographic Stress Test (`results/robustness.json`)**: Across Maldivian English–Dhivehi code-switching, Arabic *tiki-jehi* loanwords (`U+0798–U+07A5`), Addu Southern `ޱ` (`U+07B1`), Thaana punctuation (`، ؛ ؟`), and 10% dropped-*fili* typing noise, both native HF patches (`Qwen 3 + akuru` & `Llama 3.1 + akuru`) maintain **0.0% UTF-8 splits**, **0.0% syllable splits**, **100.0% lossless round-trip**, and **3.2×–7.0× fewer tokens** than `o200k_base`.

---

## Related work (2023–2026)

- **Regmi, Pudasaini & Pun (Aug 2026)** — *Vowel Signs Are Not Letters: A Pre-tokenization Ceiling on Multilingual Tokenizer Fertility* ([arXiv:2608.26449](https://arxiv.org/abs/2608.26449)). Formalized `|T(s)| >= |P(s)|`, the 5%–95% mixture sweep, and 26-language shatter bounds on FLORES-200 (which omits Dhivehi). `akuru` extends their bound across all **128 NTREX-128 languages**, proving Thaana (`6.891×`) is **#1 / 118** whitespace-delimited and **#2 / 128** globally.
- **Chaudhary (Oct 2026)** — *Merge-Based Vocabulary Extension Stalls at the Pre-Tokenizer* ([arXiv:2610.33016](https://arxiv.org/abs/2610.33016)). Introduced the 3-factor premium decomposition, script-specific English-preserving regex repair, and §V `tokenizer_class` slow-tokenizer warning. `akuru` adapts this to Thaana (`[\u07A6-\u07B0]`) inside `Qwen3` and `Llama 3.1`, verifies 0/23,964 cross-lingual diffs across 12 languages, and runs real `Qwen/Qwen3-0.6B-Base` embedding surgery.
- **Shahi / Ancoda Labs (Dec 2026)** — *Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units* ([arXiv:2612.03368](https://arxiv.org/abs/2612.03368)). Introduced Ranked Blocks (Block 0/1/2) inside an ordinary byte-level BPE merge table. Because Thaana has only 39×11 = 429 canonical syllables (no complex Brahmic conjuncts), Block 1 achieves **100.000% syllable coverage** inside a standard `tokenizer.json`.
- **Darshana (Mar 2026)** — *Separate Before You Compress: The WWHO Tokenization Architecture* ([arXiv:2603.25309](https://arxiv.org/abs/2603.25309)); **Velayuthan & Sarveswaran (COLING 2025)** — *Grapheme Pair Encoding*.
- **Liu et al. (COLM 2025) & Faster Superword Tokenization (COLM 2026, [arXiv:2604.05192](https://arxiv.org/abs/2604.05192))** — Two-phase SuperBPE / BoundlessBPE.
- **Gee et al. (2022)** — Fast vocabulary transfer / constituent mean initialization; **Zouhar et al. (ACL 2023)** — Rényi efficiency; **Petrov et al. (NeurIPS 2023)** — Tokenization parity; **Foroutan et al. (2025) / [arXiv:2606.15044](https://arxiv.org/abs/2606.15044)** — Cross-lingual Gini coefficient.

---

## Reproducing everything

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,lm]"

# 1. Fetch NTREX-128 (13 languages) and Dhivehi Wikipedia (85/15 split) with SHA-256 manifest
python scripts/fetch_data.py

# 2. Run the full 24-model tokenizer benchmark, 13-lang parity, shatter bounds, SuperBPE & mixture sweep
akuru run --data-dir data --results-dir results

# 3. Build zero-wrapper native Hugging Face tokenizer.json patches (Qwen3 or Llama 3.1)
akuru patch --base qwen3 --budget 4096
akuru patch --base llama3 --budget 4096

# 4. Build the full 128-language NTREX-128 shatter atlas (+ Semitic vocalization probe)
akuru atlas128 --json-out results/ntrex_shatter_atlas_128.json --csv-out results/ntrex_shatter_atlas_128.csv

# 5. Run Dhivehi morphological alignment, orthographic corruption & Wikipedia RAG budget benchmarks
akuru morph-bench --out results/morph_bench.json

# 6. Run real pretrained Qwen/Qwen3-0.6B-Base embedding surgery & English logit-preservation audit
akuru embed-init --out results/embed_init.json

# 7. Run live Hugging Face Dhivehi & top text-gen ecosystem census & 3-seed MiniLlamaLM BPB study
akuru census --out results/hf_census.json
akuru eval-lm --data-dir data --out results/lm_bpb.json --steps 250

# 8. Build the zero-backend live browser sandbox (docs/sandbox.html) & verify all tests
akuru build-sandbox --out docs/sandbox.html
akuru inspect "ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ."
pytest -v
```

## License

MIT — see [`LICENSE`](LICENSE). NTREX-128 and Dhivehi Wikipedia text are CC-BY-SA-4.0.
