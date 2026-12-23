# akuru · އަކުރު

**Measuring and fixing how large-language-model tokenizers treat Dhivehi (ދިވެހި / Thaana script).**

**Live interactive explorer:** https://raidwaleed.github.io/akuru/  
**Preprint manuscript:** [`paper/akuru_preprint.md`](paper/akuru_preprint.md) · **Citation:** [`CITATION.cff`](CITATION.cff)

Dhivehi is the national language of the Maldives, written right-to-left in **Thaana** (`U+0780–U+07BF`), an abugida with **no inherent vowel**: nearly every consonant (*akuru*, Unicode category `Lo`) carries a mandatory vowel or *sukun* combining mark (*fili*, Unicode category `Mn`). Every Thaana codepoint encodes to 2 UTF-8 bytes (`0xDE 0x80..0xBF`), so every syllable occupies 4 UTF-8 bytes.

`akuru` (v0.3.0) benchmarks **24 production LLM tokenizers** (including 2026 releases `Qwen 3.5`, `OpenAI gpt-oss`, `GLM-5.3`, and `LFM2.5`) across **1,997 human-translated parallel sentences** from Microsoft Research's [NTREX-128](https://github.com/MicrosoftTranslator/NTREX) in **13 languages** plus **461 held-out Dhivehi Wikipedia articles** (952,846 chars), audits **deployed Dhivehi models on Hugging Face Hub**, ships **zero-wrapper native Hugging Face `tokenizer.json` repairs for both `Qwen3-8B` and `Llama-3.1-8B`**, and validates the gains at the **model level** via a **3-arm × 3-seed from-scratch causal Transformer Bits-Per-Byte (BPB) study**.

*(Meta's 204-language FLORES-200 benchmark omits Dhivehi entirely, which is why recent multi-script audits missed Thaana and why NTREX-128 is used here.)*

---

## Headline findings

1. **World-record pre-tokenization shatter ceiling among whitespace-delimited scripts** *(extending Regmi et al., [arXiv:2608.26449](https://arxiv.org/abs/2608.26449), Aug 2026)*.
   Under GPT-2 / HuggingFace `ByteLevel`'s letters-only regex (`\p{L}+`, missing `\p{M}`), Regmi et al.'s highest whitespace-delimited language across 26 FLORES-200 languages was Malayalam (`5.82×` shatter). On the exact same 1,997 NTREX-128 sentences, **Dhivehi shatters at `6.89×` (`7.85` tokens/word floor)** — exceeding **Malayalam (`6.06×`, `7.39` tok/w)**, **Tamil (`5.80×`)**, **Bengali (`4.01×`)**, **Nepali (`3.93×`)**, **Sinhala (`3.42×`)**, **Hindi (`2.92×`)**, and even **vocalized Arabic (`6.50×`)**. Because Thaana has zero inherent vowel, **49.7%** of all letter+mark codepoints in ordinary Dhivehi prose are `Mn` combining marks.
2. **A 10.95× Token Tax on GPT-4o / o3 (`o200k_base`) and `OpenAI gpt-oss` — worsening cross-lingual Gini inequality.**
   When OpenAI doubled its vocabulary from `cl100k_base` (100k) to `o200k_base` (200k), it cut Malayalam (`9.45× → 2.03×`), Sinhala (`8.91× → 2.72×`), Tamil (`7.97× → 2.09×`), Bengali (`5.65× → 1.67×`), and Hindi (`4.91× → 1.62×`) — while leaving Dhivehi with **0 Thaana tokens** at **`10.95×`** (`[10.85, 11.05]`), actually *increasing* 13-language Gini inequality from **`0.3441 → 0.3587`** and leaving only **9.1%** of a 128k context window (`9,475` vs `103,750` English-equivalent words). **15 of 22 lossless production tokenizers** (including 2026 releases `OpenAI gpt-oss`, `GLM-5.3`, `LFM2.5`, and Indic `Sarvam-1`) have **0 valid Thaana tokens** and **100.0% UTF-8 byte splits**.
3. **The `Qwen 3 → Qwen 3.5` natural experiment (2025 → 2026).**
   `Qwen 3` (`\p{M}` missing) spends **9.99×** (`15.65` tok/word, `85.4%` UTF-8 splits, `100.0%` syllable splits, Rényi `0.287`). `Qwen 3.5` (2026, mark-aware regex) more than halves the tax to **4.78×** (`7.45` tok/word, `5.4%` UTF-8 splits, Rényi `0.681`), yet still splits **76.6%** of syllables and emits **39.1%** mark-initial tokens (detached *fili* with no base consonant — alongside `44.1%` for `Gemma 3` and `39.2%` for `mT5`).
4. **Llama 4's `0xDE` Lead-Byte Trap & Silent `<unk>` Erasure.**
   `Llama 4` (`4.96×`) fixes `\p{M}`, but raw byte-level BPE greedily merges `[fili_bytes + 0xDE]` across character boundaries, emitting **73.4% invalid partial UTF-8 tokens** and splitting **98.0%** of syllables. Meanwhile `XLM-RoBERTa` (`1.20×`) and `NLLB-200` (`1.77×`) erase Dhivehi into `<unk>` (`0.0%` round-trip).
5. **Data-mixture ceiling sweep** *(replicating Regmi et al. §4 on Dhivehi)*.
   Sweeping Dhivehi share from **5% → 95%** (19× more data) moves letters-only BPE fertility by only **−4.8%** (`5.22 → 4.97`, trapped at its `4.94` mathematical floor), whereas mark-aware BPE drops **−35.0%** (`4.03 → 2.62`) — **7.3× greater data responsiveness**.
6. **Native Hugging Face `Qwen3-8B` repair (`akuru_qwen3_thaana_4096.json`) with 0/23,964 cross-lingual regressions.**
   Combining Chaudhary's ([arXiv:2610.33016](https://arxiv.org/abs/2610.33016), Oct 2026) script-specific regex repair (`[\u07A6-\u07B0]` only) with Shahi / Ancoda's ([arXiv:2612.03368](https://arxiv.org/abs/2612.03368), Dec 2026) Ranked Protected Blocks inside Qwen 3's native BPE merge table (Block 0: 56 missing Thaana codepoints; Block 1: **all 429 canonical `consonant + fili` syllables** — 100.00% coverage; Block 2: 3,611 learned syllable merges) loads directly via stock `tokenizers.Tokenizer.from_file(...)` with zero custom wrapper:
   - Cuts Qwen 3's Dhivehi tax from **`9.99× → 1.49×`** (`[1.48, 1.50]`), raising Rényi efficiency **`0.287 → 0.713`**
   - **0.00% UTF-8 byte splits**, **0.00% syllable splits**, **100.0% exact round-trip**, and **0.089%** mark-initial tokens (exact `70 / 78,935` = the 70 orphaned-*fili* typos in source NTREX-128, zero created by the tokenizer)
   - **0 token-ID mismatches out of 23,964 sentences across all 12 non-Dhivehi NTREX-128 languages** (`eng`, `mal`, `tam`, `ben`, `nep`, `sin`, `hin`, `urd`, `arb`, `ind`, `jpn`, `zho`).
7. **Honest tight-budget SuperBPE finding** *(Liu et al., COLM 2025; [arXiv:2604.05192](https://arxiv.org/abs/2604.05192), COLM 2026)*.
   Reallocating 512 of `+4,096` slots to Phase-2 cross-whitespace Dhivehi superwords (`+3,584` within-word + `512` superwords) stays 100% lossless with 0% splits, but slightly *worsens* held-out NTREX-128 news tax (`1.51× → 1.56×`) and Rényi efficiency (`0.653`), because Wikipedia-specific multi-word idioms (e.g., `ވަނަ އަހަރު`, `ވަނަ ދުވަހެވެ`) displace generalizable within-word morphemes at tight budgets.

---

## Training-free pre-tokenization shatter ceiling (13 NTREX-128 languages)

Extending **Regmi et al. (Aug 2026, Table 4)** to Dhivehi on 1,997 parallel NTREX-128 sentences:

| Language | Script | Combining Mark Share | GPT-2 `\p{L}+` Shatter | GPT-2 Fertility Floor | Fixed `[\p{L}\p{M}]+` Floor | `cl100k` Floor vs EN |
|---|---|---:|---:|---:|---:|---:|
| **Dhivehi (`div`)** | **Thaana** | **49.7%** | **6.89×** | **7.85 tok/w** | 1.14 tok/w | **3.42×** |
| Malayalam (`mal`) | Malayalam | 40.9% | 6.06× | 7.39 tok/w | 1.22 tok/w | 3.19× |
| Tamil (`tam`) | Tamil | 41.2% | 5.80× | 6.97 tok/w | 1.20 tok/w | 3.00× |
| Bengali (`ben`) | Bengali | 37.6% | 4.01× | 4.59 tok/w | 1.14 tok/w | 2.38× |
| Nepali (`nep`) | Devanagari | 36.8% | 3.93× | 4.50 tok/w | 1.15 tok/w | 2.66× |
| Sinhala (`sin`) | Sinhala | 34.8% | 3.42× | 4.17 tok/w | 1.22 tok/w | 2.44× |
| Hindi (`hin`) | Devanagari | 30.8% | 2.92× | 3.25 tok/w | 1.11 tok/w | 2.64× |
| Arabic (`arb`, unvocalized) | Arabic | 1.8% | 1.06× | 1.20 tok/w | 1.13 tok/w | 0.93× |
| English / Urdu / Indonesian | Latin / Nastaliq | 0.0% | 1.00× | 1.08–1.17 | identical | 0.95–1.20× |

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

## Live Hugging Face ecosystem census & orthographic stress tests

- **Deployed Dhivehi models on Hugging Face Hub (`results/hf_census.json`)**: Out of **34** deployed Dhivehi text models with `tokenizer.json`, **67.6% (23/34)** are broken or fragmented — **20.6% (7/34)** silently erase Dhivehi into `<unk>` (including `nomic-ai/nomic-embed-text-v2-moe`), **41.2% (14/34)** heavily fragment words (`27–34` tokens on a 3-word sentence, including `shahukareem/dhivehi-roberta-base`), and **5.9% (2/34)** fall back to raw UTF-8 bytes. Across **70** top text-generation models on HF Hub, **65.7%** of repositories (**72.7%** of 30-day downloads) still ship a letters-only `\p{L}+` pre-tokenizer.
- **5-Category Orthographic Stress Test (`results/robustness.json`)**: Across Maldivian English–Dhivehi code-switching, Arabic *tiki-jehi* loanwords (`U+0798–U+07A5`), Addu Southern `ޱ` (`U+07B1`), Thaana punctuation (`، ؛ ؟`), and 10% dropped-*fili* typing noise, both native HF patches (`Qwen 3 + akuru` & `Llama 3.1 + akuru`) maintain **0.0% UTF-8 splits**, **0.0% syllable splits**, **100.0% lossless round-trip**, and **3.2×–7.0× fewer tokens** than `o200k_base`.

---

## Related work (2023–2026)

- **Regmi, Pudasaini & Pun (Aug 2026)** — *Vowel Signs Are Not Letters: A Pre-tokenization Ceiling on Multilingual Tokenizer Fertility* ([arXiv:2608.26449](https://arxiv.org/abs/2608.26449)). Formalized `|T(s)| >= |P(s)|`, the 5%–95% mixture sweep, and 26-language shatter bounds on FLORES-200 (which omits Dhivehi). `akuru` extends their bound to Dhivehi on NTREX-128, showing Thaana (`6.89×`) exceeds their highest whitespace-delimited script (Malayalam, `6.06×`).
- **Chaudhary (Oct 2026)** — *Merge-Based Vocabulary Extension Stalls at the Pre-Tokenizer* ([arXiv:2610.33016](https://arxiv.org/abs/2610.33016)). Introduced the 3-factor premium decomposition and script-specific English-preserving regex repair for Nepali. `akuru` adapts this to Thaana (`[\u07A6-\u07B0]`) inside `Qwen3-8B` and `Llama-3.1-8B` and verifies exact token-ID invariance across 12 non-Thaana languages (23,964 sentences).
- **Shahi / Ancoda Labs (Dec 2026)** — *Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units* ([arXiv:2612.03368](https://arxiv.org/abs/2612.03368)). Introduced Ranked Blocks (Block 0/1/2) inside an ordinary byte-level BPE merge table. Because Thaana has only 39×11 = 429 canonical syllables (no complex Brahmic conjuncts), Block 1 achieves **100.000% syllable coverage** inside a standard `tokenizer.json`.
- **Darshana (Mar 2026)** — *Separate Before You Compress: The WWHO Tokenization Architecture* ([arXiv:2603.25309](https://arxiv.org/abs/2603.25309)); **Velayuthan & Sarveswaran (COLING 2025)** — *Grapheme Pair Encoding*.
- **Liu et al. (COLM 2025) & Faster Superword Tokenization (COLM 2026, [arXiv:2604.05192](https://arxiv.org/abs/2604.05192))** — Two-phase SuperBPE / BoundlessBPE.
- **Zouhar et al. (ACL 2023)** — Rényi efficiency; **Petrov et al. (NeurIPS 2023)** — Tokenization parity; **Foroutan et al. (2025) / [arXiv:2606.15044](https://arxiv.org/abs/2606.15044)** — Cross-lingual Gini coefficient.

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

# 4. Run live Hugging Face Dhivehi & top text-gen ecosystem census
akuru census --out results/hf_census.json

# 5. Run the 3-arm x 3-seed from-scratch MiniLlamaLM Bits-Per-Byte study
akuru eval-lm --data-dir data --out results/lm_bpb.json --steps 250

# 6. Inspect any Dhivehi phrase live & verify all invariants
akuru inspect "ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ."
pytest -v
```

## License

MIT — see [`LICENSE`](LICENSE). NTREX-128 and Dhivehi Wikipedia text are CC-BY-SA-4.0.
