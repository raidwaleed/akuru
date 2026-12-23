# Every Consonant Has a Mark: The Pre-Tokenization Ceiling, Byte-Straddling Trap, and Model-Level Cost of Dhivehi (Thaana) Tokenization in Frontier LLMs

**Raidh Shaaz Waleed**  
ORCID: [0009-0003-8360-7835](https://orcid.org/0009-0003-8360-7835)  
Code, data manifest, interactive explorer, live sandbox, and native Hugging Face patches: [github.com/raidwaleed/akuru](https://github.com/raidwaleed/akuru) · [raidwaleed.github.io/akuru](https://raidwaleed.github.io/akuru/) · [raidwaleed.github.io/akuru/sandbox.html](https://raidwaleed.github.io/akuru/sandbox.html)  
Date: December 23, 2026 · Version: 0.4.0

---

## Abstract

Recent 2026 audits of multilingual tokenization (Regmi et al., 2026; Chaudhary, 2026; Shahi, 2026) have shown that letters-only pre-tokenizer regular expressions (`\p{L}+`, omitting Unicode combining marks `\p{M}`) impose a training-free fertility ceiling on abugida scripts. Because Meta's 204-language FLORES-200 benchmark omits **Dhivehi** (the national language of the Maldives, written right-to-left in the **Thaana** script, `U+0780–U+07BF`), Thaana has remained invisible to these surveys.

We present **`akuru`** (އަކުރު), an end-to-end audit, theoretical analysis, drop-in repair, neural language-model validation, pretrained embedding surgery study, morphological/RAG evaluation, and zero-backend live browser sandbox for Dhivehi tokenization across **24 production LLM tokenizers**, all **128 languages** of Microsoft Research's NTREX-128 (1,997 parallel sentences each), **461 held-out Dhivehi Wikipedia articles**, a live **Hugging Face Hub census** of deployed Dhivehi models, and real pretrained **`Qwen/Qwen3-0.6B-Base`** weights. We establish eight main findings:

1. **Full 128-language NTREX-128 Shatter Atlas (#1 / 118 whitespace-delimited, #2 / 128 global).** Unlike Brahmic abugidas (which carry an unmarked inherent vowel `/a/`) or Semitic abjads (which omit diacritics in ordinary prose), Thaana has **no inherent vowel** and requires a mandatory `Mn` combining mark (*fili* or *sukun*) on nearly every consonant (**49.70%** `Mn` share, **#1 / 128** globally). Across all **128 NTREX-128 languages** (cleanly partitioned into 118 whitespace-delimited and 10 non-whitespace languages with 128/128 script-vs-empirical agreement), Dhivehi (`div`) ranks **#1 / 118** whitespace-delimited under GPT-2's `\p{L}+` pre-tokenizer (**6.891×** shatter, **7.847 tok/w** floor), **#2 / 128** globally behind only no-space Khmer (`khm`, `11.000×`), and **#1 / 128** on `cl100k` floor vs English (**3.417×**). In a controlled 10-sentence Semitic vocalization probe (`10/10` exact `strip_Mn` identity), everyday unedited `div` (**7.281×**, 49.6% `Mn`) still exceeds fully vocalized Arabic (`arb_tashkeel`, **6.648×**) and pointed Hebrew (`heb_niqqud`, **5.981×**).
2. **A 10.95× Token Tax and worsening cross-lingual Gini inequality.** Fifteen of 22 lossless frontier tokenizers — including `GPT-4o / o3 (o200k)`, `OpenAI gpt-oss`, `DeepSeek-V3`, `Llama 3.1`, `Mistral Nemo`, `GLM-5.3`, `LFM2.5`, `Phi-4`, `OLMo 2`, and Indic `Sarvam-1` — contain **0 valid Thaana tokens** and fragment **100.0%** of Thaana characters into raw UTF-8 bytes (`9.13×–10.95×`). Upgrading OpenAI's `cl100k → o200k` cut 11 peer languages while stranding Dhivehi at `10.95×`, *increasing* 13-language Gini inequality (`0.3441 → 0.3587`). Meanwhile `XLM-RoBERTa` (`1.20×`) and `NLLB-200` (`1.77×`) achieve falsely low token counts via **0.0% round-trip `<unk>` erasure**.
3. **Ecosystem exposure.** In a live Hugging Face Hub census, **67.6% (23/34)** of deployed Dhivehi text models with `tokenizer.json` are fragmented (`41.2%`), raw byte-fallback (`5.9%`), or silently erasing Dhivehi into `<unk>` (`20.6%`, including `nomic-ai/nomic-embed-text-v2-moe`), while **65.7%** of top text-generation repositories (**72.7%** of 30-day downloads) still ship a letters-only pre-tokenizer.
4. **Natural experiment (`Qwen 3 → Qwen 3.5`) & Llama 4's `0xDE` backwards-slice trap.** Adding `\p{M}` in `Qwen 3.5` (2026) cut Dhivehi's tax from `9.99× → 4.78×` (Rényi efficiency `0.287 → 0.681`), yet still left `76.6%` syllable splits and `39.1%` mark-initial tokens. `Llama 4` (`4.96×`) fixes `\p{M}`, but raw byte-level BPE greedily merges `[fili + 0xDE]` across character boundaries, emitting **73.4% invalid partial UTF-8 tokens**, splitting **98.0%** of syllables, and exhibiting **91.4% backwards-slice inversion** on interior vowel substitutions.
5. **Zero-wrapper native Hugging Face repairs with exact 12-language invariance.** Combining script-specific regex repair (`[\u07A6-\u07B0]` only; Chaudhary, 2026) with Ranked Protected Blocks inside native BPE merges (Shahi, 2026) — exploiting Thaana's tiny finite syllable inventory (**39 × 11 = 429** syllables for **100.00% zero-breakage coverage**) — cuts `Qwen 3` from **`9.99× → 1.49×`** and `Llama 3.1` from **`10.87× → 1.50×`** with **0.00% UTF-8 splits**, **0.00% syllable splits**, **100.0% round-trip**, and **0 token-ID mismatches across 23,964 sentences in all 12 non-Dhivehi languages**. At tight `+4,096` budgets, two-phase `SuperBPE` slightly *worsens* cross-domain news tax (`1.51× → 1.56×`) because Wikipedia idioms displace generalizable morphemes.
6. **From-scratch neural causal LM Bits-Per-Byte validation.** Training matched 2.0M-parameter Llama-style causal Transformers from scratch across **3 random seeds × 3 matched 4,096-vocab arms** on Dhivehi Wikipedia, our `akuru` Syllable-Aligned Protected BPE (`Arm C`) lowers held-out out-of-domain NTREX-128 news BPB by **−12.31%** at equal compute (`−7.27%` at equal bytes read, 48% of compute) versus letters-only `cl100k` byte BPE (`Arm A`, which exhausts all possible merges at just `1,645 / 4,096` tokens), and **−2.82%** at equal compute (**−2.34%** at equal bytes read) versus mark-aware `o200k` byte BPE (`Arm B`), consistently across every seed (`24/24` pairwise seed wins across 8 conditions).
7. **Real pretrained `Qwen/Qwen3-0.6B-Base` embedding surgery & `0xDE` tied-head anisotropy.** Resizing real pretrained `Qwen/Qwen3-0.6B-Base` (`151,936 → 156,032 = 1219×128`, fixing both Chaudhary §V's slow `Qwen2Tokenizer` metadata trap and Qwen3's 26 `added_tokens` ID collisions), unscaled constituent-mean initialization (`mean_subword`) preserves **exact `0.0`** English original-vocab logit diff and **100.0%** English top-1 agreement while cutting held-out Dhivehi BPB from **`2.1448 → 1.7338 (−19.2%) → 1.6746 (−21.9%)`** on NTREX-128 and **`2.0702 → 1.5935 (−23.0%) → 1.5409 (−25.6%)`** on clean held-out Wikipedia (`0/20` train overlap) with just 2,560 frozen-backbone warm-up tokens. Because every Thaana codepoint shares lead byte `0xDE`, constituent means suffer 48.3% norm shrinkage (`0.5005` vs `0.9677`) and high anisotropy (`cos = 0.6786`), causing norm-matched scaling (`norm_matched_mean`) to inflate Qwen3's tied softmax denominator zero-shot (`7.99%` leaked English mass) until warm-up recovers it.
8. **Morphological alignment, orthographic integrity & −86.9% Wikipedia RAG chunking.** Across **9 canonical Dhivehi suffixes (`N = 26,944`)**, `akuru` patches achieve **99.91%** clean preservation (vs `0.00%–70.60%` for 9 frontier models) and **100.00%** syllable-clean words (`N = 128,183`, vs `0.00%–3.92%`), while cutting lossless 512-token RAG chunks over 461 Wikipedia articles from **`3,363 → 451`** (**−86.6%**, `qwen3_akuru_4096`) and **`3,363 → 440`** (**−86.9%**, `llama3_akuru_4096`). A zero-backend client-side browser sandbox (`docs/sandbox.html`, 78.6 KB) reproduces the exact `+4,096` BPE bit-for-bit across all 72,097 NTREX-128 tokens.

---

## 1. Introduction & Linguistic Background

Dhivehi (`ISO 639-3: div`) is the sole official language of the Republic of Maldives, spoken by ~400,000 people worldwide and written right-to-left in the **Thaana** script (`U+0780–U+07BF`). Linguistically an Insular Indo-Aryan sister language to Sinhala, Thaana is typologically unique among living writing systems:

- **39 base consonants (*akuru*, Unicode category `Lo`)**: 24 core letters (`U+0780–U+0797`), 14 Arabic *tiki-jehi* loanword letters (`U+0798–U+07A5`), and 1 Southern/Addu dialect retroflex nasal `ޱ` (`U+07B1`).
- **11 mandatory combining vowel/sukun signs (*fili*, Unicode category `Mn`)**: 10 vowels (`U+07A6–U+07AF`) plus *sukun* (`U+07B0`, marking vowel-less consonants and gemination). Except for prenasalized bare *noonu* (`ނ`, e.g., `ރަނގަޅު`), every consonant in ordinary Dhivehi prose carries a `Mn` *fili* mark.
- **Uniform 2-byte UTF-8 structure**: Every Thaana codepoint encodes to `[0xDE, b2]` (`b2 ∈ 0x80..0xBF`). Every `consonant + fili` syllable occupies exactly 2 Unicode codepoints and 4 UTF-8 bytes.

Because every Thaana character begins with byte `0xDE` and almost every consonant is immediately followed by an `Mn` mark, Thaana simultaneously triggers **every known failure mode** of modern BPE and SentencePiece pipelines: (i) missing `\p{M}` pre-tokenizers slice words backwards across every syllable; (ii) byte-level BPE without syllable protection greedily merges `[fili_bytes + 0xDE]` across character boundaries; (iii) zero-allocation vocabularies fall back to 2 tokens per character (4 tokens per syllable); and (iv) shared `0xDE` constituent bytes induce severe embedding anisotropy under tied LM heads.

---

## 2. Corpora, Tokenizers, and Evaluation Protocol

- **Parallel Benchmark**: Microsoft Research **NTREX-128** (Federmann et al., WMT 2022; CC-BY-SA-4.0), **1,997 human-translated parallel news sentences** across all **128 distinct languages** for the full pre-tokenization shatter atlas (`results/ntrex_shatter_atlas_128.json`), with a core 13-language cross-lingual parity & invariance subset (`eng`, `div`, `mal`, `tam`, `ben`, `nep`, `sin`, `hin`, `urd`, `arb`, `ind`, `jpn`, `zho`). All SHA-256 hashes are pinned in `data/manifest.json`.
- **Disjoint Training & Out-of-Domain Evaluation**: **3,225 substantive Dhivehi Wikipedia articles** (7.02M chars, `alakxender/wikipedia-div-thaa`), deterministically split 85/15 (`i % 7 != 0` → `wiki_dv_train.txt`, 2,764 articles, 6.07M chars; `i % 7 == 0` → `wiki_dv_eval.txt`, 461 articles, 952,846 chars). All tokenizer patches, from-scratch causal LMs, and Qwen3-0.6B embedding warm-up train strictly on `wiki_dv_train.txt`, ensuring **zero data leakage** into NTREX-128 or `wiki_dv_eval.txt`.
- **24 Production Tokenizers**: Spanning 14 labs across `tiktoken`, Hugging Face `tokenizers` 1.0, and `sentencepiece`, including 2026 releases `Qwen 3.5`, `OpenAI gpt-oss`, `GLM-5.3`, and `LFM2.5`.
- **Metrics**: Token Tax with 1,000-resample paired bootstrap 95% CIs (Petrov et al., 2023); Fertility (tokens/word); UTF-8 Byte-Split Rate; Consonant–*Fili* Syllable Split Rate; Mark-Initial Token Rate (Shahi, 2026); Rényi Efficiency $H_{2.5} / \log_2 |V_{\text{used}}|$ (Zouhar et al., 2023); 13-language Gini Coefficient (Foroutan et al., 2025); Regmi et al. (2026) training-free shatter ratio; Chaudhary (2026) 3-factor decomposition; morphological suffix preservation, orthographic edit locality, lossless RAG chunking budgets; and exact UTF-8 Bits Per Byte (BPB).

---

## 3. Pre-Tokenization Ceiling & 24-Tokenizer Audit

### 3.1 Full 128-Language NTREX-128 Shatter Atlas (Extending Regmi et al., 2026)

By Proposition 1 of Regmi et al. (2026), any BPE tokenizer $T$ whose merges stay inside pre-tokenizer chunks $P(s)$ satisfies $|T(s)| \ge |P(s)|$. Extending their 26-language FLORES-200 survey across **all 128 distinct NTREX-128 languages** (1,997 parallel sentences each; `results/ntrex_shatter_atlas_128.json`), we cleanly partition the corpus into **118 whitespace-delimited** and **10 non-whitespace** languages (`khm`, `tha`, `lao`, `mya`, `bod`, `dzo`, `jpn`, `zho-CN`, `zho-TW`, `yue`) with **128/128 (100%)** agreement between script typology and empirical whitespace density (`space_ratio >= 0.05` and `chars_per_ws_token <= 12.0`). Table 1 reports the global Top 10 by GPT-2 `\p{L}+` shatter ratio $|P_{\text{\p{L}+}}(s)| / |P_{[\text{\p{L}}\text{\p{M}}]+}(s)|$:

| All | WS | Code | Language | Script | WS? | GPT-2 Shatter | GPT-2 tok/w | `cl100k` Shatter | `cl100k`/EN | Marks (`Mn` / `Mc`) |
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

Dhivehi ranks **#1 / 118** whitespace-delimited (`6.891×`, `7.847` tok/w), **#2 / 128** globally behind only no-space Khmer (`11.000×`, ahead of no-space Thai `6.703×` and Myanmar `5.599×`), **#1 / 128** globally on `cl100k` floor vs English (`3.417×`), and **#1 / 128** globally on `Mn` share (`49.70%`, `0.0%` `Mc`). In a **controlled Semitic vocalization probe** across 10 parallel NTREX-128 sentences (exact `strip_Mn` identity verified `10/10`), everyday unedited Dhivehi (`49.6% Mn`, **`7.281×`** GPT-2 shatter, `8.738` tok/w) still shatters worse than fully vocalized Arabic (`arb_tashkeel`: `44.7% Mn`, **`6.648×`**, `7.638` tok/w; everyday `arb` `1.000×`) and pointed Hebrew (`heb_niqqud`: `44.2% Mn`, **`5.981×`**, `7.000` tok/w; everyday `heb` `1.000×`).

Under `cl100k` / `Llama 3.1` / `Qwen 3` (`[^\r\n\p{L}\p{N}]?\p{L}+`), the optional non-letter prefix captures each *fili* mark and attaches it to the *following* consonant (`"ދިވެހިރާއްޖެ"` → `['ދ', 'ިވ', 'ެހ', 'ިރ', 'ާއ', 'ްޖ', 'ެ']`). Because every pre-token is at most one mark plus one consonant, BPE exhausts every possible merge inside Dhivehi Wikipedia at only **1,645 tokens** (Section 6).

### 3.2 Five Mechanistic Failure Modes across 24 Production Tokenizers

Full 24-model numbers live in `results/benchmark.json` and `README.md`. Summary across failure regimes:

1. **100% Byte-Fallback Explosion (15 of 22 lossless models, `9.13×–10.95×`, Rényi `0.214–0.261`)**: `GPT-4o / o3 (o200k)` (`10.95×`), `OpenAI gpt-oss` (`10.95×`), `GPT-2` (`10.89×`), `GPT-4 (cl100k)` / `Llama 3.1` / `Phi-4` / `OLMo 2` / `GLM-5.3` (`10.87×`), `DeepSeek-V3` (`10.82×`), `Mistral Nemo` (`10.54×`), `LFM2.5` (`10.46×`), `SmolLM2` (`10.41×`), `BLOOM` (`10.10×`), `Mistral v0.3` (`9.76×`), and Indic `Sarvam-1` (`9.13×`). All have **0 valid Thaana tokens** and **100.0% UTF-8 byte splits**.
2. **Consonant–*Fili* Asymmetry (`Qwen 2.5` & `Qwen 3`, `9.99×`, Rényi `0.287`)**: 8 intact bare consonants, 0 *fili* marks (`85.4%` UTF-8 splits, `100.0%` syllable splits), caused by missing `\p{M}`.
3. **Cross-Character `0xDE` UTF-8 Straddling (`Llama 4`, `4.96×`, Rényi `0.629`)**: Fixes `\p{M}`, but raw byte-level BPE learns 12 invalid `0xDE`-straddling tokens (`0xDE A8 DE`), leaving **73.4%** of emitted tokens as invalid partial UTF-8 and **98.0%** of syllables broken.
4. **Character-Level Syllabic Shattering (`mT5` `3.18×`, `Gemma 3` `3.63×`, `Qwen 3.5` `4.78×`, `Gemma 2` `5.73×`)**: Near-zero UTF-8 byte splits (`0.0%–5.4%`), yet **61.3%–100.0%** of syllables remain broken and **39.1%–44.1%** of emitted tokens begin with a detached `Mn` *fili* mark.
5. **Silent `<unk>` Erasure (`XLM-RoBERTa` `1.20×`, `NLLB-200` `1.77×`)**: **0.0%** exact round-trip; `95,634` and `135,052` `<unk>` tokens on the 461-article Wikipedia eval set.

### 3.3 13-Language Cross-Lingual Gini Inequality

Gini coefficients across all 13 NTREX-128 languages confirm that vocabulary expansion without low-resource script coverage worsens relative inequality: `Gemma 3` (`0.1982`) < `Llama 4` (`0.2737`) < `Qwen 3.5` (`0.2806`) < `GPT-4 cl100k` (`0.3441`) < **`GPT-4o o200k` (`0.3587`)** < `Qwen 3` (`0.3704`) < `DeepSeek-V3` (`0.3807`) < `GLM-5.3` (`0.4018`) < `Llama 3.1` (`0.4141`) < `Sarvam-1` (`0.4383`) < `Mistral Nemo` (`0.4544`).

---

## 4. Live Hugging Face Hub Ecosystem Census

Auditing deployed Hugging Face models (December 2026 live snapshot, `results/hf_census.json`):

- **Deployed Dhivehi / Thaana NLP Models (`34` text models with `tokenizer.json`)**:
  - **7 / 34 (`20.6%`)** suffer **silent `<unk>` erasure** (`rt = False`), including `nomic-ai/nomic-embed-text-v2-moe` (explicitly tagged `dv`, yet erases every Dhivehi word in `"ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ."` to `<unk>`).
  - **14 / 34 (`41.2%`)** are **heavily fragmented** (`27–34` tokens on a 3-word sentence), including `shahukareem/dhivehi-roberta-base` (32 tokens — inherited HuggingFace's default `ByteLevel(use_regex=True)` letters-only pre-tokenizer!) and `olaverse/MIST-QG-1.1` (34 tokens).
  - **2 / 34 (`5.9%`)** fall back to **100% raw UTF-8 bytes** (67 tokens for 67 bytes).
  - Only **11 / 34 (`32.4%`)** are efficient (`google/madlad400-*` at 13 tokens and `alakxender`'s custom Dhivehi T5 models at 5 tokens).
- **Top Text-Generation Models (`70` classified via 512 KB HTTP Range requests)**: **65.7%** of repositories and **72.7%** of 30-day downloads still ship a letters-only `\p{L}+` pre-tokenizer (closely matching Regmi et al.'s August 2026 census of `63.3%` / `72.5%`), while only **22.9%** use a mark-aware regex.

---

## 5. Native Hugging Face Repairs, Ablations & Stress Tests

### 5.1 Zero-Wrapper Native `tokenizer.json` Construction (`Qwen3-8B` & `Llama-3.1-8B`)

We modify only the base regex to admit **Thaana *fili* marks (`[\u07A6-\u07B0]`)** (not all `\p{M}`), and append Ranked Protected Blocks directly to the native BPE merge table:
- **Block 0** (56–64 merges): assembles every missing Thaana codepoint (`0xDE + 0x80..0xBF`).
- **Block 1** (429 merges): assembles **100.00% of all 39 × 11 canonical `consonant + fili` syllables**.
- **Block 2** (~3,611 merges): learns syllable-aligned Dhivehi merges on `wiki_dv_train.txt`, banning any merge without a Thaana character.

Loaded directly through stock `tokenizers.Tokenizer.from_file(...)`:

| Model | Base Tax → Patched Tax | Fertility | UTF-8 Spl | Syl Spl | Mark-Init | Rényi ($H_{2.5}$) | 12-Lang Diffs (23,964 sents) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen 3 + akuru (+4,096)** | `9.99× → 1.49×` | `2.33` | `0.00%` | `0.00%` | `0.09%` ¹ | `0.713` | **`0 / 23,964`** |
| **Llama 3.1 + akuru (+4,096)** | `10.87× → 1.50×` | `2.34` | `0.00%` | `0.00%` | `0.09%` ¹ | `0.709` | **`0 / 23,964`** |

¹ Exact `70 / 78,935` tokens = the 70 orphaned-*fili* typos in source NTREX-128 `div.txt`; `0.000%` on well-formed Thaana syllables.

### 5.2 Controlled Ablation, Data-Mixture Sweep & Honest SuperBPE Finding

- **Pre-tokenizer ablation (+4,096 tokens, held-out NTREX-128)**: `cl100k` regex (no `\p{M}`) + byte BPE = `3.24×` (**100.00% syllable splits**); `o200k` regex (`+\p{M}`) + byte BPE = `1.66×` (**33.82% syllable splits**, **6.29% invalid UTF-8**); `akuru` Protected BPE = **`1.51×`** (**0.00% byte/syllable splits**, **0.00% invalid UTF-8**).
- **Regmi §4 data-mixture sweep (`5% → 95%` Dhivehi)**: Letters-only fertility moves only **−4.8%** (`5.22 → 4.97`, trapped at its `4.94` floor), while mark-aware fertility drops **−35.0%** (`4.03 → 2.62`).
- **Two-phase SuperBPE (`+3,584` within-word + `512` cross-space superwords)**: Remains 100% lossless with 0% splits, but *increases* held-out NTREX-128 news tax (`1.51× → 1.56×`, Rényi `0.653`) as Wikipedia-specific phrases (`ވަނަ އަހަރު`, `ވަނަ ދުވަހެވެ`) displace generalizable within-word morphemes at tight budgets.
- **5-Category Orthographic Stress Test** (`results/robustness.json`): Across Maldivian English–Dhivehi code-switching, Arabic *tiki-jehi* loanwords, Addu Southern `ޱ` (`U+07B1`), Thaana punctuation (`، ؛ ؟`), and 10% dropped-*fili* typing noise, both native HF patches achieve **0.0% UTF-8 splits**, **0.0% syllable splits**, **100.0% round-trip**, and **3.2×–7.0× fewer tokens** than `o200k_base`.

---

## 6. From-Scratch Neural Causal LM Validation (Bits Per Byte)

To test whether `akuru`'s compression and syllable-integrity guarantees translate into better language modeling (not merely lower token counts; Schmidt et al., 2024; Shahi, 2026), we trained identical **2.0M-parameter** Llama-style causal Transformers (`MiniLlamaLM`: 4 layers, $d=192$, 4 heads, SwiGLU $d_{\text{ff}}=512$, RMSNorm, tied embeddings, `vocab_size = 4,096`) from scratch across **3 independent seeds (`42, 43, 44`)** for **250 steps** (`512,000` training tokens) on `wiki_dv_train.txt` across three matched 4,096-vocab arms:

- **Arm A (`arm_a_no_pM`)**: `cl100k` letters-only regex + byte BPE (exhausts all possible merges at **`1,645 / 4,096`** tokens; `3.270 B/tok`).
- **Arm B (`arm_b_with_pM`)**: `o200k` mark-aware regex + byte BPE (`4,096` tokens; `6.496 B/tok`).
- **Arm C (`arm_c_akuru`)**: `akuru` Syllable-Aligned Protected-Block BPE (`4,096` tokens; `6.826 B/tok`).

We evaluate exact tokenizer-invariant **UTF-8 Bits Per Byte (BPB)** on held-out `wiki_dv_eval.txt` and out-of-domain NTREX-128 news at both **Equal Training Tokens** (step 250) and **Equal Training Bytes Read** (Arm B step 126, Arm C step 120 = **48% of Arm A's compute**), applying Shahi's (2026) strict decision rule (all 3 seeds same sign and $|\text{mean}| > \text{std}$):

| Arm (all 2.0M params, 3-seed mean ± std) | Learned $|V|$ | B/tok | Eq-Tokens Wiki BPB ↓ | Eq-Tokens NTREX BPB ↓ | Eq-Bytes Wiki BPB ↓ | Eq-Bytes NTREX BPB ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **Arm A**: `cl100k` (no `\p{M}`) byte BPE | 1,645 | 3.27 | `2.1040 ± 0.1537` | `1.5484 ± 0.0890` | `2.1040 ± 0.1537` *(s=250)* | `1.5484 ± 0.0890` *(s=250)* |
| **Arm B**: `o200k` (`+\p{M}`) byte BPE | 4,096 | 6.50 | `1.8745 ± 0.0040` | `1.3972 ± 0.0069` | `1.9817 ± 0.0102` *(s=126)* | `1.4702 ± 0.0113` *(s=126)* |
| **Arm C**: **`akuru` Protected BPE** | **4,096** | **6.83** | **`1.8341 ± 0.0154`** | **`1.3579 ± 0.0057`** | **`1.9651 ± 0.0143`** *(s=120)* | **`1.4358 ± 0.0028`** *(s=120)* |

**Pre-registered paired seed verdicts (`Arm C` vs `Arm A` / `Arm B`)**:
- `Arm C` vs `Arm A` (equal tokens): **−12.83%** Wiki BPB (`arm_c_akuru_better`), **−12.31%** NTREX BPB (`arm_c_akuru_better`).
- `Arm C` vs `Arm A` (equal bytes, 48% compute): **−7.27%** NTREX BPB (`arm_c_akuru_better`), **−6.60%** Wiki BPB (all 3 seeds negative, `[-0.320, -0.043, -0.054]`, conservative rule marks `no_measurable_difference` due to Arm A seed-42 variance).
- **`Arm C` vs `Arm B` (equal tokens)**: **−2.16%** Wiki BPB (`arm_c_akuru_better`), **−2.82%** NTREX BPB (`arm_c_akuru_better`, seed diffs `[-0.0402, -0.0400, -0.0378]`).
- **`Arm C` vs `Arm B` (equal bytes, 95% of Arm B compute)**: **−0.84%** Wiki BPB (`arm_c_akuru_better`), **−2.34%** NTREX BPB (`arm_c_akuru_better`, seed diffs `[-0.0399, -0.0393, -0.0239]`).

Unlike Devanagari (where Shahi 2026 found protected letter units indistinguishable from plain `+\p{M}` byte BPE), **protecting Thaana syllables delivers a consistent 2.3%–2.8% out-of-domain BPB gain over mark-aware byte BPE at both equal compute and equal bytes read**, because Thaana's 49.7% `Mn` density makes raw byte-level BPE uniquely vulnerable to `0xDE` boundary straddling.

---

## 7. Real Pretrained `Qwen/Qwen3-0.6B-Base` Embedding Surgery & HF Loading Pitfalls

To verify that `akuru`'s native Hugging Face patch transfers cleanly onto a real pretrained multilingual LLM without degrading English, we perform embedding surgery directly on pretrained **`Qwen/Qwen3-0.6B-Base`** (`Qwen3ForCausalLM`, 28 layers, $d=1024$, GQA 16/8, tied embeddings, sanity check `"The capital of France is"` → `" Paris"` $p=0.3438$; `results/embed_init.json`).

### 7.1 Two Production Hugging Face Loading Pitfalls Fixed

1. **Chaudhary (2026) §V slow-tokenizer metadata trap**: Upstream `Qwen/Qwen3-0.6B-Base` ships `"tokenizer_class": "Qwen2Tokenizer"` in `tokenizer_config.json`, which silently routes `AutoTokenizer` through the slow Python class and bypasses a patched `tokenizer.json`. `build_safe_tokenizer_config` explicitly sets `"tokenizer_class": "PreTrainedTokenizerFast"`.
2. **Qwen3 `added_tokens` ID displacement trap**: Qwen3 stores 26 special tokens (`<|endoftext|>`=`151643`..`151668`) outside `model.vocab` while padding `config.vocab_size = 151936`. Appending BPE merges directly after `151642` collides with all 26 special rows (displacing `<|endoftext|>` to `155739`). `align_patch_tokenizer_for_model` pins special + reserved pad slots (`151643..151935`) and places the `+4,096` Thaana tokens at `151936..156031` (`156,032 = 1,219 × 128` tensor-core aligned, `0/4,096` constituent byte mismatches, median `9.0` / mean `10.24` base tokens per new token).

### 7.2 Embedding Initialization Comparison, Exact English Logit Preservation & `0xDE` Anisotropy

We compare three initialization strategies (`mean_subword`, `norm_matched_mean`, `random_normal`) zero-shot (ZS) and after just **2,560 warm-up tokens** (20 steps × $B=2$ × $T=64$, momentum SGD `lr 0.025 → 0.005`, training *only* new rows `151936..156031` on `wiki_dv_train.txt` while freezing all 28 layers and rows `0..151935`). Held-out evaluation uses exact same UTF-8 bytes with `BOS=<|endoftext|>=151643` across 30 NTREX-128 English sentences (`3,421B`, 714 positions), 20 NTREX-128 Dhivehi sentences (`5,206B`, `6.821×` compression), and 20 clean Thaana-majority (`>=75%`, mean `94.9%`) held-out Wikipedia paragraphs (`4,748B`, `6.760×` compression, **`0/20`** verbatim overlap with full `wiki_dv_train.txt` and `ntrex128/div.txt`):

| Strategy | EN Orig-Logit Diff | EN Top-1 (ZS → PW) | EN BPB (ZS → PW) | NTREX DV BPB (ZS → PW) | Clean Wiki DV BPB (ZS → PW) | Init L2 / Cos |
|---|---:|---:|---:|---:|---:|---:|
| `R0_base` (unpatched) | — | 100.0% | `1.2575` | `2.1448` | `2.0702` | `0.9677` / `0.0342` |
| **`mean_subword`** | **`0.0`** | **`100.0% → 100.0%`** | **`1.2575 → 1.2575`** | **`1.7338 (−19.2%) → 1.6746 (−21.9%)`** | **`1.5935 (−23.0%) → 1.5409 (−25.6%)`** | `0.5005` / `0.6786` |
| `norm_matched_mean` | `0.0` | `87.4% → 92.9%` | `1.2915 → 1.2736` | `2.1388 (−0.3%) → 2.0446 (−4.7%)` | `2.1248 (+2.6%) → 2.0203 (−2.4%)` | `0.9677` / `0.6786` |
| `random_normal` | `0.0` | `99.4% → 99.4%` | `1.2599 → 1.2598` | `3.1176 (+45.4%) → 3.1611 (+47.4%)` | `2.8254 (+36.5%) → 2.8254 (+36.5%)` | `0.9663` / `0.0002` |

All three strategies maintain **exact `0.0`** `max_abs_orig_logit_diff` on original rows `0..151935` both zero-shot and post-warmup. Crucially, because 50% of constituent Thaana UTF-8 bytes are shared lead byte `0xDE`, constituent-mean embeddings undergo **48.3% L2 norm shrinkage** (`0.5005` vs base median `0.9677`) and exhibit **high anisotropy** (mean pairwise cosine `0.6786` vs base `0.0342`). Rescaling those anisotropic vectors up by `1.93×` under Qwen3's tied LM head (`norm_matched_mean`) inflates the shared softmax denominator zero-shot (`7.99%` leaked English mass, KL `0.1129` nats, which warm-up halves to `4.17%`), whereas unscaled **`mean_subword`** keeps English leaked mass at **`0.0078%`** (KL `7.79e-5` nats, `100.0%` top-1) while cutting held-out Dhivehi BPB by **−19.2% / −23.0%** zero-shot and **−21.9% / −25.6%** after 2,560 warm-up tokens.

---

## 8. Dhivehi Morphology, Orthographic Corruption, RAG Budget Audit & Live Sandbox

To measure practical downstream impact beyond fertility (`results/morph_bench.json`), we evaluate **11 models** (9 frontier tokenizers + native HF `qwen3_akuru_4096` and `llama3_akuru_4096`) on identical denominators across three tasks:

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

- **Morphological suffix alignment (`N = 26,944` across 9 canonical suffixes `-ތަކުގެ`, `-އަކުން`, `-އެވެ`, `-ތައް`, `-ގައި`, `-އަށް`, `-އިން`, `-އެއް`, `-ގެ`)**: Both `akuru` patches achieve **99.91%** clean preservation (`0.00%` shattered), versus **0.00%** for 6 frontier tokenizers, **39.07%** for `gemma3`, **44.07%** for `qwen35` (`0.0%` on all 8 multi-syllable suffixes), and **70.60%** for `mt5`.
- **Orthographic corruption & compression-vs-locality trade-off**: Across **128,183** Thaana words, `akuru` attains **100.00%** syllable-clean words (vs `0.00%–3.92%`). On interior *fili* substitution (`N = 10,792` unique ≥3-syllable NTREX-128 words), `llama4` exhibits **91.4% backwards-slice inversion** (`97.3%` right-consonant bleed vs `5.9%` own-consonant coupling, and `96.1%` cross-boundary shatter on suffix stripping across `N = 3,008` inflected pairs). `akuru` achieves **0.0%** backwards-slice inversion and **100.0%** own-consonant coupling (and `100.00%` structurally clean suffix-stripping edits), while explicitly documenting BPE's compression-vs-edit-locality trade-off (`35.7%` all-unchanged / `28.0%` other-syllable token change at `3.28` tok/word, versus `0.0%` trivially for raw byte-fallback models at `19.05–21.49` tok/word).
- **Wikipedia RAG budget audit (461 articles, 105,916 words, lossless word-boundary chunking)**: 512-token chunks drop from **`3,363 → 451`** (**−86.6% / 7.46×**, `qwen3_akuru_4096`) and **`3,363 → 440`** (**−86.9% / 7.64×**, `llama3_akuru_4096`), raising median chunk capacity from `30.0` words (`0.14` articles) to `236.0–242.0` words (`1.02–1.05` full articles); 4,096-token chunks drop `414 → 57 / 55` (`−86.2% / −86.7%`) and 32,768-token chunks drop `52 → 8 / 7` (`−84.6% / −86.5%`).
- **Zero-backend live browser sandbox (`docs/sandbox.html`)**: Packs all 4,096 `akuru` tokens (494 base atoms + 3,602 uint16 merges in 19,212 Base64 chars) into a 78.6 KB standalone HTML app, cross-validated bit-for-bit against Python across all **72,097** NTREX-128 tokens (`1,997` sentences, `33,288` words, `100.0%` exact match).

---

## 9. Limitations

1. **Full-parameter continued pretraining scale**: While Section 6 validates from-scratch 2.0M-parameter models across 3 seeds and Section 7 validates real pretrained `Qwen/Qwen3-0.6B-Base` weights under frozen-backbone embedding warm-up, large-scale full-parameter continued pretraining of `Qwen3-8B` / `Llama-3.1-8B` on multi-hundred-million-token Dhivehi corpora remains important future work.
2. **Corpus size & domain**: Training data for our patches comes from Dhivehi Wikipedia (6.07M chars). Incorporating Maldivian news, parliamentary transcripts, and literary corpora would further reduce out-of-domain fertility.
3. **Translated parallel text**: NTREX-128 is human-translated from English newswire; native Dhivehi Wikipedia OOD validation (`4.15–4.25` chars/token vs `0.56` on `o200k`) and clean held-out Wikipedia BPB (`−25.6%` on `Qwen3-0.6B-Base`) confirm the gains hold on native prose.

---

## References

- Chaudhary, A. (2026). *Merge-Based Vocabulary Extension Stalls at the Pre-Tokenizer: An English-Preserving Repair for Nepali, Tested in Continued Pretraining.* arXiv:2610.33016.
- Darshana, K. (2026). *Separate Before You Compress: The WWHO Tokenization Architecture.* arXiv:2603.25309.
- Federmann, C., Kocmi, T., & Xin, Y. (2022). *NTREX-128 — News Test References for MT Evaluation of 128 Languages.* WMT 2022.
- Foroutan, N., et al. (2025). *Cross-lingual tokenization fairness and Gini metrics.* See also arXiv:2606.15044 (2026).
- Gee, L., Zugarini, A., Rigutini, L., & Torroni, P. (2022). *Fast Vocabulary Transfer for Language Model Compression.* EMNLP 2022 Industry Track.
- Liu, A., et al. (2025). *SuperBPE: Space Travel for Language Models.* COLM 2025. See also *Faster Superword Tokenization*, COLM 2026 (arXiv:2604.05192).
- Petrov, A., La Malfa, E., Torr, P. H. S., & Bibi, A. (2023). *Language Model Tokenizers Introduce Unfairness Between Languages.* NeurIPS 2023.
- Regmi, S., Pudasaini, S., & Pun, C. P. (2026). *Vowel Signs Are Not Letters: A Pre-tokenization Ceiling on Multilingual Tokenizer Fertility.* arXiv:2608.26449.
- Shahi, S. B. (2026). *Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units, Tested at the Model Level.* arXiv:2612.03368.
- Velayuthan, M., & Sarveswaran, K. (2025). *Egalitarian Language Representation in Language Models: It All Begins with Tokenizers.* COLING 2025.
- Zouhar, V., Meister, C., Gastaldi, J. L., Du, L., Sachan, M., & Cotterell, R. (2023). *Tokenization and the Noiseless Channel.* ACL 2023.
