# Every Consonant Has a Mark: The Pre-Tokenization Ceiling, Byte-Straddling Trap, and Model-Level Cost of Dhivehi (Thaana) Tokenization in Frontier LLMs

**Raidh Shaaz Waleed**  
ORCID: [0009-0003-8360-7835](https://orcid.org/0009-0003-8360-7835)  
Code, data manifest, interactive explorer, and native Hugging Face patches: [github.com/raidwaleed/akuru](https://github.com/raidwaleed/akuru) · [raidwaleed.github.io/akuru](https://raidwaleed.github.io/akuru/)  
Date: December 23, 2026 · Version: 0.3.0

---

## Abstract

Recent 2026 audits of multilingual tokenization (Regmi et al., 2026; Chaudhary, 2026; Shahi, 2026) have shown that letters-only pre-tokenizer regular expressions (`\p{L}+`, omitting Unicode combining marks `\p{M}`) impose a training-free fertility ceiling on abugida scripts. Because Meta's 204-language FLORES-200 benchmark omits **Dhivehi** (the national language of the Maldives, written right-to-left in the **Thaana** script, `U+0780–U+07BF`), Thaana has remained invisible to these surveys.

We present **`akuru`** (އަކުރު), a comprehensive audit, theoretical analysis, drop-in repair, and from-scratch neural language-model validation for Dhivehi tokenization across **24 production LLM tokenizers**, **13 parallel languages** from Microsoft Research's NTREX-128 (1,997 sentences), **461 held-out Dhivehi Wikipedia articles**, and a live **Hugging Face Hub census** of deployed Dhivehi models. We establish six main findings:

1. **World-record pre-tokenization shatter ceiling.** Unlike Brahmic abugidas (which carry an unmarked inherent vowel `/a/`) or Semitic abjads (which omit diacritics in ordinary prose), Thaana has **no inherent vowel** and requires a mandatory `Mn` combining mark (*fili* or *sukun*) on nearly every consonant (**49.7%** combining-mark share). Under GPT-2's `\p{L}+` pre-tokenizer, Dhivehi shatters at **6.89×** (**7.85 tokens/word** training-free floor) — exceeding **Malayalam (6.06×)**, **Tamil (5.80×)**, **Bengali (4.01×)**, **Nepali (3.93×)**, **Sinhala (3.42×)**, and **Hindi (2.92×)** on identical NTREX-128 sentences.
2. **A 10.95× Token Tax and worsening cross-lingual Gini inequality.** Fifteen of 22 lossless frontier tokenizers — including `GPT-4o / o3 (o200k)`, `OpenAI gpt-oss`, `DeepSeek-V3`, `Llama 3.1`, `Mistral Nemo`, `GLM-5.3`, `LFM2.5`, `Phi-4`, `OLMo 2`, and Indic `Sarvam-1` — contain **0 valid Thaana tokens** and fragment **100.0%** of Thaana characters into raw UTF-8 bytes (`9.13×–10.95×`). Upgrading OpenAI's `cl100k → o200k` cut 11 peer languages while stranding Dhivehi at `10.95×`, *increasing* 13-language Gini inequality (`0.3441 → 0.3587`). Meanwhile `XLM-RoBERTa` (`1.20×`) and `NLLB-200` (`1.77×`) achieve falsely low token counts via **0.0% round-trip `<unk>` erasure**.
3. **Ecosystem exposure.** In a live Hugging Face Hub census, **67.6% (23/34)** of deployed Dhivehi text models with `tokenizer.json` are fragmented (`41.2%`), raw byte-fallback (`5.9%`), or silently erasing Dhivehi into `<unk>` (`20.6%`, including `nomic-ai/nomic-embed-text-v2-moe`), while **65.7%** of top text-generation repositories (**72.7%** of 30-day downloads) still ship a letters-only pre-tokenizer.
4. **Natural experiment (`Qwen 3 → Qwen 3.5`) & Llama 4's `0xDE` trap.** Adding `\p{M}` in `Qwen 3.5` (2026) cut Dhivehi's tax from `9.99× → 4.78×` (Rényi efficiency `0.287 → 0.681`), yet still left `76.6%` syllable splits and `39.1%` mark-initial tokens. `Llama 4` (`4.96×`) fixes `\p{M}`, but raw byte-level BPE greedily merges `[fili + 0xDE]` across character boundaries, emitting **73.4% invalid partial UTF-8 tokens**.
5. **Zero-wrapper native Hugging Face repairs with exact 12-language invariance.** Combining script-specific regex repair (`[\u07A6-\u07B0]` only; Chaudhary, 2026) with Ranked Protected Blocks inside native BPE merges (Shahi, 2026) — exploiting Thaana's tiny finite syllable inventory (**39 × 11 = 429** syllables for **100.00% zero-breakage coverage**) — cuts `Qwen 3` from **`9.99× → 1.49×`** and `Llama 3.1` from **`10.87× → 1.50×`** with **0.00% UTF-8 splits**, **0.00% syllable splits**, **100.0% round-trip**, and **0 token-ID mismatches across 23,964 sentences in all 12 non-Dhivehi languages**. At tight `+4,096` budgets, two-phase `SuperBPE` slightly *worsens* cross-domain news tax (`1.51× → 1.56×`) because Wikipedia idioms displace generalizable morphemes.
6. **Model-level Bits-Per-Byte validation.** Training matched 2.0M-parameter Llama-style causal Transformers from scratch across **3 random seeds × 3 matched 4,096-vocab arms** on Dhivehi Wikipedia, our `akuru` Syllable-Aligned Protected BPE (`Arm C`) lowers held-out out-of-domain NTREX-128 news BPB by **−12.31%** at equal compute (`−7.27%` at equal bytes read, 48% of compute) versus letters-only `cl100k` byte BPE (`Arm A`, which exhausts all possible merges at just `1,645 / 4,096` tokens), and **−2.82%** at equal compute (**−2.34%** at equal bytes read) versus mark-aware `o200k` byte BPE (`Arm B`), consistently across every seed (`24/24` pairwise seed wins across 8 conditions).

---

## 1. Introduction & Linguistic Background

Dhivehi (`ISO 639-3: div`) is the sole official language of the Republic of Maldives, spoken by ~400,000 people worldwide and written right-to-left in the **Thaana** script (`U+0780–U+07BF`). Linguistically an Insular Indo-Aryan sister language to Sinhala, Thaana is typologically unique among living writing systems:

- **39 base consonants (*akuru*, Unicode category `Lo`)**: 24 core letters (`U+0780–U+0797`), 14 Arabic *tiki-jehi* loanword letters (`U+0798–U+07A5`), and 1 Southern/Addu dialect retroflex nasal `ޱ` (`U+07B1`).
- **11 mandatory combining vowel/sukun signs (*fili*, Unicode category `Mn`)**: 10 vowels (`U+07A6–U+07AF`) plus *sukun* (`U+07B0`, marking vowel-less consonants and gemination). Except for prenasalized bare *noonu* (`ނ`, e.g., `ރަނގަޅު`), every consonant in ordinary Dhivehi prose carries a `Mn` *fili* mark.
- **Uniform 2-byte UTF-8 structure**: Every Thaana codepoint encodes to `[0xDE, b2]` (`b2 ∈ 0x80..0xBF`). Every `consonant + fili` syllable occupies exactly 2 Unicode codepoints and 4 UTF-8 bytes.

Because every Thaana character begins with byte `0xDE` and almost every consonant is immediately followed by an `Mn` mark, Thaana simultaneously triggers **every known failure mode** of modern BPE and SentencePiece pipelines: (i) missing `\p{M}` pre-tokenizers slice words backwards across every syllable; (ii) byte-level BPE without syllable protection greedily merges `[fili_bytes + 0xDE]` across character boundaries; and (iii) zero-allocation vocabularies fall back to 2 tokens per character (4 tokens per syllable).

---

## 2. Corpora, Tokenizers, and Evaluation Protocol

- **Parallel Benchmark**: Microsoft Research **NTREX-128** (Federmann et al., WMT 2022; CC-BY-SA-4.0), **1,997 human-translated parallel news sentences** across **13 languages**: English (`eng`), Dhivehi (`div`), Malayalam (`mal`), Tamil (`tam`), Bengali (`ben`), Nepali (`nep`), Sinhala (`sin`), Hindi (`hin`), Urdu (`urd`), Arabic (`arb`), Indonesian (`ind`), Japanese (`jpn`), and Chinese (`zho`). All SHA-256 hashes are pinned in `data/manifest.json`.
- **Disjoint Training & Out-of-Domain Evaluation**: **3,225 substantive Dhivehi Wikipedia articles** (7.02M chars, `alakxender/wikipedia-div-thaa`), deterministically split 85/15 (`i % 7 != 0` → `wiki_dv_train.txt`, 2,764 articles, 6.07M chars; `i % 7 == 0` → `wiki_dv_eval.txt`, 461 articles, 952,846 chars). All tokenizer patches and causal LMs train strictly on `wiki_dv_train.txt`, ensuring **zero data leakage** into NTREX-128 or `wiki_dv_eval.txt`.
- **24 Production Tokenizers**: Spanning 14 labs across `tiktoken`, Hugging Face `tokenizers` 1.0, and `sentencepiece`, including 2026 releases `Qwen 3.5`, `OpenAI gpt-oss`, `GLM-5.3`, and `LFM2.5`.
- **Metrics**: Token Tax with 1,000-resample paired bootstrap 95% CIs (Petrov et al., 2023); Fertility (tokens/word); UTF-8 Byte-Split Rate; Consonant–*Fili* Syllable Split Rate; Mark-Initial Token Rate (Shahi, 2026); Rényi Efficiency $H_{2.5} / \log_2 |V_{\text{used}}|$ (Zouhar et al., 2023); 13-language Gini Coefficient (Foroutan et al., 2025); Regmi et al. (2026) training-free shatter ratio; Chaudhary (2026) 3-factor decomposition; and exact UTF-8 Bits Per Byte (BPB).

---

## 3. Pre-Tokenization Ceiling & 24-Tokenizer Audit

### 3.1 World-Record Training-Free Shatter Ceiling (Extending Regmi et al., 2026)

By Proposition 1 of Regmi et al. (2026), any BPE tokenizer $T$ whose merges stay inside pre-tokenizer chunks $P(s)$ satisfies $|T(s)| \ge |P(s)|$. Table 1 computes the training-free shatter ratio $|P_{\text{\p{L}+}}(s)| / |P_{[\text{\p{L}}\text{\p{M}}]+}(s)|$ across 13 parallel NTREX-128 languages:

| Language | Script | `Mn`/`Mc` Share | GPT-2 `\p{L}+` Shatter | GPT-2 Floor (tok/w) | `[\p{L}\p{M}]+` Floor | `cl100k` Floor vs EN |
|---|---|---:|---:|---:|---:|---:|
| **Dhivehi (`div`)** | **Thaana** | **49.7%** | **6.89×** | **7.85** | 1.14 | **3.42×** |
| Malayalam (`mal`) | Malayalam | 40.9% | 6.06× | 7.39 | 1.22 | 3.19× |
| Tamil (`tam`) | Tamil | 41.2% | 5.80× | 6.97 | 1.20 | 3.00× |
| Bengali (`ben`) | Bengali | 37.6% | 4.01× | 4.59 | 1.14 | 2.38× |
| Nepali (`nep`) | Devanagari | 36.8% | 3.93× | 4.50 | 1.15 | 2.66× |
| Sinhala (`sin`) | Sinhala | 34.8% | 3.42× | 4.17 | 1.22 | 2.44× |
| Hindi (`hin`) | Devanagari | 30.8% | 2.92× | 3.25 | 1.11 | 2.64× |
| Arabic (`arb`) | Arabic (unvocalized) | 1.8% | 1.06× | 1.20 | 1.13 | 0.93× |
| English / Urdu / ID | Latin / Nastaliq | 0.0% | 1.00× | 1.08–1.17 | identical | 0.95–1.20× |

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

## 7. Limitations

1. **Model scale**: Our from-scratch causal LM validation uses 2.0M-parameter models trained on 512k tokens on CPU. Scaling to 100M–1B+ parameters and continued pretraining of `Qwen3-8B` / `Llama-3.1-8B` with our released `tokenizer.json` patches remains important future work (noting Chaudhary 2026's finding that small-budget continued pretraining with vocabulary extension requires careful learning-rate and embedding-initialization tuning).
2. **Corpus size & domain**: Training data for our patches comes from Dhivehi Wikipedia (6.07M chars). Incorporating Maldivian news, parliamentary transcripts, and literary corpora would further reduce out-of-domain fertility.
3. **Translated parallel text**: NTREX-128 is human-translated from English newswire; native Dhivehi Wikipedia OOD validation (`4.15–4.25` chars/token vs `0.56` on `o200k`) confirms the gains hold on native prose.

---

## References

- Chaudhary, A. (2026). *Merge-Based Vocabulary Extension Stalls at the Pre-Tokenizer: An English-Preserving Repair for Nepali, Tested in Continued Pretraining.* arXiv:2610.33016.
- Darshana, K. (2026). *Separate Before You Compress: The WWHO Tokenization Architecture.* arXiv:2603.25309.
- Federmann, C., Kocmi, T., & Xin, Y. (2022). *NTREX-128 — News Test References for MT Evaluation of 128 Languages.* WMT 2022.
- Foroutan, N., et al. (2025). *Cross-lingual tokenization fairness and Gini metrics.* See also arXiv:2606.15044 (2026).
- Liu, A., et al. (2025). *SuperBPE: Space Travel for Language Models.* COLM 2025. See also *Faster Superword Tokenization*, COLM 2026 (arXiv:2604.05192).
- Petrov, A., La Malfa, E., Torr, P. H. S., & Bibi, A. (2023). *Language Model Tokenizers Introduce Unfairness Between Languages.* NeurIPS 2023.
- Regmi, S., Pudasaini, S., & Pun, C. P. (2026). *Vowel Signs Are Not Letters: A Pre-tokenization Ceiling on Multilingual Tokenizer Fertility.* arXiv:2608.26449.
- Shahi, S. B. (2026). *Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units, Tested at the Model Level.* arXiv:2612.03368.
- Velayuthan, M., & Sarveswaran, K. (2025). *Egalitarian Language Representation in Language Models: It All Begins with Tokenizers.* COLING 2025.
- Zouhar, V., Meister, C., Gastaldi, J. L., Du, L., Sachan, M., & Cotterell, R. (2023). *Tokenization and the Noiseless Channel.* ACL 2023.
