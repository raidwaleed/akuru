# akuru · އަކުރު

**Measuring and fixing how large-language-model tokenizers treat Dhivehi (ދިވެހި / Thaana script).**

**Live interactive explorer:** https://raidwaleed.github.io/akuru/

Dhivehi is the national language of the Maldives, written right-to-left in **Thaana** (`U+0780–U+07BF`), an abugida where nearly every consonant (*akuru*, Unicode category `Lo`) carries a mandatory vowel or *sukun* mark (*fili*, Unicode category `Mn`). Every Thaana codepoint encodes to 2 UTF-8 bytes (`0xDE 0x80..0xBF`), so every syllable occupies 4 UTF-8 bytes.

`akuru` benchmarks **20 production LLM tokenizers** across **1,997 human-translated parallel sentences** from Microsoft Research's [NTREX-128](https://github.com/MicrosoftTranslator/NTREX) (`div` vs `eng`, plus 9 regional/script peers) and **461 held-out Dhivehi Wikipedia articles** (952,846 chars), uncovers the exact architectural bugs behind the **Dhivehi Token Tax**, and ships a **lossless, syllable-aligned BPE vocabulary patch** that eliminates it with zero English regression.

*(Note: Meta's 204-language FLORES-200 benchmark omits Dhivehi entirely, which is why NTREX-128 is used for parallel evaluation.)*

---

## Headline findings

1. **A 10.95× Token Tax on GPT-4o / o3 (`o200k_base`).**
   When OpenAI doubled its vocabulary from `cl100k_base` (100k) to `o200k_base` (200k), it cut Bengali from `5.65× → 1.67×`, Hindi from `4.91× → 1.62×`, Sinhala from `8.91× → 2.72×`, Tamil from `7.97× → 2.09×`, and Arabic from `3.15× → 1.43×` — while leaving Dhivehi with **0 valid Thaana tokens** and worsening its relative tax from `10.87× → 10.95×` (95% CI `[10.85, 11.05]`). A 128k-token context window holds **103,750 English words**, but only the equivalent of **9,475 English words** in Dhivehi — **90.9% of the context window evaporates**.
2. **12 of 18 lossless frontier tokenizers have ZERO valid Thaana tokens** (`GPT-4o/o3`, `GPT-4`, `GPT-2`, `Llama 3.1`, `DeepSeek-V3`, `Mistral Nemo`, `Mistral v0.3`, `Phi-4`, `OLMo 2`, `Sarvam-1`, `SmolLM2`, `BLOOM`), shattering **100.0%** of Thaana characters into raw UTF-8 bytes (`9.13×–10.95×`). Even India's flagship South Asian tokenizer (`Sarvam-1`, Hindi `1.17×`, Tamil `1.21×`, Bengali `1.23×`) has 0 Thaana tokens (`9.13×`).
3. **The `\p{M}` pre-tokenizer bug architecturally blocks syllable learning.**
   `cl100k_base`, `Llama 3.1`, `Qwen 2.5`, `Qwen 3`, `Phi-4`, and `OLMo 2` all use the regex `[^\r\n\p{L}\p{N}]?\p{L}+`, which omits Unicode Combining Marks (`\p{M}`). Because Thaana *fili* marks are `Mn`, this regex slices every Dhivehi word **backwards across every syllable boundary** before BPE even runs:
   ```text
   Input:                ދިވެހިރާއްޖެ  ("Maldives")
   o200k  regex (+\p{M}): ['ދިވެހިރާއްޖެ']
   cl100k regex (no \p{M}): ['ދ', 'ިވ', 'ެހ', 'ިރ', 'ާއ', 'ްޖ', 'ެ']
   ```
   Each vowel *fili* is glued onto the *next* consonant. In a controlled +4,096-token ablation trained on 6.07M characters of pure Dhivehi Wikipedia, this regex remains **mathematically trapped at 100.00% syllable splits** (`3.24×` tax). That is why `Qwen 2.5`/`Qwen 3` learned 8 bare Thaana consonants (`9.99×`) yet 0 *fili* marks (`100.0%` syllable splits).
4. **Llama 4's `0xDE` Lead-Byte Trap.**
   `Llama 4` fixed the regex (`\p{M}` included) and dropped the tax to `4.96×`, but raw byte-level BPE greedily merged `[fili_bytes + 0xDE]` (the lead byte of the *next* consonant, e.g. `0xDE 0xA8 0xDE`), leaving **36.7%** of Thaana characters split mid-UTF-8, **98.0%** of syllables broken, and **73.4%** of emitted tokens as **invalid partial UTF-8**.
5. **Silent `<unk>` erasure traps naive benchmarks.**
   `XLM-RoBERTa` (`1.20×`) and `NLLB-200` (`1.77×`) look best by raw token count only because they lack byte fallback and erase Dhivehi into `<unk>` (`0.0%` exact round-trip; `95,634` and `135,052` `<unk>` tokens on the 461-article Wikipedia eval set).
6. **The fix: +0.26% vocabulary already beats every frontier model; +2.05% reaches 1.51× with 0% splits.**
   Grafting a **Thaana Syllable-Aligned BPE** (`akuru.fix`) trained strictly on Dhivehi Wikipedia (`wiki_dv_train.txt`, zero overlap with NTREX-128) onto `o200k_base` cuts held-out NTREX-128 token tax from **`10.95× → 2.97×`** at just **+512 tokens (+0.26%)**, **`1.51×`** at **+4,096 tokens (+2.05%)**, and **`1.33×`** at **+8,192 tokens (+4.10%)** — with **0.00% UTF-8 byte splits**, **0.00% syllable splits**, **100.0% lossless round-trip**, and **0% English regression**.

---

## Full 20-tokenizer leaderboard (NTREX-128, 1,997 parallel sentences)

| Tokenizer | Org | Vocab | Dhivehi Tax (95% CI) | UTF-8 Byte Splits | Syllable Splits | Invalid UTF-8 Toks | Round-Trip | Thaana Vocab | 128k Ctx (EN-eq words) | Failure Mode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **o200k + akuru (+4,096)** *(fix)* | OpenAI + akuru | 204,115 | **1.51×** `[1.49, 1.52]` | **0.0%** | **0.0%** | **0.0%** | **100.0%** | 4,095 | **68,786** | `syllable_aware` |
| mT5 | Google | 250,100 | **3.18×** `[3.15, 3.21]` | 0.0% | 61.3% | 0.0% | 100.0% | 108 | 26,065 | `syllable_splitting` |
| Gemma 3 ¹ | Google | 262,145 | **3.63×** `[3.60, 3.67]` | 0.0% | 64.4% | 0.0% | 100.0% | 104 | 27,932 | `syllable_splitting` |
| Llama 4 ¹ | Meta | 201,135 | **4.96×** `[4.92, 5.01]` | 36.7% | 98.0% | 73.4% | 100.0% | 22 | 20,725 | `utf8_boundary_straddling` |
| Gemma 2 ¹ | Google | 256,000 | **5.73×** `[5.68, 5.79]` | 0.0% | 100.0% | 0.0% | 100.0% | 42 | 17,743 | `syllable_splitting` |
| Sarvam-1 (Indic) | Sarvam AI | 68,096 | **9.13×** `[9.04, 9.22]` | 100.0% | 100.0% | 93.2% | 100.0% | 0 | 9,422 | `byte_fallback_explosion` |
| Mistral v0.3 ¹ | Mistral | 32,768 | **9.76×** `[9.66, 9.85]` | 100.0% | 100.0% | 93.1% | 100.0% | 0 | 9,431 | `byte_fallback_explosion` |
| Qwen 3 | Alibaba | 151,669 | **9.99×** `[9.89, 10.09]` | 85.4% | 100.0% | 85.6% | 100.0% | 8 | 10,152 | `consonant_fili_asymmetry` |
| Qwen 2.5 | Alibaba | 151,665 | **9.99×** `[9.89, 10.09]` | 85.4% | 100.0% | 85.6% | 100.0% | 8 | 10,152 | `consonant_fili_asymmetry` |
| BLOOM | BigScience | 250,680 | **10.10×** `[10.01, 10.19]` | 100.0% | 100.0% | 99.0% | 100.0% | 0 | 10,031 | `byte_fallback_explosion` |
| SmolLM2 | Hugging Face | 49,152 | **10.41×** `[10.31, 10.51]` | 100.0% | 100.0% | 93.5% | 100.0% | 0 | 9,452 | `byte_fallback_explosion` |
| Mistral Nemo (Tekken) ¹ | Mistral | 131,072 | **10.54×** `[10.44, 10.64]` | 100.0% | 100.0% | 93.4% | 100.0% | 0 | 9,461 | `byte_fallback_explosion` |
| DeepSeek-V3 | DeepSeek | 128,818 | **10.82×** `[10.72, 10.92]` | 100.0% | 100.0% | 93.5% | 100.0% | 0 | 9,474 | `byte_fallback_explosion` |
| GPT-4 (`cl100k`) | OpenAI | 100,277 | **10.87×** `[10.77, 10.98]` | 100.0% | 100.0% | 93.5% | 100.0% | 0 | 9,474 | `byte_fallback_explosion` |
| Phi-4 | Microsoft | 100,352 | **10.87×** `[10.77, 10.98]` | 100.0% | 100.0% | 93.5% | 100.0% | 0 | 9,474 | `byte_fallback_explosion` |
| OLMo 2 | AllenAI | 100,278 | **10.87×** `[10.77, 10.98]` | 100.0% | 100.0% | 93.5% | 100.0% | 0 | 9,474 | `byte_fallback_explosion` |
| Llama 3.1 ¹ | Meta | 128,256 | **10.87×** `[10.77, 10.98]` | 100.0% | 100.0% | 93.5% | 100.0% | 0 | 9,474 | `byte_fallback_explosion` |
| GPT-2 (`r50k`) | OpenAI | 50,257 | **10.89×** `[10.79, 11.00]` | 100.0% | 100.0% | 93.7% | 100.0% | 0 | 9,475 | `byte_fallback_explosion` |
| GPT-4o / o3 (`o200k`) | OpenAI | 200,019 | **10.95×** `[10.85, 11.05]` | 100.0% | 100.0% | 93.5% | 100.0% | 0 | 9,475 | `byte_fallback_explosion` |
| *XLM-RoBERTa* *(lossy)* | Meta | 250,002 | *1.20×* *(erased)* | — | — | — | **0.0%** | 0 | — | `unk_erasure` |
| *NLLB-200* *(lossy)* | Meta | 256,204 | *1.77×* *(erased)* | — | — | — | **0.0%** | 1 | — | `unk_erasure` |

¹ Gated on Hugging Face; exact tokenizer copies published under `unsloth/*` were used (full repo IDs recorded in `src/akuru/registry.py` and `results/benchmark.json`).

---

## 11-language regional & script parity (NTREX-128, English = 1.00×)

Comparing Dhivehi (`div`) against its closest linguistic sister **Sinhala** (`sin`), South Asian abugidas (**Bengali** `ben`, **Hindi** `hin`, **Tamil** `tam`), RTL scripts (**Urdu** `urd`, **Arabic** `arb`), and regional/CJK benchmarks (**Indonesian** `ind`, **Japanese** `jpn`, **Chinese** `zho`) on the exact same 1,997 sentences:

| Model | English | **Dhivehi** | Sinhala | Bengali | Hindi | Tamil | Urdu | Arabic | Indonesian | Japanese | Chinese |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GPT-4o (`o200k`)** | 1.00 | **10.95** | 2.72 | 1.67 | 1.62 | 2.09 | 1.62 | 1.43 | 1.27 | 1.70 | 1.26 |
| **GPT-4 (`cl100k`)** | 1.00 | **10.87** | 8.91 | 5.65 | 4.91 | 7.97 | 4.29 | 3.15 | 1.57 | 2.29 | 1.90 |
| **Llama 4** | 1.00 | **4.96** | 2.78 | 2.04 | 1.70 | 3.92 | 1.86 | 1.65 | 1.15 | 1.31 | 1.10 |
| **Llama 3.1** | 1.00 | **10.87** | 8.87 | 5.61 | 2.63 | 7.97 | 3.10 | 1.73 | 1.56 | 1.52 | 1.31 |
| **Qwen 3** | 1.00 | **9.99** | 7.05 | 4.92 | 4.56 | 6.41 | 3.13 | 1.66 | 1.56 | 1.45 | 1.02 |
| **DeepSeek-V3** | 1.00 | **10.82** | 4.62 | 2.00 | 2.91 | 3.20 | 2.34 | 1.70 | 1.38 | 1.47 | 0.95 |
| **Gemma 3** | 1.00 | **3.63** | 2.33 | 1.18 | 1.34 | 1.55 | 1.48 | 1.52 | 1.15 | 1.22 | 1.09 |
| **Mistral Nemo** | 1.00 | **10.54** | 12.57 | 2.04 | 1.85 | 2.34 | 1.74 | 1.30 | 1.34 | 1.52 | 1.40 |
| **Sarvam-1 (Indic)** | 1.00 | **9.13** | 10.88 | 1.23 | 1.17 | 1.21 | 7.03 | 6.72 | 1.96 | 5.19 | 3.74 |

---

## Controlled ablation & `akuru` vocabulary fix

All variants below are trained strictly on `data/wiki_dv_train.txt` (2,764 Dhivehi Wikipedia articles, 6.07M chars) and evaluated strictly held-out on NTREX-128 (1,997 sentences) and `data/wiki_dv_eval.txt` (461 articles, 953k chars):

### 1. Pre-tokenizer & alphabet ablation (fixed +4,096 token budget)

| Architecture (+4,096 tokens) | Held-out NTREX Tax | UTF-8 Byte Splits | Syllable Splits | Invalid UTF-8 Toks | Round-Trip |
|---|---:|---:|---:|---:|---:|
| Baseline `o200k_base` (+0) | 10.95× | 100.00% | 100.00% | 93.50% | 100.0% |
| `cl100k` regex (no `\p{M}`) + byte BPE | 3.24× | 0.00% | **100.00%** | 0.00% | 100.0% |
| `o200k` regex (with `\p{M}`) + byte BPE | 1.66× | 1.03% | 33.82% | **6.29%** | 100.0% |
| **`akuru` Syllable-Aligned BPE** | **1.51×** | **0.00%** | **0.00%** | **0.00%** | **100.0%** |

### 2. Vocabulary budget curve (`o200k_base` + `akuru` patch)

| Added Tokens | Vocab Overhead | Held-out NTREX Tax (95% CI) | UTF-8 Splits | Syllable Splits | Wiki OOD Chars/Tok | English Regression |
|---:|---:|---:|---:|---:|---:|---|
| +0 (baseline) | 0.00% | 10.95× `[10.85, 11.05]` | 100.0% | 100.0% | 0.56 | — |
| **+512** | **+0.26%** | **2.97×** `[2.94, 2.99]` | 0.0% | 0.0% | 2.01 | **0.0% (exact match)** |
| **+1,024** | **+0.51%** | **2.05×** `[2.04, 2.07]` | 0.0% | 0.0% | 2.98 | **0.0% (exact match)** |
| **+2,048** | **+1.02%** | **1.74×** `[1.73, 1.76]` | 0.0% | 0.0% | 3.63 | **0.0% (exact match)** |
| **+4,096** | **+2.05%** | **1.51×** `[1.49, 1.52]` | 0.0% | 0.0% | 4.25 | **0.0% (exact match)** |
| **+8,192** | **+4.10%** | **1.33×** `[1.32, 1.34]` | 0.0% | 0.0% | 4.85 | **0.0% (exact match)** |

On `"ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ."` (*"The capital of the Maldives is Malé."*):
- `o200k_base`: **67 tokens** (63 raw UTF-8 byte fragments)
- `Llama 4`: **31 tokens** (with cross-character `0xDE` straddling)
- `Gemma 3`: **27 tokens**
- `o200k + akuru (+4,096)`: **6 tokens** — `['ދިވެހި', 'ރާއްޖޭގެ', ' ވެރިރަށަކީ', ' މާލެ', 'އެވެ', '.']`

---

## Reproducing everything

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1. Fetch NTREX-128 (11 languages) and Dhivehi Wikipedia (85/15 split) with SHA-256 manifest
python scripts/fetch_data.py

# 2. Run the complete 20-tokenizer benchmark, parity matrix, OOD eval, ablation & budget study
akuru run --data-dir data --results-dir results

# 3. Inspect any Dhivehi sentence live across frontier tokenizers
akuru inspect "ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ."

# 4. Run the verification test suite
pytest -v
```

All raw numbers live in [`results/benchmark.json`](results/benchmark.json) and [`results/leaderboard.csv`](results/leaderboard.csv), the trained `+4,096` Thaana syllable-aligned patch lives in [`results/patches/akuru_thaana_bpe_4096.json`](results/patches/akuru_thaana_bpe_4096.json), and an interactive static explorer is in [`docs/index.html`](docs/index.html).

## License

MIT — see [`LICENSE`](LICENSE). NTREX-128 is CC-BY-SA-4.0 (Microsoft Research). Dhivehi Wikipedia text is CC-BY-SA-4.0.
