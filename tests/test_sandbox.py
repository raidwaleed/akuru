"""Cross-validation & integrity test suite for the live client-side akuru sandbox.

Verifies:
1. docs/sandbox.html exists, matches scripts/build_live_sandbox.py deterministically,
   and contains valid JavaScript syntax in both engine and UI scripts (via Node.js).
2. The embedded JS vocab & merge table reconstructs all 4,096 tokens of
   results/patches/akuru_thaana_bpe_4096.json 100% bit-for-bit.
3. Bit-for-bit cross-validation of the JS akuru BPE encoder against Python
   ThaanaSyllableBPE across 50 real NTREX-128 Dhivehi sentences + adversarial edge cases
   (100.0% identical token IDs, 0.0% UTF-8 byte splits, 0.0% syllable splits,
   100.0% lossless round-trip).
4. Exact JS Unicode pre-tokenizer regex comparison (cl100k letters-only vs mark-aware)
   and exact raw UTF-8 byte fallback counts vs tiktoken o200k_base.
5. XSS-safe HTML escaping on adversarial payloads.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from akuru.fix import THAANA_WORD_RE, ThaanaSyllableBPE  # noqa: E402
from akuru.metrics import CL100K_PRETOK_RE, CL100K_REPAIRED_RE  # noqa: E402
from akuru.thaana import count_splits, extract_thaana_spans  # noqa: E402
from build_live_sandbox import pack_bpe_merges_base64, render_sandbox_html  # noqa: E402

SANDBOX_HTML = ROOT / "docs" / "sandbox.html"
PATCH_JSON = ROOT / "results" / "patches" / "akuru_thaana_bpe_4096.json"
NTREX_DIV = ROOT / "data" / "ntrex128" / "div.txt"


def _extract_script_by_id(html: str, script_id: str) -> str:
    pattern = rf'<script\s+id="{re.escape(script_id)}"[^>]*>(.*?)</script>'
    match = re.search(pattern, html, flags=re.DOTALL)
    assert match is not None, f'Could not find <script id="{script_id}"> in docs/sandbox.html'
    return match.group(1)


def _run_node(js_code: str, stdin_payload: str | None = None) -> str:
    proc = subprocess.run(
        ["node", "-e", js_code],
        input=stdin_payload,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"Node exited with {proc.returncode}:\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    return proc.stdout


@pytest.fixture(scope="module")
def sandbox_html() -> str:
    assert SANDBOX_HTML.exists(), f"Missing {SANDBOX_HTML}; run scripts/build_live_sandbox.py"
    return SANDBOX_HTML.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def py_bpe() -> ThaanaSyllableBPE:
    assert PATCH_JSON.exists(), f"Missing {PATCH_JSON}"
    return ThaanaSyllableBPE.load(PATCH_JSON)


@pytest.fixture(scope="module")
def ntrex_50_sentences() -> list[str]:
    assert NTREX_DIV.exists(), f"Missing {NTREX_DIV}"
    lines = [line.strip() for line in NTREX_DIV.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) >= 50
    return lines[:50]


def test_sandbox_html_structure_and_determinism(sandbox_html: str) -> None:
    """Verify docs/sandbox.html has required UI elements and matches build_live_sandbox.py."""
    assert len(sandbox_html) > 25_000
    assert "https://cdn.tailwindcss.com" in sandbox_html
    assert 'href="./index.html"' in sandbox_html
    assert "prefers-color-scheme: dark" in sandbox_html
    # All 5 Maldivian presets present
    for snippet in (
        "ދިވެހިރާއްޖެ",
        "ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ.",
        "Malé (މާލެ)",
        "ޙަޤީޤަތުގައި",
        "ޱާ",
    ):
        assert snippet in sandbox_html, f"Missing preset snippet {snippet!r}"

    # Deterministic rebuild matches committed file byte-for-byte
    merges_b64, meta = pack_bpe_merges_base64(PATCH_JSON)
    rebuilt = render_sandbox_html(merges_b64, meta)
    assert rebuilt == sandbox_html, "docs/sandbox.html is out of sync with scripts/build_live_sandbox.py"


def test_javascript_syntax_valid_in_node(sandbox_html: str) -> None:
    """Parse both embedded <script> blocks with Node's V8 vm.Script compiler."""
    engine_js = _extract_script_by_id(sandbox_html, "akuru-engine")
    ui_js = _extract_script_by_id(sandbox_html, "akuru-ui")

    validator = r"""
const vm = require("vm");
const fs = require("fs");
const payload = JSON.parse(fs.readFileSync(0, "utf8"));
new vm.Script(payload.engine, { filename: "akuru-engine.js" });
new vm.Script(payload.ui, { filename: "akuru-ui.js" });
// Also execute engine in a fresh sandbox context to verify runtime init
const ctx = vm.createContext({
  atob: globalThis.atob,
  TextEncoder: globalThis.TextEncoder,
  Uint8Array,
  Int32Array,
  Map,
  Array,
  String,
  RegExp,
  Error,
  Number,
  Math,
  JSON,
  Infinity,
});
ctx.globalThis = ctx;
vm.runInContext(payload.engine, ctx);
const eng = ctx.AkuruEngine;
if (!eng || eng.VOCAB_SIZE !== 4096 || eng.BASE_ATOM_COUNT !== 494 || eng.MERGE_COUNT !== 3602) {
  throw new Error("Unexpected engine metadata: " + JSON.stringify({
    v: eng && eng.VOCAB_SIZE,
    b: eng && eng.BASE_ATOM_COUNT,
    m: eng && eng.MERGE_COUNT,
  }));
}
console.log(JSON.stringify({ ok: true, vocabSize: eng.VOCAB_SIZE, mergeCount: eng.MERGE_COUNT }));
"""
    out = _run_node(validator, json.dumps({"engine": engine_js, "ui": ui_js}))
    res = json.loads(out)
    assert res == {"ok": True, "vocabSize": 4096, "mergeCount": 3602}


def test_js_vocab_exact_bit_for_bit_match(sandbox_html: str, py_bpe: ThaanaSyllableBPE) -> None:
    """Verify JS reconstructs all 4,096 vocabulary entries identically to Python JSON."""
    engine_js = _extract_script_by_id(sandbox_html, "akuru-engine")
    runner = r"""
const vm = require("vm");
const fs = require("fs");
const engineCode = fs.readFileSync(0, "utf8");
const ctx = vm.createContext({
  atob: globalThis.atob,
  TextEncoder: globalThis.TextEncoder,
  Uint8Array, Int32Array, Map, Array, String, RegExp, Error, Number, Math, JSON, Infinity,
});
ctx.globalThis = ctx;
vm.runInContext(engineCode, ctx);
console.log(JSON.stringify(ctx.AkuruEngine.vocab));
"""
    js_vocab = json.loads(_run_node(runner, engine_js))
    assert len(js_vocab) == len(py_bpe.vocab) == 4096
    assert js_vocab == py_bpe.vocab


def test_js_vs_python_bpe_exact_match_50_ntrex_and_adversarial(
    sandbox_html: str,
    py_bpe: ThaanaSyllableBPE,
    ntrex_50_sentences: list[str],
) -> None:
    """Cross-validate JS akuru BPE bit-for-bit against Python ThaanaSyllableBPE on:
    - 50 real NTREX-128 Dhivehi sentences
    - Adversarial edge cases (empty, ASCII, code-switching, prenasal bare noonu,
      all 429 canonical syllables including Addu naa ޱ, double/orphan fili,
      reserved U+07B2..U+07BF, emojis, XSS payloads).
    """
    engine_js = _extract_script_by_id(sandbox_html, "akuru-engine")

    # Build a string containing all 429 canonical (consonant + fili) syllables
    all_consonants = [chr(cp) for cp in range(0x0780, 0x07A6)] + [chr(0x07B1)]
    all_filis = [chr(cp) for cp in range(0x07A6, 0x07B1)]
    all_429_syllables = " ".join(c + f for c in all_consonants for f in all_filis)
    reserved_block = "".join(chr(cp) for cp in range(0x07B2, 0x07C0))

    adversarial_cases = [
        "",
        "Hello, world! 12345",
        "   \n\t\r\n  ",
        "ދިވެހިރާއްޖެ",
        "ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ.",
        "ރަނގަޅު",
        "Malé (މާލެ) ގައި AI startup އެއް ފަށާއިރު API cost ވަރަށް ބޮޑު.",
        "ޙަޤީޤަތުގައި ޤައުމީ ޚިދުމަތަކީ ޝަރަފުވެރި ވާޖިބެކެވެ.",
        "އައްޑޫ ބަހުން ޱާ އަކުރު ބޭނުންކޮށްގެން ލިޔެފައިވާ ޖުމްލަތައް.",
        "މަޱާ، ކަޱާ، ފަޱާ، ޱީ، ޱޫ، ޱޭ، ޱޯ — ޱ (U+07B1) 🇲🇻",
        "ދިި ަ ް ހށނރބޅކއވ",  # double fili, orphan fili, bare consonants
        "މާލެ  ރަށް\tމާލެ\nދިވެހި",  # double space, tab, newline boundaries
        f"Reserved Thaana: {reserved_block} end",
        '<script>alert("xss")</script> ދިވެހި \'<img src=x onerror=alert(1)>\'',
        all_429_syllables,
    ]

    all_cases = ntrex_50_sentences + adversarial_cases

    runner = r"""
const vm = require("vm");
const fs = require("fs");
const payload = JSON.parse(fs.readFileSync(0, "utf8"));
const ctx = vm.createContext({
  atob: globalThis.atob,
  TextEncoder: globalThis.TextEncoder,
  Uint8Array, Int32Array, Map, Array, String, RegExp, Error, Number, Math, JSON, Infinity,
});
ctx.globalThis = ctx;
vm.runInContext(payload.engine, ctx);
const eng = ctx.AkuruEngine;

const results = payload.cases.map((text) => {
  const enc = eng.encodeText(text);
  const words = enc.thaanaWords.map((w) => ({
    word: w.word,
    ids: w.ids,
    decoded: eng.decodeThaanaIds(w.ids),
  }));
  return {
    roundtripExact: enc.roundtripExact,
    decoded: enc.decoded,
    utf8ByteSplits: enc.splits.utf8ByteSplits,
    syllableSplitsTotal: enc.splits.syllableSplitsTotal,
    thaanaCodepoints: enc.splits.thaanaCodepoints,
    thaanaSyllables: enc.splits.thaanaSyllables,
    words,
  };
});
console.log(JSON.stringify(results));
"""
    raw_out = _run_node(runner, json.dumps({"engine": engine_js, "cases": all_cases}))
    js_results = json.loads(raw_out)
    assert len(js_results) == len(all_cases)

    total_words_checked = 0
    total_tokens_checked = 0

    for idx, (text, js_res) in enumerate(zip(all_cases, js_results)):
        # 1. Exact lossless round-trip
        assert js_res["roundtripExact"] is True, f"Case {idx} roundtripExact failed"
        assert js_res["decoded"] == text, f"Case {idx} decoded mismatch"

        # 2. Structural split invariants (0% UTF-8 byte splits, 0% syllable splits)
        assert js_res["utf8ByteSplits"] == 0, f"Case {idx} had UTF-8 byte splits!"
        assert js_res["syllableSplitsTotal"] == 0, f"Case {idx} had syllable splits!"

        # 3. Span count cross-check vs Python akuru.thaana.extract_thaana_spans
        py_spans = extract_thaana_spans(text)
        assert js_res["thaanaCodepoints"] == len(py_spans.codepoint_byte_spans)
        assert js_res["thaanaSyllables"] == len(py_spans.syllable_byte_spans)

        # 4. Bit-for-bit token ID comparison against Python ThaanaSyllableBPE.encode_thaana_word
        py_words = [m.group(0) for m in THAANA_WORD_RE.finditer(text)]
        js_words = [w["word"] for w in js_res["words"]]
        assert js_words == py_words, f"Case {idx} THAANA_WORD_RE mismatch: {js_words!r} != {py_words!r}"

        for w_entry in js_res["words"]:
            word = w_entry["word"]
            py_ids = py_bpe.encode_thaana_word(word)
            js_ids = w_entry["ids"]
            assert js_ids == py_ids, (
                f"Case {idx} word {word!r}: JS IDs {js_ids} != Python IDs {py_ids}"
            )
            assert w_entry["decoded"] == word
            total_words_checked += 1
            total_tokens_checked += len(py_ids)

    # Sanity check we tested a substantial corpus (50 NTREX sentences + 429 syllables + presets)
    assert total_words_checked > 1000
    assert total_tokens_checked > 1500


def test_pretokenizer_and_byte_fallback_exactness(
    sandbox_html: str,
    ntrex_50_sentences: list[str],
) -> None:
    """Verify JS cl100k vs mark-aware regexes match Python & byte-fallback matches o200k on Thaana."""
    engine_js = _extract_script_by_id(sandbox_html, "akuru-engine")
    sample_cases = [
        "ދިވެހިރާއްޖެ",
        "ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ.",
        "ޙަޤީޤަތުގައި ޤައުމީ ޚިދުމަތަކީ ޝަރަފުވެރި ވާޖިބެކެވެ.",
    ] + ntrex_50_sentences[:10]

    runner = r"""
const vm = require("vm");
const fs = require("fs");
const payload = JSON.parse(fs.readFileSync(0, "utf8"));
const ctx = vm.createContext({
  atob: globalThis.atob,
  TextEncoder: globalThis.TextEncoder,
  Uint8Array, Int32Array, Map, Array, String, RegExp, Error, Number, Math, JSON, Infinity,
});
ctx.globalThis = ctx;
vm.runInContext(payload.engine, ctx);
const eng = ctx.AkuruEngine;

const out = payload.cases.map((text) => ({
  pt: eng.comparePretokenizers(text),
  bf: eng.simulateByteFallback(text),
}));
console.log(JSON.stringify(out));
"""
    results = json.loads(_run_node(runner, json.dumps({"engine": engine_js, "cases": sample_cases})))

    # 1. Exact check on "ދިވެހިރާއްޖެ"
    r0 = results[0]
    assert [c["text"] for c in r0["pt"]["cl100k"]["chunks"]] == ["ދ", "ިވ", "ެހ", "ިރ", "ާއ", "ްޖ", "ެ"]
    assert [c["text"] for c in r0["pt"]["markAware"]["chunks"]] == ["ދިވެހިރާއްޖެ"]
    assert r0["pt"]["cl100k"]["slicedFiliCount"] == 5
    assert r0["pt"]["cl100k"]["orphanFiliCount"] == 1
    assert r0["pt"]["shatterRatio"] == pytest.approx(7.0)
    assert r0["bf"]["totalTokens"] == 24
    assert r0["bf"]["rawByteTokenCount"] == 24
    assert r0["bf"]["splits"]["utf8ByteSplitRate"] == pytest.approx(1.0)
    assert r0["bf"]["splits"]["syllableSplitRate"] == pytest.approx(1.0)

    # 2. Exact check on Capital sentence (matches tiktoken o200k_base = 67 tokens)
    r1 = results[1]
    assert r1["bf"]["totalTokens"] == 67
    assert r1["bf"]["rawByteTokenCount"] == 64

    # 3. Cross-check all 13 cases against Python CL100K_PRETOK_RE & CL100K_REPAIRED_RE
    for text, res in zip(sample_cases, results):
        js_cl = [c["text"] for c in res["pt"]["cl100k"]["chunks"]]
        js_mk = [c["text"] for c in res["pt"]["markAware"]["chunks"]]
        assert "".join(js_cl) == text
        assert "".join(js_mk) == text
        assert js_cl == CL100K_PRETOK_RE.findall(text)
        assert js_mk == CL100K_REPAIRED_RE.findall(text)

        # Cross-check byte-fallback split counts against Python count_splits
        spans = extract_thaana_spans(text)
        py_bf_splits = count_splits([t["bytes"] for t in res["bf"]["tokens"]], spans)
        assert res["bf"]["splits"]["utf8ByteSplits"] == py_bf_splits["utf8_byte_splits"]
        assert res["bf"]["splits"]["syllableSplitsTotal"] == py_bf_splits["syllable_splits_total"]
        assert py_bf_splits["utf8_byte_splits"] == py_bf_splits["thaana_codepoints"]


def test_ui_escape_html_and_dom_ids(sandbox_html: str) -> None:
    """Verify the UI script escapes XSS payloads and every getElementById target exists in HTML."""
    ui_js = _extract_script_by_id(sandbox_html, "akuru-ui")
    assert "function escapeHtml(str)" in ui_js
    # Extract escapeHtml and test directly in Node
    match = re.search(r"function escapeHtml\(str\)\s*\{.*?\}", ui_js, flags=re.DOTALL)
    assert match is not None
    esc_fn = match.group(0)
    out = _run_node(
        esc_fn + '\nconsole.log(escapeHtml(`<script>alert("x" & \'y\')</script>`));'
    ).strip()
    assert out == "&lt;script&gt;alert(&quot;x&quot; &amp; &#39;y&#39;)&lt;/script&gt;"

    # Every getElementById(...) referenced by UI must exist in docs/sandbox.html
    used_ids = sorted(set(re.findall(r'getElementById\(["\']([^"\']+)["\']\)', ui_js)))
    html_ids = set(re.findall(r'\bid=["\']([^"\']+)["\']', sandbox_html))
    missing = [elem_id for elem_id in used_ids if elem_id not in html_ids]
    assert len(used_ids) >= 25
    assert missing == [], f"Missing DOM IDs referenced by akuru-ui: {missing}"
