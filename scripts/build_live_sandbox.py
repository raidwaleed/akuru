#!/usr/bin/env python3
"""Build self-contained interactive client-side Dhivehi tokenizer sandbox at docs/sandbox.html.

Compiles the real trained Thaana Syllable-Aligned BPE patch
(`results/patches/akuru_thaana_bpe_4096.json`) into a compact lossless Base64
uint16 merge table (~19.2 KB) embedded directly inside a zero-backend HTML5
application (`docs/sandbox.html`).

Usage:
    .venv/bin/python scripts/build_live_sandbox.py
"""

from __future__ import annotations

import base64
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from akuru.fix import _all_canonical_thaana_atoms  # noqa: E402

PATCH_PATH = ROOT / "results" / "patches" / "akuru_thaana_bpe_4096.json"
OUTPUT_PATH = ROOT / "docs" / "sandbox.html"


def pack_bpe_merges_base64(patch_path: Path = PATCH_PATH) -> tuple[str, dict[str, int]]:
    """Pack akuru_thaana_bpe_4096.json into a lossless Base64 little-endian uint16 pair table.

    Verifies 100% bit-for-bit bijection with the source JSON before emitting.
    """
    data = json.loads(patch_path.read_text(encoding="utf-8"))
    vocab: list[str] = data["vocab"]
    merges: list[list[str]] = data["merges"]

    base_atoms = _all_canonical_thaana_atoms()
    base_count = len(base_atoms)
    if vocab[:base_count] != base_atoms:
        raise ValueError("Patch vocab prefix does not match _all_canonical_thaana_atoms()")

    token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(base_atoms)}
    pair_ids: list[int] = []

    for rank, pair in enumerate(merges):
        if len(pair) != 2:
            raise ValueError(f"Invalid merge entry at rank {rank}: {pair!r}")
        a, b = pair
        ia = token_to_id[a]
        ib = token_to_id[b]
        expected_id = base_count + rank
        if ia >= expected_id or ib >= expected_id:
            raise ValueError(f"Non-causal merge at rank {rank}: ({ia}, {ib}) >= {expected_id}")
        merged = a + b
        if vocab[expected_id] != merged:
            raise ValueError(
                f"Vocab mismatch at ID {expected_id}: expected {merged!r}, got {vocab[expected_id]!r}"
            )
        token_to_id[merged] = expected_id
        pair_ids.append(ia)
        pair_ids.append(ib)

    if len(vocab) != base_count + len(merges):
        raise ValueError(
            f"Vocab size ({len(vocab)}) != base_count ({base_count}) + merges ({len(merges)})"
        )
    if len(vocab) > 65535:
        raise ValueError("Vocab exceeds uint16 capacity")

    raw_bytes = struct.pack(f"<{len(pair_ids)}H", *pair_ids)
    merges_b64 = base64.b64encode(raw_bytes).decode("ascii")
    meta = {
        "vocab_size": len(vocab),
        "base_atoms": base_count,
        "num_merges": len(merges),
        "raw_bytes": len(raw_bytes),
        "b64_chars": len(merges_b64),
    }
    return merges_b64, meta


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>akuru · އަކުރު — Live Dhivehi Tokenizer Sandbox (+4,096 BPE)</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    :root {
      --background: #f8fafc; --content: #f1f5f9; --card: #ffffff; --border: #e2e8f0;
      --foreground: #0f172a; --muted-foreground: #475569; --code-foreground: #0369a1;
      --primary: #2563eb; --primary-foreground: #ffffff;
      --success: #16a34a; --warning: #d97706; --error: #dc2626;
      --chart-1: #0284c7; --chart-4: #9333ea;
      --chip-a: #dcfce7; --chip-a-bdr: #86efac;
      --chip-b: #dbeafe; --chip-b-bdr: #93c5fd;
      --chip-c: #f3e8ff; --chip-c-bdr: #d8b4fe;
      --chip-d: #fef3c7; --chip-d-bdr: #fcd34d;
      --chip-e: #ccfbf1; --chip-e-bdr: #5eead4;
      --chip-base: #f1f5f9; --chip-base-bdr: #cbd5e1;
      color-scheme: light;
    }
    @media (prefers-color-scheme: dark) {
      :root:not([data-theme="light"]) {
        --background: #0b1120; --content: #0f172a; --card: #111c33; --border: #1e293b;
        --foreground: #f1f5f9; --muted-foreground: #94a3b8; --code-foreground: #38bdf8;
        --primary: #3b82f6; --primary-foreground: #ffffff;
        --success: #22c55e; --warning: #f59e0b; --error: #ef4444;
        --chart-1: #38bdf8; --chart-4: #c084fc;
        --chip-a: rgba(34, 197, 94, 0.16); --chip-a-bdr: rgba(34, 197, 94, 0.48);
        --chip-b: rgba(59, 130, 246, 0.18); --chip-b-bdr: rgba(59, 130, 246, 0.48);
        --chip-c: rgba(192, 132, 252, 0.17); --chip-c-bdr: rgba(192, 132, 252, 0.48);
        --chip-d: rgba(245, 158, 11, 0.17); --chip-d-bdr: rgba(245, 158, 11, 0.48);
        --chip-e: rgba(20, 184, 166, 0.17); --chip-e-bdr: rgba(20, 184, 166, 0.48);
        --chip-base: rgba(148, 163, 184, 0.12); --chip-base-bdr: rgba(148, 163, 184, 0.35);
        color-scheme: dark;
      }
    }
    :root[data-theme="dark"] {
      --background: #0b1120; --content: #0f172a; --card: #111c33; --border: #1e293b;
      --foreground: #f1f5f9; --muted-foreground: #94a3b8; --code-foreground: #38bdf8;
      --primary: #3b82f6; --primary-foreground: #ffffff;
      --success: #22c55e; --warning: #f59e0b; --error: #ef4444;
      --chart-1: #38bdf8; --chart-4: #c084fc;
      --chip-a: rgba(34, 197, 94, 0.16); --chip-a-bdr: rgba(34, 197, 94, 0.48);
      --chip-b: rgba(59, 130, 246, 0.18); --chip-b-bdr: rgba(59, 130, 246, 0.48);
      --chip-c: rgba(192, 132, 252, 0.17); --chip-c-bdr: rgba(192, 132, 252, 0.48);
      --chip-d: rgba(245, 158, 11, 0.17); --chip-d-bdr: rgba(245, 158, 11, 0.48);
      --chip-e: rgba(20, 184, 166, 0.17); --chip-e-bdr: rgba(20, 184, 166, 0.48);
      --chip-base: rgba(148, 163, 184, 0.12); --chip-base-bdr: rgba(148, 163, 184, 0.35);
      color-scheme: dark;
    }
    .rtl-thaana {
      direction: rtl;
      unicode-bidi: isolate;
      font-family: system-ui, -apple-system, "MV Boli", "Faruma", "Noto Sans Thaana", sans-serif;
    }
    .thaana-font {
      font-family: system-ui, -apple-system, "MV Boli", "Faruma", "Noto Sans Thaana", sans-serif;
    }
    .tok-chip {
      display: inline-flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      padding: 4px 8px;
      border-radius: 7px;
      border: 1px solid var(--border);
      font-size: 13px;
      line-height: 1.3;
      transition: transform 0.1s ease, box-shadow 0.1s ease;
    }
    .tok-chip:hover {
      transform: translateY(-1px);
      box-shadow: 0 2px 6px rgba(15, 23, 42, 0.12);
    }
    .tok-valid {
      background: color-mix(in srgb, var(--success) 14%, var(--card));
      border-color: color-mix(in srgb, var(--success) 45%, var(--border));
    }
    .tok-byte-lead {
      background: color-mix(in srgb, var(--error) 17%, var(--card));
      border-color: color-mix(in srgb, var(--error) 52%, var(--border));
    }
    .tok-byte-trail {
      background: color-mix(in srgb, var(--warning) 16%, var(--card));
      border-color: color-mix(in srgb, var(--warning) 50%, var(--border));
    }
    .tok-sliced {
      background: color-mix(in srgb, var(--error) 16%, var(--card));
      border-color: color-mix(in srgb, var(--error) 55%, var(--border));
    }
    .tok-orphan {
      background: color-mix(in srgb, var(--warning) 18%, var(--card));
      border-color: color-mix(in srgb, var(--warning) 55%, var(--border));
    }
    .tok-base {
      background: var(--chip-base);
      border-color: var(--chip-base-bdr);
    }
    .tok-c0 { background: var(--chip-a); border-color: var(--chip-a-bdr); }
    .tok-c1 { background: var(--chip-b); border-color: var(--chip-b-bdr); }
    .tok-c2 { background: var(--chip-c); border-color: var(--chip-c-bdr); }
    .tok-c3 { background: var(--chip-d); border-color: var(--chip-d-bdr); }
    .tok-c4 { background: var(--chip-e); border-color: var(--chip-e-bdr); }
    .preset-btn {
      background: var(--content);
      border: 1px solid var(--border);
      color: var(--foreground);
      transition: all 0.12s ease;
    }
    .preset-btn:hover, .preset-btn[data-active="true"] {
      border-color: var(--primary);
      background: color-mix(in srgb, var(--primary) 12%, var(--card));
      color: var(--primary);
    }
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0 min-h-screen">
  <div class="max-w-6xl mx-auto px-3 sm:px-6 py-5 space-y-5">

    <!-- Header -->
    <header class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-6 space-y-4">
      <div class="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
        <div class="space-y-1.5">
          <div class="flex items-center gap-2.5 flex-wrap">
            <h1 class="text-xl sm:text-2xl font-bold tracking-tight">
              akuru · <span class="rtl-thaana">އަކުރު</span>
            </h1>
            <span class="text-xs px-2.5 py-0.5 rounded-full border font-medium"
                  style="border-color: color-mix(in srgb, var(--success) 50%, var(--border)); color: var(--success); background: color-mix(in srgb, var(--success) 10%, var(--card));">
              Live Interactive Sandbox · +4,096 BPE
            </span>
            <span class="text-xs px-2 py-0.5 rounded-full border border-[var(--border)] text-[var(--muted-foreground)] font-mono">
              100% Client-Side · Zero Backend
            </span>
          </div>
          <p class="text-sm text-[var(--muted-foreground)] max-w-3xl">
            Type or paste <strong>any</strong> Dhivehi or mixed English–Dhivehi text to run the real trained
            <code class="text-[var(--code-foreground)]">akuru_thaana_bpe_4096</code> syllable-aligned BPE engine
            live in your browser — side-by-side against raw UTF-8 byte fallback
            (<code class="text-[var(--code-foreground)]">o200k</code> / <code class="text-[var(--code-foreground)]">cl100k</code> / <code class="text-[var(--code-foreground)]">DeepSeek-V3</code> / <code class="text-[var(--code-foreground)]">Llama 3.1</code>)
            and Unicode <code class="text-[var(--code-foreground)]">\p{M}</code> pre-tokenizer shatter.
          </p>
        </div>

        <div class="flex items-center gap-2 shrink-0 flex-wrap">
          <a href="./index.html"
             class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-[var(--border)] bg-[var(--content)] hover:border-[var(--primary)] transition">
            <span>←</span><span>Benchmark Explorer</span>
          </a>
          <button id="theme-toggle" type="button" title="Toggle light / dark theme"
                  class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-[var(--border)] bg-[var(--content)] hover:border-[var(--primary)] transition cursor-pointer">
            <span id="theme-label">Theme: Auto</span>
          </button>
        </div>
      </div>

      <!-- Preset Selector + Text Input -->
      <div class="space-y-2.5 pt-1">
        <div class="flex items-center justify-between gap-2 flex-wrap">
          <span class="text-xs font-semibold uppercase tracking-wide text-[var(--muted-foreground)]">
            One-Click Maldivian Presets
          </span>
          <span class="text-xs text-[var(--muted-foreground)]">
            Embedded model: <span class="font-mono text-[var(--code-foreground)]">4,096</span> tokens
            (<span class="font-mono">494</span> base atoms + <span class="font-mono">3,602</span> BPE merges)
          </span>
        </div>

        <div id="preset-bar" class="flex flex-wrap gap-2"></div>

        <div class="relative">
          <label for="sandbox-input" class="sr-only">Enter Dhivehi or mixed English–Dhivehi text</label>
          <textarea id="sandbox-input" rows="3" dir="auto" spellcheck="false"
                    placeholder="Type or paste any Dhivehi (ދިވެހި) or mixed English–Dhivehi text here..."
                    class="w-full rounded-xl border border-[var(--border)] bg-[var(--content)] text-[var(--foreground)] px-4 py-3 text-base sm:text-lg leading-relaxed thaana-font focus:outline-none focus:ring-2 focus:ring-[var(--primary)] resize-y"></textarea>
        </div>

        <div class="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--muted-foreground)]">
          <div id="input-stats" class="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono tabular-nums"></div>
          <div class="flex items-center gap-2">
            <button id="btn-copy-ids" type="button"
                    class="px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] hover:border-[var(--primary)] transition cursor-pointer">
              Copy Token JSON
            </button>
            <button id="btn-clear" type="button"
                    class="px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] hover:border-[var(--error)] transition cursor-pointer">
              Clear
            </button>
          </div>
        </div>
      </div>

      <!-- Live KPI Strip -->
      <div class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3 pt-1">
        <div class="rounded-lg border border-[var(--border)] bg-[var(--content)] p-3">
          <div class="text-xs text-[var(--muted-foreground)]">akuru (+4,096) Tokens</div>
          <div id="kpi-akuru-tokens" class="text-2xl font-bold tabular-nums mt-0.5" style="color: var(--success)">0</div>
          <div id="kpi-akuru-sub" class="text-xs text-[var(--muted-foreground)] mt-0.5 truncate">0 Thaana · 0 base</div>
        </div>
        <div class="rounded-lg border border-[var(--border)] bg-[var(--content)] p-3">
          <div class="text-xs text-[var(--muted-foreground)]">vs GPT-4o Raw Bytes</div>
          <div id="kpi-compression" class="text-2xl font-bold tabular-nums mt-0.5" style="color: var(--primary)">—</div>
          <div id="kpi-compression-sub" class="text-xs text-[var(--muted-foreground)] mt-0.5 truncate">0 → 0 tokens</div>
        </div>
        <div class="rounded-lg border border-[var(--border)] bg-[var(--content)] p-3">
          <div class="text-xs text-[var(--muted-foreground)]">UTF-8 Byte Splits</div>
          <div id="kpi-byte-splits" class="text-2xl font-bold tabular-nums mt-0.5" style="color: var(--success)">0.0%</div>
          <div id="kpi-byte-splits-sub" class="text-xs text-[var(--muted-foreground)] mt-0.5 truncate">o200k: 0.0%</div>
        </div>
        <div class="rounded-lg border border-[var(--border)] bg-[var(--content)] p-3">
          <div class="text-xs text-[var(--muted-foreground)]">Syllable (Fili) Splits</div>
          <div id="kpi-syl-splits" class="text-2xl font-bold tabular-nums mt-0.5" style="color: var(--success)">0.0%</div>
          <div id="kpi-syl-splits-sub" class="text-xs text-[var(--muted-foreground)] mt-0.5 truncate">o200k: 0.0%</div>
        </div>
        <div class="rounded-lg border border-[var(--border)] bg-[var(--content)] p-3 col-span-2 sm:col-span-1">
          <div class="text-xs text-[var(--muted-foreground)]">Lossless Round-Trip</div>
          <div id="kpi-roundtrip" class="text-lg font-bold mt-1" style="color: var(--success)">✓ Exact</div>
          <div id="kpi-roundtrip-sub" class="text-xs font-mono text-[var(--muted-foreground)] mt-0.5 truncate">decode(encode(x)) === x</div>
        </div>
      </div>
    </header>

    <!-- SECTION 1: LIVE AKURU (+4,096) SYLLABLE-ALIGNED BPE -->
    <section class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3.5">
      <div class="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 class="text-base font-semibold flex items-center gap-2 flex-wrap">
            <span>1. Real <code class="text-[var(--code-foreground)]">akuru</code> (+4,096) Syllable-Aligned BPE</span>
            <span id="badge-akuru-count" class="text-xs font-mono px-2 py-0.5 rounded-full border border-[var(--border)] bg-[var(--content)]">0 tokens</span>
            <span id="badge-roundtrip" class="text-xs font-mono px-2 py-0.5 rounded-full border"
                  style="border-color: color-mix(in srgb, var(--success) 50%, var(--border)); color: var(--success); background: color-mix(in srgb, var(--success) 10%, var(--card));">
              ✓ decode(encode(x)) === x
            </span>
          </h2>
          <p class="text-xs text-[var(--muted-foreground)] mt-0.5">
            Exact client-side port of Python <code class="text-[var(--code-foreground)]">ThaanaSyllableBPE.encode_thaana_word</code>.
            Every Thaana consonant+<em>fili</em> syllable is an atomic base unit (494 atoms + 3,602 ranked merges), guaranteeing
            <strong>0.0% UTF-8 byte splits</strong> and <strong>0.0% syllable splits</strong> on arbitrary unseen words.
          </p>
        </div>
        <div class="flex items-center gap-3 text-xs text-[var(--muted-foreground)]">
          <label class="inline-flex items-center gap-1.5 cursor-pointer select-none">
            <input id="opt-show-ids" type="checkbox" checked class="accent-[var(--primary)]" />
            <span>Token IDs</span>
          </label>
          <label class="inline-flex items-center gap-1.5 cursor-pointer select-none">
            <input id="opt-show-bytes" type="checkbox" class="accent-[var(--primary)]" />
            <span>Byte sizes</span>
          </label>
        </div>
      </div>

      <div id="akuru-chips" dir="auto"
           class="flex flex-wrap gap-1.5 p-3.5 rounded-lg border border-[var(--border)] bg-[var(--content)] min-h-[64px] items-center"></div>

      <div class="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--muted-foreground)]">
        <div class="flex flex-wrap items-center gap-3">
          <span class="inline-flex items-center gap-1.5"><span class="w-3 h-3 rounded tok-c0 inline-block border"></span> Thaana BPE token (cycling colors)</span>
          <span class="inline-flex items-center gap-1.5"><span class="w-3 h-3 rounded tok-base inline-block border"></span> Non-Thaana base pre-token</span>
        </div>
        <div id="akuru-id-stream" class="font-mono text-[11px] text-[var(--muted-foreground)] truncate max-w-full sm:max-w-xl"></div>
      </div>
    </section>

    <!-- SECTION 2: PRE-TOKENIZER UNICODE REGEX COMPARISON -->
    <section class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3.5">
      <div class="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 class="text-base font-semibold flex items-center gap-2 flex-wrap">
            <span>2. Live Pre-Tokenizer <code class="text-[var(--code-foreground)]">\p{M}</code> Shatter Comparison</span>
            <span id="badge-shatter-ratio" class="text-xs font-mono px-2 py-0.5 rounded-full border"
                  style="border-color: color-mix(in srgb, var(--error) 50%, var(--border)); color: var(--error); background: color-mix(in srgb, var(--error) 10%, var(--card));">
              1.00× shatter
            </span>
          </h2>
          <p class="text-xs text-[var(--muted-foreground)] mt-0.5">
            Running exact JavaScript Unicode regexes (<code class="text-[var(--code-foreground)]">/gu</code>) before BPE even starts.
            Because Thaana vowel <em>fili</em> are Unicode combining marks (<code class="text-[var(--code-foreground)]">\p{M}</code>, category <code class="text-[var(--code-foreground)]">Mn</code>),
            letters-only regexes (<code class="text-[var(--code-foreground)]">[^\r\n\p{L}\p{N}]?\p{L}+</code>) glue every preceding <em>fili</em> backwards onto the <em>next</em> consonant!
          </p>
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
        <!-- Letters-only cl100k -->
        <div class="rounded-lg border border-[var(--border)] bg-[var(--content)] p-3.5 space-y-2.5">
          <div class="flex items-center justify-between gap-2 flex-wrap">
            <div>
              <div class="text-xs font-semibold" style="color: var(--error)">
                cl100k Letters-Only (<code class="font-mono">[^\r\n\p{L}\p{N}]?\p{L}+</code>)
              </div>
              <div class="text-[11px] text-[var(--muted-foreground)]">
                Used by GPT-4, Llama 3.1, Qwen 3, GLM-5.3, LFM2.5
              </div>
            </div>
            <div id="pretok-cl100k-meta" class="text-xs font-mono text-right"></div>
          </div>
          <div id="pretok-cl100k-chips" dir="auto" class="flex flex-wrap gap-1.5 min-h-[44px] items-center"></div>
          <div class="flex flex-wrap items-center gap-3 text-[11px] text-[var(--muted-foreground)] pt-1 border-t border-[var(--border)]">
            <span class="inline-flex items-center gap-1.5"><span class="w-2.5 h-2.5 rounded tok-sliced inline-block border"></span> Backwards-sliced <em>fili</em> + next consonant</span>
            <span class="inline-flex items-center gap-1.5"><span class="w-2.5 h-2.5 rounded tok-orphan inline-block border"></span> Orphaned trailing <em>fili</em></span>
          </div>
        </div>

        <!-- Mark-aware -->
        <div class="rounded-lg border border-[var(--border)] bg-[var(--content)] p-3.5 space-y-2.5">
          <div class="flex items-center justify-between gap-2 flex-wrap">
            <div>
              <div class="text-xs font-semibold" style="color: var(--success)">
                Mark-Aware (<code class="font-mono">[\p{L}\p{M}]+</code>)
              </div>
              <div class="text-[11px] text-[var(--muted-foreground)]">
                Used by o200k, Qwen 3.5, repaired cl100k &amp; akuru
              </div>
            </div>
            <div id="pretok-mark-meta" class="text-xs font-mono text-right"></div>
          </div>
          <div id="pretok-mark-chips" dir="auto" class="flex flex-wrap gap-1.5 min-h-[44px] items-center"></div>
          <div class="flex flex-wrap items-center gap-3 text-[11px] text-[var(--muted-foreground)] pt-1 border-t border-[var(--border)]">
            <span class="inline-flex items-center gap-1.5"><span class="w-2.5 h-2.5 rounded tok-valid inline-block border"></span> Intact Thaana word chunk (0 pre-token <em>fili</em> slices)</span>
          </div>
        </div>
      </div>
    </section>

    <!-- SECTION 3: UTF-8 RAW-BYTE FALLBACK BREAKDOWN -->
    <section class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3.5">
      <div class="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 class="text-base font-semibold flex items-center gap-2 flex-wrap">
            <span>3. Raw UTF-8 Byte Fallback (<code class="text-[var(--code-foreground)]">o200k</code> / <code class="text-[var(--code-foreground)]">cl100k</code> / <code class="text-[var(--code-foreground)]">DeepSeek-V3</code> / <code class="text-[var(--code-foreground)]">Llama 3.1</code>)</span>
            <span id="badge-o200k-count" class="text-xs font-mono px-2 py-0.5 rounded-full border"
                  style="border-color: color-mix(in srgb, var(--error) 50%, var(--border)); color: var(--error); background: color-mix(in srgb, var(--error) 10%, var(--card));">
              0 tokens
            </span>
          </h2>
          <p class="text-xs text-[var(--muted-foreground)] mt-0.5">
            Because frontier BPE vocabularies contain zero Thaana merges, every Thaana codepoint (<code class="text-[var(--code-foreground)]">U+0780..U+07BF</code>)
            shatters into <strong>2 invalid raw UTF-8 byte tokens</strong> (<code class="text-[var(--code-foreground)]">0xDE</code> + <code class="text-[var(--code-foreground)]">0x80..0xBF</code>)
            — <strong>4 tokens per consonant+<em>fili</em> syllable</strong>! Non-Thaana text uses standard mark-aware pre-tokens for side-by-side comparison.
          </p>
        </div>
        <div id="byte-summary-pill" class="text-xs font-mono text-[var(--muted-foreground)]"></div>
      </div>

      <div id="utf8-byte-chips"
           class="flex flex-wrap gap-1.5 p-3.5 rounded-lg border border-[var(--border)] bg-[var(--content)] min-h-[64px] items-center"></div>

      <div class="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--muted-foreground)]">
        <div class="flex flex-wrap items-center gap-3">
          <span class="inline-flex items-center gap-1.5"><span class="w-3 h-3 rounded tok-byte-lead inline-block border"></span> <code>0xDE</code> UTF-8 lead byte (invalid UTF-8 alone)</span>
          <span class="inline-flex items-center gap-1.5"><span class="w-3 h-3 rounded tok-byte-trail inline-block border"></span> <code>0x80..0xBF</code> trail byte (consonant or <em>fili</em>)</span>
          <span class="inline-flex items-center gap-1.5"><span class="w-3 h-3 rounded tok-base inline-block border"></span> Non-Thaana base pre-token (est.)</span>
        </div>
        <button id="btn-expand-bytes" type="button" class="hidden px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] text-xs font-medium cursor-pointer hover:border-[var(--primary)]"></button>
      </div>
    </section>

    <!-- SECTION 4: LIVE API COST & CONTEXT-WINDOW SAVINGS -->
    <section class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-4">
      <div class="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 class="text-base font-semibold">4. Live Estimated API Cost &amp; Context-Window Savings</h2>
          <p class="text-xs text-[var(--muted-foreground)] mt-0.5">
            Computed directly from your input's live token ratio (raw UTF-8 byte fallback vs <code class="text-[var(--code-foreground)]">akuru</code> +4,096 BPE).
          </p>
        </div>
        <div class="flex flex-wrap items-center gap-3 text-xs">
          <label class="flex items-center gap-1.5 text-[var(--muted-foreground)]">
            Price ($/1M tok):
            <input id="api-price" type="number" min="0.05" max="100" step="0.25" value="2.50"
                   class="w-20 bg-[var(--content)] border border-[var(--border)] rounded-md px-2 py-1 font-mono text-[var(--foreground)]" />
          </label>
          <label class="flex items-center gap-1.5 text-[var(--muted-foreground)]">
            Volume (calls):
            <select id="api-volume" class="bg-[var(--content)] border border-[var(--border)] rounded-md px-2 py-1 text-[var(--foreground)]">
              <option value="100000">100K calls</option>
              <option value="1000000" selected>1M calls</option>
              <option value="10000000">10M calls</option>
            </select>
          </label>
        </div>
      </div>

      <div id="savings-grid" class="grid grid-cols-1 sm:grid-cols-3 gap-3"></div>
    </section>

    <footer class="text-xs text-[var(--muted-foreground)] flex flex-wrap items-center justify-between gap-2 pt-1 pb-4">
      <span>akuru (އަކުރު) Live Sandbox · Exact 4,096-token Thaana Syllable-Aligned BPE (__B64_CHARS__ B64 chars embedded)</span>
      <div class="flex items-center gap-3">
        <a href="./index.html" class="hover:text-[var(--primary)] underline-offset-2 hover:underline">Benchmark Explorer</a>
        <span>·</span>
        <a href="https://github.com/raidwaleed/akuru" target="_blank" rel="noopener noreferrer" class="hover:text-[var(--primary)] underline-offset-2 hover:underline">github.com/raidwaleed/akuru</a>
      </div>
    </footer>
  </div>

  <!-- PURE CLIENT-SIDE AKURU ENGINE (zero DOM dependencies; cross-validated against Python via Node) -->
  <script id="akuru-engine">
(function (globalScope) {
  "use strict";

  // Losslessly packed 3,602 uint16 merge pairs from results/patches/akuru_thaana_bpe_4096.json
  const MERGES_B64 = "__MERGES_B64__";

  const THAANA_START = 0x0780;
  const THAANA_END = 0x07BF;
  const FILI_START = 0x07A6;
  const FILI_END = 0x07B0;
  const NAA_CP = 0x07B1;

  // Exact routing regex matching Python akuru.fix.THAANA_WORD_RE
  const THAANA_WORD_RE = / ?[\u0780-\u07BF]+/g;

  // Exact JS Unicode pre-tokenizer regexes (/gu)
  const CL100K_LETTERS_RE = /(?:'[sStTdDmM]|'[rR][eE]|'[vV][eE]|'[lL][lL])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
  const MARK_AWARE_RE = /(?:'[sStTdDmM]|'[rR][eE]|'[vV][eE]|'[lL][lL])|[^\r\n\p{L}\p{N}\p{M}]?[\p{L}\p{M}]+|\p{N}{1,3}| ?[^\s\p{L}\p{N}\p{M}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

  const utf8Encoder = new TextEncoder();

  function isThaanaCp(cp) {
    return cp >= THAANA_START && cp <= THAANA_END;
  }

  function isThaanaConsonantCp(cp) {
    return (cp >= 0x0780 && cp <= 0x07A5) || cp === NAA_CP;
  }

  function isThaanaFiliCp(cp) {
    return cp >= FILI_START && cp <= FILI_END;
  }

  function utf8Length(str) {
    return utf8Encoder.encode(str).length;
  }

  function decodeBase64Bytes(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      out[i] = bin.charCodeAt(i);
    }
    return out;
  }

  function buildBaseAtoms() {
    const atoms = [" "];
    for (let cp = THAANA_START; cp <= THAANA_END; cp++) {
      atoms.push(String.fromCharCode(cp));
    }
    const consonants = [];
    for (let cp = 0x0780; cp <= 0x07A5; cp++) {
      consonants.push(String.fromCharCode(cp));
    }
    consonants.push(String.fromCharCode(NAA_CP));
    const filis = [];
    for (let cp = FILI_START; cp <= FILI_END; cp++) {
      filis.push(String.fromCharCode(cp));
    }
    for (let i = 0; i < consonants.length; i++) {
      for (let j = 0; j < filis.length; j++) {
        atoms.push(consonants[i] + filis[j]);
      }
    }
    return atoms;
  }

  // Reconstruct exact 4,096-entry vocabulary & 3,602 merge ranks
  const vocab = buildBaseAtoms();
  const BASE_ATOM_COUNT = vocab.length; // 494
  const tokenToId = new Map();
  for (let i = 0; i < vocab.length; i++) {
    tokenToId.set(vocab[i], i);
  }

  const mergeBytes = decodeBase64Bytes(MERGES_B64);
  const MERGE_COUNT = mergeBytes.length >>> 2;
  const VOCAB_STRIDE = 4096;
  const mergeRank = new Map();

  for (let rank = 0; rank < MERGE_COUNT; rank++) {
    const off = rank * 4;
    const ia = mergeBytes[off] | (mergeBytes[off + 1] << 8);
    const ib = mergeBytes[off + 2] | (mergeBytes[off + 3] << 8);
    const merged = vocab[ia] + vocab[ib];
    const mergedId = BASE_ATOM_COUNT + rank;
    vocab.push(merged);
    tokenToId.set(merged, mergedId);
    mergeRank.set(ia * VOCAB_STRIDE + ib, rank);
  }

  const VOCAB_SIZE = vocab.length; // 4096

  /**
   * Exact port of Python akuru.thaana.segment_thaana_clusters(text).
   */
  function segmentThaanaClusters(text) {
    const chars = Array.from(text);
    const units = [];
    const n = chars.length;
    let i = 0;
    while (i < n) {
      const ch = chars[i];
      const cp = ch.codePointAt(0);
      if (isThaanaConsonantCp(cp) && i + 1 < n && isThaanaFiliCp(chars[i + 1].codePointAt(0))) {
        units.push(ch + chars[i + 1]);
        i += 2;
      } else {
        units.push(ch);
        i += 1;
      }
    }
    return units;
  }

  /**
   * Exact port of Python akuru.fix.ThaanaSyllableBPE.encode_thaana_word(word).
   */
  function encodeThaanaWord(word) {
    const units = segmentThaanaClusters(word);
    let syms = new Array(units.length);
    for (let i = 0; i < units.length; i++) {
      const id = tokenToId.get(units[i]);
      if (id === undefined) {
        throw new Error("Non-Thaana symbol passed to encodeThaanaWord: " + JSON.stringify(units[i]));
      }
      syms[i] = id;
    }
    while (syms.length > 1) {
      let bestRank = Infinity;
      let bestA = -1;
      let bestB = -1;
      for (let i = 0; i < syms.length - 1; i++) {
        const r = mergeRank.get(syms[i] * VOCAB_STRIDE + syms[i + 1]);
        if (r !== undefined && r < bestRank) {
          bestRank = r;
          bestA = syms[i];
          bestB = syms[i + 1];
        }
      }
      if (bestRank === Infinity) {
        break;
      }
      const mergedId = BASE_ATOM_COUNT + bestRank;
      const next = [];
      let i = 0;
      const n = syms.length;
      while (i < n) {
        if (i + 1 < n && syms[i] === bestA && syms[i + 1] === bestB) {
          next.push(mergedId);
          i += 2;
        } else {
          next.push(syms[i]);
          i += 1;
        }
      }
      syms = next;
    }
    return syms;
  }

  function decodeThaanaIds(ids) {
    let out = "";
    for (let i = 0; i < ids.length; i++) {
      out += vocab[ids[i]];
    }
    return out;
  }

  /**
   * Exact port of Python akuru.thaana.extract_thaana_spans(text).
   */
  function extractThaanaSpans(text) {
    const chars = Array.from(text);
    const codepointByteSpans = [];
    const syllableByteSpans = [];
    let bareConsonantCount = 0;
    let filiCount = 0;
    let bytePos = 0;
    let i = 0;
    const n = chars.length;

    while (i < n) {
      const ch = chars[i];
      const cp = ch.codePointAt(0);
      const chLen = utf8Length(ch);
      if (isThaanaCp(cp)) {
        codepointByteSpans.push([bytePos, bytePos + chLen]);
        if (isThaanaConsonantCp(cp)) {
          if (i + 1 < n && isThaanaFiliCp(chars[i + 1].codePointAt(0))) {
            const filiLen = utf8Length(chars[i + 1]);
            syllableByteSpans.push([bytePos, bytePos + chLen + filiLen]);
            codepointByteSpans.push([bytePos + chLen, bytePos + chLen + filiLen]);
            filiCount += 1;
            bytePos += chLen + filiLen;
            i += 2;
            continue;
          } else {
            bareConsonantCount += 1;
          }
        } else if (isThaanaFiliCp(cp)) {
          filiCount += 1;
        }
      }
      bytePos += chLen;
      i += 1;
    }

    return {
      codepointByteSpans,
      syllableByteSpans,
      bareConsonantCount,
      filiCount,
      totalBytes: bytePos,
    };
  }

  /**
   * Exact port of Python akuru.thaana.count_splits(token_byte_lengths, spans).
   */
  function countSplits(tokenByteLengths, spans) {
    let totalBytes = 0;
    for (let i = 0; i < tokenByteLengths.length; i++) {
      totalBytes += tokenByteLengths[i];
    }
    const byteToTok = new Int32Array(totalBytes);
    let pos = 0;
    for (let tokIdx = 0; tokIdx < tokenByteLengths.length; tokIdx++) {
      const end = pos + tokenByteLengths[tokIdx];
      for (let b = pos; b < end; b++) {
        byteToTok[b] = tokIdx;
      }
      pos = end;
    }

    let byteSplits = 0;
    for (let i = 0; i < spans.codepointByteSpans.length; i++) {
      const s = spans.codepointByteSpans[i][0];
      const e = spans.codepointByteSpans[i][1];
      if (e <= totalBytes && byteToTok[s] !== byteToTok[e - 1]) {
        byteSplits += 1;
      }
    }

    let syllableSplitsTotal = 0;
    let syllableSplitsCleanCp = 0;
    for (let i = 0; i < spans.syllableByteSpans.length; i++) {
      const s = spans.syllableByteSpans[i][0];
      const e = spans.syllableByteSpans[i][1];
      if (e <= totalBytes && byteToTok[s] !== byteToTok[e - 1]) {
        syllableSplitsTotal += 1;
        const consIntact = byteToTok[s] === byteToTok[s + 1];
        const filiIntact = byteToTok[s + 2] === byteToTok[e - 1];
        if (consIntact && filiIntact) {
          syllableSplitsCleanCp += 1;
        }
      }
    }

    const cpCount = spans.codepointByteSpans.length;
    const sylCount = spans.syllableByteSpans.length;
    return {
      thaanaCodepoints: cpCount,
      utf8ByteSplits: byteSplits,
      utf8ByteSplitRate: cpCount > 0 ? byteSplits / cpCount : 0,
      thaanaSyllables: sylCount,
      syllableSplitsTotal: syllableSplitsTotal,
      syllableSplitsCleanCp: syllableSplitsCleanCp,
      syllableSplitRate: sylCount > 0 ? syllableSplitsTotal / sylCount : 0,
    };
  }

  function matchAllLossless(text, re) {
    if (!text) return [];
    const flags = re.flags.includes("g") ? re.flags : re.flags + "g";
    const clone = new RegExp(re.source, flags);
    const out = [];
    let lastEnd = 0;
    let m;
    while ((m = clone.exec(text)) !== null) {
      if (m.index > lastEnd) {
        out.push(text.slice(lastEnd, m.index));
      }
      if (m[0].length === 0) {
        clone.lastIndex += 1;
        continue;
      }
      out.push(m[0]);
      lastEnd = m.index + m[0].length;
    }
    if (lastEnd < text.length) {
      out.push(text.slice(lastEnd));
    }
    return out;
  }

  function hasThaana(str) {
    for (const ch of str) {
      if (isThaanaCp(ch.codePointAt(0))) return true;
    }
    return false;
  }

  /**
   * Encode arbitrary Dhivehi / mixed English-Dhivehi text with exact akuru Thaana BPE
   * routed via THAANA_WORD_RE and mark-aware pre-tokenization for non-Thaana spans.
   */
  function encodeText(text) {
    const tokens = [];
    const thaanaWords = [];
    const re = new RegExp(THAANA_WORD_RE.source, "g");
    let pos = 0;
    let akuruTokenCount = 0;
    let baseTokenCount = 0;
    let m;

    const pushNonThaana = (segment) => {
      const pieces = matchAllLossless(segment, MARK_AWARE_RE);
      for (let i = 0; i < pieces.length; i++) {
        const p = pieces[i];
        tokens.push({
          text: p,
          id: null,
          kind: "base",
          bytes: utf8Length(p),
        });
        baseTokenCount += 1;
      }
    };

    while ((m = re.exec(text)) !== null) {
      const start = m.index;
      if (start > pos) {
        pushNonThaana(text.slice(pos, start));
      }
      const word = m[0];
      const ids = encodeThaanaWord(word);
      thaanaWords.push({ word, ids });
      for (let i = 0; i < ids.length; i++) {
        const tid = ids[i];
        const tStr = vocab[tid];
        tokens.push({
          text: tStr,
          id: tid,
          kind: "akuru",
          isBaseAtom: tid < BASE_ATOM_COUNT,
          bytes: utf8Length(tStr),
        });
        akuruTokenCount += 1;
      }
      pos = start + word.length;
    }

    if (pos < text.length) {
      pushNonThaana(text.slice(pos));
    }

    const decoded = tokens.map((t) => t.text).join("");
    const spans = extractThaanaSpans(text);
    const splits = countSplits(
      tokens.map((t) => t.bytes),
      spans
    );

    return {
      tokens,
      thaanaWords,
      totalTokens: tokens.length,
      akuruTokenCount,
      baseTokenCount,
      decoded,
      roundtripExact: decoded === text,
      spans,
      splits,
    };
  }

  /**
   * Exact UTF-8 raw-byte fallback simulation for o200k / cl100k / DeepSeek-V3 / Llama 3.1
   * on Thaana codepoints (every Thaana codepoint -> 0xDE + 0x80..0xBF) paired with
   * mark-aware base pre-tokens on non-Thaana spans.
   */
  function simulateByteFallback(text) {
    const chunks = matchAllLossless(text, MARK_AWARE_RE);
    const tokens = [];
    let rawByteTokenCount = 0;
    let baseTokenCount = 0;

    for (let i = 0; i < chunks.length; i++) {
      const chunk = chunks[i];
      if (!hasThaana(chunk)) {
        tokens.push({
          text: chunk,
          kind: "base",
          bytes: utf8Length(chunk),
        });
        baseTokenCount += 1;
        continue;
      }
      let nonThaanaBuf = "";
      const flushBuf = () => {
        if (nonThaanaBuf.length > 0) {
          tokens.push({
            text: nonThaanaBuf,
            kind: "base",
            bytes: utf8Length(nonThaanaBuf),
          });
          baseTokenCount += 1;
          nonThaanaBuf = "";
        }
      };

      for (const ch of chunk) {
        const cp = ch.codePointAt(0);
        if (isThaanaCp(cp)) {
          flushBuf();
          const b = utf8Encoder.encode(ch);
          const cpHex = "U+" + cp.toString(16).toUpperCase().padStart(4, "0");
          const isFili = isThaanaFiliCp(cp);
          for (let j = 0; j < b.length; j++) {
            const hex = b[j].toString(16).toUpperCase().padStart(2, "0");
            tokens.push({
              text: "0x" + hex,
              byte: b[j],
              hex,
              kind: j === 0 ? "byte_lead" : "byte_trail",
              char: ch,
              cpHex,
              isFili,
              bytes: 1,
            });
            rawByteTokenCount += 1;
          }
        } else {
          nonThaanaBuf += ch;
        }
      }
      flushBuf();
    }

    const spans = extractThaanaSpans(text);
    const splits = countSplits(
      tokens.map((t) => t.bytes),
      spans
    );

    return {
      tokens,
      totalTokens: tokens.length,
      rawByteTokenCount,
      baseTokenCount,
      totalUtf8Bytes: spans.totalBytes,
      splits,
    };
  }

  /**
   * Exact JavaScript Unicode regex pre-tokenizer comparison:
   * cl100k letters-only vs mark-aware, flagging every backwards-sliced or orphaned fili.
   */
  function comparePretokenizers(text) {
    const clRaw = matchAllLossless(text, CL100K_LETTERS_RE);
    const mkRaw = matchAllLossless(text, MARK_AWARE_RE);
    const spans = extractThaanaSpans(text);

    let slicedFiliCount = 0;
    let orphanFiliCount = 0;

    const clChunks = clRaw.map((chunk) => {
      const chars = Array.from(chunk);
      const firstCp = chars.length > 0 ? chars[0].codePointAt(0) : -1;
      const startsWithFili = isThaanaFiliCp(firstCp);
      const secondCp = chars.length > 1 ? chars[1].codePointAt(0) : -1;
      const isSlicedFili = startsWithFili && isThaanaConsonantCp(secondCp);
      const isOrphanFili = startsWithFili && !isSlicedFili;
      if (isSlicedFili) slicedFiliCount += 1;
      if (isOrphanFili) orphanFiliCount += 1;
      return {
        text: chunk,
        bytes: utf8Length(chunk),
        hasThaana: hasThaana(chunk),
        startsWithFili,
        isSlicedFili,
        isOrphanFili,
      };
    });

    const mkChunks = mkRaw.map((chunk) => ({
      text: chunk,
      bytes: utf8Length(chunk),
      hasThaana: hasThaana(chunk),
    }));

    const clSplits = countSplits(
      clChunks.map((c) => c.bytes),
      spans
    );
    const mkSplits = countSplits(
      mkChunks.map((c) => c.bytes),
      spans
    );

    const clThaanaCount = clChunks.filter((c) => c.hasThaana).length;
    const mkThaanaCount = mkChunks.filter((c) => c.hasThaana).length;
    const shatterRatio = mkThaanaCount > 0
      ? clThaanaCount / mkThaanaCount
      : (mkChunks.length > 0 ? clChunks.length / mkChunks.length : 1.0);

    return {
      cl100k: {
        chunks: clChunks,
        count: clChunks.length,
        thaanaChunkCount: clThaanaCount,
        slicedFiliCount,
        orphanFiliCount,
        totalBrokenFiliChunks: slicedFiliCount + orphanFiliCount,
        splits: clSplits,
      },
      markAware: {
        chunks: mkChunks,
        count: mkChunks.length,
        thaanaChunkCount: mkThaanaCount,
        splits: mkSplits,
      },
      shatterRatio,
    };
  }

  function computeSavings(o200kTokens, akuruTokens, pricePerMillion, volumeCalls) {
    const safePrice = Number.isFinite(pricePerMillion) && pricePerMillion >= 0 ? pricePerMillion : 2.5;
    const safeVol = Number.isFinite(volumeCalls) && volumeCalls > 0 ? volumeCalls : 1000000;
    const baselineCost = (o200kTokens * safeVol / 1e6) * safePrice;
    const akuruCost = (akuruTokens * safeVol / 1e6) * safePrice;
    const savedUsd = Math.max(0, baselineCost - akuruCost);
    const savedPct = o200kTokens > 0 ? Math.max(0, (1 - akuruTokens / o200kTokens) * 100) : 0;
    const contextBoost = akuruTokens > 0 ? o200kTokens / akuruTokens : 1;
    return {
      baselineCost,
      akuruCost,
      savedUsd,
      savedPct,
      contextBoost,
    };
  }

  globalScope.AkuruEngine = {
    VERSION: "0.4.0",
    VOCAB_SIZE,
    BASE_ATOM_COUNT,
    MERGE_COUNT,
    vocab,
    tokenToId,
    mergeRank,
    isThaanaCp,
    isThaanaConsonantCp,
    isThaanaFiliCp,
    segmentThaanaClusters,
    encodeThaanaWord,
    decodeThaanaIds,
    extractThaanaSpans,
    countSplits,
    encodeText,
    simulateByteFallback,
    comparePretokenizers,
    computeSavings,
  };
})(typeof globalThis !== "undefined" ? globalThis : window);
  </script>

  <!-- INTERACTIVE SANDBOX UI (XSS-safe rendering) -->
  <script id="akuru-ui">
(function () {
  "use strict";

  const engine = window.AkuruEngine;
  const BYTE_RENDER_LIMIT = 240;
  let expandAllBytes = false;
  let lastSnapshot = null;

  const PRESETS = [
    {
      id: "country",
      label: "1. Country Name",
      hint: "Maldives (1 word)",
      text: "ދިވެހިރާއްޖެ",
    },
    {
      id: "capital",
      label: "2. Capital Sentence",
      hint: "The capital of the Maldives is Malé.",
      text: "ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ.",
    },
    {
      id: "codeswitch",
      label: "3. Code-Switching",
      hint: "English + Dhivehi tech prose",
      text: "Malé (މާލެ) ގައި AI startup އެއް ފަށާއިރު API cost ވަރަށް ބޮޑު.",
    },
    {
      id: "tikijehi",
      label: "4. Arabic Tiki-Jehi",
      hint: "Dotted Thaana consonants (ޙ ޤ ޚ ޝ)",
      text: "ޙަޤީޤަތުގައި ޤައުމީ ޚިދުމަތަކީ ޝަރަފުވެރި ވާޖިބެކެވެ.",
    },
    {
      id: "addu",
      label: "5. Addu Dialect (ޱ)",
      hint: "Southern retroflex naa (U+07B1)",
      text: "އައްޑޫ ބަހުން ޱާ އަކުރު ބޭނުންކޮށްގެން ލިޔެފައިވާ ޖުމްލަތައް.",
    },
  ];

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatVisibleToken(str) {
    if (str === " ") return "␣";
    if (str === "\n") return "↵";
    if (str === "\r\n") return "↵";
    if (str === "\t") return "⇥";
    return str
      .replace(/^ /, "␣")
      .replace(/\n/g, "↵")
      .replace(/\r/g, "")
      .replace(/\t/g, "⇥");
  }

  function formatUsd(amount) {
    if (amount >= 1000) {
      return "$" + amount.toLocaleString(undefined, { maximumFractionDigits: 0 });
    }
    if (amount >= 10) {
      return "$" + amount.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    }
    return "$" + amount.toFixed(3);
  }

  // Theme management (auto -> dark -> light)
  const themeOrder = ["auto", "dark", "light"];
  let themeIdx = 0;
  const themeBtn = document.getElementById("theme-toggle");
  const themeLabel = document.getElementById("theme-label");

  function applyTheme(mode) {
    if (mode === "auto") {
      document.documentElement.removeAttribute("data-theme");
      themeLabel.textContent = "Theme: Auto";
    } else if (mode === "dark") {
      document.documentElement.setAttribute("data-theme", "dark");
      themeLabel.textContent = "Theme: Dark";
    } else {
      document.documentElement.setAttribute("data-theme", "light");
      themeLabel.textContent = "Theme: Light";
    }
  }

  themeBtn.addEventListener("click", () => {
    themeIdx = (themeIdx + 1) % themeOrder.length;
    applyTheme(themeOrder[themeIdx]);
  });

  // DOM references
  const inputEl = document.getElementById("sandbox-input");
  const presetBar = document.getElementById("preset-bar");
  const inputStats = document.getElementById("input-stats");
  const optShowIds = document.getElementById("opt-show-ids");
  const optShowBytes = document.getElementById("opt-show-bytes");
  const btnClear = document.getElementById("btn-clear");
  const btnCopyIds = document.getElementById("btn-copy-ids");
  const btnExpandBytes = document.getElementById("btn-expand-bytes");
  const apiPriceEl = document.getElementById("api-price");
  const apiVolumeEl = document.getElementById("api-volume");

  function renderPresets(activeId) {
    presetBar.innerHTML = PRESETS.map((p) => {
      const active = p.id === activeId ? 'data-active="true"' : "";
      return (
        '<button type="button" class="preset-btn px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer" ' +
        'data-preset="' + escapeHtml(p.id) + '" ' + active + ' title="' + escapeHtml(p.hint) + '">' +
        escapeHtml(p.label) +
        "</button>"
      );
    }).join("");

    presetBar.querySelectorAll("button[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const found = PRESETS.find((p) => p.id === btn.dataset.preset);
        if (!found) return;
        expandAllBytes = false;
        inputEl.value = found.text;
        updateAll(found.id);
      });
    });
  }

  function renderAkuruChips(ak) {
    const el = document.getElementById("akuru-chips");
    const showIds = optShowIds.checked;
    const showBytes = optShowBytes.checked;

    if (ak.tokens.length === 0) {
      el.innerHTML = '<span class="text-xs text-[var(--muted-foreground)] italic">Type or choose a preset above to inspect live akuru tokens...</span>';
      document.getElementById("akuru-id-stream").textContent = "";
      return;
    }

    let colorIdx = 0;
    el.innerHTML = ak.tokens.map((tok) => {
      const isAkuru = tok.kind === "akuru";
      const cls = isAkuru ? "tok-c" + (colorIdx++ % 5) : "tok-base";
      const dirAttr = isAkuru ? ' dir="rtl"' : "";
      const vis = formatVisibleToken(tok.text);
      const subParts = [];
      if (showIds) {
        subParts.push(isAkuru ? "#" + tok.id : "base");
      }
      if (showBytes) {
        subParts.push(tok.bytes + "B");
      }
      const title = isAkuru
        ? "akuru token #" + tok.id + (tok.isBaseAtom ? " (base atom)" : " (BPE merge)") + " · " + tok.bytes + " UTF-8 bytes"
        : "Non-Thaana base pre-token · " + tok.bytes + " UTF-8 bytes";

      return (
        '<span class="tok-chip ' + cls + '" title="' + escapeHtml(title) + '">' +
        '<span class="font-medium thaana-font text-sm"' + dirAttr + ">" + escapeHtml(vis) + "</span>" +
        (subParts.length
          ? '<span class="text-[10px] font-mono text-[var(--muted-foreground)] mt-0.5">' + escapeHtml(subParts.join(" · ")) + "</span>"
          : "") +
        "</span>"
      );
    }).join("");

    const thaanaIds = ak.tokens.filter((t) => t.kind === "akuru").map((t) => t.id);
    const preview = thaanaIds.length > 24
      ? "[" + thaanaIds.slice(0, 24).join(", ") + ", … +" + (thaanaIds.length - 24) + " more]"
      : "[" + thaanaIds.join(", ") + "]";
    document.getElementById("akuru-id-stream").textContent =
      thaanaIds.length > 0 ? "Thaana IDs: " + preview : "No Thaana codepoints in input";
  }

  function renderPretokComparison(pt) {
    const ratioBadge = document.getElementById("badge-shatter-ratio");
    ratioBadge.textContent = pt.shatterRatio.toFixed(2) + "× shatter";

    document.getElementById("pretok-cl100k-meta").innerHTML =
      '<span style="color: var(--error)">' + pt.cl100k.count + " chunks</span>" +
      ' · <span class="text-[var(--muted-foreground)]">' + pt.cl100k.totalBrokenFiliChunks + " sliced fili</span>";

    document.getElementById("pretok-mark-meta").innerHTML =
      '<span style="color: var(--success)">' + pt.markAware.count + " chunks</span>" +
      ' · <span class="text-[var(--muted-foreground)]">' + (pt.markAware.splits.syllableSplitRate * 100).toFixed(1) + "% syl split</span>";

    const clEl = document.getElementById("pretok-cl100k-chips");
    if (pt.cl100k.chunks.length === 0) {
      clEl.innerHTML = '<span class="text-xs text-[var(--muted-foreground)] italic">No input</span>';
    } else {
      clEl.innerHTML = pt.cl100k.chunks.map((c) => {
        const cls = c.isSlicedFili ? "tok-sliced" : (c.isOrphanFili ? "tok-orphan" : "tok-base");
        const tag = c.isSlicedFili ? "⚠ sliced fili" : (c.isOrphanFili ? "⚠ orphan fili" : "");
        const title = c.isSlicedFili
          ? "Backwards-sliced fili: previous consonant's vowel mark glued onto next consonant"
          : c.isOrphanFili
          ? "Orphaned fili: combining mark detached from its consonant"
          : "Pre-token chunk";
        return (
          '<span class="tok-chip ' + cls + '" title="' + escapeHtml(title) + '">' +
          '<span class="thaana-font font-medium text-sm"' + (c.hasThaana ? ' dir="rtl"' : "") + ">" +
          escapeHtml(formatVisibleToken(c.text)) +
          "</span>" +
          (tag ? '<span class="text-[9px] font-mono" style="color: var(--error)">' + escapeHtml(tag) + "</span>" : "") +
          "</span>"
        );
      }).join("");
    }

    const mkEl = document.getElementById("pretok-mark-chips");
    if (pt.markAware.chunks.length === 0) {
      mkEl.innerHTML = '<span class="text-xs text-[var(--muted-foreground)] italic">No input</span>';
    } else {
      mkEl.innerHTML = pt.markAware.chunks.map((c) => {
        const cls = c.hasThaana ? "tok-valid" : "tok-base";
        return (
          '<span class="tok-chip ' + cls + '">' +
          '<span class="thaana-font font-medium text-sm"' + (c.hasThaana ? ' dir="rtl"' : "") + ">" +
          escapeHtml(formatVisibleToken(c.text)) +
          "</span></span>"
        );
      }).join("");
    }
  }

  function renderUtf8Bytes(bf) {
    document.getElementById("badge-o200k-count").textContent = bf.totalTokens + " tokens";
    document.getElementById("byte-summary-pill").textContent =
      bf.rawByteTokenCount + " raw Thaana byte tokens · " + bf.baseTokenCount + " base pre-tokens";

    const el = document.getElementById("utf8-byte-chips");
    if (bf.tokens.length === 0) {
      el.innerHTML = '<span class="text-xs text-[var(--muted-foreground)] italic">No input</span>';
      btnExpandBytes.classList.add("hidden");
      return;
    }

    const truncated = !expandAllBytes && bf.tokens.length > BYTE_RENDER_LIMIT;
    const slice = truncated ? bf.tokens.slice(0, BYTE_RENDER_LIMIT) : bf.tokens;

    el.innerHTML = slice.map((tok) => {
      if (tok.kind === "base") {
        return (
          '<span class="tok-chip tok-base" title="Non-Thaana base pre-token">' +
          '<span class="font-medium text-xs">' + escapeHtml(formatVisibleToken(tok.text)) + "</span>" +
          '<span class="text-[9px] font-mono text-[var(--muted-foreground)]">base</span>' +
          "</span>"
        );
      }
      const cls = tok.kind === "byte_lead" ? "tok-byte-lead" : "tok-byte-trail";
      const sub = tok.kind === "byte_lead"
        ? tok.char + " " + tok.cpHex
        : (tok.isFili ? "fili" : "cons");
      const title = "Raw UTF-8 byte " + tok.text + " of Thaana " + (tok.isFili ? "fili" : "consonant") + " " + tok.char + " (" + tok.cpHex + ")";
      return (
        '<span class="tok-chip ' + cls + '" title="' + escapeHtml(title) + '">' +
        '<span class="font-mono font-semibold text-xs">' + escapeHtml(tok.text) + "</span>" +
        '<span class="text-[9px] font-mono text-[var(--muted-foreground)] thaana-font">' + escapeHtml(sub) + "</span>" +
        "</span>"
      );
    }).join("");

    if (truncated) {
      btnExpandBytes.classList.remove("hidden");
      btnExpandBytes.textContent = "Show all " + bf.tokens.length + " tokens (+" + (bf.tokens.length - BYTE_RENDER_LIMIT) + " hidden)";
    } else if (bf.tokens.length > BYTE_RENDER_LIMIT) {
      btnExpandBytes.classList.remove("hidden");
      btnExpandBytes.textContent = "Collapse to first " + BYTE_RENDER_LIMIT + " tokens";
    } else {
      btnExpandBytes.classList.add("hidden");
    }
  }

  function renderSavings(bf, ak) {
    const price = parseFloat(apiPriceEl.value);
    const vol = parseInt(apiVolumeEl.value, 10);
    const s = engine.computeSavings(bf.totalTokens, ak.totalTokens, price, vol);
    const volLabel = vol >= 1e6 ? (vol / 1e6) + "M" : (vol / 1e3) + "K";

    document.getElementById("savings-grid").innerHTML =
      '<div class="rounded-lg border border-[var(--border)] bg-[var(--content)] p-3.5 space-y-1">' +
        '<div class="text-xs text-[var(--muted-foreground)]">Unmodified o200k / GPT-4o (' + escapeHtml(volLabel) + " calls)</div>" +
        '<div class="text-2xl font-bold font-mono tabular-nums" style="color: var(--error)">' + escapeHtml(formatUsd(s.baselineCost)) + "</div>" +
        '<div class="text-xs text-[var(--muted-foreground)] font-mono">' + bf.totalTokens + " tok/call · " + (bf.totalTokens * vol / 1e6).toFixed(1) + "M total tok</div>" +
      "</div>" +
      '<div class="rounded-lg border border-[var(--border)] bg-[var(--content)] p-3.5 space-y-1">' +
        '<div class="text-xs text-[var(--muted-foreground)]">With akuru (+4,096 BPE · ' + escapeHtml(volLabel) + " calls)</div>" +
        '<div class="text-2xl font-bold font-mono tabular-nums" style="color: var(--success)">' + escapeHtml(formatUsd(s.akuruCost)) + "</div>" +
        '<div class="text-xs text-[var(--muted-foreground)] font-mono">' + ak.totalTokens + " tok/call · " + (ak.totalTokens * vol / 1e6).toFixed(1) + "M total tok</div>" +
      "</div>" +
      '<div class="rounded-lg border border-[var(--border)] bg-[var(--content)] p-3.5 space-y-1">' +
        '<div class="text-xs text-[var(--muted-foreground)]">Estimated Cost Reduction &amp; Context Gain</div>' +
        '<div class="text-2xl font-bold font-mono tabular-nums" style="color: var(--primary)">' +
          escapeHtml(formatUsd(s.savedUsd)) + ' <span class="text-sm font-semibold">(-' + s.savedPct.toFixed(1) + "%)</span>" +
        "</div>" +
        '<div class="text-xs text-[var(--muted-foreground)] font-mono">' + s.contextBoost.toFixed(2) + "× more text fits in 128k context</div>" +
      "</div>";
  }

  function updateAll(activePresetId) {
    const text = inputEl.value;
    const ak = engine.encodeText(text);
    const bf = engine.simulateByteFallback(text);
    const pt = engine.comparePretokenizers(text);
    lastSnapshot = { text, ak, bf, pt };

    const matchedPreset = activePresetId || (PRESETS.find((p) => p.text === text) || {}).id || "";
    presetBar.querySelectorAll("button[data-preset]").forEach((btn) => {
      btn.setAttribute("data-active", btn.dataset.preset === matchedPreset ? "true" : "false");
    });

    const charCount = Array.from(text).length;
    inputStats.innerHTML =
      "<span>" + charCount + " chars</span>" +
      "<span>·</span>" +
      "<span>" + ak.spans.codepointByteSpans.length + " Thaana codepoints</span>" +
      "<span>·</span>" +
      "<span>" + ak.spans.syllableByteSpans.length + " syllables</span>" +
      "<span>·</span>" +
      "<span>" + ak.spans.totalBytes + " UTF-8 bytes</span>";

    // KPIs
    document.getElementById("kpi-akuru-tokens").textContent = ak.totalTokens.toLocaleString();
    document.getElementById("kpi-akuru-sub").textContent =
      ak.akuruTokenCount + " Thaana · " + ak.baseTokenCount + " base";
    document.getElementById("badge-akuru-count").textContent = ak.totalTokens + " tokens";

    const compRatio = ak.totalTokens > 0 ? bf.totalTokens / ak.totalTokens : 0;
    const savedPct = bf.totalTokens > 0 ? (1 - ak.totalTokens / bf.totalTokens) * 100 : 0;
    document.getElementById("kpi-compression").textContent =
      ak.totalTokens > 0 ? compRatio.toFixed(2) + "×" : "—";
    document.getElementById("kpi-compression-sub").textContent =
      bf.totalTokens + " → " + ak.totalTokens + " (" + (savedPct >= 0 ? "-" : "+") + Math.abs(savedPct).toFixed(1) + "%)";

    const akBytePct = (ak.splits.utf8ByteSplitRate * 100).toFixed(1) + "%";
    const bfBytePct = (bf.splits.utf8ByteSplitRate * 100).toFixed(1) + "%";
    document.getElementById("kpi-byte-splits").textContent = akBytePct;
    document.getElementById("kpi-byte-splits-sub").textContent = "o200k: " + bfBytePct;

    const akSylPct = (ak.splits.syllableSplitRate * 100).toFixed(1) + "%";
    const bfSylPct = (bf.splits.syllableSplitRate * 100).toFixed(1) + "%";
    document.getElementById("kpi-syl-splits").textContent = akSylPct;
    document.getElementById("kpi-syl-splits-sub").textContent = "o200k: " + bfSylPct;

    const rtEl = document.getElementById("kpi-roundtrip");
    const rtBadge = document.getElementById("badge-roundtrip");
    if (ak.roundtripExact) {
      rtEl.textContent = "✓ Exact";
      rtEl.style.color = "var(--success)";
      rtBadge.textContent = "✓ decode(encode(x)) === x";
      rtBadge.style.color = "var(--success)";
    } else {
      rtEl.textContent = "✗ Mismatch";
      rtEl.style.color = "var(--error)";
      rtBadge.textContent = "✗ Round-trip mismatch";
      rtBadge.style.color = "var(--error)";
    }

    renderAkuruChips(ak);
    renderPretokComparison(pt);
    renderUtf8Bytes(bf);
    renderSavings(bf, ak);
  }

  // Wire events
  inputEl.addEventListener("input", () => {
    expandAllBytes = false;
    updateAll("");
  });
  optShowIds.addEventListener("change", () => lastSnapshot && renderAkuruChips(lastSnapshot.ak));
  optShowBytes.addEventListener("change", () => lastSnapshot && renderAkuruChips(lastSnapshot.ak));
  apiPriceEl.addEventListener("input", () => lastSnapshot && renderSavings(lastSnapshot.bf, lastSnapshot.ak));
  apiVolumeEl.addEventListener("change", () => lastSnapshot && renderSavings(lastSnapshot.bf, lastSnapshot.ak));

  btnClear.addEventListener("click", () => {
    inputEl.value = "";
    expandAllBytes = false;
    updateAll("");
    inputEl.focus();
  });

  btnExpandBytes.addEventListener("click", () => {
    expandAllBytes = !expandAllBytes;
    if (lastSnapshot) renderUtf8Bytes(lastSnapshot.bf);
  });

  btnCopyIds.addEventListener("click", () => {
    if (!lastSnapshot) return;
    const payload = JSON.stringify({
      input: lastSnapshot.text,
      akuru_token_count: lastSnapshot.ak.totalTokens,
      o200k_raw_byte_token_count: lastSnapshot.bf.totalTokens,
      roundtrip_exact: lastSnapshot.ak.roundtripExact,
      utf8_byte_split_rate: lastSnapshot.ak.splits.utf8ByteSplitRate,
      syllable_split_rate: lastSnapshot.ak.splits.syllableSplitRate,
      tokens: lastSnapshot.ak.tokens.map((t) => ({ text: t.text, id: t.id, kind: t.kind, bytes: t.bytes })),
    }, null, 2);
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(payload).then(() => {
        const orig = btnCopyIds.textContent;
        btnCopyIds.textContent = "Copied!";
        setTimeout(() => { btnCopyIds.textContent = orig; }, 1200);
      }).catch(() => {});
    }
  });

  // Initialize with preset 2 (Capital sentence)
  renderPresets("capital");
  inputEl.value = PRESETS[1].text;
  updateAll("capital");
})();
  </script>
</body>
</html>
"""


def render_sandbox_html(merges_b64: str, meta: dict[str, int]) -> str:
    """Render the complete self-contained HTML playground with embedded JS BPE engine."""
    return (
        HTML_TEMPLATE.replace("__MERGES_B64__", merges_b64)
        .replace("__B64_CHARS__", f"{meta['b64_chars']:,}")
    )


def build_sandbox(
    patch_path: Path = PATCH_PATH,
    output_path: Path = OUTPUT_PATH,
) -> dict[str, int]:
    """Compile docs/sandbox.html from results/patches/akuru_thaana_bpe_4096.json."""
    merges_b64, meta = pack_bpe_merges_base64(patch_path)
    html = render_sandbox_html(merges_b64, meta)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    meta["html_bytes"] = output_path.stat().st_size
    return meta


def main() -> None:
    meta = build_sandbox()
    print(
        f"Built {OUTPUT_PATH} ({meta['html_bytes']:,} bytes) from {PATCH_PATH.name}: "
        f"{meta['vocab_size']} vocab ({meta['base_atoms']} base + {meta['num_merges']} merges), "
        f"embedded merge table = {meta['b64_chars']:,} Base64 chars ({meta['raw_bytes']:,} raw bytes)."
    )


if __name__ == "__main__":
    main()
