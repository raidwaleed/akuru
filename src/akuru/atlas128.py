"""Full 128-language NTREX-128 pre-tokenization shatter atlas (Regmi et al., 2026).

Extends Regmi et al. (Aug 2026, arXiv:2608.26449; 26 FLORES-200 languages, omitting Dhivehi)
to all 128 distinct language varieties in Microsoft Research's parallel NTREX-128 benchmark
(1,997 parallel sentences each) plus a controlled parallel Semitic vocalization probe
comparing everyday unedited Dhivehi (Thaana) against fully vocalized Arabic (tashkeel)
and fully pointed Hebrew (niqqud) on identical NTREX-128 sentences.

Downloads are cached under ``/tmp/ntrex128_all/`` so repository ``data/`` stays clean.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import tarfile
import time
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from akuru.metrics import (
    CL100K_PRETOK_RE,
    CL100K_REPAIRED_RE,
    GPT2_LETTERS_RE,
    GPT2_MARKS_RE,
)

NTREX_TARBALL_URL = (
    "https://github.com/MicrosoftTranslator/NTREX/archive/refs/heads/main.tar.gz"
)
DEFAULT_CACHE_DIR = Path("/tmp/ntrex128_all")
DEFAULT_JSON_OUT = Path("results/ntrex_shatter_atlas_128.json")
DEFAULT_CSV_OUT = Path("results/ntrex_shatter_atlas_128.csv")

# Scripts that do not delimit words with ASCII whitespace (scriptio continua or
# syllable-punctuation delimited like Tibetan/Dzongkha tsheg U+0F0B).
NON_WHITESPACE_SCRIPTS: frozenset[str] = frozenset(
    {
        "Han",
        "Japanese (Kana/Han)",
        "Thai",
        "Lao",
        "Khmer",
        "Myanmar",
        "Tibetan",
    }
)

# Controlled parallel probe on 10 clean NTREX-128 sentences (0-indexed).
# Each (idx, arb_vocalized_tashkeel, heb_pointed_niqqud) entry satisfies the exact
# invariance property: stripping Mn marks recovers the unmodified NTREX-128 arb/heb line.
SEMITIC_VOCALIZATION_PROBE: tuple[tuple[int, str, str], ...] = (
    (
        25,
        "وَقَالَ سَبَبُ اخْتِفَاءِ الْبَارَاتِ أَمْرٌ مَفْهُومٌ.",
        "לִדְבָרָיו אֶפְשָׁר לְהָבִין אֶת הַהֵעָלְמוּת שֶׁל בָּרִים.",
    ),
    (
        26,
        'وَقَالَ "إِنَّ النَّاسَ يَخْتَلِطُونَ بِالْآخَرِينَ بِطُرُقٍ مُخْتَلِفَةٍ" فِي هَذِهِ الْأَيَّامِ.',
        "„חַיֵּי הַחֶבְרָה שֶׁל אֲנָשִׁים הַיּוֹם מִתְנַהֲלִים אַחֶרֶת“, צִיֵּין.",
    ),
    (
        27,
        '"لَمْ تَعُدِ الْبَارَاتُ أَمَاكِنَ مُرِيحَةً فِي الْحَيِّ يَذْهَبُ النَّاسُ إِلَيْهَا بِانْتِظَامٍ."',
        '"בָּרִים הֵם כְּבָר לֹא הַסָּלוֹן הַשְּׁכוּנָתִי שֶׁבּוֹ אֲנָשִׁים מְבַקְּרִים עַל בָּסִיס קָבוּעַ."',
    ),
    (
        42,
        "وَاشْتَكَى بَعْضُ الْأَبْرَشِيِّينَ مِنْ غِيَابِ الْمِصْدَاقِيَّةِ مِنْ جَانِبِ مَجْلِسِ الْكَنِيسَةِ.",
        "חֵלֶק מֵהַמַּאֲמִינִים הִתְלוֹנְנוּ עַל הֵיעָדֵר שְׁקִיפוּת מִצַּד הַבִּישׁוֹפוּת.",
    ),
    (
        52,
        "وَمِنْ غَيْرِ الْمَعْرُوفِ فَصِيلَةُ سَمَكَةِ الْقِرْشِ الْمَسْؤُولَةِ عَنِ الْهُجُومِ.",
        "לֹא יָדוּעַ מֵאֵיזֶה זַן הַכָּרִישׁ שֶׁתָּקַף אֶת הַנַּעַר.",
    ),
    (
        54,
        "وَأَضَافَ جَايِلْزُ بِأَنَّ الضَّحِيَّةَ قَدْ تَعَرَّضَ لِإِصَابَاتٍ فِي مِنْطَقَةِ الْجِذْعِ الْعُلْوِيِّ.",
        "גַּיְילְס הוֹסִיף שֶׁהַקּוֹרְבָּן סָפַג פְּצִיעוֹת טְרָאוּמָטִיּוֹת בְּאֵזוֹר הַגּוּף הָעֶלְיוֹן.",
    ),
    (
        73,
        "كَمَا اسْتَثْمَرْنَا فِي زُمَلَائِنَا الْمُدَرَّبِينَ عَلَى نَحْوٍ خَاصٍّ الَّذِينَ سَيُتَاحُونَ لِتَقْدِيمِ الْمَشُورَةِ.",
        "בְּנוֹסָף, הִשְׁקַעְנוּ בְּעוֹבְדִים שֶׁהוּכְשְׁרוּ בִּמְיוּחָד וְיִהְיוּ נְגִישִׁים לְמַתַּן יִיעוּץ בַּמָּקוֹם.",
    ),
    (
        85,
        "وَكَانَ هَذَا يُمَثِّلُ مُسْتَقْبَلَهَا عَلَى الْمَدَى الطَّوِيلِ الَّذِي سَيَنْتَظِرُهَا خِلَالَ الْعُقُودِ الْقَلِيلَةِ الْقَادِمَةِ.",
        "זֶה הָיָה אָמוּר לִהְיוֹת הֶעָתִיד שֶׁלָּהּ לַטְּוָוח הָאָרוֹךְ שֶׁיְּסַפֵּק לָהּ הַכְנָסָה בָּעֲשׂוֹרִים הַקְּרוֹבִים.",
    ),
    (
        90,
        "وَقَدْ يَعْنِي الْأَمْرُ نِهَايَةَ الصَّدَاقَةِ الطَّوِيلَةِ.",
        "וְזֶה עָשׂוּי לְהָבִיא לְסִיּוּמָהּ שֶׁל חֲבֵרוּת אֲרוּכָּה.",
    ),
    (
        99,
        'قَالَ تْرَامْبُ مَزْحَتَهُ بِصَوْتِ "مُذِيعِ الْأَخْبَارِ".',
        "אָמַר טְרַאמְפּ בְּקוֹל שֶׁל „מַגִּישׁ חֲדָשׁוֹת“.",
    ),
)

CSV_COLUMNS: tuple[str, ...] = (
    "rank_all_gpt2_shatter",
    "rank_ws_gpt2_shatter",
    "rank_all_cl100k_floor_vs_en",
    "rank_all_mn_share",
    "rank_all_combining_mark_share",
    "lang",
    "language_name",
    "script_family",
    "whitespace_delimited",
    "sentences",
    "combining_mark_share",
    "mn_share",
    "mc_share",
    "gpt2_shatter_ratio",
    "gpt2_bound_tok_per_word",
    "gpt2_fixed_tok_per_word",
    "gpt2_bound_tok_per_100c",
    "cl100k_shatter_ratio",
    "cl100k_floor_vs_en",
    "cl100k_repaired_floor_vs_en",
    "space_ratio",
    "chars_per_ws_token",
    "letters_count",
    "mn_count",
    "mc_count",
    "gpt2_letters_pretokens",
    "gpt2_marks_pretokens",
    "cl100k_letters_pretokens",
    "cl100k_marks_pretokens",
)


def strip_nonspacing_marks(text: str) -> str:
    """Remove all Unicode Mn (Nonspacing Mark) characters from text."""
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def detect_script_family(lines: list[str] | str) -> str:
    """Infer majority Unicode script family from letter codepoints (category L*)."""
    text = lines if isinstance(lines, str) else "\n".join(lines)
    counts: Counter[str] = Counter()
    for ch in text:
        if not unicodedata.category(ch).startswith("L"):
            continue
        name = unicodedata.name(ch, "")
        if not name:
            continue
        first = name.split()[0]
        if first == "CJK":
            counts["Han"] += 1
        elif first in ("HIRAGANA", "KATAKANA"):
            counts["Kana"] += 1
        elif first == "HANGUL":
            counts["Hangul"] += 1
        else:
            counts[first.title()] += 1
    if not counts:
        return "Unknown"
    total = sum(counts.values())
    if counts.get("Kana", 0) > 0 and counts.get("Han", 0) > 0:
        if (counts["Kana"] + counts["Han"]) / total > 0.5:
            return "Japanese (Kana/Han)"
    return counts.most_common(1)[0][0]


def is_whitespace_delimited(
    script_family: str,
    space_ratio: float,
    chars_per_ws_token: float,
) -> bool:
    """Classify whether a corpus uses whitespace to delimit words.

    Combines typological script classification with empirical space-density bounds
    (on NTREX-128, both criteria agree identically across all 128 languages: every
    non-whitespace script has space_ratio <= 0.0691 and chars_per_ws_token >= 13.3,
    while every whitespace-delimited language has space_ratio >= 0.0948 and
    chars_per_ws_token <= 9.9).
    """
    if script_family in NON_WHITESPACE_SCRIPTS:
        return False
    return space_ratio >= 0.05 and chars_per_ws_token <= 12.0


def parse_languages_tsv(tsv_path: Path) -> dict[str, str]:
    """Parse NTREX LANGUAGES.tsv mapping ISO/BCP-47 codes to language names."""
    mapping: dict[str, str] = {}
    if not tsv_path.exists():
        return mapping
    for line in tsv_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            mapping[parts[0]] = parts[1].strip()
    return mapping


def fetch_ntrex128_all(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force: bool = False,
) -> tuple[dict[str, Path], dict[str, str], list[str]]:
    """Fetch and cache all NTREX-128 language files from MicrosoftTranslator/NTREX.

    Downloads the repository tarball once into ``cache_dir`` if not already cached.
    Returns ``(lang_to_path, lang_names, excluded_files)``.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing = list(cache_dir.glob("newstest2019-*.txt"))
    tsv_path = cache_dir / "LANGUAGES.tsv"

    if force or len(existing) < 120 or not tsv_path.exists():
        req = urllib.request.Request(
            NTREX_TARBALL_URL,
            headers={"User-Agent": "akuru-atlas128/0.3"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            tar_bytes = resp.read()
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                if "/NTREX-128/" in member.name and member.name.endswith(".txt"):
                    fname = Path(member.name).name
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        (cache_dir / fname).write_bytes(extracted.read())
                elif member.name.endswith("/LANGUAGES.tsv"):
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        tsv_path.write_bytes(extracted.read())

    lang_names = parse_languages_tsv(tsv_path)
    lang_names.setdefault("eng", "English (source)")

    lang_files: dict[str, Path] = {}
    excluded_files: list[str] = []
    for path in sorted(cache_dir.glob("newstest2019-*.txt")):
        fname = path.name
        if fname == "newstest2019-src.eng.txt":
            lang_files["eng"] = path
        elif fname.startswith("newstest2019-ref."):
            code = fname[len("newstest2019-ref.") : -len(".txt")]
            lang_files[code] = path
        else:
            # e.g. newstest2019-ref-2.spa.txt (duplicate second Spanish reference)
            excluded_files.append(fname)

    return lang_files, lang_names, excluded_files


def compute_language_shatter_metrics(
    lines: list[str],
    en_cl100k_repaired_total: int,
    lang: str = "",
    language_name: str = "",
) -> dict[str, Any]:
    """Compute exact Regmi et al. (2026) pre-tokenization shatter bounds for one corpus."""
    words = sum(len(s.split()) for s in lines)
    chars = sum(len(s) for s in lines)
    spaces = sum(s.count(" ") for s in lines)

    g_l = sum(len(GPT2_LETTERS_RE.findall(s)) for s in lines)
    g_lm = sum(len(GPT2_MARKS_RE.findall(s)) for s in lines)
    c_l = sum(len(CL100K_PRETOK_RE.findall(s)) for s in lines)
    c_lm = sum(len(CL100K_REPAIRED_RE.findall(s)) for s in lines)

    n_letters = 0
    n_mn = 0
    n_mc = 0
    for s in lines:
        for ch in s:
            cat = unicodedata.category(ch)
            if cat.startswith("L"):
                n_letters += 1
            elif cat == "Mn":
                n_mn += 1
            elif cat == "Mc":
                n_mc += 1

    denom = n_letters + n_mn + n_mc
    mark_share = (n_mn + n_mc) / denom if denom else 0.0
    mn_share = n_mn / denom if denom else 0.0
    mc_share = n_mc / denom if denom else 0.0

    space_ratio = spaces / chars if chars else 0.0
    chars_per_ws_token = chars / words if words else 0.0
    script_family = detect_script_family(lines)
    ws_delim = is_whitespace_delimited(script_family, space_ratio, chars_per_ws_token)

    return {
        "lang": lang,
        "language_name": language_name or lang,
        "script_family": script_family,
        "whitespace_delimited": ws_delim,
        "sentences": len(lines),
        "total_chars": chars,
        "total_words_ws": words,
        "space_ratio": round(space_ratio, 4),
        "chars_per_ws_token": round(chars_per_ws_token, 2),
        "letters_count": n_letters,
        "mn_count": n_mn,
        "mc_count": n_mc,
        "combining_mark_share": round(mark_share, 4),
        "mn_share": round(mn_share, 4),
        "mc_share": round(mc_share, 4),
        "gpt2_letters_pretokens": g_l,
        "gpt2_marks_pretokens": g_lm,
        "gpt2_shatter_ratio": round(g_l / g_lm, 3) if g_lm else 0.0,
        "gpt2_bound_tok_per_word": round(g_l / words, 3) if (ws_delim and words) else None,
        "gpt2_fixed_tok_per_word": round(g_lm / words, 3) if (ws_delim and words) else None,
        "gpt2_bound_tok_per_100c": round(100.0 * g_l / chars, 2) if chars else 0.0,
        "cl100k_letters_pretokens": c_l,
        "cl100k_marks_pretokens": c_lm,
        "cl100k_shatter_ratio": round(c_l / c_lm, 3) if c_lm else 0.0,
        "cl100k_floor_vs_en": round(c_l / en_cl100k_repaired_total, 3)
        if en_cl100k_repaired_total
        else 0.0,
        "cl100k_repaired_floor_vs_en": round(c_lm / en_cl100k_repaired_total, 3)
        if en_cl100k_repaired_total
        else 0.0,
    }


def assign_atlas_rankings(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort rows by gpt2_shatter_ratio descending and assign global & whitespace ranks."""
    rows_sorted = sorted(
        rows,
        key=lambda r: (
            -r["gpt2_shatter_ratio"],
            -r["cl100k_floor_vs_en"],
            r["lang"],
        ),
    )

    ws_rank = 0
    for idx, row in enumerate(rows_sorted, start=1):
        row["rank_all_gpt2_shatter"] = idx
        if row["whitespace_delimited"]:
            ws_rank += 1
            row["rank_ws_gpt2_shatter"] = ws_rank
        else:
            row["rank_ws_gpt2_shatter"] = None

    for metric_key, rank_key in (
        ("cl100k_floor_vs_en", "rank_all_cl100k_floor_vs_en"),
        ("mn_share", "rank_all_mn_share"),
        ("combining_mark_share", "rank_all_combining_mark_share"),
    ):
        order = sorted(
            rows_sorted,
            key=lambda r: (-r[metric_key], -r["gpt2_shatter_ratio"], r["lang"]),
        )
        for rank_idx, row in enumerate(order, start=1):
            row[rank_key] = rank_idx

    return rows_sorted


def run_semitic_vocalization_probe(lang_files: dict[str, Path]) -> dict[str, Any]:
    """Compare everyday unedited Dhivehi against vocalized Arabic & pointed Hebrew.

    Evaluates 10 identical NTREX-128 parallel sentences across English, unedited
    Dhivehi, unvocalized & fully vocalized Arabic (tashkeel), and unpointed &
    fully pointed Hebrew (niqqud). Verifies exact strip-Mn identity for every sentence.
    """
    eng_all = lang_files["eng"].read_text(encoding="utf-8").splitlines()
    div_all = lang_files["div"].read_text(encoding="utf-8").splitlines()
    arb_all = lang_files["arb"].read_text(encoding="utf-8").splitlines()
    heb_all = lang_files["heb"].read_text(encoding="utf-8").splitlines()

    eng_s: list[str] = []
    div_s: list[str] = []
    arb_u: list[str] = []
    arb_v: list[str] = []
    heb_u: list[str] = []
    heb_v: list[str] = []
    sentence_records: list[dict[str, Any]] = []

    for idx, arb_voc, heb_voc in SEMITIC_VOCALIZATION_PROBE:
        if strip_nonspacing_marks(arb_voc) != arb_all[idx]:
            raise ValueError(f"Vocalized Arabic mismatch after Mn-strip at NTREX idx={idx}")
        if strip_nonspacing_marks(heb_voc) != heb_all[idx]:
            raise ValueError(f"Pointed Hebrew mismatch after Mn-strip at NTREX idx={idx}")
        eng_s.append(eng_all[idx])
        div_s.append(div_all[idx])
        arb_u.append(arb_all[idx])
        arb_v.append(arb_voc)
        heb_u.append(heb_all[idx])
        heb_v.append(heb_voc)
        sentence_records.append(
            {
                "ntrex_idx": idx,
                "eng": eng_all[idx],
                "div": div_all[idx],
                "arb_unvocalized": arb_all[idx],
                "arb_tashkeel": arb_voc,
                "heb_unpointed": heb_all[idx],
                "heb_niqqud": heb_voc,
            }
        )

    en_cl_rep = sum(len(CL100K_REPAIRED_RE.findall(s)) for s in eng_s)
    variants: list[tuple[str, str, list[str]]] = [
        ("div_everyday", "Dhivehi (everyday unedited Thaana)", div_s),
        ("arb_tashkeel", "Arabic (fully vocalized with tashkeel)", arb_v),
        ("heb_niqqud", "Hebrew (fully pointed with niqqud)", heb_v),
        ("arb_everyday", "Arabic (everyday unvocalized NTREX)", arb_u),
        ("heb_everyday", "Hebrew (everyday unpointed NTREX)", heb_u),
        ("eng_reference", "English (NTREX source reference)", eng_s),
    ]

    metrics_by_variant: dict[str, dict[str, Any]] = {}
    for key, label, lines in variants:
        metrics_by_variant[key] = compute_language_shatter_metrics(
            lines=lines,
            en_cl100k_repaired_total=en_cl_rep,
            lang=key,
            language_name=label,
        )

    return {
        "description": (
            "Controlled 10-sentence parallel NTREX-128 probe comparing everyday unedited "
            "Dhivehi (mandatory Thaana fili) against unvocalized vs fully vocalized Arabic "
            "(MSA tashkeel) and unpointed vs fully pointed Hebrew (Modern Hebrew niqqud). "
            "Stripping Mn marks from every vocalized Arabic and pointed Hebrew sentence "
            "exactly reproduces the unmodified NTREX-128 source sentence."
        ),
        "ntrex_sentence_indices": [idx for idx, _, _ in SEMITIC_VOCALIZATION_PROBE],
        "n_sentences": len(SEMITIC_VOCALIZATION_PROBE),
        "strip_mn_exact_match_verified": True,
        "metrics": metrics_by_variant,
        "sentences": sentence_records,
    }


def _summarize_scripts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate summary statistics per Unicode script family."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["script_family"], []).append(row)

    summary: list[dict[str, Any]] = []
    for script, members in grouped.items():
        top = max(members, key=lambda r: r["gpt2_shatter_ratio"])
        summary.append(
            {
                "script_family": script,
                "n_languages": len(members),
                "whitespace_delimited": members[0]["whitespace_delimited"],
                "max_gpt2_shatter_ratio": top["gpt2_shatter_ratio"],
                "mean_gpt2_shatter_ratio": round(
                    sum(r["gpt2_shatter_ratio"] for r in members) / len(members), 3
                ),
                "max_combining_mark_share": max(r["combining_mark_share"] for r in members),
                "top_lang": top["lang"],
                "languages": [r["lang"] for r in members],
            }
        )
    summary.sort(key=lambda s: (-s["max_gpt2_shatter_ratio"], s["script_family"]))
    return summary


def write_atlas_outputs(
    atlas: dict[str, Any],
    json_out: Path = DEFAULT_JSON_OUT,
    csv_out: Path = DEFAULT_CSV_OUT,
) -> None:
    """Persist atlas JSON and flat sorted CSV outputs."""
    json_out.parent.mkdir(parents=True, exist_ok=True)
    csv_out.parent.mkdir(parents=True, exist_ok=True)

    json_out.write_text(
        json.dumps(atlas, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    with csv_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in atlas["languages"]:
            writer.writerow({col: row.get(col) for col in CSV_COLUMNS})


def build_atlas(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    json_out: Path | None = DEFAULT_JSON_OUT,
    csv_out: Path | None = DEFAULT_CSV_OUT,
    force_download: bool = False,
) -> dict[str, Any]:
    """Fetch all NTREX-128 languages, compute the full shatter atlas, and save outputs."""
    t0 = time.perf_counter()
    lang_files, lang_names, excluded_files = fetch_ntrex128_all(
        cache_dir=cache_dir, force=force_download
    )

    en_lines = lang_files["eng"].read_text(encoding="utf-8").splitlines()
    en_cl100k_repaired_total = sum(len(CL100K_REPAIRED_RE.findall(s)) for s in en_lines)

    rows: list[dict[str, Any]] = []
    script_vs_empirical_agreements = 0
    for code, path in sorted(lang_files.items()):
        lines = path.read_text(encoding="utf-8").splitlines()
        row = compute_language_shatter_metrics(
            lines=lines,
            en_cl100k_repaired_total=en_cl100k_repaired_total,
            lang=code,
            language_name=lang_names.get(code, code),
        )
        script_ws = row["script_family"] not in NON_WHITESPACE_SCRIPTS
        emp_ws = row["space_ratio"] >= 0.05 and row["chars_per_ws_token"] <= 12.0
        if script_ws == emp_ws:
            script_vs_empirical_agreements += 1
        rows.append(row)

    rows_ranked = assign_atlas_rankings(rows)
    by_lang = {r["lang"]: r for r in rows_ranked}
    div_row = by_lang["div"]
    ws_rows = [r for r in rows_ranked if r["whitespace_delimited"]]
    non_ws_rows = [r for r in rows_ranked if not r["whitespace_delimited"]]

    probe = run_semitic_vocalization_probe(lang_files)
    script_summary = _summarize_scripts(rows_ranked)

    atlas: dict[str, Any] = {
        "version": "0.3.0",
        "source_dataset": "MicrosoftTranslator/NTREX (NTREX-128)",
        "source_url": "https://github.com/MicrosoftTranslator/NTREX/tree/main/NTREX-128",
        "sentences_per_language": len(en_lines),
        "total_languages": len(rows_ranked),
        "whitespace_delimited_languages": len(ws_rows),
        "non_whitespace_languages": len(non_ws_rows),
        "excluded_duplicate_ref_files": excluded_files,
        "whitespace_classifier_agreement": {
            "script_vs_empirical_matches": script_vs_empirical_agreements,
            "total_languages": len(rows_ranked),
            "empirical_rule": "space_ratio >= 0.05 and chars_per_ws_token <= 12.0",
            "non_whitespace_scripts": sorted(NON_WHITESPACE_SCRIPTS),
            "non_whitespace_langs": [r["lang"] for r in non_ws_rows],
        },
        "english_baseline": {
            "lang": "eng",
            "sentences": len(en_lines),
            "cl100k_repaired_pretokens": en_cl100k_repaired_total,
        },
        "dhivehi_summary": {
            "lang": "div",
            "script_family": div_row["script_family"],
            "whitespace_delimited": div_row["whitespace_delimited"],
            "rank_all_gpt2_shatter": div_row["rank_all_gpt2_shatter"],
            "rank_ws_gpt2_shatter": div_row["rank_ws_gpt2_shatter"],
            "rank_all_cl100k_floor_vs_en": div_row["rank_all_cl100k_floor_vs_en"],
            "rank_all_mn_share": div_row["rank_all_mn_share"],
            "rank_all_combining_mark_share": div_row["rank_all_combining_mark_share"],
            "gpt2_shatter_ratio": div_row["gpt2_shatter_ratio"],
            "gpt2_bound_tok_per_word": div_row["gpt2_bound_tok_per_word"],
            "cl100k_shatter_ratio": div_row["cl100k_shatter_ratio"],
            "cl100k_floor_vs_en": div_row["cl100k_floor_vs_en"],
            "combining_mark_share": div_row["combining_mark_share"],
            "mn_share": div_row["mn_share"],
            "mc_share": div_row["mc_share"],
        },
        "top_15_all_languages": rows_ranked[:15],
        "top_15_whitespace_delimited": ws_rows[:15],
        "script_family_summary": script_summary,
        "semitic_vocalization_probe": probe,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "languages": rows_ranked,
    }

    if json_out is not None and csv_out is not None:
        write_atlas_outputs(atlas, json_out=json_out, csv_out=csv_out)

    return atlas


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute full 128-language NTREX-128 pre-tokenization shatter atlas."
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Cache directory for downloaded NTREX-128 text files.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=DEFAULT_JSON_OUT,
        help="Output path for full JSON atlas.",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=DEFAULT_CSV_OUT,
        help="Output path for sorted CSV atlas.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force re-download of MicrosoftTranslator/NTREX tarball.",
    )
    args = parser.parse_args()

    atlas = build_atlas(
        cache_dir=args.cache_dir,
        json_out=args.json_out,
        csv_out=args.csv_out,
        force_download=args.force_download,
    )
    dv = atlas["dhivehi_summary"]
    print(
        f"Atlas built for {atlas['total_languages']} languages "
        f"({atlas['whitespace_delimited_languages']} whitespace-delimited, "
        f"{atlas['non_whitespace_languages']} non-whitespace) in {atlas['elapsed_seconds']}s."
    )
    print(
        f"Dhivehi (div): #{dv['rank_all_gpt2_shatter']}/{atlas['total_languages']} global GPT-2 shatter "
        f"({dv['gpt2_shatter_ratio']}x), #{dv['rank_ws_gpt2_shatter']}/{atlas['whitespace_delimited_languages']} "
        f"whitespace-delimited, #{dv['rank_all_cl100k_floor_vs_en']}/{atlas['total_languages']} global cl100k "
        f"floor vs EN ({dv['cl100k_floor_vs_en']}x), #{dv['rank_all_mn_share']}/{atlas['total_languages']} "
        f"global Mn share ({dv['mn_share']*100:.2f}%)."
    )


if __name__ == "__main__":
    main()
