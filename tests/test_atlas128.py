"""Tests for the 128-language NTREX-128 pre-tokenization shatter atlas (`akuru.atlas128`)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from akuru.atlas128 import (
    CSV_COLUMNS,
    DEFAULT_CSV_OUT,
    DEFAULT_JSON_OUT,
    assign_atlas_rankings,
    compute_language_shatter_metrics,
    detect_script_family,
    is_whitespace_delimited,
    strip_nonspacing_marks,
)


def test_strip_nonspacing_marks_and_script_detection() -> None:
    assert strip_nonspacing_marks("وَقَالَ") == "وقال"
    assert strip_nonspacing_marks("שָׁלוֹם") == "שלום"
    assert strip_nonspacing_marks("ދިވެހި") == "ދވހ"
    assert strip_nonspacing_marks("Hello world") == "Hello world"

    assert detect_script_family(["Hello world, this is English."]) == "Latin"
    assert detect_script_family(["ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ."]) == "Thaana"
    assert detect_script_family(["नेपाल एक सुन्दर देश हो।"]) == "Devanagari"
    assert detect_script_family(["កម្ពុជា"]) == "Khmer"
    assert detect_script_family(["東京の天気は晴れです。"]) == "Japanese (Kana/Han)"
    assert detect_script_family(["今天天气很好。"]) == "Han"
    assert detect_script_family(["مرحبا بالعالم"]) == "Arabic"
    assert detect_script_family(["שלום עולם"]) == "Hebrew"
    assert detect_script_family(["12345 !@#"]) == "Unknown"


def test_whitespace_delimited_classifier() -> None:
    assert is_whitespace_delimited("Thaana", space_ratio=0.105, chars_per_ws_token=9.0) is True
    assert is_whitespace_delimited("Latin", space_ratio=0.17, chars_per_ws_token=5.5) is True
    assert is_whitespace_delimited("Malayalam", space_ratio=0.095, chars_per_ws_token=9.9) is True

    # Scriptio continua and tsheg-delimited scripts must always be False
    for script in ("Thai", "Lao", "Khmer", "Myanmar", "Tibetan", "Han", "Japanese (Kana/Han)"):
        assert is_whitespace_delimited(script, space_ratio=0.15, chars_per_ws_token=5.0) is False

    # Empirical density fallback catches dense no-space text even in other scripts
    assert is_whitespace_delimited("Latin", space_ratio=0.02, chars_per_ws_token=35.0) is False


def test_compute_language_shatter_metrics_deterministic() -> None:
    en_lines = ["The Maldives is a nation in the Indian Ocean."]
    dv_lines = ["ދިވެހިރާއްޖޭގެ ވެރިރަށަކީ މާލެއެވެ."]
    ar_unvoc = ["المالديف دولة في المحيط الهندي."]
    ar_voc = ["الْمَالْدِيفُ دَوْلَةٌ فِي الْمُحِيطِ الْهِنْدِيِّ."]

    en_m = compute_language_shatter_metrics(en_lines, en_cl100k_repaired_total=10, lang="eng")
    dv_m = compute_language_shatter_metrics(dv_lines, en_cl100k_repaired_total=10, lang="div")
    ar_u_m = compute_language_shatter_metrics(ar_unvoc, en_cl100k_repaired_total=10, lang="arb")
    ar_v_m = compute_language_shatter_metrics(ar_voc, en_cl100k_repaired_total=10, lang="arb_voc")

    # Deterministic repeat call
    assert dv_m == compute_language_shatter_metrics(dv_lines, en_cl100k_repaired_total=10, lang="div")

    # English & unvocalized Arabic have 0 combining marks -> 1.0x shatter
    assert en_m["combining_mark_share"] == 0.0
    assert en_m["gpt2_shatter_ratio"] == 1.0
    assert ar_u_m["combining_mark_share"] == 0.0
    assert ar_u_m["gpt2_shatter_ratio"] == 1.0

    # Dhivehi has ~50% Mn marks (0% Mc) and high shatter ratio
    assert dv_m["script_family"] == "Thaana"
    assert dv_m["mn_share"] == pytest.approx(0.5, abs=0.02)
    assert dv_m["mc_share"] == 0.0
    assert dv_m["combining_mark_share"] == dv_m["mn_share"]
    assert dv_m["gpt2_shatter_ratio"] > 5.0
    assert dv_m["cl100k_shatter_ratio"] > 3.0

    # Vocalized Arabic shatters sharply compared to unvocalized Arabic
    assert ar_v_m["mn_share"] > 0.35
    assert ar_v_m["gpt2_shatter_ratio"] > 4.0

    # Ranking helper assigns global and whitespace ranks cleanly
    khm_m = compute_language_shatter_metrics(
        ["កម្ពុជាជាប្រទេសមួយនៅអាស៊ីអាគ្នេយ៍"],
        en_cl100k_repaired_total=10,
        lang="khm",
    )
    ranked = assign_atlas_rankings([en_m, dv_m, ar_u_m, khm_m])
    by_lang = {r["lang"]: r for r in ranked}
    assert by_lang["khm"]["whitespace_delimited"] is False
    assert by_lang["khm"]["rank_ws_gpt2_shatter"] is None
    assert by_lang["div"]["rank_ws_gpt2_shatter"] == 1
    assert [r["rank_all_gpt2_shatter"] for r in ranked] == [1, 2, 3, 4]


def test_atlas_artifacts_exist_and_cover_128_languages() -> None:
    assert DEFAULT_JSON_OUT.exists(), f"Missing {DEFAULT_JSON_OUT}"
    assert DEFAULT_CSV_OUT.exists(), f"Missing {DEFAULT_CSV_OUT}"

    atlas = json.loads(DEFAULT_JSON_OUT.read_text(encoding="utf-8"))
    langs = atlas["languages"]

    assert atlas["total_languages"] >= 120
    assert atlas["total_languages"] == len(langs) == 128
    assert atlas["sentences_per_language"] == 1997
    assert all(r["sentences"] == 1997 for r in langs)

    # Whitespace vs non-whitespace partition & 100% agreement between script & empirical rules
    ws_langs = [r for r in langs if r["whitespace_delimited"]]
    non_ws_langs = [r for r in langs if not r["whitespace_delimited"]]
    assert len(ws_langs) == atlas["whitespace_delimited_languages"] == 118
    assert len(non_ws_langs) == atlas["non_whitespace_languages"] == 10
    assert (
        atlas["whitespace_classifier_agreement"]["script_vs_empirical_matches"]
        == atlas["total_languages"]
    )
    non_ws_codes = {r["lang"] for r in non_ws_langs}
    assert {"khm", "tha", "lao", "mya", "bod", "dzo", "jpn", "zho-CN", "zho-TW", "yue"} == non_ws_codes

    # Verify exact sorting order and contiguous ranks
    assert [r["rank_all_gpt2_shatter"] for r in langs] == list(range(1, len(langs) + 1))
    assert [r["rank_ws_gpt2_shatter"] for r in ws_langs] == list(range(1, len(ws_langs) + 1))
    assert all(r["rank_ws_gpt2_shatter"] is None for r in non_ws_langs)
    for a, b in zip(langs, langs[1:]):
        assert a["gpt2_shatter_ratio"] >= b["gpt2_shatter_ratio"]


def test_dhivehi_exact_global_and_whitespace_rankings() -> None:
    atlas = json.loads(DEFAULT_JSON_OUT.read_text(encoding="utf-8"))
    by_lang = {r["lang"]: r for r in atlas["languages"]}
    div = by_lang["div"]
    khm = by_lang["khm"]
    mal = by_lang["mal"]
    mya = by_lang["mya"]

    # Global GPT-2 shatter rank: #2 / 128 overall (behind only no-space Khmer)
    assert khm["rank_all_gpt2_shatter"] == 1
    assert khm["whitespace_delimited"] is False
    assert div["rank_all_gpt2_shatter"] == 2
    assert div["whitespace_delimited"] is True

    # Whitespace-delimited GPT-2 shatter rank: #1 / 118 globally!
    assert div["rank_ws_gpt2_shatter"] == 1
    assert mal["rank_ws_gpt2_shatter"] == 2
    assert div["gpt2_shatter_ratio"] == pytest.approx(6.891, abs=0.001)
    assert div["gpt2_bound_tok_per_word"] == pytest.approx(7.847, abs=0.001)
    assert div["gpt2_shatter_ratio"] > mal["gpt2_shatter_ratio"]

    # Global #1 / 128 on cl100k_floor_vs_en and #1 / 128 on Mn combining mark share
    assert div["rank_all_cl100k_floor_vs_en"] == 1
    assert div["cl100k_floor_vs_en"] == pytest.approx(3.417, abs=0.001)
    assert div["rank_all_mn_share"] == 1
    assert div["mn_share"] == pytest.approx(0.497, abs=0.0005)
    assert div["mc_share"] == 0.0
    assert div["rank_all_combining_mark_share"] == 2  # #2 behind Myanmar (Mn+Mc = 51.8%)
    assert mya["rank_all_combining_mark_share"] == 1

    # Headline summary block matches row exactly
    summary = atlas["dhivehi_summary"]
    for key in (
        "rank_all_gpt2_shatter",
        "rank_ws_gpt2_shatter",
        "rank_all_cl100k_floor_vs_en",
        "rank_all_mn_share",
        "gpt2_shatter_ratio",
        "cl100k_floor_vs_en",
    ):
        assert summary[key] == div[key]


def test_atlas_matches_existing_benchmark_json_on_overlapping_languages() -> None:
    bench_path = Path("results/benchmark.json")
    if not bench_path.exists():
        pytest.skip("results/benchmark.json not present")

    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    atlas = json.loads(DEFAULT_JSON_OUT.read_text(encoding="utf-8"))
    atlas_by_lang = {r["lang"]: r for r in atlas["languages"]}

    for row in bench["pretoken_shatter_bounds"]:
        atlas_code = "zho-CN" if row["lang"] == "zho" else row["lang"]
        arow = atlas_by_lang[atlas_code]
        assert arow["gpt2_shatter_ratio"] == pytest.approx(row["gpt2_shatter_ratio"], abs=0.001)
        assert arow["cl100k_shatter_ratio"] == pytest.approx(row["cl100k_shatter_ratio"], abs=0.001)
        assert arow["cl100k_floor_vs_en"] == pytest.approx(row["cl100k_floor_vs_en"], abs=0.001)
        assert arow["combining_mark_share"] == pytest.approx(row["combining_mark_share"], abs=0.0002)


def test_semitic_vocalization_probe_invariants() -> None:
    atlas = json.loads(DEFAULT_JSON_OUT.read_text(encoding="utf-8"))
    probe = atlas["semitic_vocalization_probe"]

    assert probe["n_sentences"] == 10
    assert probe["strip_mn_exact_match_verified"] is True
    assert len(probe["sentences"]) == 10

    for rec in probe["sentences"]:
        assert strip_nonspacing_marks(rec["arb_tashkeel"]) == rec["arb_unvocalized"]
        assert strip_nonspacing_marks(rec["heb_niqqud"]) == rec["heb_unpointed"]

    m = probe["metrics"]
    # Unedited everyday Arabic & Hebrew do not shatter (~1.0x)
    assert m["arb_everyday"]["gpt2_shatter_ratio"] == 1.0
    assert m["heb_everyday"]["gpt2_shatter_ratio"] == 1.0

    # Full vocalization causes severe shatter in Arabic & Hebrew (>5.5x)
    assert m["arb_tashkeel"]["gpt2_shatter_ratio"] > 6.0
    assert m["heb_niqqud"]["gpt2_shatter_ratio"] > 5.5

    # Everyday unedited Dhivehi STILL exceeds both fully vocalized Arabic and pointed Hebrew
    assert m["div_everyday"]["mn_share"] > m["arb_tashkeel"]["mn_share"]
    assert m["div_everyday"]["mn_share"] > m["heb_niqqud"]["mn_share"]
    assert m["div_everyday"]["gpt2_shatter_ratio"] > m["arb_tashkeel"]["gpt2_shatter_ratio"]
    assert m["div_everyday"]["gpt2_shatter_ratio"] > m["heb_niqqud"]["gpt2_shatter_ratio"]


def test_csv_matches_json_exactly() -> None:
    atlas = json.loads(DEFAULT_JSON_OUT.read_text(encoding="utf-8"))
    with DEFAULT_CSV_OUT.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS
        csv_rows = list(reader)

    assert len(csv_rows) == len(atlas["languages"]) == 128
    assert csv_rows[0]["lang"] == "khm"
    assert csv_rows[1]["lang"] == "div"
    assert csv_rows[1]["rank_all_gpt2_shatter"] == "2"
    assert csv_rows[1]["rank_ws_gpt2_shatter"] == "1"
    assert csv_rows[1]["rank_all_cl100k_floor_vs_en"] == "1"
    assert csv_rows[1]["rank_all_mn_share"] == "1"
