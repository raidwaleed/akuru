"""Reproducible dataset downloader for akuru.

Fetches:
1. Microsoft Research NTREX-128 (1,997 human-translated parallel sentences across 11 languages)
2. Dhivehi Wikipedia (alakxender/wikipedia-div-thaa) with deterministic 85/15 train/eval split
   (strictly disjoint from NTREX-128 for zero-leakage BPE training and OOD evaluation).
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

NTREX_FILES = {
    "eng": "newstest2019-src.eng.txt",
    "div": "newstest2019-ref.div.txt",
    "mal": "newstest2019-ref.mal.txt",
    "tam": "newstest2019-ref.tam.txt",
    "ben": "newstest2019-ref.ben.txt",
    "nep": "newstest2019-ref.nep.txt",
    "sin": "newstest2019-ref.sin.txt",
    "hin": "newstest2019-ref.hin.txt",
    "urd": "newstest2019-ref.urd.txt",
    "arb": "newstest2019-ref.arb.txt",
    "ind": "newstest2019-ref.ind.txt",
    "jpn": "newstest2019-ref.jpn.txt",
    "zho": "newstest2019-ref.zho-CN.txt",
}

WIKI_PARQUET_URL = (
    "https://huggingface.co/datasets/alakxender/wikipedia-div-thaa/"
    "resolve/main/data/train-00000-of-00001.parquet"
)


def main() -> None:
    data_dir = Path("data")
    ntrex_dir = data_dir / "ntrex128"
    ntrex_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict = {"ntrex128": {}}
    for code, fname in NTREX_FILES.items():
        url = f"https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main/NTREX-128/{fname}"
        req = urllib.request.Request(url, headers={"User-Agent": "akuru-benchmark/0.1"})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
        (ntrex_dir / f"{code}.txt").write_bytes(raw)
        lines = raw.decode("utf-8").splitlines()
        manifest["ntrex128"][code] = {
            "source_file": fname,
            "lines": len(lines),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        print(f"Downloaded NTREX-128 {code}: {len(lines)} lines")

    pq_tmp = Path("/tmp/akuru_wiki_dv.parquet")
    urllib.request.urlretrieve(WIKI_PARQUET_URL, pq_tmp)
    tbl = pq.read_table(pq_tmp)
    texts = tbl["text"].to_pylist()
    clean = []
    for t in texts:
        if not t:
            continue
        t = t.strip()
        thaana = sum(1 for ch in t if 0x0780 <= ord(ch) <= 0x07BF)
        if len(t) >= 200 and thaana >= 120:
            clean.append(t)

    train_docs = [d for i, d in enumerate(clean) if i % 7 != 0]
    eval_docs = [d for i, d in enumerate(clean) if i % 7 == 0]
    (data_dir / "wiki_dv_train.txt").write_text("\n\n".join(train_docs), encoding="utf-8")
    (data_dir / "wiki_dv_eval.txt").write_text("\n\n".join(eval_docs), encoding="utf-8")

    manifest["wiki_dv"] = {
        "source": "huggingface:alakxender/wikipedia-div-thaa",
        "source_parquet_sha256": hashlib.sha256(pq_tmp.read_bytes()).hexdigest(),
        "total_substantive_articles": len(clean),
        "train_articles": len(train_docs),
        "train_chars": sum(len(x) for x in train_docs),
        "eval_articles": len(eval_docs),
        "eval_chars": sum(len(x) for x in eval_docs),
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pq_tmp.unlink(missing_ok=True)
    print(f"Saved {len(train_docs)} train + {len(eval_docs)} eval Dhivehi Wikipedia articles.")


if __name__ == "__main__":
    main()
