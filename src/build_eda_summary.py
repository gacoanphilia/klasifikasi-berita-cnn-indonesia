"""Buat ringkasan EDA kecil untuk aplikasi Streamlit versi online.

Dataset lengkap (data/processed/news_clean.csv) tidak diunggah ke repo karena
berisi teks artikel CNN Indonesia. File ini hanya menyimpan angka agregat,
frekuensi kata per kategori, dan judul + URL contoh berita, tanpa isi artikel.

Jalankan dari akar repo:  python src/build_eda_summary.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "processed" / "news_clean.csv"
OUT = ROOT / "data" / "summary" / "eda_summary.json"

TOP_WORDS = 100     # cukup untuk word cloud (max_words=100) dan grafik 20 kata
CONTOH = 20         # contoh berita per kategori


def main() -> None:
    data = pd.read_csv(SRC).fillna("")
    ringkasan = {
        "jumlah_berita": int(len(data)),
        "rata_token": float(data["text_final"].str.split().str.len().mean()),
        "distribusi": {k: int(v) for k, v in data["kategori"].value_counts().items()},
        "kata": {},
        "contoh": {},
    }
    for kat, grup in data.groupby("kategori"):
        cnt = Counter(w for t in grup["text_final"] for w in t.split())
        ringkasan["kata"][kat] = dict(cnt.most_common(TOP_WORDS))
        ringkasan["contoh"][kat] = grup[["tanggal", "judul", "url"]].head(CONTOH).to_dict("records")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(ringkasan, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
