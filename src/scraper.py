"""
Scraper berita CNN Indonesia per kanal (kategori) untuk tugas Text Mining.

Sumber    : https://www.cnnindonesia.com  (robots.txt: "User-agent: * / Allow: /")
Metode    : 1) kumpulkan URL artikel dari halaman indeks kanal per tanggal
              /{kanal}/indeks/{id}?date=YYYY/MM/DD
            2) buka tiap URL, ambil judul, tanggal, kata kunci, dan isi berita
Etika     : jeda antar-request, jumlah worker kecil, hanya untuk keperluan akademik.

Contoh:
    python src/scraper.py urls     --start 2026-01-01 --end 2026-11-30 --per-category 1600
    python src/scraper.py articles --workers 3
    python src/scraper.py all      --start 2026-01-01 --end 2026-11-30 --per-category 1600

Script bisa dihentikan dan dilanjutkan: URL/artikel yang sudah tersimpan dilewati.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

BASE = "https://www.cnnindonesia.com"
ROOT = Path(__file__).resolve().parents[1]
URLS_CSV = ROOT / "data" / "raw" / "urls.csv"
ARTICLES_CSV = ROOT / "data" / "raw" / "news_raw.csv"

# kanal -> id indeks (dari dropdown di https://www.cnnindonesia.com/indeks)
CATEGORIES = {
    "nasional": 3,
    "internasional": 6,
    "ekonomi": 5,
    "olahraga": 7,
    "teknologi": 8,
    "hiburan": 9,
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36 (academic text-mining project)",
    "Accept-Language": "id-ID,id;q=0.9",
}

ARTICLE_RE = re.compile(r"^https://www\.cnnindonesia\.com/([a-z-]+)/(\d{14})-(\d+)-(\d+)/[a-z0-9-]+$")
# judul yang bukan berita teks biasa
SKIP_TITLE_RE = re.compile(r"^\s*(FOTO|VIDEO|INFOGRAFIS|POPULER|KILAS|LIVE|TEKA-TEKI)\b", re.I)
JUNK_PARA_RE = re.compile(
    r"^\s*(baca juga|advertisement|scroll to (continue|resume)|lihat juga|simak video|"
    r"\[gambas|saksikan video|tonton video)", re.I
)

_local = threading.local()


def session() -> requests.Session:
    if not hasattr(_local, "s"):
        s = requests.Session()
        s.headers.update(HEADERS)
        retry = Retry(total=4, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
        s.mount("https://", HTTPAdapter(max_retries=retry))
        _local.s = s
    return _local.s


def get(url: str, delay: float) -> str | None:
    time.sleep(delay * random.uniform(0.7, 1.3))
    try:
        r = session().get(url, timeout=30)
    except requests.RequestException as e:
        tqdm.write(f"[gagal] {url}: {e}")
        return None
    if r.status_code != 200:
        tqdm.write(f"[{r.status_code}] {url}")
        return None
    return r.text


# ---------------------------------------------------------------- tahap 1: URL
def daterange(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def index_urls(kanal: str, kid: int, d: date, delay: float) -> list[str]:
    url = f"{BASE}/{kanal}/indeks/{kid}?date={d:%Y/%m/%d}"
    html = get(url, delay)
    if not html:
        return []
    soup = BeautifulSoup(html, "lxml")
    found = []
    for a in soup.select("article a[href]") or soup.select("a[href]"):
        href = a["href"].split("?")[0]
        m = ARTICLE_RE.match(href)
        if m and m.group(1) == kanal and href not in found:
            found.append(href)
    return found


def collect_urls(start: date, end: date, per_category: int, delay: float, workers: int, cats: list[str]):
    URLS_CSV.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    have = {c: 0 for c in cats}
    done_days = set()
    if URLS_CSV.exists():
        with open(URLS_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                seen.add(row["url"])
                have[row["kategori"]] = have.get(row["kategori"], 0) + 1
                done_days.add((row["kategori"], row["tanggal_indeks"]))

    days = list(daterange(start, end))
    per_day = math.ceil(per_category / len(days))  # sebar merata sepanjang periode
    new_file = not URLS_CSV.exists()
    lock = threading.Lock()
    with open(URLS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["url", "kategori", "tanggal_indeks"])
        for kanal in cats:
            kid = CATEGORIES[kanal]
            todo = [d for d in days if (kanal, d.isoformat()) not in done_days]
            if have[kanal] >= per_category:
                print(f"{kanal}: sudah {have[kanal]} URL, lewati")
                continue
            bar = tqdm(total=per_category, initial=have[kanal], desc=f"URL {kanal}")
            with ThreadPoolExecutor(workers) as ex:
                futs = {ex.submit(index_urls, kanal, kid, d, delay): d for d in todo}
                for fut in as_completed(futs):
                    d = futs[fut]
                    urls = [u for u in fut.result() if u not in seen]
                    random.shuffle(urls)
                    with lock:
                        for u in urls[:per_day]:
                            if have[kanal] >= per_category:
                                break
                            seen.add(u)
                            have[kanal] += 1
                            w.writerow([u, kanal, d.isoformat()])
                            bar.update(1)
                        f.flush()
            bar.close()
    print("Jumlah URL per kategori:", have)


# ----------------------------------------------------------- tahap 2: artikel
def meta(soup: BeautifulSoup, name: str) -> str:
    tag = soup.find("meta", attrs={"name": name})
    return tag["content"].strip() if tag and tag.has_attr("content") else ""


def parse_article(url: str, kategori: str, delay: float) -> dict | None:
    html = get(url, delay)
    if not html:
        return None
    soup = BeautifulSoup(html, "lxml")
    h1 = soup.select_one("h1#article-judul") or soup.find("h1")
    judul = h1.get_text(" ", strip=True) if h1 else ""
    body = soup.select_one("div.detail-text")
    if not judul or body is None:
        return None
    for junk in body.select("script, style, table, .detail_ads, .linksisip, .para_caption, iframe, video"):
        junk.decompose()
    paras = []
    for p in body.find_all("p"):
        t = p.get_text(" ", strip=True)
        if t and not JUNK_PARA_RE.match(t):
            paras.append(t)
    isi = "\n".join(paras)
    return {
        "url": url,
        "kategori": kategori,
        "judul": judul,
        "isi": isi,
        "tanggal": meta(soup, "dtk:publishdate"),
        "kata_kunci": meta(soup, "dtk:keywords"),
        "tipe_konten": meta(soup, "dtk:contenttype"),
        "subkanal_id": meta(soup, "dtk:kanalid"),
    }


FIELDS = ["url", "kategori", "judul", "isi", "tanggal", "kata_kunci", "tipe_konten", "subkanal_id"]


def collect_articles(delay: float, workers: int):
    with open(URLS_CSV, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)]
    done = set()
    if ARTICLES_CSV.exists():
        with open(ARTICLES_CSV, encoding="utf-8") as f:
            done = {r["url"] for r in csv.DictReader(f)}
    todo = [r for r in rows if r["url"] not in done and not SKIP_TITLE_RE.match(r["url"].rsplit("/", 1)[-1])]
    print(f"{len(done)} artikel sudah ada, {len(todo)} akan diambil")
    new_file = not ARTICLES_CSV.exists()
    lock = threading.Lock()
    ok = fail = 0
    with open(ARTICLES_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        with ThreadPoolExecutor(workers) as ex:
            futs = [ex.submit(parse_article, r["url"], r["kategori"], delay) for r in todo]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Artikel"):
                art = fut.result()
                with lock:
                    if art and not SKIP_TITLE_RE.match(art["judul"]):
                        w.writerow(art)
                        ok += 1
                        if ok % 50 == 0:
                            f.flush()
                    else:
                        fail += 1
    print(f"Selesai: {ok} tersimpan, {fail} dilewati/gagal -> {ARTICLES_CSV}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tahap", choices=["urls", "articles", "all"])
    ap.add_argument("--start", default="2026-01-01")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--per-category", type=int, default=1600)
    ap.add_argument("--categories", nargs="+", default=list(CATEGORIES), choices=list(CATEGORIES))
    ap.add_argument("--delay", type=float, default=1.0, help="jeda (detik) per request per worker")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--urls-csv", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    global URLS_CSV, ARTICLES_CSV
    if a.urls_csv:
        URLS_CSV = a.urls_csv
    if a.out:
        ARTICLES_CSV = a.out

    if a.tahap in ("urls", "all"):
        collect_urls(date.fromisoformat(a.start), date.fromisoformat(a.end), a.per_category,
                     a.delay, a.workers, a.categories)
    if a.tahap in ("articles", "all"):
        collect_articles(a.delay, a.workers)


if __name__ == "__main__":
    sys.exit(main())
