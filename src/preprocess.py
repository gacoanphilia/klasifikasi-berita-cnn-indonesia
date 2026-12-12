"""
Modul text preprocessing berita berbahasa Indonesia.

Dipakai oleh notebook 03_preprocessing dan aplikasi Streamlit, supaya teks
input pengguna diproses dengan cara yang sama persis seperti data latih.

Tahapan:
    1. remove_boilerplate  : buang teks khas portal (lead "Jakarta, CNN Indonesia --",
                             "Baca juga", [Gambas:...], inisial redaksi, dll.)
    2. case_folding        : huruf kecil semua
    3. clean               : buang URL, email, mention, angka, tanda baca, karakter non-huruf
    4. tokenize            : pecah per kata
    5. remove_stopwords    : stopword Bahasa Indonesia (Sastrawi + tambahan khas berita)
    6. stem                : stemming Sastrawi (dengan cache per kata)
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# ------------------------------------------------------------------ boilerplate
BOILERPLATE_PATTERNS = [
    r"^\s*[A-Za-z .'-]{2,40},\s*CNN\s*Indonesia\s*-{1,2}\s*",   # lead lokasi
    r"\bcnn\s*indonesia(\.com)?\b",                              # nama portal (cegah leakage)
    r"\bcnnindonesia\.com\b",
    r"\[gambas:[^\]]*\]",
    r"(?im)^\s*(baca juga|lihat juga|simak juga)\s*:?.*$",
    r"(?im)^\s*(advertisement|scroll to (continue|resume) with content)\s*$",
    r"\(\s*[a-z]{2,5}(\s*/\s*[a-z]{2,5}){1,3}\s*\)\s*$",         # inisial redaksi "(fra/dal)"
]

# Kredit sumber berita (kantor berita & media yang dikutip). Kata-kata ini bukan isi berita,
# tetapi berkorelasi kuat dengan kanal (mis. "detikHot" -> Hiburan, "AFP" -> Internasional),
# sehingga dihapus agar model belajar dari topik, bukan dari sumber kutipan.
MEDIA_SOURCES = [
    r"detik(\.com|com|hot|finance|sport|inet|health|travel|oto|news|edu|food|jatim|jabar|jateng|sumut|bali|sulsel)",  # bukan kata "detik"
    r"cnbc(\s*indonesia)?", r"cnn", r"afp", r"reuters", r"associated\s+press", r"ap",
    r"al\s*jazeera", r"bbc(\s*news)?", r"xinhua", r"kyodo(\s*news)?", r"bloomberg", r"yonhap",
    r"anadolu(\s*agency)?", r"antara(\s*news)?", r"tass", r"sputnik", r"nikkei(\s*asia)?",
    r"(the\s+)?guardian", r"(the\s+)?new\s+york\s+times", r"nyt", r"(the\s+)?washington\s+post",
    r"south\s+china\s+morning\s+post", r"scmp", r"(the\s+)?straits\s+times", r"(the\s+)?times\s+of\s+israel",
    r"(the\s+)?hollywood\s+reporter", r"soompi", r"allkpop",
    r"the\s+verge", r"techcrunch", r"gsmarena", r"engadget", r"espn", r"goal\.com",
]
BOILERPLATE_PATTERNS.append(r"\b(" + "|".join(MEDIA_SOURCES) + r")\b")
_BOILER_RE = [re.compile(p, re.I) for p in BOILERPLATE_PATTERNS]


def remove_boilerplate(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    for rx in _BOILER_RE:
        text = rx.sub(" ", text)
    return text


# --------------------------------------------------------- case folding & clean
def case_folding(text: str) -> str:
    return text.lower()


_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+")
_MENTION_RE = re.compile(r"[@#]\w+")
_NONALPHA_RE = re.compile(r"[^a-z\s]")
_REPEAT_RE = re.compile(r"(.)\1{2,}")      # "gooool" -> "gool"
_SPACE_RE = re.compile(r"\s+")


def clean(text: str) -> str:
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = text.replace("-", " ")             # "amerika-serikat" -> dua kata
    text = _NONALPHA_RE.sub(" ", text)       # angka, tanda baca, emoji, simbol
    text = _REPEAT_RE.sub(r"\1\1", text)
    return _SPACE_RE.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    return [t for t in text.split() if len(t) > 1]


# ------------------------------------------------------------------- stopwords
# kata kerja pelapor & kata umum berita yang muncul di semua kategori
EXTRA_STOPWORDS = {
    "kata", "katanya", "ujar", "ujarnya", "ucap", "ucapnya", "tutur", "tuturnya",
    "jelas", "jelasnya", "ungkap", "ungkapnya", "sebut", "menyebut", "menurut",
    "lanjut", "lanjutnya", "pungkas", "pungkasnya", "imbuh", "imbuhnya", "tambah",
    "tambahnya", "mengatakan", "menjelaskan", "mengungkapkan", "menambahkan",
    "senin", "selasa", "rabu", "kamis", "jumat", "sabtu", "minggu",
    "januari", "februari", "maret", "april", "mei", "juni", "juli", "agustus",
    "september", "oktober", "november", "desember",
    "yg", "dgn", "nya", "pun", "lah", "kah", "tak", "tersebut", "yakni", "yaitu",
    # bentuk dasar hasil stemming yang umum di semua kategori
    "jadi", "laku", "lebih", "hingga", "sama", "lalu", "mulai", "kira", "sesuai",
    "nyata", "wib", "pukul", "tahun", "hari", "kali",
    "the", "of", "and", "to", "in",
}
STOPWORDS = set(StopWordRemoverFactory().get_stop_words()) | EXTRA_STOPWORDS


def remove_stopwords(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in STOPWORDS]


# -------------------------------------------------------------------- stemming
_stemmer = StemmerFactory().create_stemmer()


_STEM_CACHE: dict[str, str] = {}


@lru_cache(maxsize=200_000)
def stem_word(word: str) -> str:
    if word in _STEM_CACHE:
        return _STEM_CACHE[word]
    return _stemmer.stem(word)


def _stem_batch(words: list[str]) -> list[str]:
    return [_stemmer.stem(w) for w in words]


def warm_stem_cache(texts, cache_path=None, n_jobs: int | None = None) -> int:
    """Stem semua kata unik secara paralel lalu simpan ke cache.

    Sastrawi lambat (~50 ms/kata) sehingga untuk ribuan dokumen stemming kata unik
    dikerjakan paralel di semua core. Jika `cache_path` diberikan, hasil disimpan ke
    file JSON dan dipakai ulang saat notebook dijalankan lagi.
    Mengembalikan jumlah kata yang baru di-stem.
    """
    import json
    import os
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    if cache_path and Path(cache_path).exists():
        _STEM_CACHE.update(json.loads(Path(cache_path).read_text(encoding="utf-8")))
    vocab = set()
    for t in texts:
        vocab.update(tokenize(clean(case_folding(remove_boilerplate(t)))))
    todo = sorted(vocab - _STEM_CACHE.keys())
    if todo:
        n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)
        size = max(1, -(-len(todo) // (n_jobs * 8)))
        chunks = [todo[i:i + size] for i in range(0, len(todo), size)]
        with ProcessPoolExecutor(n_jobs) as ex:
            for chunk, res in zip(chunks, ex.map(_stem_batch, chunks)):
                _STEM_CACHE.update(zip(chunk, res))
        stem_word.cache_clear()
        if cache_path:
            Path(cache_path).write_text(json.dumps(_STEM_CACHE, ensure_ascii=False), encoding="utf-8")
    return len(todo)


def stem(tokens: list[str]) -> list[str]:
    return [stem_word(t) for t in tokens]


# ---------------------------------------------------------------- pipeline
def preprocess(text: str, stopword: bool = True, stemming: bool = True) -> str:
    """Pipeline lengkap; mengembalikan string token dipisah spasi."""
    tokens = tokenize(clean(case_folding(remove_boilerplate(text))))
    if stopword:
        tokens = remove_stopwords(tokens)
    if stemming:
        tokens = stem(tokens)
        if stopword:                       # bentuk dasar hasil stem bisa jadi stopword
            tokens = remove_stopwords(tokens)
    return " ".join(tokens)


VARIANTS = {
    # nama kolom      : (stopword, stemming)  -> dipakai Skenario 1
    "text_clean":       (False, False),
    "text_nostop":      (True, False),
    "text_stem":        (False, True),
    "text_final":       (True, True),
}
