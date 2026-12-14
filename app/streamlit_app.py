"""
Prototipe Streamlit — Klasifikasi Kategori Berita CNN Indonesia.

Jalankan dari folder proyek:
    streamlit run app/streamlit_app.py

Tampilan: tema Cobalt (Hallmark). Warna dan font ada di app/tokens.css,
app/style.css dan .streamlit/config.toml.
"""
from __future__ import annotations

import html
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import preprocess as pp  # noqa: E402

MODEL_PATH = ROOT / "models" / "model_final.joblib"
META_PATH = ROOT / "models" / "model_meta.json"
RES = ROOT / "reports" / "results"
DATA_CLEAN = ROOT / "data" / "processed" / "news_clean.csv"
EDA_SUMMARY = ROOT / "data" / "summary" / "eda_summary.json"  # dipakai bila dataset lengkap tidak ada
APP = Path(__file__).resolve().parent

st.set_page_config(page_title="Klasifikasi berita CNN Indonesia", page_icon=":material/newspaper:",
                   layout="wide", initial_sidebar_state="collapsed")

# Padanan hex token Cobalt (app/tokens.css) untuk grafik Altair dan word cloud,
# yang tidak bisa membaca variabel CSS.
TOKEN = {
    "paper": "#f8fbfe", "paper-3": "#e3e8ef", "ink": "#111825", "ink-2": "#363e49", "muted": "#5d646e",
    "rule": "#dadee4", "accent": "#0462d3", "accent-deep": "#0040bb", "accent-ink": "#f8fbfe",
    "glyph-1": "#d0dceb", "glyph-2": "#aec3de", "glyph-3": "#7ba1d3", "glyph-4": "#4a81cc",
}

CONTOH = {
    "Olahraga": "Timnas Indonesia menang 2-1 atas Vietnam dalam laga kualifikasi Piala Dunia. "
                "Gol kemenangan dicetak lewat sundulan pada menit ke-85 setelah memanfaatkan umpan sepak pojok.",
    "Ekonomi": "Bank Indonesia mempertahankan suku bunga acuan di level 6 persen. Keputusan ini diambil "
               "untuk menjaga stabilitas nilai tukar rupiah dan mengendalikan inflasi di tengah ketidakpastian global.",
    "Teknologi": "Perusahaan teknologi merilis ponsel pintar terbaru dengan chip kecerdasan buatan dan kamera "
                 "200 megapiksel. Perangkat ini juga mendukung jaringan 5G dan pengisian daya cepat 100 watt.",
    "Internasional": "Presiden Amerika Serikat bertemu Perdana Menteri Jepang di Tokyo untuk membahas "
                     "kerja sama keamanan di kawasan Indo-Pasifik dan ketegangan di Laut China Selatan.",
}


# ------------------------------------------------------------------ style
def stylesheet() -> str:
    """tokens.css + base.css + style.css jadi satu blok <style> (st.html tidak memuat @import lokal)."""
    css = "\n".join((APP / f).read_text(encoding="utf-8") for f in ["tokens.css", "base.css", "style.css"])
    return re.sub(r'@import url\("\./(tokens|base)\.css"\);', "", css)


st.html(f"<style>{stylesheet()}</style>")


# ------------------------------------------------------------------ loaders
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, {}
    meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
    return joblib.load(MODEL_PATH), meta


@st.cache_data
def load_csv(path: Path, **kw):
    return pd.read_csv(path, **kw) if path.exists() else None


@st.cache_data
def load_eda():
    """Bahan tab Eksplorasi: dari dataset lengkap bila ada, kalau tidak dari ringkasan
    (src/build_eda_summary.py), supaya versi online yang tanpa teks artikel tetap terisi."""
    data = load_csv(DATA_CLEAN)
    if data is not None:
        data = data.fillna("")
        kata = {k: dict(Counter(w for t in g["text_final"] for w in t.split()))
                for k, g in data.groupby("kategori")}
        contoh = {k: g[["tanggal", "judul", "url"]].head(20) for k, g in data.groupby("kategori")}
        return {"jumlah_berita": len(data),
                "rata_token": data["text_final"].str.split().str.len().mean(),
                "distribusi": data["kategori"].value_counts().to_dict(),
                "kata": kata, "contoh": contoh}
    if EDA_SUMMARY.exists():
        eda = json.loads(EDA_SUMMARY.read_text(encoding="utf-8"))
        eda["contoh"] = {k: pd.DataFrame(v) for k, v in eda["contoh"].items()}
        return eda
    return None


model, meta = load_model()


# ------------------------------------------------------------------ helpers
def pct(v: float, d: int = 1) -> str:
    """0.9447 -> '94,5%' (format angka Indonesia)."""
    return f"{v * 100:.{d}f}%".replace(".", ",")


def desimal(v: float, d: int = 3) -> str:
    """0.197 -> '0,197'."""
    return f"{v:.{d}f}".replace(".", ",")


def ribu(n) -> str:
    """7003 -> '7.003'; nilai non-angka dikembalikan apa adanya."""
    return f"{int(n):,}".replace(",", ".") if isinstance(n, (int, float, np.integer, np.floating)) else str(n)


def linear_weights(pipe):
    """Ambil (vectorizer, kelas, matriks bobot) dari pipeline; None jika tidak tersedia."""
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    if hasattr(clf, "calibrated_classifiers_"):            # CalibratedClassifierCV(LinearSVC)
        coefs = [c.estimator.coef_ for c in clf.calibrated_classifiers_]
        return vec, clf.classes_, np.mean(coefs, axis=0)
    if hasattr(clf, "coef_"):
        return vec, clf.classes_, clf.coef_
    if hasattr(clf, "feature_log_prob_"):
        return vec, clf.classes_, clf.feature_log_prob_
    return None


def kata_berpengaruh(teks_bersih: str, kelas: str, top: int = 10) -> pd.DataFrame:
    w = linear_weights(model)
    if w is None:
        return pd.DataFrame()
    vec, classes, W = w
    x = vec.transform([teks_bersih])
    idx = x.nonzero()[1]
    if len(idx) == 0:
        return pd.DataFrame()
    k = list(classes).index(kelas)
    # bobot relatif: seberapa kuat kata mendukung kelas ini dibanding rata-rata semua kelas
    # (berlaku untuk koefisien model linear maupun log-probabilitas Naive Bayes)
    W_rel = W[k, idx] - W[:, idx].mean(axis=0)
    skor = x.toarray()[0, idx] * W_rel
    fitur = vec.get_feature_names_out()[idx]
    out = pd.DataFrame({"kata": fitur, "kontribusi": skor})
    out = out[out["kontribusi"] > 0].sort_values("kontribusi", ascending=False)
    return out.head(top)


def prediksi(teks_list: list[str]):
    bersih = [pp.preprocess(t) for t in teks_list]
    proba = model.predict_proba(bersih)
    return bersih, pd.DataFrame(proba, columns=model.classes_)


def bar_h(df: pd.DataFrame, x: str, y: str, fmt: str = ".1%", highlight: str | None = None):
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:Q", title=None, axis=alt.Axis(format=fmt, grid=True, gridColor=TOKEN["rule"],
                                                   domain=False, ticks=False, labelColor=TOKEN["muted"])),
        y=alt.Y(f"{y}:N", sort="-x", title=None,
                axis=alt.Axis(domain=False, ticks=False, labelColor=TOKEN["ink-2"], labelLimit=220)),
    )
    color = (alt.condition(alt.datum[y] == highlight, alt.value(TOKEN["accent"]), alt.value(TOKEN["glyph-2"]))
             if highlight else alt.value(TOKEN["accent"]))
    bars = base.mark_bar(cornerRadius=1, height={"band": 0.62}).encode(
        color=color, tooltip=[y, alt.Tooltip(x, format=fmt)])
    text = base.mark_text(align="left", dx=4, color=TOKEN["ink-2"]).encode(text=alt.Text(f"{x}:Q", format=fmt))
    return (bars + text).properties(height=max(150, 32 * len(df)))


def hasil_html(p: pd.Series, kb: pd.DataFrame) -> str:
    """Putusan model: kategori, meter keyakinan 50 sel, daftar probabilitas, kata pendorong."""
    label, yakin = p.index[0], float(p.iloc[0])
    sel = round(yakin * 50)
    meter = "".join(f'<span class="{"on" if i < sel else ""}"></span>' for i in range(50))
    rows = "".join(
        f'<tr class="{"top" if k == label else ""}"><td>{html.escape(k.capitalize())}</td>'
        f'<td><div class="track"><i style="--w:{v * 100:.1f}%"></i></div></td>'
        f'<td class="num">{pct(v)}</td></tr>'
        for k, v in p.items())
    out = (f'<div class="verdict"><p class="label">Prediksi kategori</p>'
           f'<p class="verdict__name">{html.escape(label.capitalize())}</p>'
           f'<p class="verdict__sure">Keyakinan model <b>{pct(yakin)}</b></p>'
           f'<div class="meter" role="img" aria-label="Keyakinan {pct(yakin)}">{meter}</div></div>'
           f'<table class="ledger"><caption>Probabilitas tiap kategori</caption><tbody>{rows}</tbody></table>')
    if not kb.empty:
        mx = float(kb["kontribusi"].max())
        drows = "".join(
            f'<tr><td>{html.escape(str(r.kata))}</td>'
            f'<td><div class="track"><i style="--w:{r.kontribusi / mx * 100:.1f}%"></i></div></td>'
            f'<td class="num">{desimal(r.kontribusi)}</td></tr>'
            for r in kb.itertuples())
        out += (f'<table class="ledger ledger--drivers"><caption>Kata yang paling mendorong prediksi '
                f'{html.escape(label)}</caption><tbody>{drows}</tbody></table>')
    return out


# ------------------------------------------------------------------ top bar
if model is None:
    st.html('<header class="bar"><p class="bar__name">Klasifikasi berita</p>'
            '<p class="bar__line">Model belum dimuat</p></header>')
    st.error("Model belum ada. Jalankan `notebooks/04_modeling_skenario.ipynb` terlebih dahulu.")
else:
    st.html('<header class="bar"><p class="bar__name">Klasifikasi berita</p>'
            f'<p class="bar__line">{html.escape(meta.get("algoritma", "-"))}, '
            f'F1-macro <b>{pct(meta.get("f1_macro", 0), 2)}</b> pada '
            f'<b>{ribu(meta.get("n_uji", "-"))}</b> berita uji CNN Indonesia</p></header>')

tab_pred, tab_eval, tab_eda, tab_about = st.tabs(
    ["Klasifikasi", "Evaluasi model", "Eksplorasi data", "Tentang"])

# ================================================================== KLASIFIKASI
with tab_pred:
    if model is None:
        st.info("Model belum tersedia.")
    else:
        mode = st.segmented_control("Sumber input", ["Ketik / tempel teks", "Unggah file (.txt / .csv)"],
                                    default="Ketik / tempel teks", label_visibility="collapsed")
        mode = mode or "Ketik / tempel teks"

        if mode == "Ketik / tempel teks":
            kiri, kanan = st.columns([5, 6], gap="large")
            with kiri:
                st.html('<p class="label">Coba contoh</p>')
                cols = st.columns(2)
                for i, (nama, teks) in enumerate(CONTOH.items()):
                    if cols[i % 2].button(nama, width="stretch"):
                        st.session_state["teks_input"] = teks
                teks = st.text_area("Teks berita (judul dan/atau isi)", key="teks_input", height=240,
                                    placeholder="Tempel judul dan isi berita di sini…")
                jalan = st.button("Klasifikasikan", type="primary", disabled=not teks.strip(),
                                  width="stretch")
            with kanan:
                if jalan:
                    bersih, proba = prediksi([teks])
                    p = proba.iloc[0].sort_values(ascending=False)
                    label = p.index[0]
                    if len(bersih[0].split()) < 5:
                        st.warning("Teks sangat pendek setelah preprocessing; hasil bisa kurang akurat.")
                    st.html(hasil_html(p, kata_berpengaruh(bersih[0], label)))
                    with st.expander("Lihat hasil preprocessing"):
                        st.code(bersih[0] or "(kosong)", language=None)
                else:
                    st.html('<div class="empty"><p class="empty__head">Belum ada teks yang dinilai</p>'
                            '<p>Pilih contoh atau tempel berita di kiri, lalu tekan Klasifikasikan. '
                            'Kategori, keyakinan model dan kata pendorongnya muncul di sini.</p></div>')

        else:
            st.caption("**.txt**: satu berita per file. **.csv**: satu berita per baris; "
                       "kolom teks bernama `isi`, `teks`, `text`, atau `judul` (+`isi`).")
            files = st.file_uploader("Unggah file", type=["txt", "csv"], accept_multiple_files=True)
            if files:
                rows = []
                for f in files:
                    if f.name.lower().endswith(".txt"):
                        rows.append({"sumber": f.name, "teks": f.read().decode("utf-8", errors="ignore")})
                    else:
                        d = pd.read_csv(io.BytesIO(f.read()))
                        cols_lower = {c.lower(): c for c in d.columns}
                        if "judul" in cols_lower and "isi" in cols_lower:
                            t = d[cols_lower["judul"]].fillna("") + ". " + d[cols_lower["isi"]].fillna("")
                        else:
                            kol = next((cols_lower[c] for c in ["isi", "teks", "text", "judul", "content"]
                                        if c in cols_lower), d.columns[0])
                            t = d[kol].fillna("").astype(str)
                        rows += [{"sumber": f"{f.name}#{i+1}", "teks": x} for i, x in enumerate(t)]
                data = pd.DataFrame(rows)
                data = data[data["teks"].str.strip().str.len() > 0].reset_index(drop=True)
                st.write(f"{len(data)} teks dibaca.")
                if len(data) and st.button("Klasifikasikan semua", type="primary"):
                    with st.spinner("Memproses…"):
                        _, proba = prediksi(data["teks"].tolist())
                    data["prediksi"] = proba.idxmax(axis=1)
                    data["keyakinan"] = proba.max(axis=1)
                    c1, c2 = st.columns([2, 1], gap="large")
                    c1.dataframe(
                        data.assign(teks=data["teks"].str[:150] + "…"),
                        width="stretch", hide_index=True,
                        column_config={"keyakinan": st.column_config.ProgressColumn(
                            format="%.2f", min_value=0, max_value=1)})
                    dist = data["prediksi"].value_counts().rename_axis("kategori").reset_index(name="jumlah")
                    c2.altair_chart(bar_h(dist, "jumlah", "kategori", fmt="d"), width="stretch")
                    st.download_button("Unduh hasil (.csv)", data.to_csv(index=False).encode("utf-8"),
                                       "hasil_klasifikasi.csv", "text/csv")

# ================================================================== EVALUASI
with tab_eval:
    cm = load_csv(RES / "final_confusion_matrix.csv", index_col=0)
    rep = load_csv(RES / "final_classification_report.csv", index_col=0)
    if cm is None:
        st.info("Hasil evaluasi belum ada. Jalankan notebook 04 terlebih dahulu.")
    else:
        st.subheader("Performa model final pada data uji")
        st.caption(f"{meta.get('algoritma', '-')}, dilatih dengan {ribu(meta.get('n_latih', '-'))} berita "
                   f"dan diuji pada {ribu(meta.get('n_uji', '-'))} berita.")
        c = st.columns(4)
        for col, k, n in zip(c, ["accuracy", "precision_macro", "recall_macro", "f1_macro"],
                             ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]):
            col.metric(n, pct(meta.get(k, 0), 2))
        with st.expander("Parameter terbaik"):
            st.dataframe(pd.DataFrame(
                [{"parameter": k, "nilai": str(v)} for k, v in meta.get("parameter_terbaik", {}).items()]),
                hide_index=True, width="stretch")

        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            st.subheader("Confusion matrix")
            normal = st.toggle("Tampilkan proporsi per kelas asli", value=True)
            m = cm.div(cm.sum(axis=1), axis=0) if normal else cm
            long = m.rename_axis("asli").reset_index().melt("asli", var_name="prediksi", value_name="nilai")
            fmt = ".2f" if normal else "d"
            heat = alt.Chart(long).mark_rect(stroke=TOKEN["paper"], strokeWidth=2).encode(
                x=alt.X("prediksi:N", title="Prediksi", axis=alt.Axis(labelAngle=0, domain=False, ticks=False)),
                y=alt.Y("asli:N", title="Asli", axis=alt.Axis(domain=False, ticks=False)),
                color=alt.Color("nilai:Q", legend=None, scale=alt.Scale(
                    range=[TOKEN["paper-3"], TOKEN["glyph-2"], TOKEN["accent"], TOKEN["accent-deep"]])),
                tooltip=["asli", "prediksi", alt.Tooltip("nilai:Q", format=fmt)])
            txt = alt.Chart(long).mark_text().encode(
                x="prediksi:N", y="asli:N", text=alt.Text("nilai:Q", format=fmt),
                color=alt.condition(alt.datum.nilai > long["nilai"].max() / 2, alt.value(TOKEN["accent-ink"]),
                                    alt.value(TOKEN["ink"])))
            st.altair_chart((heat + txt).properties(height=380), width="stretch")
        with c2:
            st.subheader("Classification report")
            if rep is not None:
                st.dataframe(rep.style.format("{:.3f}").format(ribu, subset=["support"]),
                             width="stretch")

        st.divider()
        st.subheader("Hasil skenario pengujian")
        skenario = {
            "Skenario 1: variasi preprocessing": ("skenario1_preprocessing.csv", "preprocessing"),
            "Skenario 2: metode ekstraksi fitur": ("skenario2_fitur.csv", "fitur"),
            "Skenario 3: perbandingan algoritma": ("skenario3_algoritma.csv", "algoritma"),
            "Skenario 4: input dan rasio data": ("skenario4_input_rasio.csv", None),
            "Skenario 5: hyperparameter tuning": ("skenario5_tuning.csv", "model"),
        }
        pilih = st.selectbox("Pilih skenario", list(skenario))
        fname, kunci = skenario[pilih]
        d = load_csv(RES / fname)
        if d is None:
            st.info(f"{fname} belum ada.")
        else:
            lo = max(0.0, float(d["f1_macro"].min()) - 0.05)
            skala = alt.Scale(domain=[lo, 1.0])
            if kunci is None:
                kunci = "variasi"
                d = d.assign(variasi=d["input"] + ", " + d["rasio_latih_uji"])
                warna = alt.Color("input:N", title="Input", scale=alt.Scale(range=[TOKEN["glyph-3"], TOKEN["accent"]]))
            else:
                terbaik = d.loc[d["f1_macro"].idxmax(), kunci]
                warna = alt.condition(alt.datum[kunci] == terbaik, alt.value(TOKEN["accent"]),
                                      alt.value(TOKEN["glyph-2"]))
            base = alt.Chart(d).encode(
                y=alt.Y(f"{kunci}:N", title=None, sort="-x",
                        axis=alt.Axis(labelLimit=260, domain=False, ticks=False, labelColor=TOKEN["ink-2"])),
                x=alt.X("f1_macro:Q", title="F1-macro", scale=skala,
                        axis=alt.Axis(gridColor=TOKEN["rule"], domain=False, ticks=False)),
                tooltip=[kunci, alt.Tooltip("f1_macro", format=".4f"), alt.Tooltip("accuracy", format=".4f")])
            ch = base.mark_bar(cornerRadius=1, height={"band": 0.62}).encode(x2=alt.datum(lo), color=warna) + \
                base.mark_text(align="left", dx=4, color=TOKEN["ink-2"]).encode(
                    text=alt.Text("f1_macro:Q", format=".4f"))
            st.altair_chart(ch.properties(height=max(160, 40 * len(d))), width="stretch")
            num = d.select_dtypes("number").columns
            st.dataframe(d.style.format({c: "{:.4f}" for c in num if d[c].dtype.kind == "f"}),
                         width="stretch", hide_index=True)

# ================================================================== EDA
with tab_eda:
    eda = load_eda()
    if eda is None:
        st.info("Data hasil preprocessing belum ada. Jalankan notebook 03 terlebih dahulu.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah berita", ribu(eda["jumlah_berita"]))
        c2.metric("Jumlah kategori", len(eda["distribusi"]))
        c3.metric("Rata-rata token per berita", f"{eda['rata_token']:.0f}")

        st.subheader("Berita per kategori")
        dist = (pd.Series(eda["distribusi"]).sort_values(ascending=False)
                .rename_axis("kategori").reset_index(name="jumlah"))
        st.altair_chart(bar_h(dist, "jumlah", "kategori", fmt="d"), width="stretch")

        st.subheader("Kata terbanyak")
        kat = st.selectbox("Kategori", sorted(eda["distribusi"]))
        cnt = Counter(eda["kata"][kat])
        top = pd.DataFrame(cnt.most_common(20), columns=["kata", "frekuensi"])
        try:
            from matplotlib.colors import LinearSegmentedColormap
            from wordcloud import WordCloud
            peta = LinearSegmentedColormap.from_list(
                "cobalt", [TOKEN["glyph-3"], TOKEN["glyph-4"], TOKEN["accent"], TOKEN["accent-deep"], TOKEN["ink"]])
            wc_img = WordCloud(width=900, height=450, background_color=TOKEN["paper"], colormap=peta,
                               font_path=None, max_words=100, prefer_horizontal=1.0,
                               ).generate_from_frequencies(cnt).to_array()
        except Exception as e:  # wordcloud gagal dimuat (mis. path Windows terlalu panjang)
            wc_img = None
            st.caption(f"Word cloud tidak tersedia ({type(e).__name__}); ditampilkan grafik frekuensi.")
        if wc_img is not None:
            c1, c2 = st.columns([3, 2], gap="large")
            c1.image(wc_img, caption=f"Word cloud kategori {kat}", width="stretch")
            c2.altair_chart(bar_h(top, "frekuensi", "kata", fmt="d"), width="stretch")
        else:
            st.altair_chart(bar_h(top, "frekuensi", "kata", fmt="d"), width="stretch")

        with st.expander("Contoh berita"):
            st.dataframe(eda["contoh"][kat], width="stretch", hide_index=True)

# ================================================================== TENTANG
with tab_about:
    log = load_csv(ROOT / "data" / "processed" / "log_cleaning.csv")
    st.markdown("""
### Tentang proyek
Prototipe klasifikasi kategori berita berbahasa Indonesia untuk tugas akhir mata kuliah Text Mining.

**Dataset**
- Sumber: scraping mandiri dari [CNN Indonesia](https://www.cnnindonesia.com) (robots.txt mengizinkan)
- Kanal/label: Nasional, Internasional, Ekonomi, Olahraga, Teknologi, Hiburan
- Periode: 1 Januari – 30 November 2026
- Metode: halaman indeks per kanal per tanggal, lalu halaman artikel (`src/scraper.py`)

**Tahapan text mining**
1. Pengumpulan data (scraping)
2. Preprocessing: hapus boilerplate, case folding, cleaning, tokenizing, stopword removal, stemming (Sastrawi)
3. Ekstraksi fitur: BoW, TF-IDF, word embedding
4. Pemodelan: Multinomial Naive Bayes, Logistic Regression, Linear SVM
5. Evaluasi: accuracy, precision, recall, F1-macro, confusion matrix, 5 skenario pengujian
6. Prototipe Streamlit (aplikasi ini)
""")
    if log is not None:
        st.subheader("Jumlah data per tahap cleaning")
        st.dataframe(log, hide_index=True)
