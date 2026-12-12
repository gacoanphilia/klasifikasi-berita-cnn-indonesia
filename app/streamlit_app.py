"""
Prototipe Streamlit — Klasifikasi Kategori Berita CNN Indonesia.

Jalankan dari folder proyek:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import io
import json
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

st.set_page_config(page_title="Klasifikasi Berita", page_icon="📰", layout="wide")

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


model, meta = load_model()


# ------------------------------------------------------------------ helpers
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
        x=alt.X(f"{x}:Q", title=None, axis=alt.Axis(format=fmt)),
        y=alt.Y(f"{y}:N", sort="-x", title=None),
    )
    color = (alt.condition(alt.datum[y] == highlight, alt.value("#1f77b4"), alt.value("#c7d7e8"))
             if highlight else alt.value("#1f77b4"))
    bars = base.mark_bar().encode(color=color, tooltip=[y, alt.Tooltip(x, format=fmt)])
    text = base.mark_text(align="left", dx=3, color="#8a8a8a").encode(text=alt.Text(f"{x}:Q", format=fmt))
    return (bars + text).properties(height=max(150, 32 * len(df)))


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("📰 Klasifikasi Berita")
    st.caption("Prototipe Text Mining — klasifikasi kategori berita CNN Indonesia")
    if model is None:
        st.error("Model belum ada. Jalankan `notebooks/04_modeling_skenario.ipynb` terlebih dahulu.")
    else:
        st.subheader("Model aktif")
        st.write(f"**Algoritma:** {meta.get('algoritma', '-')}")
        st.metric("Accuracy (data uji)", f"{meta.get('accuracy', 0):.2%}")
        st.metric("F1-macro (data uji)", f"{meta.get('f1_macro', 0):.2%}")
        st.write("**Kategori:** " + ", ".join(k.capitalize() for k in meta.get("labels", model.classes_)))
        with st.expander("Parameter terbaik"):
            st.json(meta.get("parameter_terbaik", {}))
        st.caption(f"Data latih: {meta.get('n_latih', '-')} · data uji: {meta.get('n_uji', '-')}")

tab_pred, tab_eval, tab_eda, tab_about = st.tabs(
    ["🔎 Klasifikasi", "📊 Evaluasi Model", "🔤 Eksplorasi Data", "ℹ️ Tentang"])

# ================================================================== KLASIFIKASI
with tab_pred:
    if model is None:
        st.info("Model belum tersedia.")
    else:
        mode = st.radio("Sumber input", ["Ketik / tempel teks", "Unggah file (.txt / .csv)"], horizontal=True)

        if mode == "Ketik / tempel teks":
            st.write("Contoh cepat:")
            cols = st.columns(len(CONTOH))
            for col, (nama, teks) in zip(cols, CONTOH.items()):
                if col.button(nama, width="stretch"):
                    st.session_state["teks_input"] = teks
            teks = st.text_area("Teks berita (judul dan/atau isi)", key="teks_input", height=200,
                                placeholder="Tempel judul dan isi berita di sini…")
            if st.button("Klasifikasikan", type="primary", disabled=not teks.strip()):
                bersih, proba = prediksi([teks])
                p = proba.iloc[0].sort_values(ascending=False)
                label = p.index[0]
                if len(bersih[0].split()) < 5:
                    st.warning("Teks sangat pendek setelah preprocessing; hasil bisa kurang akurat.")

                c1, c2 = st.columns([1, 2])
                with c1:
                    st.metric("Prediksi kategori", label.capitalize(), f"keyakinan {p.iloc[0]:.1%}",
                              delta_color="off")
                    st.write("**3 kategori teratas**")
                    for k, v in p.head(3).items():
                        st.progress(float(v), text=f"{k.capitalize()} — {v:.1%}")
                with c2:
                    dfp = p.rename_axis("kategori").reset_index(name="probabilitas")
                    st.altair_chart(bar_h(dfp, "probabilitas", "kategori", highlight=label),
                                    width="stretch")

                kb = kata_berpengaruh(bersih[0], label)
                if not kb.empty:
                    st.write(f"**Kata yang paling mendorong prediksi _{label}_**")
                    st.altair_chart(bar_h(kb, "kontribusi", "kata", fmt=".3f"), width="stretch")
                with st.expander("Lihat hasil preprocessing"):
                    st.code(bersih[0] or "(kosong)", language=None)

        else:
            st.caption("**.txt** → satu berita per file. **.csv** → satu berita per baris; "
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
                    c1, c2 = st.columns([2, 1])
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
        c = st.columns(4)
        for col, k, n in zip(c, ["accuracy", "precision_macro", "recall_macro", "f1_macro"],
                             ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]):
            col.metric(n, f"{meta.get(k, 0):.1%}")

        c1, c2 = st.columns([3, 2])
        with c1:
            st.write("**Confusion matrix**")
            normal = st.toggle("Tampilkan proporsi per kelas asli", value=True)
            m = cm.div(cm.sum(axis=1), axis=0) if normal else cm
            long = m.rename_axis("asli").reset_index().melt("asli", var_name="prediksi", value_name="nilai")
            fmt = ".2f" if normal else "d"
            heat = alt.Chart(long).mark_rect().encode(
                x=alt.X("prediksi:N", title="Prediksi"), y=alt.Y("asli:N", title="Asli"),
                color=alt.Color("nilai:Q", scale=alt.Scale(scheme="blues"), legend=None),
                tooltip=["asli", "prediksi", alt.Tooltip("nilai:Q", format=fmt)])
            txt = alt.Chart(long).mark_text().encode(
                x="prediksi:N", y="asli:N", text=alt.Text("nilai:Q", format=fmt),
                color=alt.condition(alt.datum.nilai > long["nilai"].max() / 2, alt.value("white"),
                                    alt.value("black")))
            st.altair_chart((heat + txt).properties(height=380), width="stretch")
        with c2:
            st.write("**Classification report**")
            if rep is not None:
                st.dataframe(rep.style.format("{:.3f}"), width="stretch")

        st.divider()
        st.subheader("Hasil skenario pengujian")
        skenario = {
            "1 · Variasi preprocessing": ("skenario1_preprocessing.csv", "preprocessing"),
            "2 · Metode ekstraksi fitur": ("skenario2_fitur.csv", "fitur"),
            "3 · Perbandingan algoritma": ("skenario3_algoritma.csv", "algoritma"),
            "4 · Input & rasio data": ("skenario4_input_rasio.csv", None),
            "5 · Hyperparameter tuning": ("skenario5_tuning.csv", "model"),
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
                d = d.assign(variasi=d["input"] + " · " + d["rasio_latih_uji"])
                warna = alt.Color("input:N", title="Input")
            else:
                warna = alt.value("#1f77b4")
            base = alt.Chart(d).encode(
                y=alt.Y(f"{kunci}:N", title=None, sort="-x", axis=alt.Axis(labelLimit=260)),
                x=alt.X("f1_macro:Q", title="F1-macro", scale=skala),
                tooltip=[kunci, alt.Tooltip("f1_macro", format=".4f"), alt.Tooltip("accuracy", format=".4f")])
            ch = base.mark_bar(clip=True).encode(color=warna) + base.mark_text(
                align="left", dx=3, color="#8a8a8a").encode(text=alt.Text("f1_macro:Q", format=".4f"))
            st.altair_chart(ch.properties(height=max(160, 40 * len(d))), width="stretch")
            num = d.select_dtypes("number").columns
            st.dataframe(d.style.format({c: "{:.4f}" for c in num if d[c].dtype.kind == "f"}),
                         width="stretch", hide_index=True)

# ================================================================== EDA
with tab_eda:
    data = load_csv(DATA_CLEAN)
    if data is None:
        st.info("Data hasil preprocessing belum ada. Jalankan notebook 03 terlebih dahulu.")
    else:
        data = data.fillna("")
        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah berita", f"{len(data):,}")
        c2.metric("Jumlah kategori", data["kategori"].nunique())
        c3.metric("Rata-rata token / berita", f"{data['text_final'].str.split().str.len().mean():.0f}")

        dist = data["kategori"].value_counts().rename_axis("kategori").reset_index(name="jumlah")
        st.altair_chart(bar_h(dist, "jumlah", "kategori", fmt="d"), width="stretch")

        kat = st.selectbox("Kategori", sorted(data["kategori"].unique()))
        cnt = Counter(w for t in data.loc[data["kategori"] == kat, "text_final"] for w in t.split())
        top = pd.DataFrame(cnt.most_common(20), columns=["kata", "frekuensi"])
        try:
            from wordcloud import WordCloud
            wc_img = WordCloud(width=900, height=450, background_color="white",
                               colormap="viridis", max_words=100).generate_from_frequencies(cnt).to_array()
        except Exception as e:  # wordcloud gagal dimuat (mis. path Windows terlalu panjang)
            wc_img = None
            st.caption(f"Word cloud tidak tersedia ({type(e).__name__}); ditampilkan grafik frekuensi.")
        if wc_img is not None:
            c1, c2 = st.columns([3, 2])
            c1.image(wc_img, caption=f"Word cloud — {kat}", width="stretch")
            c2.altair_chart(bar_h(top, "frekuensi", "kata", fmt="d"), width="stretch")
        else:
            st.altair_chart(bar_h(top, "frekuensi", "kata", fmt="d"), width="stretch")

        with st.expander("Contoh berita"):
            st.dataframe(data.loc[data["kategori"] == kat, ["tanggal", "judul", "url"]].head(20),
                         width="stretch", hide_index=True)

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
- Metode: halaman indeks per kanal per tanggal → halaman artikel (`src/scraper.py`)

**Tahapan text mining**
1. Pengumpulan data (scraping)
2. Preprocessing: hapus boilerplate, case folding, cleaning, tokenizing, stopword removal, stemming (Sastrawi)
3. Ekstraksi fitur: BoW, TF-IDF, word embedding
4. Pemodelan: Multinomial Naive Bayes, Logistic Regression, Linear SVM
5. Evaluasi: accuracy, precision, recall, F1-macro, confusion matrix, 5 skenario pengujian
6. Prototipe Streamlit (aplikasi ini)
""")
    if log is not None:
        st.write("**Jumlah data per tahap cleaning**")
        st.dataframe(log, hide_index=True)
