import io, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

import core

st.set_page_config(page_title="MT5022 Kelompok 3 – ML Tarik Off-axis 45°", layout="wide")
sns.set_theme(style="whitegrid")

# ------------------------------------------------------------------ sidebar
st.sidebar.header("⚙️ Pengaturan")
up = st.sidebar.file_uploader("Upload CSV dataset (opsional)", type="csv")
target_label = st.sidebar.selectbox("Target regresi", list(core.TARGET_OPTIONS))
count_blank = st.sidebar.checkbox("Hitung sel kosong / '-' sebagai NR", value=True)
nr_thr = st.sidebar.slider("Ambang NR (%) – Skenario 2", 0.0, 50.0, 5.0, 0.5)
corr_thr = st.sidebar.slider("Ambang |r| – Skenario 3", 0.0, 0.5, 0.10, 0.01)
s3_base = st.sidebar.radio("Basis Skenario 3", ["full", "nr_filtered"],
                           format_func=lambda v: "Semua fitur" if v == "full" else "Hasil filter NR (S2)")
room_temp = st.sidebar.number_input("Asumsi 'Room Temp' (°C)", value=23.0)
n_splits = st.sidebar.slider("Jumlah fold (GroupKFold per sumber)", 3, 8, 5)
n_trees = st.sidebar.select_slider("Jumlah pohon Random Forest", [100, 200, 300, 500], value=300)

# ------------------------------------------------------------------ data
DEFAULT_CSV = os.path.join(os.path.dirname(__file__), "dataset.csv")


@st.cache_data(show_spinner="Membaca & membersihkan data…")
def get_data(file_bytes, target_key, room_temp):
    df = core.load_dataset(io.BytesIO(file_bytes))
    X, y, g, tcol, audit, rows = core.build_features(df, target_key, room_temp)
    return df, X, y, g, tcol, audit, rows


@st.cache_data(show_spinner="Menjalankan 3 skenario (GroupKFold)…")
def run_scenarios(X, y, g, nr_feat, nr_thr, corr_thr, s3_base, n_splits, n_trees):
    sel = core.make_selectors(X, nr_feat, nr_thr, corr_thr, s3_base)
    return [core.evaluate(X, y, g, f, n, n_splits, n_trees) for n, f in sel.items()]


if up is not None:
    file_bytes = up.getvalue()
elif os.path.exists(DEFAULT_CSV):
    file_bytes = open(DEFAULT_CSV, "rb").read()
else:
    st.title("MT5022 – Demo Interaktif ML Komposit")
    st.info("Upload CSV dataset lewat sidebar, atau taruh file `dataset.csv` di folder aplikasi.")
    st.stop()

df, X, y, g, tcol, audit, rows = get_data(file_bytes, core.TARGET_OPTIONS[target_label], room_temp)
nr_feat = core.feature_nr(X, rows, count_blank)

st.title("MT5022 – Demo Interaktif: Tarik Off-axis 45° (Kelompok 3)")
st.caption(f"Target: **{tcol}** · {len(y)} rekaman bertarget valid dari {len(df)} baris terisi · "
           f"{g.nunique()} sumber · Random Forest + baseline median · split per sumber")

tab1, tab2, tab3, tab4 = st.tabs(["📋 Data & NR", "🔥 Heatmap", "📊 Skenario & Evaluasi", "🎯 Prediksi Interaktif"])

# ------------------------------------------------------------------ tab 1
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Baris terisi", len(df)); c2.metric("Baris bertarget valid", len(y)); c3.metric("Jumlah sumber", g.nunique())
    st.subheader("Persentase NR per kolom (seluruh dataset)")
    st.dataframe(core.nr_raw_table(df, count_blank), width="stretch", height=350)

    st.subheader(f"NR per fitur model (ambang {nr_thr:g}%)")
    t = nr_feat.sort_values(ascending=False).to_frame("NR(%)")
    t["lolos"] = t["NR(%)"] <= nr_thr
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(t.index, t["NR(%)"], color=np.where(t["lolos"], "tab:green", "tab:red"))
    ax.axvline(nr_thr, color="k", ls="--"); ax.invert_yaxis(); ax.set_xlabel("NR (%)")
    ax.set_title("Merah = dibuang di Skenario 2")
    st.pyplot(fig)

    with st.expander("🔍 Audit konversi teks → angka (cek ke sumber)"):
        st.caption("Sel yang bukan angka murni dan dikonversi: rentang → titik tengah, '±' → nilai pertama, 'Room Temp' → asumsi di sidebar.")
        st.dataframe(audit, width="stretch")
    with st.expander("Dataset fitur bersih untuk model"):
        st.dataframe(pd.concat([X, y.rename(tcol)], axis=1), width="stretch")

# ------------------------------------------------------------------ tab 2
with tab2:
    Xe, r = core.corr_with_target(X, y)
    view = st.radio("Tampilan", ["Fitur vs target", "Matriks penuh"], horizontal=True)
    if view == "Fitur vs target":
        rt = r.reindex(r.abs().sort_values(ascending=False).index)
        fig, ax = plt.subplots(figsize=(4.5, max(6, .28 * len(rt))))
        sns.heatmap(rt.to_frame("r"), annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, cbar=False, ax=ax)
        ax.set_title(f"Korelasi fitur vs {tcol}")
        st.pyplot(fig)
    else:
        full = pd.concat([Xe, y.rename(f"TARGET: {tcol}")], axis=1).corr()
        fig, ax = plt.subplots(figsize=(16, 13))
        sns.heatmap(full, mask=np.triu(np.ones_like(full, dtype=bool), 1), cmap="coolwarm", center=0, vmin=-1, vmax=1,
                    square=True, cbar_kws={"shrink": .6}, linewidths=.2, ax=ax)
        st.pyplot(fig)
    imp = r.abs().groupby(core.owner).max().sort_values(ascending=False).to_frame("max|r|")
    imp["lolos S3 (≥ ambang)"] = imp["max|r|"] >= corr_thr
    st.subheader("Ringkasan per fitur (|r| maksimum dari dummy-nya)")
    st.dataframe(imp.round(3), width="stretch")

# ------------------------------------------------------------------ tab 3
res = run_scenarios(X, y, g, nr_feat, nr_thr, corr_thr, s3_base, n_splits, n_trees)
tab = pd.DataFrame([{k: v for k, v in r_.items() if k not in ("pred", "fitur_dipakai")} for r_ in res]).set_index("Skenario")
with tab3:
    st.subheader("Perbandingan metrik (out-of-fold, GroupKFold per sumber)")
    st.dataframe(tab.round(3), width="stretch")
    best = tab["MAE"].idxmin()
    msg = (f"MAE terendah: **{best}** ({tab.loc[best, 'MAE']:.3f}) vs baseline median {tab['MAE_baseline'].iloc[0]:.3f}. "
           f"Simpangan MAE antar-fold ±{tab.loc[best, 'MAE_fold_std']:.2f} — selisih antar skenario yang lebih kecil dari ini belum tentu bermakna.")
    (st.success if tab.loc[best, "MAE"] < tab["MAE_baseline"].iloc[0] else st.warning)(
        msg if tab.loc[best, "MAE"] < tab["MAE_baseline"].iloc[0] else "Tidak ada skenario yang mengalahkan baseline median. " + msg)

    lim = [min(y.min(), min(r_["pred"].min() for r_ in res)) * .95, max(y.max(), max(r_["pred"].max() for r_ in res)) * 1.05]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
    for ax, r_ in zip(axes, res):
        ax.scatter(y, r_["pred"], s=26, alpha=.7, edgecolor="k", linewidth=.3)
        ax.plot(lim, lim, "r--", lw=1); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        ax.set_title(f"{r_['Skenario']}\nMAE={r_['MAE']:.2f}  RMSE={r_['RMSE']:.2f}  R²={r_['R2']:.2f}")
        ax.set_xlabel(f"Aktual ({tcol})")
    axes[0].set_ylabel("Prediksi")
    st.pyplot(fig)

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    labels = list(tab.index) + ["Baseline median"]
    mae_v = list(tab["MAE"]) + [tab["MAE_baseline"].iloc[0]]; rmse_v = list(tab["RMSE"]) + [tab["RMSE_baseline"].iloc[0]]
    x = np.arange(len(labels)); w = .38
    for off, vals, lab in ((-w/2, mae_v, "MAE"), (w/2, rmse_v, "RMSE")):
        for b in ax[0].bar(x + off, vals, w, label=lab):
            ax[0].text(b.get_x() + b.get_width()/2, b.get_height(), f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels, rotation=15); ax[0].set_title("MAE & RMSE (lebih rendah = lebih baik)"); ax[0].legend()
    for b in ax[1].bar(tab.index, tab["R2"], color="tab:green"):
        ax[1].text(b.get_x() + b.get_width()/2, b.get_height(), f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=9)
    ax[1].axhline(0, color="k", lw=.8); ax[1].set_title("R² (lebih tinggi = lebih baik)"); ax[1].tick_params(axis="x", rotation=15)
    st.pyplot(fig)

    with st.expander("Fitur yang dipakai"):
        for r_ in res:
            st.markdown(f"**{r_['Skenario']}**")
            for i, u in enumerate(r_["fitur_dipakai"], 1):
                if i == 1 or r_["Skenario"].startswith("S3"):
                    st.write(f"fold {i}: {', '.join(u)}")

# ------------------------------------------------------------------ tab 4
with tab4:
    st.subheader("Prediksi untuk spesimen hipotetis")
    st.caption("Model akhir dilatih pada **seluruh** data bertarget valid (bukan hasil CV). Input numerik dibatasi pada rentang data latih; "
               "centang NR bila nilai tidak dilaporkan (diimputasi median / kategori 'NR' seperti saat pelatihan).")
    sc_name = st.selectbox("Skenario fitur", [r_["Skenario"] for r_ in res])
    sel = core.make_selectors(X, nr_feat, nr_thr, corr_thr, s3_base)[sc_name]
    cols = sel(X, y)
    model = core.fit_final(X, y, cols, n_trees)
    st.write("Fitur model:", ", ".join(cols))

    inp, cA, cB = {}, *st.columns(2)
    for i, c in enumerate(cols):
        box = cA if i % 2 == 0 else cB
        with box:
            if c in core.NUM_FEATS:
                s = X[c].dropna()
                if s.empty:
                    inp[c] = np.nan; st.write(f"{c}: tidak ada data"); continue
                lo, hi = float(s.min()), float(s.max())
                nr = st.checkbox(f"{c} = NR", key=f"nr_{c}")
                v = st.number_input(c, min_value=lo, max_value=hi, value=float(s.median()), disabled=nr, key=f"v_{c}")
                inp[c] = np.nan if nr else v
            else:
                opts = sorted(X[c].dropna().unique()) + ["NR"]
                v = st.selectbox(c, opts, key=f"v_{c}")
                inp[c] = np.nan if v == "NR" else v

    xrow = pd.DataFrame([inp])[cols]
    pre, rf = model.named_steps["pre"], model.named_steps["model"]
    Xt = pre.transform(xrow)
    tree_preds = np.array([t.predict(Xt)[0] for t in rf.estimators_])
    mean, sd = tree_preds.mean(), tree_preds.std()
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Prediksi {tcol}", f"{mean:.2f}"); m2.metric("Sebaran antar-pohon (±1 SD)", f"{sd:.2f}")
    m3.metric("Baseline (median data)", f"{y.median():.2f}")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.hist(y, bins=30, color="lightgray", label="Distribusi data (aktual)")
    ax.axvline(mean, color="tab:red", label="Prediksi")
    ax.axvspan(mean - sd, mean + sd, color="tab:red", alpha=.15)
    ax.set_xlabel(tcol); ax.legend()
    st.pyplot(fig)
    st.warning("Sebaran antar-pohon **bukan** interval kepercayaan. Hasil CV di tab Skenario menunjukkan error tipikal sebesar MAE; "
               "prediksi hanya indikatif karena data heterogen lintas sumber.")
