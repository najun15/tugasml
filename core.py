"""Logika data & model (sama dengan notebook MT5022 Kelompok 3), dipisah dari UI Streamlit."""
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGET_OPTIONS = {"Modulus Ex (GPa)": "Modulus Ex",
                  "Kekuatan Tarik (MPa)": "Kekuatan Tarik",
                  "Strain Gagal (%)": "Strain Gagal"}

NUM_COLS = {  # nama fitur : (kolom sumber, is_temp)
    "Vf_pct": ("Vf (%)", False), "n_plies": ("Jumlah Lapis", False), "angle_deg": ("Sudut Off-axis", False),
    "length_mm": ("Panjang (mm)", False), "width_mm": ("Lebar (mm)", False), "thickness_mm": ("Tebal (mm)", False),
    "gauge_len_mm": ("Panjang Gauge", False), "porosity_pct": ("Porositas", False),
    "test_rate_mm_min": ("Laju Uji", False), "test_temp_C": ("Temperatur Uji", True)}
CAT_COLS = {"fiber_type": "Jenis Serat", "matrix_type": "Jenis Matriks", "architecture": "Arsitektur",
            "manufacturing": "Metode Manufaktur", "strain_meas": "Pengukuran Regangan",
            "test_standard": "Standar Uji", "tab_type": "Tab"}
NUM_FEATS, CAT_FEATS = list(NUM_COLS), list(CAT_COLS)

RULES = {
 "fiber_type": [("carbon", r"karbon|carbon"), ("glass", r"glass"), ("natural", r"alam|flax|sisal|jute|kenaf|bambu|bamboo|hemp"),
                ("aramid", r"aramid|kevlar"), ("basalt", r"basalt"), ("polyethylene", r"dyneema|uhmwpe"), ("hybrid", r"hibrida|hybrid")],
 "matrix_type": [("vinyl_ester", r"vinil ester|vinyl ester"), ("polyester", r"polyester|poliester"), ("epoxy", r"epoxy|epoksi"),
                 ("polyamide", r"^pa\d*$|polyamide"), ("polypropylene", r"^pp$|polypropylene"), ("hp_thermoplastic", r"peek|pekk|pei")],
 "architecture": [("UD", r"cetak 3d"), ("woven_3D", r"3[- ]?d|2\.5d"), ("braided", r"braid"), ("NCF", r"ncf|non-crimp|stitched"),
                  ("woven_2D", r"woven|twill|satin|plain"), ("angle_cross_ply", r"angle-ply|cross-?ply|quasi"),
                  ("UD", r"^ud|unidirectional")],
 "manufacturing": [("3D_printing", r"3d printing"), ("infusion", r"vartm|vari\b|\bvap\b|infusion|rfi|resin transfer|resin injection"),
                   ("prepreg_autoclave", r"prepreg|autoclave|hot-melt|film stacking"),
                   ("press_molding", r"^compression|^hot[- ]press|^cold press"),
                   ("layup_vacuum_bag", r"hand|manual|wet|casting|vacuum|layer")],
 "test_standard": [("ASTM_D3518_ISO14129", r"d3518|14129|d3519"), ("ASTM_D3039", r"d3039"), ("ASTM_D638", r"d638"),
                   ("ISO_EN_DIN_JIS", r"iso|\ben\b|din|jis"), ("ASTM_other", r"astm")],
 "tab_type": [("no_tab", r"tanpa tab"), ("metal", r"alumin|baja|steel"), ("glass_composite", r"gfrp|glass|g10|composite")],
}

RANGE = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*[–—-]\s*(\d+(?:[.,]\d+)?)")
NUM = re.compile(r"[-+]?\d+(?:[.,]\d+)?")
_f = lambda s: float(s.replace(",", "."))


# ---------------------------------------------------------------- data
def read_raw(file_or_path):
    """Baca semua sel sebagai teks. Mendukung path atau file-like (upload)."""
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            if hasattr(file_or_path, "seek"):
                file_or_path.seek(0)
            return pd.read_csv(file_or_path, header=None, dtype=str, encoding=enc, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise ValueError("Encoding file tidak terbaca.")


def load_dataset(file_or_path):
    raw = read_raw(file_or_path)
    hdr = next(i for i in range(5) if raw.iloc[i].str.contains("Modulus Ex", regex=False).any())
    df = raw.iloc[hdr + 1:].copy()
    df.columns = [c.strip() for c in raw.iloc[hdr]]
    df = df.apply(lambda s: s.str.strip())
    non_id = [c for c in df.columns if c != "No"]
    return df[(df[non_id] != "").any(axis=1)].reset_index(drop=True)


def col(df, name, exact=False):
    if name in df.columns:
        return name
    m = [c for c in df.columns if c.lower().startswith(name.lower())]
    assert len(m) == 1, f"Kolom '{name}' ambigu/tidak ketemu: {m}"
    return m[0]


def parse_num(x, temp=False, room_temp=23.0):
    s = str(x).strip()
    low = s.lower()
    if low == "" or low.startswith(("nr", "fig", "tab")):
        return np.nan
    if temp and low.startswith("room temp"):
        return room_temp
    s2 = s.replace("~", "").replace("%", "").strip()
    m = RANGE.match(s2)
    if m:
        return (_f(m.group(1)) + _f(m.group(2))) / 2
    m = NUM.search(s2)
    return _f(m.group()) if m else np.nan


def classify(x, rules, default="other"):
    s = str(x).strip().lower()
    if s in ("", "-") or s.startswith("nr"):
        return np.nan
    for label, pat in rules:
        if re.search(pat, s):
            return label
    return default


def strain_class(x):
    s = str(x).strip().lower()
    if s in ("", "-") or s.startswith("nr"):
        return np.nan
    hits = [k for k, p in {"DIC": r"\bdic\b|digital image", "extensometer": r"extensometer",
                           "strain_gauge": r"gauge", "crosshead": r"crosshead"}.items() if re.search(p, s)]
    return hits[0] if len(hits) == 1 else ("combined" if len(hits) > 1 else "other")


def nr_raw_table(df, count_blank=True):
    def one(series):
        low = series.astype(str).str.strip().str.lower()
        nr, dash, blank = low.str.startswith("nr").mean() * 100, (low == "-").mean() * 100, (low == "").mean() * 100
        return pd.Series({"NR_token(%)": nr, "dash_-(%)": dash, "blank(%)": blank,
                          "NR_total(%)": nr + dash + (blank if count_blank else 0)})
    t = df.apply(one).T.round(1)
    t["n_unik"] = df.nunique()
    return t.sort_values("NR_total(%)", ascending=False)


def build_features(df, target_key, room_temp=23.0):
    X_all, audit = pd.DataFrame(index=df.index), []
    for name, (src, is_temp) in NUM_COLS.items():
        c = col(df, src)
        X_all[name] = df[c].apply(parse_num, temp=is_temp, room_temp=room_temp)
        plain = df[c].str.fullmatch(r"[-+]?\d+(?:[.,]\d+)?")
        conv = X_all[name].notna() & ~plain
        audit += [(i, c, df.loc[i, c], X_all.loc[i, name]) for i in df.index[conv]]
    for name, src in CAT_COLS.items():
        c = col(df, src, exact=True)
        X_all[name] = df[c].apply(strain_class) if name == "strain_meas" else df[c].apply(classify, rules=RULES[name])
    tcol = col(df, target_key)
    y_all = df[tcol].apply(parse_num)
    norm = lambda s: re.sub(r"\s+", " ", str(s).lower()).strip()
    g = df[col(df, "Judul")].apply(norm)
    g = g.where(g != "", df[col(df, "Kode Sumber")])
    g = g.where(g != "", "row_" + df["No"])
    mask = y_all.notna()
    audit_df = pd.DataFrame(audit, columns=["baris", "kolom", "nilai_asli", "nilai_terpakai"]).drop_duplicates(["kolom", "nilai_asli"])
    return (X_all[mask].reset_index(drop=True), y_all[mask].reset_index(drop=True),
            g[mask].reset_index(drop=True), tcol, audit_df, df.loc[mask].reset_index(drop=True))


def feature_nr(X, rows, count_blank=True):
    if count_blank:
        return (X.isna().mean() * 100).round(1)
    src = {**{k: v[0] for k, v in NUM_COLS.items()}, **CAT_COLS}
    return pd.Series({k: ((rows[col(rows, v)].str.lower().str.startswith("nr")) | (rows[col(rows, v)] == "-")).mean() * 100
                      for k, v in src.items()}).round(1)


# ---------------------------------------------------------------- korelasi
def encode(X):
    Xc = X.copy()
    Xc[CAT_FEATS] = Xc[CAT_FEATS].fillna("NR")
    return pd.get_dummies(Xc, columns=CAT_FEATS, dtype=float)


def owner(colname):
    return next((c for c in CAT_FEATS if colname.startswith(c + "_")), colname)


def corr_with_target(X, y):
    Xe = encode(X)
    r = Xe.apply(lambda s: s.corr(y) if s.nunique(dropna=True) > 1 else np.nan).fillna(0.0)
    return Xe, r


# ---------------------------------------------------------------- model
def make_pipe(num_cols, cat_cols, baseline=False, n_estimators=300, random_state=42):
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", keep_empty_features=True), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="NR")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)])
    model = DummyRegressor(strategy="median") if baseline else \
        RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=2, random_state=random_state, n_jobs=-1)
    return Pipeline([("pre", pre), ("model", model)])


def make_selectors(X, nr_feat, nr_thr, corr_thr, s3_base="full"):
    all_f = list(X.columns)
    nr_f = [c for c in all_f if nr_feat[c] <= nr_thr]

    def s1(Xtr, ytr): return all_f
    def s2(Xtr, ytr): return nr_f

    def s3(Xtr, ytr):
        base = all_f if s3_base == "full" else nr_f
        if not base:
            return base
        _, r = corr_with_target(Xtr[base], ytr)
        keep = r.abs().groupby(owner).max()
        chosen = [c for c in base if keep.get(c, 0) >= corr_thr]
        return chosen if chosen else [keep.idxmax()]
    return {"S1: Full dataset": s1, f"S2: NR ≤ {nr_thr:g}%": s2, f"S3: |r| ≥ {corr_thr:g}": s3}


def evaluate(X, y, g, selector, name, n_splits=5, n_estimators=300, random_state=42):
    gkf = GroupKFold(n_splits=min(n_splits, g.nunique()))
    pred, base = pd.Series(np.nan, index=y.index), pd.Series(np.nan, index=y.index)
    fold_mae, used = [], []
    for tr, te in gkf.split(X, y, groups=g):
        cols = selector(X.iloc[tr], y.iloc[tr])
        used.append(cols)
        nc = [c for c in cols if c in NUM_FEATS]; cc = [c for c in cols if c in CAT_FEATS]
        m = make_pipe(nc, cc, n_estimators=n_estimators, random_state=random_state).fit(X.iloc[tr][cols], y.iloc[tr])
        b = make_pipe(nc, cc, baseline=True).fit(X.iloc[tr][cols], y.iloc[tr])
        pred.iloc[te], base.iloc[te] = m.predict(X.iloc[te][cols]), b.predict(X.iloc[te][cols])
        fold_mae.append(mean_absolute_error(y.iloc[te], pred.iloc[te]))
    rm = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))
    return dict(Skenario=name, n_fitur=float(np.mean([len(u) for u in used])),
                MAE=mean_absolute_error(y, pred), RMSE=rm(y, pred), R2=r2_score(y, pred),
                MAE_fold_mean=float(np.mean(fold_mae)), MAE_fold_std=float(np.std(fold_mae)),
                MAE_baseline=mean_absolute_error(y, base), RMSE_baseline=rm(y, base),
                pred=pred, fitur_dipakai=used)


def fit_final(X, y, cols, n_estimators=300, random_state=42):
    """Model akhir dilatih pada SEMUA data untuk demo prediksi interaktif."""
    nc = [c for c in cols if c in NUM_FEATS]; cc = [c for c in cols if c in CAT_FEATS]
    return make_pipe(nc, cc, n_estimators=n_estimators, random_state=random_state).fit(X[cols], y)
