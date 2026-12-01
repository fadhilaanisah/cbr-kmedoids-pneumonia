import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CBR + K-Medoids Pneumonia", page_icon="🫁", layout="wide")

# ------------------------------------------------------------
# KONFIGURASI ATRIBUT (sama dengan perhitungan di PPT)
# nama : (kolom di CSV ternormalisasi, tipe, bobot)
# ------------------------------------------------------------
ATRIBUT = {
    'Gender':              (['Gender'], 'numerik', 1),
    'Age_group':           (['Age_group'], 'numerik', 1),
    'Cough':               (['Cough_Dry', 'Cough_Wet', 'Cough_Bloody'], 'nominal', 1),
    'Fever':               (['Fever'], 'numerik', 1),
    'Shortness_of_breath': (['Shortness_of_breath'], 'numerik', 1),
    'Chest_pain':          (['Chest_pain'], 'numerik', 1),
    'Fatigue':             (['Fatigue'], 'numerik', 1),
    'Confusion':           (['Confusion'], 'numerik', 1),
    'Oxygen_saturation':   (['Oxygen_saturation'], 'numerik', 1),
    'Crackles':            (['Crackles'], 'numerik', 1),
    'Sputum_color':        (['Sputum_Clear', 'Sputum_Yellow', 'Sputum_Green', 'Sputum_Bloody'], 'nominal', 1),
    'Temperature':         (['Temperature'], 'numerik', 1),
}
COUGH_COLS = ATRIBUT['Cough'][0]
SPUTUM_COLS = ATRIBUT['Sputum_color'][0]
SKALA = ["Tidak ada", "Mild", "Moderate", "Severe"]


# ------------------------------------------------------------
# FUNGSI INTI
# ------------------------------------------------------------
def sim_matrix(Q, B):
    """Global similarity Q (m kasus) vs B (n kasus) -> matriks m x n.
    numerik: 1-|x-y| ; nominal: 1 jika sama, 0 jika beda ; dirata-rata berbobot."""
    total, bobot = 0, 0
    for _, (kol, tipe, w) in ATRIBUT.items():
        a, b = Q[kol].values.astype(float), B[kol].values.astype(float)
        if tipe == 'numerik':
            s = 1 - np.abs(a[:, 0][:, None] - b[:, 0][None, :])
        else:
            s = (a[:, None, :] == b[None, :, :]).all(axis=2).astype(float)
        total = total + w * s
        bobot += w
    return total / bobot


def sim_lokal(q, b):
    """Similarity lokal per atribut untuk 2 kasus (1 baris DataFrame masing-masing)."""
    out = {}
    for nama, (kol, tipe, w) in ATRIBUT.items():
        a, c = q[kol].values.astype(float)[0], b[kol].values.astype(float)[0]
        out[nama] = (1 - abs(a[0] - c[0])) if tipe == 'numerik' else float(np.all(a == c))
    return out


def kmedoids_pam(D, k, seed=42, max_iter=100):
    """K-Medoids gaya PPT: medoid awal acak, coba tukar medoid dengan non-medoid,
    terima jika dJ = J_baru - J_lama < 0, berhenti jika tidak ada swap yang menurunkan cost."""
    rng = np.random.default_rng(seed)
    n = len(D)
    medoids = list(rng.choice(n, k, replace=False))
    cost = D[:, medoids].min(axis=1).sum()
    riwayat = [cost]
    for _ in range(max_iter):
        terbaik, cost_terbaik = None, cost
        for i in range(k):
            for h in range(n):
                if h in medoids:
                    continue
                kandidat = medoids.copy()
                kandidat[i] = h
                c = D[:, kandidat].min(axis=1).sum()
                if c < cost_terbaik:            # dJ < 0
                    terbaik, cost_terbaik = kandidat, c
        if terbaik is None:                     # tidak ada swap yang menurunkan cost
            break
        medoids, cost = terbaik, cost_terbaik
        riwayat.append(cost)
    labels = np.argmin(D[:, medoids], axis=1)
    return np.array(medoids), labels, cost, riwayat


@st.cache_data(show_spinner="Menghitung K-Medoids...")
def bangun_index(df, k, seed):
    X = df[[c for _, (cols, _, _) in ATRIBUT.items() for c in cols]]
    D = 1 - sim_matrix(X, X)                    # distance = 1 - global similarity
    return kmedoids_pam(D, k, seed)


# ------------------------------------------------------------
# SIDEBAR: DATA & PARAMETER
# ------------------------------------------------------------
st.sidebar.header("⚙️ Pengaturan")
file = st.sidebar.file_uploader("Case base (pneumonia_normalized.csv)", type="csv")
K = st.sidebar.number_input("Jumlah cluster (k)", 2, 10, 2)
THRESHOLD = st.sidebar.slider("Threshold similarity (revise)", 0.0, 1.0, 0.80, 0.01)
TOP_N = st.sidebar.number_input("Jumlah kasus termirip ditampilkan", 1, 10, 3)
SEED = st.sidebar.number_input("Seed medoid awal", 0, 9999, 42)

if file is None:
    try:
        raw = pd.read_csv("pneumonia_normalized.csv")
    except FileNotFoundError:
        st.title("🫁 CBR + K-Medoids — Diagnosis Pneumonia")
        st.info("Upload dulu file **pneumonia_normalized.csv** di sidebar (atau taruh di folder yang sama dengan app.py).")
        st.stop()
else:
    raw = pd.read_csv(file)

if "cb" not in st.session_state or st.session_state.get("sumber") != (file.name if file else "lokal"):
    st.session_state.cb = raw.reset_index(drop=True)
    st.session_state.sumber = file.name if file else "lokal"
    st.session_state.n_retain = 0

cb = st.session_state.cb
medoid_idx, labels, total_cost, riwayat = bangun_index(raw.reset_index(drop=True), K, SEED)
medoid_idx = list(medoid_idx)

# cluster untuk case base (kasus hasil retain sudah punya kolom Cluster)
if "Cluster" not in cb.columns or st.session_state.get("k_aktif") != (K, SEED, st.session_state.sumber):
    cb = cb.copy()
    cb["Cluster"] = np.nan
    cb.loc[:len(raw) - 1, "Cluster"] = labels
    st.session_state.k_aktif = (K, SEED, st.session_state.sumber)
    st.session_state.cb = cb

# ------------------------------------------------------------
# HEADER & INFO INDEX
# ------------------------------------------------------------
st.title("🫁 CBR + K-Medoids — Diagnosis Pneumonia")
st.caption("Retrieve → Reuse → Revise → Retain | K-Medoids dipakai untuk indexing case base")

with st.expander("📦 Info case base & hasil K-Medoids", expanded=False):
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah kasus", len(cb))
    c2.metric("Total cost (J)", f"{total_cost:.4f}")
    c3.metric("Iterasi swap", len(riwayat) - 1)
    info = pd.DataFrame({
        "Cluster": range(K),
        "Medoid (PatientID)": [raw.loc[m, "PatientID"] for m in medoid_idx],
        "Jumlah kasus": [int((cb["Cluster"] == c).sum()) for c in range(K)],
        "% Pneumonia (Yes)": [round((cb.loc[cb["Cluster"] == c, "Diagnosis"].astype(str).str.lower().isin(["yes", "1", "true"])).mean() * 100, 1) for c in range(K)],
    })
    st.dataframe(info, hide_index=True, use_container_width=True)
    st.caption("Riwayat total cost tiap swap: " + " → ".join(f"{x:.4f}" for x in riwayat))

# ------------------------------------------------------------
# FORM INPUT KASUS BARU (input mentah -> normalisasi Min-Max)
# ------------------------------------------------------------
st.subheader("1️⃣ Input Kasus Baru")
with st.form("form_kasus"):
    a, b, c = st.columns(3)
    with a:
        gender = st.selectbox("Gender", ["F", "M"])
        usia = st.number_input("Usia (tahun)", 0, 120, 40)
        cough = st.selectbox("Cough", ["Tidak ada", "Dry", "Wet", "Bloody"])
        fever = st.selectbox("Fever", ["Tidak ada", "Low", "Moderate", "High"])
    with b:
        sob = st.selectbox("Shortness of breath", SKALA)
        chest = st.selectbox("Chest pain", SKALA)
        fatigue = st.selectbox("Fatigue", SKALA)
        confusion = st.selectbox("Confusion", ["No", "Yes"])
    with c:
        o2 = st.number_input("Oxygen saturation (%)", 70.0, 100.0, 95.0, 0.5)
        crackles = st.selectbox("Crackles", ["No", "Yes"])
        sputum = st.selectbox("Sputum color", ["Tidak ada", "Clear", "Yellow", "Green", "Bloody"])
        suhu = st.number_input("Temperature (°C)", 34.0, 45.0, 37.0, 0.1)
    kirim = st.form_submit_button("🔍 Cari kasus termirip", type="primary")

if kirim:
    age_group = 0 if usia <= 9 else 1 if usia <= 18 else 2 if usia <= 59 else 3
    q = {
        "Gender": 1 if gender == "M" else 0,
        "Age_group": age_group / 3,
        "Fever": ["Tidak ada", "Low", "Moderate", "High"].index(fever) / 3,
        "Shortness_of_breath": SKALA.index(sob) / 3,
        "Chest_pain": SKALA.index(chest) / 3,
        "Fatigue": SKALA.index(fatigue) / 3,
        "Confusion": 1 if confusion == "Yes" else 0,
        "Oxygen_saturation": float(np.clip((o2 - 85) / 15, 0, 1)),
        "Crackles": 1 if crackles == "Yes" else 0,
        "Temperature": float(np.clip((suhu - 35) / 8, 0, 1)),
    }
    for col in COUGH_COLS:
        q[col] = 1 if col == f"Cough_{cough}" else 0
    for col in SPUTUM_COLS:
        q[col] = 1 if col == f"Sputum_{sputum}" else 0
    st.session_state.q = pd.DataFrame([q])
    st.session_state.q_mentah = dict(Gender=gender, Usia=usia, Cough=cough, Fever=fever, SOB=sob, Chest=chest,
                                      Fatigue=fatigue, Confusion=confusion, O2=o2, Crackles=crackles,
                                      Sputum=sputum, Suhu=suhu)
    st.session_state.pop("retained", None)

if "q" not in st.session_state:
    st.stop()

q = st.session_state.q
FEATS = [c for _, (cols, _, _) in ATRIBUT.items() for c in cols]

# ------------------------------------------------------------
# RETRIEVE
# ------------------------------------------------------------
st.subheader("2️⃣ Retrieve")
with st.expander("Hasil normalisasi kasus baru"):
    st.dataframe(q[FEATS].round(4), hide_index=True, use_container_width=True)

med_df = raw.loc[medoid_idx, FEATS]
jarak_medoid = 1 - sim_matrix(q, med_df)[0]
cluster_q = int(np.argmin(jarak_medoid))

st.markdown("**a. Tentukan cluster** (distance ke tiap medoid, d = 1 − similarity)")
tab_med = pd.DataFrame({
    "Cluster": range(K),
    "Medoid": [raw.loc[m, "PatientID"] for m in medoid_idx],
    "Similarity": (1 - jarak_medoid).round(4),
    "Distance": jarak_medoid.round(4),
})
st.dataframe(tab_med, hide_index=True, use_container_width=True)
st.success(f"Kasus baru diarahkan ke **Cluster {cluster_q}** (medoid terdekat).")

kandidat = cb[cb["Cluster"] == cluster_q].copy()
kandidat["Similarity"] = sim_matrix(q, kandidat[FEATS])[0]
kandidat = kandidat.sort_values("Similarity", ascending=False)
top = kandidat.head(int(TOP_N))

st.markdown(f"**b. Similarity hanya terhadap anggota Cluster {cluster_q}** ({len(kandidat)} kasus)")
st.dataframe(top[["PatientID", "Diagnosis", "Similarity"]].round(4), hide_index=True, use_container_width=True)

terbaik = top.iloc[0]
with st.expander(f"Rincian similarity lokal dengan kasus termirip ({terbaik['PatientID']})"):
    sl = sim_lokal(q, top.iloc[[0]])
    st.dataframe(pd.DataFrame({"Atribut": sl.keys(), "Similarity lokal": np.round(list(sl.values()), 4)}),
                 hide_index=True, use_container_width=True)
    st.write(f"Σ sim = {sum(sl.values()):.4f}  →  Global similarity = Σ/12 = **{terbaik['Similarity']:.4f}**")

# ------------------------------------------------------------
# REUSE
# ------------------------------------------------------------
st.subheader("3️⃣ Reuse")
solusi, sim = terbaik["Diagnosis"], float(terbaik["Similarity"])
st.info(f"Diagnosis kasus termirip ({terbaik['PatientID']}, similarity {sim:.2%}) dipakai ulang → **Diagnosis = {solusi}**")

# ------------------------------------------------------------
# REVISE
# ------------------------------------------------------------
st.subheader("4️⃣ Revise")
opsi = sorted(cb["Diagnosis"].astype(str).unique())
if sim < THRESHOLD:
    st.warning(f"Similarity {sim:.4f} < threshold {THRESHOLD:.2f} → solusi perlu diperiksa pakar.")
    final = st.selectbox("Diagnosis akhir menurut pakar", opsi, index=opsi.index(str(solusi)))
else:
    st.success(f"Similarity {sim:.4f} ≥ threshold {THRESHOLD:.2f} → tidak perlu revisi.")
    final = str(solusi)

# ------------------------------------------------------------
# RETAIN
# ------------------------------------------------------------
st.subheader("5️⃣ Retain")
if st.button("💾 Simpan kasus ke case base"):
    baru = q.copy()
    st.session_state.n_retain += 1
    baru["PatientID"] = f"NEW{st.session_state.n_retain:04d}"
    baru["Diagnosis"] = final
    baru["Cluster"] = cluster_q
    st.session_state.cb = pd.concat([cb, baru], ignore_index=True)
    st.session_state.retained = True
    st.rerun()

if st.session_state.get("retained"):
    st.success(f"Kasus disimpan di Cluster {cluster_q}. Ukuran case base sekarang: {len(st.session_state.cb)}")

st.download_button("⬇️ Unduh case base terbaru (CSV)",
                   st.session_state.cb.drop(columns=["Cluster"], errors="ignore").to_csv(index=False),
                   "case_base_terbaru.csv", "text/csv")
