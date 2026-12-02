import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CBR + K-Medoids Pneumonia", page_icon="🫁", layout="wide")

st.markdown("""<style>
.hero{background:linear-gradient(120deg,#0f4c81,#1fa2a6);padding:26px 32px;border-radius:18px;margin-bottom:14px}
.hero h1{margin:0;font-size:2rem;color:#fff;padding:0}
.hero p{margin:6px 0 0;color:#e8f6f7}
.card{background:rgba(127,127,127,.09);border:1px solid rgba(127,127,127,.25);border-radius:14px;padding:16px 20px;margin:8px 0}
.badge{display:inline-block;padding:6px 18px;border-radius:999px;font-weight:700;color:#fff;font-size:1.1rem}
.yes{background:#d64545}.no{background:#2e9e6a}
.big{font-size:2.3rem;font-weight:800;line-height:1.1}
.lbl{opacity:.7;font-size:.85rem}
.step{display:inline-block;background:#1fa2a6;color:#fff;border-radius:8px;padding:1px 10px;font-weight:700;margin-right:8px}
</style>""", unsafe_allow_html=True)
st.markdown("""<div class="hero"><h1>🫁 CBR + K-Medoids — Diagnosis Pneumonia</h1>
<p>Case-Based Reasoning: Retrieve → Reuse → Revise → Retain &nbsp;|&nbsp; K-Medoids sebagai indexing case base</p></div>""",
            unsafe_allow_html=True)

ATRIBUT = {
    'Gender': (['Gender'], 'numerik', 1), 'Age_group': (['Age_group'], 'numerik', 1),
    'Cough': (['Cough_Dry', 'Cough_Wet', 'Cough_Bloody'], 'nominal', 1),
    'Fever': (['Fever'], 'numerik', 1), 'Shortness_of_breath': (['Shortness_of_breath'], 'numerik', 1),
    'Chest_pain': (['Chest_pain'], 'numerik', 1), 'Fatigue': (['Fatigue'], 'numerik', 1),
    'Confusion': (['Confusion'], 'numerik', 1), 'Oxygen_saturation': (['Oxygen_saturation'], 'numerik', 1),
    'Crackles': (['Crackles'], 'numerik', 1),
    'Sputum_color': (['Sputum_Clear', 'Sputum_Yellow', 'Sputum_Green', 'Sputum_Bloody'], 'nominal', 1),
    'Temperature': (['Temperature'], 'numerik', 1),
}
FEATS = [c for _, (cols, _, _) in ATRIBUT.items() for c in cols]
COUGH_COLS, SPUTUM_COLS = ATRIBUT['Cough'][0], ATRIBUT['Sputum_color'][0]
SKALA = ["Tidak ada", "Mild", "Moderate", "Severe"]
is_yes = lambda x: str(x).strip().lower() in ("yes", "1", "true")


def badge(d):
    return f'<span class="badge {"yes" if is_yes(d) else "no"}">{"Pneumonia (Yes)" if is_yes(d) else "Non-Pneumonia (No)"}</span>'


def sim_matrix(Q, B):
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
    out = {}
    for nama, (kol, tipe, w) in ATRIBUT.items():
        a, c = q[kol].values.astype(float)[0], b[kol].values.astype(float)[0]
        out[nama] = (1 - abs(a[0] - c[0])) if tipe == 'numerik' else float(np.all(a == c))
    return out


def kmedoids_pam(D, k, seed=42, max_iter=100):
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
                kand = medoids.copy()
                kand[i] = h
                c = D[:, kand].min(axis=1).sum()
                if c < cost_terbaik:
                    terbaik, cost_terbaik = kand, c
        if terbaik is None:
            break
        medoids, cost = terbaik, cost_terbaik
        riwayat.append(cost)
    return np.array(medoids), np.argmin(D[:, medoids], axis=1), cost, riwayat


@st.cache_data(show_spinner="Menghitung K-Medoids...")
def bangun_index(df, k, seed):
    D = 1 - sim_matrix(df[FEATS], df[FEATS])
    return kmedoids_pam(D, k, seed)


# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙️ Pengaturan (tab 710 kasus)")
file = st.sidebar.file_uploader("Ganti case base (opsional)", type="csv")
K = st.sidebar.number_input("Jumlah cluster (k)", 2, 10, 2)
THRESHOLD = st.sidebar.slider("Threshold similarity (revise)", 0.0, 1.0, 0.80, 0.01)
TOP_N = st.sidebar.number_input("Jumlah kasus termirip", 1, 10, 3)
SEED = st.sidebar.number_input("Seed medoid awal", 0, 9999, 42)
st.sidebar.caption("Mengubah k / seed / file akan mereset kasus hasil Retain.")


# ============================================================
# TAB 1 : 710 KASUS
# ============================================================
def tab_utama():
    try:
        raw = pd.read_csv(file) if file else pd.read_csv("pneumonia_normalized.csv")
    except FileNotFoundError:
        st.info("Upload **pneumonia_normalized.csv** di sidebar.")
        return
    raw = raw.reset_index(drop=True)
    medoid_idx, labels, total_cost, riwayat = bangun_index(raw, K, SEED)
    medoid_idx = list(medoid_idx)

    sig = (file.name if file else "lokal", K, SEED)
    if st.session_state.get("sig") != sig:
        cb = raw.copy()
        cb["Cluster"] = labels
        st.session_state.update(cb=cb, sig=sig, n_retain=0)
        st.session_state.pop("q", None)
    cb = st.session_state.cb

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah kasus (case base)", len(cb))
    m2.metric("Jumlah cluster", K)
    m3.metric("Total cost (J)", f"{total_cost:.4f}")
    m4.metric("Kasus ditambah (Retain)", st.session_state.n_retain)

    with st.expander("📦 Detail cluster & medoid"):
        info = pd.DataFrame({
            "Cluster": range(K),
            "Medoid": [raw.loc[m, "PatientID"] for m in medoid_idx],
            "Jumlah kasus": [int((cb["Cluster"] == c).sum()) for c in range(K)],
            "% Pneumonia": [round(cb.loc[cb["Cluster"] == c, "Diagnosis"].map(is_yes).mean() * 100, 1) for c in range(K)],
        })
        st.dataframe(info, hide_index=True, use_container_width=True)
        ct = pd.crosstab(cb["Cluster"], cb["Diagnosis"].astype(str))
        st.bar_chart(ct)
        st.caption("Riwayat cost tiap swap: " + " → ".join(f"{x:.4f}" for x in riwayat))

    with st.expander("📚 Lihat isi case base"):
        f1, f2 = st.columns(2)
        pc = f1.multiselect("Filter cluster", sorted(cb["Cluster"].unique()), default=sorted(cb["Cluster"].unique()))
        pd_ = f2.multiselect("Filter diagnosis", sorted(cb["Diagnosis"].astype(str).unique()),
                             default=sorted(cb["Diagnosis"].astype(str).unique()))
        v = cb[cb["Cluster"].isin(pc) & cb["Diagnosis"].astype(str).isin(pd_)]
        st.caption(f"{len(v)} kasus ditampilkan")
        st.dataframe(v, hide_index=True, use_container_width=True, height=300)

    st.markdown('### <span class="step">1</span>Input Kasus Baru', unsafe_allow_html=True)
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
        kirim = st.form_submit_button("🔍 Cari kasus termirip", type="primary", use_container_width=True)

    if kirim:
        q = {"Gender": int(gender == "M"),
             "Age_group": (0 if usia <= 9 else 1 if usia <= 18 else 2 if usia <= 59 else 3) / 3,
             "Fever": ["Tidak ada", "Low", "Moderate", "High"].index(fever) / 3,
             "Shortness_of_breath": SKALA.index(sob) / 3, "Chest_pain": SKALA.index(chest) / 3,
             "Fatigue": SKALA.index(fatigue) / 3, "Confusion": int(confusion == "Yes"),
             "Oxygen_saturation": float(np.clip((o2 - 85) / 15, 0, 1)), "Crackles": int(crackles == "Yes"),
             "Temperature": float(np.clip((suhu - 35) / 8, 0, 1))}
        for col in COUGH_COLS:
            q[col] = int(col == f"Cough_{cough}")
        for col in SPUTUM_COLS:
            q[col] = int(col == f"Sputum_{sputum}")
        st.session_state.q = pd.DataFrame([q])
        st.session_state.pop("retained", None)
    if "q" not in st.session_state:
        return
    q = st.session_state.q

    jarak = 1 - sim_matrix(q, raw.loc[medoid_idx, FEATS])[0]
    cl = int(np.argmin(jarak))
    kand = cb[cb["Cluster"] == cl].copy()
    kand["Similarity"] = sim_matrix(q, kand[FEATS])[0]
    kand = kand.sort_values("Similarity", ascending=False)
    top = kand.head(int(TOP_N))
    best = top.iloc[0]
    sim, solusi = float(best["Similarity"]), best["Diagnosis"]

    st.markdown('### <span class="step">2</span>Retrieve', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame({"Cluster": range(K), "Medoid": [raw.loc[m, "PatientID"] for m in medoid_idx],
                               "Similarity": (1 - jarak).round(4), "Distance": jarak.round(4)}),
                 hide_index=True, use_container_width=True)
    st.success(f"Kasus baru masuk **Cluster {cl}** (medoid terdekat). Pencarian hanya di {len(kand)} kasus cluster ini.")
    t = top[["PatientID", "Diagnosis", "Similarity"]].copy()
    t["Diagnosis"] = t["Diagnosis"].astype(str)
    st.dataframe(t, hide_index=True, use_container_width=True,
                 column_config={"Similarity": st.column_config.ProgressColumn("Similarity", min_value=0, max_value=1, format="%.4f")})
    with st.expander(f"Rincian similarity lokal dengan {best['PatientID']}"):
        sl = sim_lokal(q, top.iloc[[0]])
        st.dataframe(pd.DataFrame({"Atribut": sl.keys(), "Similarity lokal": np.round(list(sl.values()), 4)}),
                     hide_index=True, use_container_width=True)
        st.write(f"Σ sim = {sum(sl.values()):.4f} → Global similarity = Σ/12 = **{sim:.4f}**")

    st.markdown('### <span class="step">3</span>Reuse', unsafe_allow_html=True)
    st.markdown(f'<div class="card"><div class="lbl">Diagnosis usulan sistem (dari kasus {best["PatientID"]})</div>'
                f'<div style="margin:8px 0">{badge(solusi)}</div>'
                f'<div class="lbl">Similarity</div><div class="big">{sim:.2%}</div></div>', unsafe_allow_html=True)

    st.markdown('### <span class="step">4</span>Revise', unsafe_allow_html=True)
    opsi = sorted(cb["Diagnosis"].astype(str).unique())
    if sim < THRESHOLD:
        st.warning(f"Similarity {sim:.4f} < threshold {THRESHOLD:.2f} → perlu diperiksa pakar.")
        final = st.selectbox("Diagnosis akhir menurut pakar", opsi, index=opsi.index(str(solusi)))
    else:
        st.success(f"Similarity {sim:.4f} ≥ threshold {THRESHOLD:.2f} → tidak perlu revisi.")
        final = str(solusi)

    st.markdown('### <span class="step">5</span>Retain', unsafe_allow_html=True)
    if st.button("💾 Simpan kasus ke case base"):
        baru = q.copy()
        st.session_state.n_retain += 1
        baru["PatientID"], baru["Diagnosis"], baru["Cluster"] = f"NEW{st.session_state.n_retain:04d}", final, cl
        st.session_state.cb = pd.concat([cb, baru], ignore_index=True)
        st.session_state.retained = cl
        st.rerun()
    if st.session_state.get("retained") is not None:
        st.success(f"Tersimpan di Cluster {st.session_state.retained}. Case base sekarang {len(st.session_state.cb)} kasus.")
    st.download_button("⬇️ Unduh case base terbaru (CSV)",
                       st.session_state.cb.drop(columns=["Cluster"], errors="ignore").to_csv(index=False),
                       "case_base_terbaru.csv", "text/csv")


# ============================================================
# TAB 2 : PERHITUNGAN MANUAL (6 KASUS, sama dengan PPT)
# ============================================================
def tab_manual():
    T = lambda t: (t - 35) / 8
    cols = ["Kode", "Gender", "Age_group", "Cough", "Fever", "Shortness_of_breath", "Chest_pain", "Fatigue",
            "Confusion", "Oxygen_saturation", "Crackles", "Sputum_color", "Temperature", "Diagnosis"]
    data = [
        ("K1", 0, 1, "Bloody", 1/3, 2/3, 1, 0, 0, 8/15, 1, "Yellow", T(39.6), "Yes"),
        ("K2", 1, 1/3, "Bloody", 1/3, 2/3, 1/3, 1/3, 0, 9/15, 1, "Yellow", T(39.7), "Yes"),
        ("K3", 1, 1, "Wet", 1/3, 1/3, 1/3, 1/3, 0, 11/15, 1, "Clear", T(37.1), "Yes"),
        ("K4", 1, 2/3, "Tidak ada", 0, 0, 0, 1/3, 0, 4/15, 0, "Clear", T(36), "No"),
        ("K5", 0, 2/3, "Dry", 0, 1/3, 1/3, 1/3, 0, 9/15, 1, "Clear", T(38), "No"),
        ("K6", 0, 2/3, "Tidak ada", 1/3, 1/3, 0, 1/3, 0, 12/15, 1, "Clear", T(36), "No"),
    ]
    baru = ("K7", 0, 1, "Tidak ada", 1, 1/3, 1, 2/3, 0, 4/15, 1, "Yellow", T(36.2), "?")
    df = pd.DataFrame(data, columns=cols)
    kb = pd.DataFrame([baru], columns=cols)

    def onehot(d):
        o = d.copy()
        for c in ["Dry", "Wet", "Bloody"]:
            o[f"Cough_{c}"] = (o["Cough"] == c).astype(int)
        for c in ["Clear", "Yellow", "Green", "Bloody"]:
            o[f"Sputum_{c}"] = (o["Sputum_color"] == c).astype(int)
        return o

    A, Q = onehot(df), onehot(kb)
    names = list(df["Kode"])
    S = sim_matrix(A, A)
    D = 1 - S

    st.info("Contoh perhitungan manual dengan **6 kasus lama (K1–K6)** dan **1 kasus baru (K7)**, k = 2, "
            "medoid awal K1 dan K4. Semua angka dihitung langsung oleh kode dan sama dengan PPT.")

    st.markdown('### <span class="step">1</span>Data setelah normalisasi (Min-Max)', unsafe_allow_html=True)
    st.caption("x' = (x − min) / (max − min) · Oxygen: 85–100 · Temperature: 35–43 · Kategori dibandingkan sama/beda.")
    st.dataframe(pd.concat([df, kb]).set_index("Kode").round(4), use_container_width=True)

    st.markdown('### <span class="step">2</span>Matriks similarity global', unsafe_allow_html=True)
    st.caption("S(A,B) = Σ sim lokal / 12 (numerik: 1 − |x − y|, nominal: 1 jika sama, 0 jika beda)")
    st.dataframe(pd.DataFrame(S, index=names, columns=names).round(4), use_container_width=True)

    st.markdown('### <span class="step">3</span>Matriks distance', unsafe_allow_html=True)
    st.caption("d(A,B) = 1 − S(A,B)")
    st.dataframe(pd.DataFrame(D, index=names, columns=names).round(4), use_container_width=True)

    st.markdown('### <span class="step">4</span>K-Medoids (k = 2)', unsafe_allow_html=True)
    med, J = [0, 3], None
    it = 0
    while True:
        it += 1
        J = D[:, med].min(axis=1).sum()
        lab = np.argmin(D[:, med], axis=1)
        rows = []
        for i in range(2):
            for h in range(len(D)):
                if h in med:
                    continue
                c = med.copy(); c[i] = h
                Jb = D[:, c].min(axis=1).sum()
                rows.append((c, Jb))
        bc, bJ = min(rows, key=lambda r: r[1])
        diterima = bJ < J - 1e-12
        with st.expander(f"Iterasi {it}: medoid {names[med[0]]} & {names[med[1]]} — J = {J:.4f}", expanded=(it == 1)):
            mem = pd.DataFrame({"Kasus": names, f"Jarak ke {names[med[0]]}": D[:, med[0]].round(4),
                                f"Jarak ke {names[med[1]]}": D[:, med[1]].round(4),
                                "Cluster": [f"C{l+1}" for l in lab]})
            st.dataframe(mem, hide_index=True, use_container_width=True)
            st.write("**Cost** = " + " + ".join(f"{D[i, med[lab[i]]]:.4f}" for i in range(len(D))) + f" = **{J:.4f}**")
            cand = pd.DataFrame({"Medoid baru": [f"{names[c[0]]} & {names[c[1]]}" for c, _ in rows],
                                 "J baru": [round(j, 4) for _, j in rows],
                                 "ΔJ = J baru − J lama": [round(j - J, 4) for _, j in rows]})
            cand["Keputusan"] = np.where(cand["ΔJ = J baru − J lama"] < -1e-9, "ΔJ < 0 → layak", "Ditolak")
            st.dataframe(cand.sort_values("J baru"), hide_index=True, use_container_width=True)
            if diterima:
                st.success(f"Swap terbaik: {names[bc[0]]} & {names[bc[1]]} (J = {bJ:.4f}, ΔJ = {bJ - J:.4f}) → diterima.")
            else:
                st.error("Tidak ada swap dengan ΔJ < 0 → algoritma berhenti.")
        if not diterima:
            break
        med = bc

    lab = np.argmin(D[:, med], axis=1)
    c1, c2, c3 = st.columns(3)
    c1.metric("Medoid akhir", f"{names[med[0]]} & {names[med[1]]}")
    c2.metric("Total cost akhir", f"{J:.4f}")
    c3.metric("Iterasi", it)
    st.markdown("**Cluster akhir:** " + " | ".join(
        f"C{c+1} = {', '.join(n for n, l in zip(names, lab) if l == c)}" for c in range(2)))

    st.markdown('### <span class="step">5</span>CBR untuk kasus baru K7', unsafe_allow_html=True)
    sm = sim_matrix(Q, A)[0]
    dm = 1 - sm[med]
    cl = int(np.argmin(dm))
    st.write("**Retrieve (a)** — distance K7 ke medoid: " +
             ", ".join(f"d(K7,{names[m]}) = 1 − {sm[m]:.4f} = {1 - sm[m]:.4f}" for m in med) +
             f" → K7 masuk **C{cl+1}**.")
    idx = [i for i in range(len(names)) if lab[i] == cl]
    tab = pd.DataFrame({"Kasus": [names[i] for i in idx], "Similarity ke K7": [round(sm[i], 4) for i in idx],
                        "Diagnosis": [df.loc[i, "Diagnosis"] for i in idx]}).sort_values("Similarity ke K7", ascending=False)
    st.write(f"**Retrieve (b)** — similarity hanya terhadap anggota C{cl+1}:")
    st.dataframe(tab, hide_index=True, use_container_width=True,
                 column_config={"Similarity ke K7": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.4f")})
    b = tab.iloc[0]
    st.markdown(f'<div class="card"><b>Reuse</b> — kasus termirip {b["Kasus"]} (similarity {b["Similarity ke K7"]:.4f}) → '
                f'{badge(b["Diagnosis"])}</div>', unsafe_allow_html=True)
    if b["Similarity ke K7"] < 0.8:
        st.warning(f"**Revise** — {b['Similarity ke K7']:.4f} < threshold 0,8 → diperiksa pakar. "
                   "Diagnosis asli K7 = Yes, sehingga solusi dikonfirmasi.")
    else:
        st.success("**Revise** — similarity ≥ 0,8, tidak perlu revisi.")
    st.success(f"**Retain** — K7 + diagnosis disimpan ke case base sebagai anggota C{cl+1}.")


tab1, tab2 = st.tabs(["🔎 Diagnosis (710 Kasus)", "🧮 Perhitungan Manual (6 Kasus)"])
with tab1:
    tab_utama()
with tab2:
    tab_manual()
