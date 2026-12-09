"""Q-Shield dashboard.  Run:  streamlit run app/streamlit_app.py"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from qshield.kernels import QuantumKernel, concentration  # noqa: E402
from qshield.paths import FIGS, MODELS, RESULTS  # noqa: E402
from qshield.pipeline import RAW_COLS, QShield  # noqa: E402

st.set_page_config(page_title="Q-Shield", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_model():
    return QShield()


@st.cache_data
def load_demo():
    return pd.read_csv(MODELS / "demo_transactions.csv")


qs, demo = load_model(), load_demo()
st.title("Q-Shield · hybrid quantum-classical fraud detection")
st.caption("XGBoost screens every transaction; the uncertain band is re-scored by a quantum-kernel expert "
           f"({qs.p['qkernel']['k']} qubits, {qs.p['qkernel']['map'].upper()} feature map, "
           f"{len(qs.p['expert'].L)} quantum landmarks). CodeRed26 · PS-07")

tab_live, tab_stream, tab_lab, tab_res = st.tabs(["Live scoring", "Stream replay", "Circuit lab", "Results"])

# ------------------------------------------------------------------ live scoring
with tab_live:
    c1, c2 = st.columns([1, 2])
    with c1:
        pick = st.radio("Pick a transaction", ["Known fraud", "Uncertain band", "Random legit"], horizontal=False)
        if st.button("Draw another") or "row" not in st.session_state or st.session_state.get("pick") != pick:
            st.session_state.pick = pick
            sc = pd.DataFrame(qs.score(demo[RAW_COLS]))
            if pick == "Known fraud":
                pool = demo.index[demo.Class == 1]
            elif pick == "Uncertain band":
                pool = demo.index[sc.route.values == "quantum"]
            else:
                pool = demo.index[demo.Class == 0]
            st.session_state.row = int(np.random.choice(pool))
        row = demo.loc[st.session_state.row].copy()
        row["Amount"] = st.number_input("Amount (EUR)", value=float(row["Amount"]), min_value=0.0)
        st.write(f"Ground truth: **{'FRAUD' if row['Class'] == 1 else 'legit'}**")
    with c2:
        res = qs.score({k: row[k] for k in RAW_COLS})[0]
        color = {"block": "red", "review": "orange", "approve": "green"}[res["decision"]]
        st.markdown(f"### Decision: :{color}[{res['decision'].upper()}]")
        m = st.columns(4)
        m[0].metric("Final score", f"{res['score']:.4f}")
        m[1].metric("XGBoost", f"{res['xgb_score']:.4f}")
        m[2].metric("Quantum expert", "—" if res["quantum_score"] is None else f"{res['quantum_score']:.4f}")
        m[3].metric("Latency", f"{res['latency_ms']:.2f} ms")
        st.info(f"Route: **{res['route']}** · {res['reason']}")
        if res["route"] == "quantum":
            Z = qs.p["reducer"].transform(qs._features(pd.DataFrame([{k: row[k] for k in RAW_COLS}])))
            kr = qs.p["expert"].kernel_row(Z)[0]
            L_is_fraud = np.r_[np.ones(len(kr) // 2), np.zeros(len(kr) - len(kr) // 2)]
            st.write("Similarity to quantum landmarks (fidelity), fraud landmarks first:")
            st.bar_chart(pd.DataFrame({"fidelity": kr, "landmark": ["fraud" if f else "legit" for f in L_is_fraud]}),
                         y="fidelity", color="landmark")

# ------------------------------------------------------------------ stream replay
with tab_stream:
    n = st.slider("Transactions to replay", 200, len(demo), min(1000, len(demo)), step=100)
    speed = st.select_slider("Speed", ["fast", "instant"], value="instant")
    if st.button("Replay stream"):
        sub = demo.iloc[:n]
        res = pd.DataFrame(qs.score(sub[RAW_COLS]))
        res["Class"], res["Amount"] = sub.Class.values, sub.Amount.values
        ph = st.empty()
        chunks = range(50, n + 1, 50) if speed == "fast" else [n]
        for k in chunks:
            r = res.iloc[:k]
            caught = r[(r.decision != "approve") & (r.Class == 1)]
            missed = r[(r.decision == "approve") & (r.Class == 1)]
            with ph.container():
                cols = st.columns(5)
                cols[0].metric("Transactions", k)
                cols[1].metric("Routed to quantum", f"{(r.route == 'quantum').mean():.1%}")
                cols[2].metric("Fraud caught", f"{len(caught)} / {int(r.Class.sum())}")
                cols[3].metric("Money protected", f"€{caught.Amount.sum():,.0f}")
                cols[4].metric("False alarms", int(((r.decision != 'approve') & (r.Class == 0)).sum()))
                st.dataframe(r.tail(12)[["decision", "route", "score", "xgb_score", "quantum_score", "Amount", "Class"]])
            if speed == "fast":
                time.sleep(0.15)
        st.caption("Demo set = all test-period fraud + uncertain-band and random legit transactions, so fraud is "
                   "over-represented compared with real traffic (0.17%).")

# ------------------------------------------------------------------ circuit lab
with tab_lab:
    c1, c2 = st.columns([1, 2])
    with c1:
        mp = st.selectbox("Feature map", ["iqp", "zz", "angle"])
        k = st.slider("Qubits (k)", 2, 8, qs.p["qkernel"]["k"])
        reps = st.slider("Repetitions", 1, 3, 1)
        beta = st.select_slider("Bandwidth beta", [0.05, 0.1, 0.25, 0.5, 1.0], value=0.25)
    with c2:
        img = FIGS / "gallery" / f"{mp}_k{k}_r{reps}.png"
        if img.exists():
            st.image(str(img))
        else:
            st.warning("Run scripts/make_circuit_gallery.py to render circuits.")
        gal = RESULTS / "gallery_resources.csv"
        if gal.exists():
            g = pd.read_csv(gal)
            st.table(g[(g["map"] == mp) & (g.qubits == k) & (g.reps == reps)])
    from qshield.reduce import Reducer
    rng = np.random.default_rng(0)
    sub = pd.concat([demo[demo.Class == 1].sample(30, random_state=0), demo[demo.Class == 0].sample(30, random_state=0)])
    X = qs._features(sub[RAW_COLS])
    red = Reducer("select", k).fit(X, sub.Class.values)
    K = QuantumKernel.build(mp, k, reps, beta)(red.transform(X))
    v, m = concentration(K)
    st.write(f"Kernel on 30 fraud + 30 legit demo transactions · off-diagonal mean {m:.3f}, variance {v:.4f} "
             "(variance near 0 = concentrated kernel, lower beta to fix)")
    import plotly.express as px
    st.plotly_chart(px.imshow(K, color_continuous_scale="magma", zmin=0, zmax=1), width="content")

# ------------------------------------------------------------------ results
with tab_res:
    for name, title in (("summary_table", "Headline comparison (test set)"), ("router_time", "Router vs controls"),
                        ("qsvm_final_time", "Matched comparison: QSVM vs RBF-SVM vs LR (same k, same n)")):
        p = RESULTS / f"{name}.csv"
        if p.exists():
            st.subheader(title)
            st.dataframe(pd.read_csv(p), width="stretch")
    for f in sorted(FIGS.glob("*.png")):
        with st.expander(f.stem.replace("_", " ")):
            st.image(str(f))
