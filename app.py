import json, os, pandas as pd, joblib, streamlit as st
from train_model import train, MODEL_PATH, META_PATH, TEST_PATH
from features import synth_signal

st.set_page_config(page_title="AI-Driven Epilepsy Care System", page_icon="🧠", layout="wide")
st.markdown("""<style>
.stApp{background:linear-gradient(135deg,#0f0c29,#1b1f4b 55%,#0b3b52);color:#eef}
.hero{padding:26px;border-radius:20px;background:linear-gradient(90deg,#7b2ff7,#2f80ed,#00d2c6);text-align:center;margin-bottom:18px;box-shadow:0 8px 30px #0006}
.hero h1{margin:0;color:#fff;font-size:2rem;letter-spacing:.06em}.hero p{margin:6px 0 0;color:#e8f6ff}
.chipx{display:inline-block;padding:4px 12px;border-radius:99px;margin:3px;font-size:.78rem;background:#ffffff22;color:#fff}
.fc{background:#ffffff12;border:1px solid #ffffff22;border-left:5px solid #00d2c6;border-radius:14px;padding:10px 14px;margin-bottom:10px}
.fc span{font-size:.72rem;color:#9fb3d9;text-transform:uppercase}.fc b{display:block;font-size:1.25rem;color:#fff}
.sz,.ns{padding:22px;border-radius:18px;text-align:center;font-size:2rem;font-weight:800;color:#fff;margin:10px 0}
.sz{background:linear-gradient(90deg,#ff416c,#ff4b2b)}.ns{background:linear-gradient(90deg,#11998e,#38ef7d);color:#05221a}
.mc{border-radius:16px;padding:16px;text-align:center;color:#fff;font-weight:700}.mc b{display:block;font-size:1.8rem}
div.stButton>button{background:linear-gradient(90deg,#f7971e,#ffd200);color:#222;font-weight:800;border:0;border-radius:12px;padding:.6rem 2rem}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load():
    if not os.path.exists(MODEL_PATH): train()
    return joblib.load(MODEL_PATH), json.load(open(META_PATH)), pd.read_csv(TEST_PATH)
model, meta, test = load()
F = meta["features"]; demo = meta["demo"]

st.markdown(f"""<div class="hero"><h1>🧠 AI-DRIVEN EPILEPSY CARE SYSTEM</h1>
<p>EEG-based seizure detection using a Random Forest classifier</p>
<span class="chipx">✅ Software: running</span><span class="chipx">⏳ Hardware / IoHT: pending</span>
<span class="chipx">{'🧪 DEMO MODE (simulated EEG)' if demo else '📂 Real dataset'}</span></div>""", unsafe_allow_html=True)

st.sidebar.header("⚙️ Input")
mode = st.sidebar.radio("Choose input", ["Select sample from dataset", "Upload feature CSV"])
feats, actual, name, wave = None, None, None, None
if mode == "Select sample from dataset":
    flt = st.sidebar.selectbox("Filter samples", ["All", "Actual seizure", "Actual non-seizure"])
    d = test if flt == "All" else test[test.label == (1 if flt == "Actual seizure" else 0)]
    name = st.sidebar.selectbox("Select EEG sample", [f"Sample_{int(i)}" for i in d["id"]])
    row = test[test["id"] == int(name.split("_")[1])].iloc[0]
    feats, actual = row[F].astype(float), int(row.label)
    if demo: wave = synth_signal(actual, int(row["id"]))[::2]
else:
    up = st.sidebar.file_uploader("Feature CSV (needs the model's feature columns)", type="csv")
    if up:
        df = pd.read_csv(up); miss = [c for c in F if c not in df.columns]
        if miss: st.sidebar.error(f"Missing columns: {miss}")
        else:
            k = st.sidebar.number_input("Row number", 0, len(df) - 1, 0)
            feats = df.loc[k, F].astype(float); name = f"Upload_row_{k}"
            actual = int(df.loc[k, "label"]) if "label" in df.columns else None

t1, t2, t3 = st.tabs(["🎯 Prediction", "📊 Model performance", "ℹ️ About & limits"])
with t1:
    if feats is None:
        st.info("👈 Select a sample (or upload a CSV) in the sidebar.")
    else:
        st.subheader(f"Selected EEG Sample: {name}")
        cols = st.columns(4)
        for i, f in enumerate(F):
            cols[i % 4].markdown(f'<div class="fc"><span>{f.replace("_"," ")}</span><b>{feats[f]:.3f}</b></div>', unsafe_allow_html=True)
        if wave is not None:
            st.caption("Simulated EEG segment (demo mode)")
            st.line_chart(pd.DataFrame({"EEG (µV)": wave}), color="#00d2c6", height=200)
        if st.button("🔍 Predict"):
            X = pd.DataFrame([feats.values], columns=F)
            st.session_state.res = (name, int(model.predict(X)[0]), float(model.predict_proba(X)[0, 1]))
        res = st.session_state.get("res")
        if res and res[0] == name:
            _, p, pr = res
            st.markdown(f'<div class="{"sz" if p else "ns"}">{"⚠️ SEIZURE" if p else "✅ NON-SEIZURE"}</div>', unsafe_allow_html=True)
            st.progress(pr, text=f"Seizure probability: {pr*100:.1f}%")
            a = "N/A" if actual is None else ("SEIZURE" if actual else "NON-SEIZURE")
            r = "Actual label not available" if actual is None else ("Correct Prediction ✅" if actual == p else "Incorrect Prediction ❌")
            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted Class", "SEIZURE" if p else "NON-SEIZURE"); c2.metric("Actual Class", a); c3.metric("Result", r)
            show = "\n".join(f"{f.replace('_',' ').title():<26}: {feats[f]:.2f}" for f in F[:4])
            st.code(f"{'='*40}\n     AI-DRIVEN EPILEPSY CARE SYSTEM\n{'='*40}\n\nSelected EEG Sample: {name}\n\nEEG FEATURES\n{'-'*40}\n{show}\n\nAI PREDICTION\n{'-'*40}\nPredicted Class : {'SEIZURE' if p else 'NON-SEIZURE'}\nActual Class    : {a}\nResult          : {r}\n{'='*40}", language="text")
with t2:
    m = meta["metrics"]; c = st.columns(4)
    for col, (n, k, g) in zip(c, [("Accuracy", "accuracy", "#7b2ff7,#2f80ed"), ("Precision", "precision", "#11998e,#38ef7d"), ("Recall", "recall", "#ff416c,#ff4b2b"), ("F1-score", "f1", "#f7971e,#ffb347")]):
        col.markdown(f'<div class="mc" style="background:linear-gradient(135deg,{g})">{n}<b>{m[k]*100:.1f}%</b></div>', unsafe_allow_html=True)
    st.caption(f"Measured on {meta['n_test']} held-out samples ({meta['n_train']} used for training)." + (" ⚠️ Demo numbers come from simulated data." if demo else ""))
    cm = meta["confusion"]; c = st.columns(4)
    for col, (n, v, g) in zip(c, [("True non-seizure", cm[0][0], "#11998e"), ("False alarm", cm[0][1], "#f7971e"), ("Missed seizure", cm[1][0], "#ff416c"), ("True seizure", cm[1][1], "#2f80ed")]):
        col.markdown(f'<div class="mc" style="background:{g}">{n}<b>{v}</b></div>', unsafe_allow_html=True)
    st.subheader("Top features used by the model")
    st.bar_chart(pd.DataFrame(meta["importance"][:10], columns=["feature", "importance"]).set_index("feature"), color="#00d2c6")
with t3:
    st.markdown("""**Workflow:** EEG dataset → Feature extraction → Random Forest → Seizure / Non-seizure → Dashboard

**Current status:** software prototype. EEG hardware, ESP32, GSM/SMS and buzzer alerts are **not** implemented (future IoHT work).

**Important:** the model classifies existing EEG segments. It does **not** predict when a future seizure will occur, and it is not clinically validated or a medical device.""")
