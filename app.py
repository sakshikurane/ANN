"""
ANN Predictor - Streamlit app
-----------------------------
Serves the Keras Sequential model saved in your `ANN` file
(10 inputs -> Dense(8, relu) -> Dense(10, relu) -> Dense(1, sigmoid)).

Run locally :  streamlit run app.py
Deploy      :  see render.yaml (Render.com)
"""

import io
import os
import tempfile
import zipfile

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="ANN Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Colour themes  (pick one in the sidebar)
# --------------------------------------------------------------------------
THEMES = {
    "Ocean Blue": dict(
        bg="#F4F8FC", card="#FFFFFF", text="#0F2A43", muted="#5B7287",
        primary="#1E6FD9", secondary="#00B3C7", good="#12B886", bad="#E8590C",
        grad="linear-gradient(120deg,#0B3C8C 0%,#1E6FD9 55%,#00B3C7 100%)",
        side="#0B2A52", side_text="#E6F0FF",
    ),
    "Royal Purple": dict(
        bg="#F8F5FD", card="#FFFFFF", text="#2A1647", muted="#74638C",
        primary="#7C3AED", secondary="#EC4899", good="#16A34A", bad="#DC2626",
        grad="linear-gradient(120deg,#4C1D95 0%,#7C3AED 55%,#EC4899 100%)",
        side="#2E1065", side_text="#F3E8FF",
    ),
    "Emerald Forest": dict(
        bg="#F3FAF6", card="#FFFFFF", text="#0E3B2C", muted="#587A6B",
        primary="#0F9D6B", secondary="#84CC16", good="#0F9D6B", bad="#D9480F",
        grad="linear-gradient(120deg,#064E3B 0%,#0F9D6B 55%,#84CC16 100%)",
        side="#063B2C", side_text="#E2F8EE",
    ),
    "Sunset Orange": dict(
        bg="#FFF8F3", card="#FFFFFF", text="#4A1D0B", muted="#8C6A58",
        primary="#F26B21", secondary="#F5B301", good="#2F9E44", bad="#C92A2A",
        grad="linear-gradient(120deg,#B7380B 0%,#F26B21 55%,#F5B301 100%)",
        side="#5A210A", side_text="#FFEDE0",
    ),
    "Midnight Dark": dict(
        bg="#0E1117", card="#171C26", text="#E8EDF5", muted="#98A4B8",
        primary="#4DA3FF", secondary="#B388FF", good="#3DDC97", bad="#FF6B6B",
        grad="linear-gradient(120deg,#16213E 0%,#2A3F7A 55%,#6A4BC4 100%)",
        side="#0A0D13", side_text="#DDE5F2",
    ),
}

# --------------------------------------------------------------------------
# Feature setup
# --------------------------------------------------------------------------
# The saved model expects 10 numeric inputs. The preset below ASSUMES the common
# "Customer Churn" feature order. Choose "Generic" in the sidebar if your data differs.
CHURN_FEATURES = [
    # name, kind, a, b, default, step, help
    ("CreditScore", "int", 300, 900, 650, 1, "Customer credit score"),
    ("Geography", "cat", ["France", "Germany", "Spain"], "France", None, None,
     "Label-encoded alphabetically: France=0, Germany=1, Spain=2"),
    ("Gender", "cat", ["Female", "Male"], "Female", None, None,
     "Label-encoded: Female=0, Male=1"),
    ("Age", "int", 18, 92, 40, 1, "Age in years"),
    ("Tenure", "int", 0, 10, 5, 1, "Years with the company"),
    ("Balance", "float", 0.0, 250000.0, 75000.0, 500.0, "Account balance"),
    ("NumOfProducts", "int", 1, 4, 2, 1, "Number of products held"),
    ("HasCrCard", "bin", None, None, "Yes", None, "Has a credit card?"),
    ("IsActiveMember", "bin", None, None, "Yes", None, "Is an active member?"),
    ("EstimatedSalary", "float", 0.0, 200000.0, 100000.0, 500.0, "Estimated yearly salary"),
]
CHURN_NAMES = [f[0] for f in CHURN_FEATURES]

# Approximate mean / std of the public Churn_Modelling dataset, used only when you pick
# "Built-in" scaling. For exact results upload the scaler you trained with.
CHURN_STATS = {
    "CreditScore": (650.53, 96.65), "Geography": (0.746, 0.829),
    "Gender": (0.546, 0.498), "Age": (38.92, 10.49), "Tenure": (5.01, 2.89),
    "Balance": (76485.89, 62397.41), "NumOfProducts": (1.53, 0.58),
    "HasCrCard": (0.7055, 0.456), "IsActiveMember": (0.515, 0.50),
    "EstimatedSalary": (100090.24, 57510.49),
}

# --------------------------------------------------------------------------
# Model loading (nothing is unpickled: the .keras archive inside `ANN` is extracted)
# --------------------------------------------------------------------------
MODEL_CANDIDATES = ["ANN_model.keras", "model.keras", "ANN", "model.h5"]


def _extract_keras_archive(raw: bytes) -> bytes:
    """The `ANN` file is a pickle that wraps a .keras zip. Pull the zip out directly."""
    start = raw.find(b"PK\x03\x04")
    if start == -1:
        raise ValueError("No Keras archive found inside the file.")
    zf = zipfile.ZipFile(io.BytesIO(raw[start:]))
    if "config.json" not in zf.namelist():
        raise ValueError("Archive does not look like a Keras model.")
    return raw[start:]


@st.cache_resource(show_spinner="Loading model…")
def load_model_from_bytes(raw: bytes, filename: str):
    import keras  # lazy import so the UI still renders if TensorFlow is missing

    suffix = os.path.splitext(filename)[1].lower()
    with tempfile.TemporaryDirectory() as tmp:
        if suffix in (".h5", ".keras"):
            path = os.path.join(tmp, "model" + suffix)
            with open(path, "wb") as fh:
                fh.write(raw)
        else:  # extension-less "ANN" pickle wrapper
            path = os.path.join(tmp, "model.keras")
            with open(path, "wb") as fh:
                fh.write(_extract_keras_archive(raw))
        return keras.models.load_model(path, compile=False)


def find_local_model():
    here = os.path.dirname(os.path.abspath(__file__))
    for name in MODEL_CANDIDATES:
        p = os.path.join(here, name)
        if os.path.isfile(p):
            with open(p, "rb") as fh:
                return fh.read(), name
    return None, None


# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
def inject_css(t: dict):
    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', sans-serif; }}
.stApp {{ background: {t['bg']}; color: {t['text']}; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 1.4rem; max-width: 1250px; }}

/* Sidebar */
section[data-testid="stSidebar"] {{ background: {t['side']}; }}
section[data-testid="stSidebar"] * {{ color: {t['side_text']} !important; }}

/* Hero */
.hero {{ background: {t['grad']}; border-radius: 22px; padding: 2.1rem 2.4rem; color: #fff;
        box-shadow: 0 14px 34px rgba(0,0,0,.18); margin-bottom: 1.4rem; }}
.hero h1 {{ margin: 0; font-size: 2.2rem; font-weight: 800; letter-spacing: -.5px; color:#fff; }}
.hero p {{ margin: .45rem 0 0; opacity: .92; font-size: 1.02rem; color:#fff; }}
.pill {{ display:inline-block; background: rgba(255,255,255,.18); border:1px solid rgba(255,255,255,.35);
        padding: .22rem .75rem; border-radius: 999px; font-size: .78rem; margin: .8rem .4rem 0 0; color:#fff; }}

/* Cards */
.card {{ background: {t['card']}; border-radius: 18px; padding: 1.3rem 1.5rem;
        box-shadow: 0 6px 22px rgba(20,30,60,.08); border: 1px solid rgba(128,128,128,.14); }}
.card h3 {{ margin-top: 0; color: {t['text']}; }}
.kpi {{ text-align:center; }}
.kpi .v {{ font-size: 2rem; font-weight: 800; color: {t['primary']}; line-height: 1.1; }}
.kpi .l {{ font-size: .8rem; color: {t['muted']}; text-transform: uppercase; letter-spacing: .08em; }}

/* Verdict banner */
.verdict {{ border-radius: 16px; padding: 1rem 1.3rem; font-weight: 700; font-size: 1.15rem; color:#fff; }}
.verdict.good {{ background: linear-gradient(120deg,{t['good']},{t['secondary']}); }}
.verdict.bad  {{ background: linear-gradient(120deg,{t['bad']},{t['secondary']}); }}
.verdict small {{ display:block; font-weight:500; opacity:.92; font-size:.85rem; margin-top:.15rem; }}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 8px; }}
.stTabs [data-baseweb="tab"] {{ background: {t['card']}; border-radius: 12px 12px 0 0; padding: .6rem 1.2rem;
        color: {t['muted']}; font-weight: 600; border: 1px solid rgba(128,128,128,.14); }}
.stTabs [aria-selected="true"] {{ background: {t['primary']} !important; color: #fff !important; }}

/* Buttons */
.stButton > button, .stDownloadButton > button {{
    background: {t['grad']}; color: #fff; border: 0; border-radius: 12px;
    padding: .7rem 1.6rem; font-weight: 700; box-shadow: 0 6px 16px rgba(0,0,0,.18);
    transition: transform .15s ease; width: 100%; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ transform: translateY(-2px); color:#fff; }}
.stApp label, .stApp .stMarkdown p, .stApp li {{ color: {t['text']}; }}
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] li {{ color: {t['side_text']} !important; }}
</style>
""",
        unsafe_allow_html=True,
    )


def hero(model=None):
    chips = ["Neural Network", "Keras", "Binary Classifier"]
    if model is not None:
        chips.append(f"{model.count_params():,} parameters")
    pills = "".join(f'<span class="pill">{x}</span>' for x in chips)
    st.markdown(
        f"""<div class="hero"><h1>🧠 ANN Predictor</h1>
        <p>Enter values, get an instant probability from your trained artificial neural network.</p>
        {pills}</div>""",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def scale(X: np.ndarray, mode: str, names: list, scaler) -> np.ndarray:
    if mode.startswith("Uploaded") and scaler is not None:
        return np.asarray(scaler.transform(X), dtype="float32")
    if mode.startswith("Built-in"):
        mean = np.array([CHURN_STATS[n][0] for n in names])
        std = np.array([CHURN_STATS[n][1] for n in names])
        return ((X - mean) / std).astype("float32")
    return X


def gauge(prob: float, threshold: float, t: dict, pos_label: str):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "font": {"size": 46, "color": t["text"]}},
            title={"text": f"Probability of “{pos_label}”", "font": {"size": 15, "color": t["muted"]}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": t["muted"]},
                "bar": {"color": t["primary"], "thickness": 0.28},
                "bgcolor": "rgba(0,0,0,0)",
                "steps": [
                    {"range": [0, threshold * 100], "color": t["good"] + "55"},
                    {"range": [threshold * 100, 100], "color": t["bad"] + "55"},
                ],
                "threshold": {"line": {"color": t["text"], "width": 4}, "thickness": 0.85,
                              "value": threshold * 100},
            },
        )
    )
    fig.update_layout(height=290, margin=dict(l=20, r=20, t=60, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", font={"family": "Inter"})
    return fig


def architecture_figure(model, t: dict):
    dense = [l for l in model.layers if hasattr(l, "units")]
    sizes = [int(model.input_shape[-1])] + [int(l.units) for l in dense]
    labels = ["Input"] + [
        f"{l.name} · {getattr(l.activation, '__name__', 'linear')}" for l in dense
    ]
    fig = go.Figure()
    shown = [min(n, 12) for n in sizes]
    for i in range(len(sizes) - 1):
        a, b = shown[i], shown[i + 1]
        for p in range(a):
            for q in range(b):
                fig.add_trace(go.Scatter(
                    x=[i, i + 1], y=[p - (a - 1) / 2, q - (b - 1) / 2], mode="lines",
                    line=dict(color=t["muted"], width=0.6), opacity=0.25,
                    hoverinfo="skip", showlegend=False))
    xs, ys, cols = [], [], []
    for i, n in enumerate(shown):
        colour = t["secondary"] if i == 0 else (t["bad"] if i == len(shown) - 1 else t["primary"])
        for j in range(n):
            xs.append(i)
            ys.append(j - (n - 1) / 2)
            cols.append(colour)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers",
                             marker=dict(size=18, color=cols, line=dict(color=t["card"], width=2)),
                             hoverinfo="skip", showlegend=False))
    for i, (n, lab) in enumerate(zip(sizes, labels)):
        fig.add_annotation(x=i, y=-7.2, text=f"<b>{lab}</b><br>{n} units", showarrow=False,
                           font=dict(size=12, color=t["text"]))
    fig.update_layout(height=470, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(visible=False, range=[-0.5, len(sizes) - 0.5]),
                      yaxis=dict(visible=False, range=[-8.5, 7]))
    return fig


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    theme_name = st.selectbox("🎨 Colour theme", list(THEMES.keys()))
    theme = THEMES[theme_name]

    st.markdown("---")
    st.markdown("### 📦 Model")
    raw, fname = find_local_model()
    uploaded_model = st.file_uploader("Upload model (ANN / .keras / .h5)", type=None)
    if uploaded_model is not None:
        raw, fname = uploaded_model.getvalue(), uploaded_model.name
    elif fname:
        st.caption(f"Using `{fname}` from the app folder.")

    st.markdown("---")
    st.markdown("### 🧾 Inputs")
    preset = st.radio("Feature layout", ["Customer Churn (10 features)", "Generic (10 numbers)"])
    pos_label = st.text_input("Label for class 1", "Positive")
    neg_label = st.text_input("Label for class 0", "Negative")
    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.01)

    st.markdown("---")
    st.markdown("### 📏 Scaling")
    options = ["None (raw values)", "Uploaded scaler"]
    if preset.startswith("Customer"):
        options.insert(0, "Built-in (approx. churn stats)")
    scale_mode = st.radio("How was your training data scaled?", options)
    scaler = None
    if scale_mode.startswith("Uploaded"):
        sc_file = st.file_uploader("scaler.pkl / .joblib (StandardScaler etc.)", type=["pkl", "joblib"])
        if sc_file is not None:
            try:
                scaler = joblib.load(sc_file)  # only upload scaler files you created yourself
            except Exception as e:
                st.error(f"Could not read scaler: {e}")
        st.caption("Only upload scaler files you trust – they are Python pickles.")

inject_css(theme)

# --------------------------------------------------------------------------
# Load model
# --------------------------------------------------------------------------
model, load_error = None, None
if raw is None:
    load_error = ("No model found. Place `ANN_model.keras` (or the original `ANN` file) "
                  "next to `app.py`, or upload it from the sidebar.")
else:
    try:
        model = load_model_from_bytes(raw, fname)
    except Exception as e:
        load_error = f"Could not load the model: {e}"

hero(model)

if model is None:
    st.error(load_error)
    st.stop()

n_inputs = int(model.input_shape[-1])
use_churn = preset.startswith("Customer") and n_inputs == len(CHURN_FEATURES)
if preset.startswith("Customer") and not use_churn:
    st.warning(f"This model expects {n_inputs} inputs, so the generic layout is shown instead.")

# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
tab_predict, tab_batch, tab_model, tab_help = st.tabs(
    ["🎯 Predict", "📂 Batch (CSV)", "🏗️ Model insights", "ℹ️ Help"]
)
feature_names = CHURN_NAMES if use_churn else [f"Feature {i + 1}" for i in range(n_inputs)]
if not use_churn and scale_mode.startswith("Built-in"):
    scale_mode = "None (raw values)"

# ---------------- Predict ----------------
with tab_predict:
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        st.markdown('<div class="card"><h3>Enter values</h3>', unsafe_allow_html=True)
        values = []
        c1, c2 = st.columns(2)
        if use_churn:
            for idx, (name, kind, a, b, default, step, help_) in enumerate(CHURN_FEATURES):
                with (c1 if idx % 2 == 0 else c2):
                    if kind == "int":
                        v = st.number_input(name, int(a), int(b), int(default), int(step), help=help_)
                    elif kind == "float":
                        v = st.number_input(name, float(a), float(b), float(default), float(step), help=help_)
                    elif kind == "cat":
                        choice = st.selectbox(name, a, index=a.index(b), help=help_)
                        v = a.index(choice)
                    else:  # yes/no
                        v = 1 if st.selectbox(name, ["Yes", "No"], help=help_) == "Yes" else 0
                values.append(float(v))
        else:
            for i in range(n_inputs):
                with (c1 if i % 2 == 0 else c2):
                    values.append(float(st.number_input(f"Feature {i + 1}", value=0.0, format="%.4f")))
        run = st.button("🚀 Predict now")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        if run:
            X = scale(np.array([values], dtype="float32"), scale_mode, feature_names, scaler)
            prob = float(model.predict(X, verbose=0).ravel()[0])
            is_pos = prob >= threshold
            label = pos_label if is_pos else neg_label
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.plotly_chart(gauge(prob, threshold, theme, pos_label), use_container_width=True)
            st.markdown(
                f'<div class="verdict {"bad" if is_pos else "good"}">Prediction: {label}'
                f"<small>Model probability {prob:.1%} · threshold {threshold:.0%}</small></div>",
                unsafe_allow_html=True,
            )
            k1, k2, k3 = st.columns(3)
            k1.markdown(f'<div class="kpi" style="margin-top:1rem"><div class="v">{prob:.1%}</div>'
                        f'<div class="l">{pos_label}</div></div>', unsafe_allow_html=True)
            k2.markdown(f'<div class="kpi" style="margin-top:1rem"><div class="v">{1 - prob:.1%}</div>'
                        f'<div class="l">{neg_label}</div></div>', unsafe_allow_html=True)
            k3.markdown(f'<div class="kpi" style="margin-top:1rem"><div class="v">{abs(prob - threshold) * 100:.0f}</div>'
                        f'<div class="l">pts from threshold</div></div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="card" style="text-align:center;padding:3.2rem 1.5rem">'
                '<div style="font-size:3rem">🎯</div><h3>Your result appears here</h3>'
                f'<p style="color:{theme["muted"]}">Fill in the form and press <b>Predict now</b>.</p></div>',
                unsafe_allow_html=True,
            )

# ---------------- Batch ----------------
with tab_batch:
    st.markdown('<div class="card"><h3>Predict from a CSV file</h3>', unsafe_allow_html=True)
    st.caption("Columns, in this order: " + ", ".join(feature_names))
    st.caption("Values must already be numeric (encode categories the same way as in training).")
    up = st.file_uploader("Upload CSV", type=["csv"], key="batch")
    if up is not None:
        df = pd.read_csv(up)
        if set(feature_names).issubset(df.columns):
            feats = df[feature_names]
        else:
            feats = df.iloc[:, :n_inputs]
        if feats.shape[1] != n_inputs:
            st.error(f"Need {n_inputs} numeric columns, found {feats.shape[1]}.")
        else:
            try:
                Xb = scale(feats.to_numpy(dtype="float32"), scale_mode, feature_names, scaler)
                p = model.predict(Xb, verbose=0).ravel()
                out = df.copy()
                out["probability"] = p.round(4)
                out["prediction"] = np.where(p >= threshold, pos_label, neg_label)
                m1, m2, m3 = st.columns(3)
                m1.markdown(f'<div class="kpi"><div class="v">{len(out):,}</div><div class="l">rows</div></div>',
                            unsafe_allow_html=True)
                m2.markdown(f'<div class="kpi"><div class="v">{int((p >= threshold).sum()):,}</div>'
                            f'<div class="l">{pos_label}</div></div>', unsafe_allow_html=True)
                m3.markdown(f'<div class="kpi"><div class="v">{p.mean():.1%}</div>'
                            f'<div class="l">avg probability</div></div>', unsafe_allow_html=True)
                st.dataframe(out, use_container_width=True, height=320)
                hist = go.Figure(go.Histogram(x=p, nbinsx=25, marker_color=theme["primary"]))
                hist.update_layout(height=260, margin=dict(l=10, r=10, t=40, b=10),
                                   title="Probability distribution", paper_bgcolor="rgba(0,0,0,0)",
                                   plot_bgcolor="rgba(0,0,0,0)", font=dict(color=theme["text"]))
                st.plotly_chart(hist, use_container_width=True)
                st.download_button("⬇️ Download predictions", out.to_csv(index=False).encode(),
                                   "predictions.csv", "text/csv")
            except Exception as e:
                st.error(f"Could not score this file: {e}")
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- Model insights ----------------
with tab_model:
    a, b = st.columns([1.5, 1], gap="large")
    with a:
        st.markdown('<div class="card"><h3>Network architecture</h3>', unsafe_allow_html=True)
        st.plotly_chart(architecture_figure(model, theme), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with b:
        st.markdown('<div class="card"><h3>Layers</h3>', unsafe_allow_html=True)
        rows = [
            {
                "Layer": l.name,
                "Units": getattr(l, "units", "-"),
                "Activation": getattr(getattr(l, "activation", None), "__name__", "-"),
                "Params": l.count_params(),
            }
            for l in model.layers
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.markdown(f"**Total parameters:** {model.count_params():,}")
        st.markdown(f"**Input shape:** {model.input_shape} · **Output shape:** {model.output_shape}")
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------- Help ----------------
with tab_help:
    st.markdown(
        """<div class="card"><h3>How this app works</h3>
<ol>
<li>The model file is loaded safely (the Keras archive is extracted; nothing is unpickled).</li>
<li>Your inputs are scaled the same way as during training, then fed to the network.</li>
<li>The final sigmoid neuron outputs a probability between 0 and 1; the decision threshold turns it into a class.</li>
</ol>
<h3>Important</h3>
<ul>
<li>Use the <b>same feature order and encoding</b> as in training.</li>
<li>If you scaled your data (e.g. <code>StandardScaler</code>), upload that scaler or results will be off.
Save it in your notebook with <code>joblib.dump(sc, "scaler.pkl")</code>.</li>
<li>"Built-in" scaling is only an approximation based on the public churn dataset.</li>
</ul></div>""",
        unsafe_allow_html=True,
    )
