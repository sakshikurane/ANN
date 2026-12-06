"""
ANN prediction web app (Flask) - ready for Render.

Files needed next to this one in your repo:
    app.py            (this file)
    requirements.txt
    ANN.pkl           (your pickle file, renamed from "ANN__2_")

Render settings:
    Build command : pip install -r requirements.txt
    Start command : gunicorn app:app
    Env variable  : PYTHON_VERSION = 3.12.3

How the model is loaded
-----------------------
Your pickle is a Keras Sequential model (10 inputs -> Dense 8 -> Dense 10 -> Dense 1).
Importing TensorFlow/Keras needs far more memory than Render's free plan gives, so this
app reads the pickle's raw bytes WITHOUT running any code from it, pulls out the saved
layer weights, and runs the forward pass in plain NumPy. Results are the same as Keras.
"""

import glob
import io
import json
import math
import os
import pickletools
import threading
import zipfile

import numpy as np
from flask import Flask, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------------------
# EDIT THIS SECTION to match the data your model was trained on
# --------------------------------------------------------------------------------------
# The pickle does not store feature names, so these are assumed to be the 10 columns of
# the common "Churn Modelling" dataset. Change names, order, ranges and encodings so they
# match your training data EXACTLY (the order below is the order the model receives).
APP_TITLE = "Customer Churn Predictor"
APP_TAGLINE = "Fill in the customer details and the neural network estimates the result."
OUTCOME_NAME = "churn"                       # used in "Estimated churn probability"
POSITIVE_LABEL = "Likely to leave"           # model output >= THRESHOLD
NEGATIVE_LABEL = "Likely to stay"            # model output <  THRESHOLD
POSITIVE_COLOR = "#e11d48"
NEGATIVE_COLOR = "#0d9488"
THRESHOLD = 0.5

FEATURES = [
    {"key": "CreditScore", "label": "Credit score", "type": "number",
     "min": 300, "max": 900, "step": 1, "default": 650, "hint": "300 to 900"},
    {"key": "Geography", "label": "Country", "type": "select",
     "options": [["France", 0], ["Germany", 1], ["Spain", 2]], "default": 0},
    {"key": "Gender", "label": "Gender", "type": "select",
     "options": [["Female", 0], ["Male", 1]], "default": 0},
    {"key": "Age", "label": "Age", "type": "number",
     "min": 18, "max": 100, "step": 1, "default": 40, "hint": "Years"},
    {"key": "Tenure", "label": "Tenure", "type": "number",
     "min": 0, "max": 10, "step": 1, "default": 5, "hint": "Years with the bank"},
    {"key": "Balance", "label": "Account balance", "type": "number",
     "min": 0, "max": 300000, "step": 0.01, "default": 60000, "hint": "Currency units"},
    {"key": "NumOfProducts", "label": "Number of products", "type": "number",
     "min": 1, "max": 4, "step": 1, "default": 2, "hint": "1 to 4"},
    {"key": "HasCrCard", "label": "Has credit card", "type": "select",
     "options": [["No", 0], ["Yes", 1]], "default": 1},
    {"key": "IsActiveMember", "label": "Active member", "type": "select",
     "options": [["No", 0], ["Yes", 1]], "default": 1},
    {"key": "EstimatedSalary", "label": "Estimated salary", "type": "number",
     "min": 0, "max": 300000, "step": 0.01, "default": 100000, "hint": "Per year"},
]
# --------------------------------------------------------------------------------------


# ------------------------------- model loading ----------------------------------------
def _find_model_file():
    env_path = os.environ.get("MODEL_PATH")
    if env_path:
        return env_path
    for pattern in ("ANN.pkl", "ANN*.pkl", "ANN*", "*.pkl", "*.pickle"):
        for hit in sorted(glob.glob(os.path.join(BASE_DIR, pattern))):
            if os.path.isfile(hit) and not hit.endswith((".py", ".txt")):
                return hit
    raise FileNotFoundError(
        "Model file not found. Put your pickle next to app.py and name it ANN.pkl "
        "(or set the MODEL_PATH environment variable)."
    )


def _extract_keras_archive(raw):
    """Find the embedded .keras zip inside the pickle without executing the pickle."""
    biggest = b""
    for _op, arg, _pos in pickletools.genops(raw):
        if isinstance(arg, (bytes, bytearray)) and len(arg) > len(biggest):
            biggest = bytes(arg)
    if not zipfile.is_zipfile(io.BytesIO(biggest)):
        raise ValueError("The pickle does not contain a Keras model archive.")
    return biggest


def _relu(x):
    return np.maximum(x, 0.0)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


ACTIVATIONS = {
    "relu": _relu,
    "sigmoid": _sigmoid,
    "tanh": np.tanh,
    "softmax": _softmax,
    "linear": lambda x: x,
    None: lambda x: x,
}


def _read_dense_layers(archive_bytes):
    import h5py  # light-weight; reads the weights stored inside the model

    zf = zipfile.ZipFile(io.BytesIO(archive_bytes))
    config = json.loads(zf.read("config.json"))
    dense_cfgs = [l["config"] for l in config["config"]["layers"] if l["class_name"] == "Dense"]

    layers = []
    with h5py.File(io.BytesIO(zf.read("model.weights.h5")), "r") as h5:
        for cfg in dense_cfgs:
            group = h5["layers"][cfg["name"]]["vars"]
            kernel = np.array(group["0"], dtype=np.float32)
            bias = np.array(group["1"], dtype=np.float32) if cfg.get("use_bias", True) else None
            layers.append((kernel, bias, cfg.get("activation")))
    return layers


class Model:
    def __init__(self):
        path = _find_model_file()
        with open(path, "rb") as fh:
            raw = fh.read()
        self.layers = _read_dense_layers(_extract_keras_archive(raw))
        self.n_inputs = self.layers[0][0].shape[0]
        self.arch = [self.n_inputs] + [k.shape[1] for k, _, _ in self.layers]

        self.scaler = None
        scaler_path = os.environ.get("SCALER_PATH", os.path.join(BASE_DIR, "scaler.pkl"))
        if os.path.isfile(scaler_path):  # optional: only if you trained on scaled data
            import joblib

            self.scaler = joblib.load(scaler_path)

    def predict(self, row):
        x = np.asarray([row], dtype=np.float32)
        if self.scaler is not None:
            x = np.asarray(self.scaler.transform(x), dtype=np.float32)
        for kernel, bias, activation in self.layers:
            x = x @ kernel
            if bias is not None:
                x = x + bias
            x = ACTIVATIONS[activation](x)
        return float(x.reshape(-1)[0])


_model = None
_model_error = None
_lock = threading.Lock()


def get_model():
    global _model, _model_error
    if _model is None and _model_error is None:
        with _lock:
            if _model is None and _model_error is None:
                try:
                    _model = Model()
                    if _model.n_inputs != len(FEATURES):
                        raise ValueError(
                            f"The model expects {_model.n_inputs} inputs but FEATURES in app.py "
                            f"lists {len(FEATURES)}. Edit FEATURES to match."
                        )
                except Exception as exc:  # shown on the page and in /health
                    _model_error = f"{type(exc).__name__}: {exc}"
    if _model_error:
        raise RuntimeError(_model_error)
    return _model


# ------------------------------------ web app -----------------------------------------
app = Flask(__name__)


def _page_config():
    try:
        arch = get_model().arch
    except Exception:
        arch = [len(FEATURES), 8, 10, 1]
    return {
        "title": APP_TITLE,
        "tagline": APP_TAGLINE,
        "outcome": OUTCOME_NAME,
        "positive": {"label": POSITIVE_LABEL, "color": POSITIVE_COLOR},
        "negative": {"label": NEGATIVE_LABEL, "color": NEGATIVE_COLOR},
        "threshold": THRESHOLD,
        "features": FEATURES,
        "arch": arch,
    }


@app.get("/")
def index():
    cfg = json.dumps(_page_config()).replace("</", "<\\/")
    html = PAGE.replace("__CONFIG__", cfg).replace("__TITLE__", APP_TITLE)
    return html


@app.get("/health")
def health():
    try:
        get_model()
        return jsonify(status="ok")
    except Exception as exc:
        return jsonify(status="error", detail=str(exc)), 500


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    values = payload.get("values", {})
    row = []
    for feat in FEATURES:
        raw = values.get(feat["key"])
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return jsonify(error=f"{feat['label']} must be a number."), 400
        if not math.isfinite(val):
            return jsonify(error=f"{feat['label']} must be a valid number."), 400
        if feat["type"] == "select":
            allowed = {float(opt[1]) for opt in feat["options"]}
            if val not in allowed:
                return jsonify(error=f"Choose a valid option for {feat['label']}."), 400
        else:
            lo, hi = feat.get("min"), feat.get("max")
            if lo is not None and val < lo or hi is not None and val > hi:
                return jsonify(error=f"{feat['label']} must be between {lo} and {hi}."), 400
        row.append(val)

    try:
        prob = get_model().predict(row)
    except Exception as exc:
        return jsonify(error=f"Model could not run: {exc}"), 500

    positive = prob >= THRESHOLD
    return jsonify(
        probability=prob,
        positive=positive,
        label=POSITIVE_LABEL if positive else NEGATIVE_LABEL,
    )


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600&family=Sora:wght@600;700;800&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#ffffff;
    --ink:#0f1b3d;
    --ink-2:#34425f;
    --muted:#5b6784;
    --line:#e3e7f6;
    --indigo:#4f46e5;
    --violet:#7c3aed;
    --teal:#0d9488;
    --sky:#0ea5e9;
    --amber:#f59e0b;
    --rose:#e11d48;
    --radius:20px;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  html{scroll-behavior:smooth}
  body{
    font-family:"DM Sans",system-ui,sans-serif;
    background:var(--bg);
    color:var(--ink);
    min-height:100vh;
    overflow-x:hidden;
    line-height:1.55;
  }
  h1,h2,h3{font-family:"Sora",system-ui,sans-serif;color:var(--ink);letter-spacing:-.02em}

  /* ---------- drifting colour blobs behind everything ---------- */
  .blobs{position:fixed;inset:0;z-index:0;pointer-events:none;overflow:hidden}
  .blob{position:absolute;border-radius:50%;filter:blur(70px);opacity:.55;will-change:transform}
  .b1{width:46vw;height:46vw;left:-12vw;top:-14vw;background:#c7d2fe;animation:drift1 22s ease-in-out infinite}
  .b2{width:38vw;height:38vw;right:-10vw;top:8vh;background:#99f6e4;animation:drift2 26s ease-in-out infinite}
  .b3{width:34vw;height:34vw;left:30vw;bottom:-16vw;background:#fde68a;animation:drift3 30s ease-in-out infinite}
  .b4{width:26vw;height:26vw;right:12vw;bottom:-8vw;background:#fecdd3;animation:drift1 28s ease-in-out infinite reverse}
  @keyframes drift1{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(6vw,5vh) scale(1.12)}}
  @keyframes drift2{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(-7vw,6vh) scale(.92)}}
  @keyframes drift3{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(-5vw,-6vh) scale(1.1)}}

  .shell{position:relative;z-index:1;max-width:1180px;margin:0 auto;padding:28px 24px 56px}

  /* ---------- header ---------- */
  header{display:flex;align-items:center;gap:12px;margin-bottom:40px;animation:rise .7s .05s both cubic-bezier(.2,.8,.2,1)}
  .mark{
    width:38px;height:38px;border-radius:12px;
    background:conic-gradient(from 0deg,var(--indigo),var(--sky),var(--teal),var(--amber),var(--rose),var(--violet),var(--indigo));
    animation:spin 9s linear infinite;position:relative;
  }
  .mark::after{content:"";position:absolute;inset:7px;border-radius:7px;background:#fff}
  @keyframes spin{to{transform:rotate(360deg)}}
  .brand{font-family:"Sora";font-weight:700;font-size:1.05rem;color:var(--ink)}
  .badge{
    margin-left:auto;font-size:.82rem;font-weight:600;color:var(--ink-2);
    background:#fff;border:1px solid var(--line);border-radius:999px;padding:6px 14px;
    display:flex;align-items:center;gap:8px;
  }
  .dot{width:8px;height:8px;border-radius:50%;background:var(--teal);animation:pulse 1.8s ease-out infinite}
  @keyframes pulse{0%{box-shadow:0 0 0 0 rgba(13,148,136,.55)}100%{box-shadow:0 0 0 10px rgba(13,148,136,0)}}

  /* ---------- layout ---------- */
  .grid{display:grid;grid-template-columns:1fr 1.05fr;gap:40px;align-items:start}
  @media(max-width:920px){.grid{grid-template-columns:1fr}}

  /* ---------- hero (left) ---------- */
  .hero h1{font-size:clamp(2.1rem,4.4vw,3.3rem);line-height:1.08;font-weight:800;animation:rise .8s .15s both cubic-bezier(.2,.8,.2,1)}
  .bar{
    height:6px;width:150px;border-radius:6px;margin:18px 0 20px;
    background:linear-gradient(90deg,var(--indigo),var(--sky),var(--teal),var(--amber),var(--rose),var(--indigo));
    background-size:200% 100%;
    animation:grow .9s .35s both cubic-bezier(.2,.8,.2,1),slide 5s linear infinite;
    transform-origin:left;
  }
  @keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
  @keyframes slide{to{background-position:-200% 0}}
  .hero p.lead{font-size:1.08rem;color:var(--ink-2);max-width:46ch;animation:rise .8s .3s both cubic-bezier(.2,.8,.2,1)}
  .netwrap{
    margin-top:30px;background:rgba(255,255,255,.75);backdrop-filter:blur(6px);
    border:1px solid var(--line);border-radius:var(--radius);padding:14px 14px 10px;
    box-shadow:0 18px 50px -22px rgba(79,70,229,.35);
    animation:rise .9s .45s both cubic-bezier(.2,.8,.2,1);
  }
  #net{width:100%;height:290px;display:block}
  .legend{display:flex;flex-wrap:wrap;gap:14px;font-size:.82rem;color:var(--ink-2);padding:4px 6px 6px;font-weight:500}
  .legend span{display:flex;align-items:center;gap:6px}
  .legend i{width:10px;height:10px;border-radius:50%;display:inline-block}

  /* ---------- form card (right) ---------- */
  .card{
    background:#fff;border:1px solid var(--line);border-radius:26px;padding:30px;
    box-shadow:0 30px 70px -30px rgba(15,27,61,.28),0 0 0 1px rgba(255,255,255,.6) inset;
    position:relative;overflow:hidden;
    animation:cardIn 1s .25s both cubic-bezier(.2,.8,.2,1);
  }
  .card::before{
    content:"";position:absolute;left:0;right:0;top:0;height:6px;
    background:linear-gradient(90deg,var(--indigo),var(--sky),var(--teal),var(--amber),var(--rose));
    background-size:200% 100%;animation:slide 6s linear infinite;
  }
  @keyframes cardIn{from{opacity:0;transform:translateY(40px) scale(.97)}to{opacity:1;transform:none}}
  @keyframes rise{from{opacity:0;transform:translateY(22px)}to{opacity:1;transform:none}}
  .card h2{font-size:1.35rem;margin-bottom:4px}
  .card .sub{color:var(--muted);font-size:.95rem;margin-bottom:22px}

  form{display:grid;grid-template-columns:1fr 1fr;gap:16px 18px}
  @media(max-width:560px){form{grid-template-columns:1fr}}
  .field{display:flex;flex-direction:column;gap:6px}
  .field label{font-size:.88rem;font-weight:600;color:var(--ink)}
  .field small{font-size:.76rem;color:var(--muted)}
  .field input,.field select{
    font:inherit;color:var(--ink);background:#f8f9ff;
    border:1.6px solid var(--line);border-radius:12px;padding:11px 13px;width:100%;
    transition:border-color .2s,box-shadow .25s,background .2s,transform .2s;
  }
  .field select{appearance:none;cursor:pointer;
    background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8' viewBox='0 0 12 8'%3E%3Cpath d='M1 1l5 5 5-5' fill='none' stroke='%234f46e5' stroke-width='2' stroke-linecap='round'/%3E%3C/svg%3E");
    background-repeat:no-repeat;background-position:right 14px center;padding-right:36px}
  .field input:hover,.field select:hover{border-color:#c4cbf0}
  .field input:focus,.field select:focus{
    outline:none;background:#fff;border-color:var(--indigo);
    box-shadow:0 0 0 4px rgba(79,70,229,.16);transform:translateY(-1px);
  }
  .field.bad input,.field.bad select{border-color:var(--rose);box-shadow:0 0 0 4px rgba(225,29,72,.12);animation:shake .35s}
  @keyframes shake{25%{transform:translateX(-4px)}75%{transform:translateX(4px)}}

  .actions{grid-column:1/-1;display:flex;gap:12px;margin-top:6px;flex-wrap:wrap}
  button{font:inherit;cursor:pointer;border:0}
  .go{
    flex:1 1 220px;color:#fff;font-weight:700;font-size:1.02rem;padding:14px 22px;border-radius:14px;
    background:linear-gradient(110deg,var(--indigo),var(--violet),var(--sky),var(--indigo));
    background-size:250% 100%;animation:slide 7s linear infinite;
    box-shadow:0 14px 30px -12px rgba(79,70,229,.7);
    transition:transform .2s,box-shadow .2s;position:relative;overflow:hidden;
    display:flex;align-items:center;justify-content:center;gap:10px;
  }
  .go:hover{transform:translateY(-2px);box-shadow:0 20px 36px -12px rgba(79,70,229,.75)}
  .go:active{transform:translateY(0) scale(.99)}
  .go:focus-visible,.ghost:focus-visible{outline:3px solid var(--amber);outline-offset:3px}
  .go[disabled]{opacity:.85;cursor:progress}
  .spin{width:18px;height:18px;border-radius:50%;border:3px solid rgba(255,255,255,.45);border-top-color:#fff;animation:spin .7s linear infinite;display:none}
  .go.loading .spin{display:inline-block}
  .ghost{
    padding:14px 20px;border-radius:14px;font-weight:600;color:var(--ink-2);
    background:#fff;border:1.6px solid var(--line);transition:background .2s,border-color .2s,transform .2s;
  }
  .ghost:hover{background:#f4f5ff;border-color:#c4cbf0;transform:translateY(-1px)}

  .error{
    grid-column:1/-1;background:#fff1f3;color:#9f1239;border:1px solid #fecdd3;
    border-radius:12px;padding:11px 14px;font-size:.92rem;font-weight:500;display:none;
  }
  .error.show{display:block;animation:rise .35s both}

  /* ---------- result ---------- */
  .result{
    grid-column:1/-1;display:none;align-items:center;gap:24px;margin-top:8px;
    padding:22px;border-radius:20px;border:1.6px solid var(--line);background:#fbfbff;
  }
  .result.show{display:flex;animation:pop .6s cubic-bezier(.2,1.2,.3,1) both}
  @keyframes pop{from{opacity:0;transform:scale(.92) translateY(12px)}to{opacity:1;transform:none}}
  @media(max-width:560px){.result.show{flex-direction:column;text-align:center}}
  .ringbox{position:relative;width:140px;height:140px;flex:none}
  .ringbox svg{width:140px;height:140px}
  .track{fill:none;stroke:#e8ebfa;stroke-width:12}
  .arc{fill:none;stroke-width:12;stroke-linecap:round;stroke-dasharray:339.292;stroke-dashoffset:339.292}
  .ringnum{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
    font-family:"Sora";font-weight:800;font-size:1.9rem;color:var(--ink)}
  .ringnum small{font-size:1rem;margin-left:2px;margin-top:6px;color:var(--ink-2)}
  .verdict h3{font-size:1.45rem;margin-bottom:4px}
  .verdict p{color:var(--ink-2);font-size:.96rem}
  .meter{height:8px;border-radius:8px;background:#e8ebfa;margin-top:14px;position:relative;overflow:hidden;min-width:200px}
  .meter b{position:absolute;left:0;top:0;bottom:0;width:0;border-radius:8px}
  .tick{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--ink)}

  footer{margin-top:34px;text-align:center;color:var(--muted);font-size:.84rem;animation:rise .8s .9s both}

  @media (prefers-reduced-motion:reduce){
    *,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}
  }
</style>
</head>
<body>
<div class="blobs" aria-hidden="true"><div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div><div class="blob b4"></div></div>

<div class="shell">
  <header>
    <div class="mark" aria-hidden="true"></div>
    <span class="brand">__TITLE__</span>
    <span class="badge"><span class="dot"></span><span id="archBadge">Neural network</span></span>
  </header>

  <main class="grid">
    <section class="hero">
      <h1 id="title"></h1>
      <div class="bar"></div>
      <p class="lead" id="tagline"></p>
      <div class="netwrap">
        <canvas id="net" aria-label="Animated diagram of the neural network"></canvas>
        <div class="legend" id="legend"></div>
      </div>
    </section>

    <section class="card">
      <h2>Enter the details</h2>
      <p class="sub">All fields are required. Defaults are filled in so you can try it straight away.</p>
      <form id="form" novalidate>
        <div class="error" id="error" role="alert"></div>
        <div class="actions">
          <button type="submit" class="go" id="go"><span class="spin"></span><span id="goText">Run prediction</span></button>
          <button type="button" class="ghost" id="reset">Reset values</button>
        </div>
        <div class="result" id="result" aria-live="polite">
          <div class="ringbox">
            <svg viewBox="0 0 140 140" aria-hidden="true">
              <circle class="track" cx="70" cy="70" r="54"></circle>
              <circle class="arc" id="arc" cx="70" cy="70" r="54" transform="rotate(-90 70 70)"></circle>
            </svg>
            <div class="ringnum"><span id="pct">0</span><small>%</small></div>
          </div>
          <div class="verdict">
            <h3 id="verdict"></h3>
            <p id="detail"></p>
            <div class="meter"><b id="meterFill"></b><i class="tick" id="tick"></i></div>
          </div>
        </div>
      </form>
    </section>
  </main>

  <footer>Predictions come from a trained neural network and are estimates, not guarantees.</footer>
</div>

<script>
const CFG = __CONFIG__;
const $ = (id) => document.getElementById(id);
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ---------- text ---------- */
document.title = CFG.title;
$("title").textContent = CFG.title;
$("tagline").textContent = CFG.tagline;
$("archBadge").textContent = CFG.arch.join(" \u2192 ") + " network";
$("tick").style.left = (CFG.threshold * 100) + "%";

/* ---------- build the form ---------- */
const form = $("form");
const actions = form.querySelector(".actions");
CFG.features.forEach((f, i) => {
  const wrap = document.createElement("div");
  wrap.className = "field";
  wrap.dataset.key = f.key;
  wrap.style.animation = "rise .6s " + (0.45 + i * 0.05) + "s both cubic-bezier(.2,.8,.2,1)";
  const label = document.createElement("label");
  label.htmlFor = "f_" + f.key;
  label.textContent = f.label;
  let input;
  if (f.type === "select") {
    input = document.createElement("select");
    f.options.forEach(([text, value]) => {
      const o = document.createElement("option");
      o.value = value; o.textContent = text;
      if (Number(value) === Number(f.default)) o.selected = true;
      input.appendChild(o);
    });
  } else {
    input = document.createElement("input");
    input.type = "number";
    input.inputMode = "decimal";
    if (f.min !== undefined) input.min = f.min;
    if (f.max !== undefined) input.max = f.max;
    input.step = f.step || "any";
    input.value = f.default;
  }
  input.id = "f_" + f.key;
  input.name = f.key;
  input.required = true;
  wrap.append(label, input);
  if (f.hint) {
    const s = document.createElement("small");
    s.textContent = f.hint;
    wrap.appendChild(s);
  }
  form.insertBefore(wrap, $("error"));
});

$("reset").addEventListener("click", () => {
  CFG.features.forEach((f) => { $("f_" + f.key).value = f.default; });
  document.querySelectorAll(".field.bad").forEach((el) => el.classList.remove("bad"));
  $("error").classList.remove("show");
});

/* ---------- animated network diagram ---------- */
const net = (function () {
  const cv = $("net"), ctx = cv.getContext("2d");
  const sizes = CFG.arch, L = sizes.length;
  const palette = ["#4f46e5", "#0d9488", "#7c3aed", "#0ea5e9", "#f59e0b"];
  const layerColor = (l) => (l === L - 1 ? "#f59e0b" : palette[l % palette.length]);
  const names = ["Inputs", ...sizes.slice(1, -1).map((_, i) => "Hidden layer " + (i + 1)), "Output"];
  $("legend").innerHTML = sizes.map((n, l) =>
    '<span><i style="background:' + layerColor(l) + '"></i>' + names[l] + " (" + n + ")</span>").join("");

  let W = 0, H = 0, nodes = [], pulses = [], lastSpawn = 0, outColor = null, outAt = 0;

  function layout() {
    const r = cv.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    cv.width = r.width * dpr; cv.height = r.height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    W = r.width; H = r.height;
    const padX = 34;
    nodes = sizes.map((n, l) => {
      const x = padX + l * (W - 2 * padX) / (L - 1);
      const gap = Math.min(28, (H - 36) / Math.max(n - 1, 1));
      return Array.from({ length: n }, (_, i) => ({ x, y: H / 2 + (i - (n - 1) / 2) * gap }));
    });
    if (reduceMotion) draw(performance.now());
  }

  function spawnIdle(now) {
    const l = Math.floor(Math.random() * (L - 1));
    pulses.push({ l, a: Math.floor(Math.random() * sizes[l]), b: Math.floor(Math.random() * sizes[l + 1]),
                  start: now, delay: 0, dur: 1100, strong: false });
  }

  function draw(now) {
    ctx.clearRect(0, 0, W, H);
    ctx.lineWidth = 1;
    for (let l = 0; l < L - 1; l++) {
      ctx.strokeStyle = "rgba(79,70,229,0.13)";
      for (const a of nodes[l]) for (const b of nodes[l + 1]) {
        ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      }
    }
    pulses = pulses.filter((p) => now - p.start - p.delay < p.dur);
    for (const p of pulses) {
      const t = (now - p.start - p.delay) / p.dur;
      if (t < 0) continue;
      const e = t < .5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
      const a = nodes[p.l][p.a], b = nodes[p.l + 1][p.b];
      const x = a.x + (b.x - a.x) * e, y = a.y + (b.y - a.y) * e;
      ctx.globalAlpha = Math.sin(Math.PI * t) * (p.strong ? 1 : .8);
      ctx.fillStyle = layerColor(p.l + 1);
      ctx.beginPath(); ctx.arc(x, y, p.strong ? 3.6 : 3, 0, 7); ctx.fill();
      ctx.globalAlpha = 1;
    }
    for (let l = 0; l < L; l++) {
      const isOut = l === L - 1;
      for (const n of nodes[l]) {
        const r = isOut ? 10 : 6;
        if (isOut && outColor && now > outAt) {
          const k = Math.min((now - outAt) / 1400, 1);
          ctx.globalAlpha = (1 - k) * .55;
          ctx.strokeStyle = outColor; ctx.lineWidth = 3;
          ctx.beginPath(); ctx.arc(n.x, n.y, r + 4 + k * 26, 0, 7); ctx.stroke();
          ctx.globalAlpha = 1;
        }
        ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, 7);
        ctx.fillStyle = isOut && outColor && now > outAt ? outColor : "#fff";
        ctx.fill();
        ctx.lineWidth = 2.4; ctx.strokeStyle = layerColor(l); ctx.stroke();
      }
    }
  }

  function loop(now) {
    if (now - lastSpawn > 260) { spawnIdle(now); lastSpawn = now; }
    draw(now);
    requestAnimationFrame(loop);
  }

  window.addEventListener("resize", layout);
  layout();
  if (!reduceMotion) requestAnimationFrame(loop);

  return {
    burst(color) {
      const now = performance.now();
      outColor = color;
      outAt = now + (L - 1) * 650;
      if (reduceMotion) { outAt = now; draw(now); return; }
      for (let l = 0; l < L - 1; l++)
        for (let a = 0; a < sizes[l]; a++) for (let b = 0; b < sizes[l + 1]; b++)
          pulses.push({ l, a, b, start: now, delay: l * 650 + Math.random() * 120, dur: 700, strong: true });
    },
  };
})();

/* ---------- prediction ---------- */
function showError(msg, keys) {
  document.querySelectorAll(".field.bad").forEach((el) => el.classList.remove("bad"));
  (keys || []).forEach((k) => document.querySelector('.field[data-key="' + k + '"]')?.classList.add("bad"));
  const el = $("error"); el.textContent = msg; el.classList.add("show");
}

function animateResult(prob, positive) {
  const color = positive ? CFG.positive.color : CFG.negative.color;
  const pct = prob * 100, circ = 339.292;
  const res = $("result"), arc = $("arc"), meter = $("meterFill");
  res.classList.remove("show"); void res.offsetWidth; res.classList.add("show");
  arc.style.stroke = color; meter.style.background = color;
  $("verdict").textContent = positive ? CFG.positive.label : CFG.negative.label;
  $("verdict").style.color = color;
  $("detail").textContent = "Estimated " + CFG.outcome + " probability: " + pct.toFixed(1) + "%";
  const dur = reduceMotion ? 0 : 1400, t0 = performance.now();
  (function step(now) {
    const k = dur ? Math.min((now - t0) / dur, 1) : 1;
    const e = 1 - Math.pow(1 - k, 3);
    $("pct").textContent = (pct * e).toFixed(1);
    arc.style.strokeDashoffset = circ - circ * (prob * e);
    meter.style.width = (pct * e) + "%";
    if (k < 1) requestAnimationFrame(step);
  })(t0);
  res.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "nearest" });
}

form.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("error").classList.remove("show");
  document.querySelectorAll(".field.bad").forEach((el) => el.classList.remove("bad"));

  const values = {}, bad = [];
  CFG.features.forEach((f) => {
    const el = $("f_" + f.key);
    const v = el.value.trim();
    values[f.key] = v;
    if (v === "" || isNaN(Number(v))) { bad.push(f.key); return; }
    if (f.type !== "select") {
      if (f.min !== undefined && Number(v) < f.min) bad.push(f.key);
      if (f.max !== undefined && Number(v) > f.max) bad.push(f.key);
    }
  });
  if (bad.length) {
    const names = bad.map((k) => CFG.features.find((f) => f.key === k).label);
    return showError("Check these fields: " + names.join(", ") + ".", bad);
  }

  const btn = $("go");
  btn.disabled = true; btn.classList.add("loading"); $("goText").textContent = "Running";
  try {
    const resp = await fetch("/predict", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ values }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Something went wrong.");
    const color = data.positive ? CFG.positive.color : CFG.negative.color;
    net.burst(color);
    animateResult(data.probability, data.positive);
  } catch (err) {
    showError(err.message || "Could not reach the server. Try again in a moment.");
  } finally {
    btn.disabled = false; btn.classList.remove("loading"); $("goText").textContent = "Run prediction";
  }
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)

