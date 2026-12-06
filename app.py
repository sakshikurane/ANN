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
# "mean"/"std" are the values used for scaling (see SCALE_INPUTS). They are typical values
# for that dataset - replace them with scaler.mean_ and scaler.scale_ from your notebook.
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
# Most notebooks standardise the inputs before training: x_scaled = (x - mean) / std.
# True  -> the app applies that using the "mean" and "std" listed for each feature below.
# False -> the raw numbers go straight into the model.
# (A scaler.pkl placed next to app.py overrides this.)
SCALE_INPUTS = True
CONFETTI_ON = "negative"                 # confetti for: "negative", "positive", "both" or "none"

FEATURES = [
    {"key": "CreditScore", "mean": 650.53, "std": 96.65, "label": "Credit score", "type": "number",
     "min": 300, "max": 900, "step": 1, "default": 650, "hint": "300 to 900"},
    {"key": "Geography", "mean": 0.7463, "std": 0.8271, "label": "Country", "type": "select",
     "options": [["France", 0], ["Germany", 1], ["Spain", 2]], "default": 0},
    {"key": "Gender", "mean": 0.5457, "std": 0.4979, "label": "Gender", "type": "select",
     "options": [["Female", 0], ["Male", 1]], "default": 0},
    {"key": "Age", "mean": 38.92, "std": 10.487, "label": "Age", "type": "number",
     "min": 18, "max": 100, "step": 1, "default": 40, "hint": "Years"},
    {"key": "Tenure", "mean": 5.0128, "std": 2.8921, "label": "Tenure", "type": "number",
     "min": 0, "max": 10, "step": 1, "default": 5, "hint": "Years with the bank"},
    {"key": "Balance", "mean": 76485.89, "std": 62394.0, "label": "Account balance", "type": "number",
     "min": 0, "max": 300000, "step": 0.01, "default": 60000, "hint": "Currency units"},
    {"key": "NumOfProducts", "mean": 1.5302, "std": 0.5817, "label": "Number of products", "type": "number",
     "min": 1, "max": 4, "step": 1, "default": 2, "hint": "1 to 4"},
    {"key": "HasCrCard", "mean": 0.7055, "std": 0.4558, "label": "Has credit card", "type": "select",
     "options": [["No", 0], ["Yes", 1]], "default": 1},
    {"key": "IsActiveMember", "mean": 0.5151, "std": 0.4998, "label": "Active member", "type": "select",
     "options": [["No", 0], ["Yes", 1]], "default": 1},
    {"key": "EstimatedSalary", "mean": 100090.24, "std": 57507.0, "label": "Estimated salary", "type": "number",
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

    def order_key(name):
        # "dense" -> 0, "dense_1" -> 1, "dense_8" -> 8 ... (position order used by Keras)
        tail = name.rsplit("_", 1)[-1]
        return int(tail) if tail.isdigit() else 0

    weights = []  # (kernel, bias) in layer order
    with h5py.File(io.BytesIO(zf.read("model.weights.h5")), "r") as h5:
        root = h5["layers"]
        # The group names in the file follow position, not the layer names in config.json,
        # so read every group that holds weights, in order.
        for name in sorted(root.keys(), key=order_key):
            group = root[name]
            if "vars" not in group:
                continue
            arrays = [np.array(group["vars"][k], dtype=np.float32)
                      for k in sorted(group["vars"].keys(), key=order_key)]
            kernels = [a for a in arrays if a.ndim == 2]
            biases = [a for a in arrays if a.ndim == 1]
            if kernels:
                weights.append((kernels[0], biases[0] if biases else None))

    if len(weights) != len(dense_cfgs):
        raise ValueError(
            f"Found {len(weights)} weight groups but {len(dense_cfgs)} Dense layers in the model."
        )
    layers = []
    for (kernel, bias), cfg in zip(weights, dense_cfgs):
        if kernel.shape[1] != cfg["units"]:
            raise ValueError("Weight shapes do not match the model layout.")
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
        elif SCALE_INPUTS and all("mean" in f and "std" in f for f in FEATURES):
            mean = np.array([f["mean"] for f in FEATURES], dtype=np.float32)
            std = np.array([f["std"] for f in FEATURES], dtype=np.float32)
            x = (x - mean) / std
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
        "confetti": CONFETTI_ON,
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
  @property --ang{syntax:"<angle>";inherits:false;initial-value:0deg}
  :root{
    --bg:#ffffff; --ink:#0f1b3d; --ink-2:#34425f; --muted:#5b6784; --line:#e3e7f6;
    --indigo:#4f46e5; --violet:#7c3aed; --teal:#0d9488; --sky:#0ea5e9; --amber:#f59e0b; --rose:#e11d48;
    --spring:cubic-bezier(.34,1.56,.64,1);
    --smooth:cubic-bezier(.2,.8,.2,1);
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:"DM Sans",system-ui,sans-serif;background:var(--bg);color:var(--ink);min-height:100vh;overflow-x:hidden;line-height:1.55}
  h1,h2,h3{font-family:"Sora",system-ui,sans-serif;color:var(--ink);letter-spacing:-.02em}

  /* ---------- rising bubbles ---------- */
  .bubbles{position:fixed;inset:0;z-index:0;pointer-events:none;overflow:hidden}
  .bubble{
    position:absolute;bottom:-90px;border-radius:50%;
    background:radial-gradient(circle at 30% 28%,rgba(255,255,255,.95),color-mix(in srgb,var(--c) 28%,transparent) 62%);
    border:1.5px solid color-mix(in srgb,var(--c) 45%,transparent);
    animation:rise-up var(--d) linear var(--delay) infinite;
  }
  @keyframes rise-up{
    0%{transform:translate(0,0) scale(.8);opacity:0}
    8%{opacity:.9}
    50%{transform:translate(var(--sway),-60vh) scale(1)}
    92%{opacity:.9}
    100%{transform:translate(calc(var(--sway) * -1),-125vh) scale(1.1);opacity:0}
  }

  .shell{position:relative;z-index:1;max-width:1180px;margin:0 auto;padding:28px 24px 56px}

  /* ---------- header ---------- */
  header{display:flex;align-items:center;gap:12px;margin-bottom:38px;animation:from-top .7s var(--smooth) backwards}
  @keyframes from-top{from{opacity:0;transform:translateY(-24px)}}
  .mark{
    width:40px;height:40px;
    background:linear-gradient(135deg,var(--indigo),var(--sky) 50%,var(--teal));
    animation:morph 6s ease-in-out infinite,floaty 3.4s ease-in-out infinite;
    box-shadow:0 10px 24px -10px rgba(79,70,229,.8);
  }
  @keyframes morph{
    0%,100%{border-radius:42% 58% 63% 37%/45% 45% 55% 55%}
    33%{border-radius:60% 40% 38% 62%/58% 38% 62% 42%}
    66%{border-radius:38% 62% 55% 45%/40% 60% 40% 60%}
  }
  @keyframes floaty{0%,100%{translate:0 0}50%{translate:0 -4px}}
  .brand{font-family:"Sora";font-weight:700;font-size:1.05rem}
  .badge{margin-left:auto;font-size:.82rem;font-weight:600;color:var(--ink-2);background:#fff;border:1px solid var(--line);
    border-radius:999px;padding:6px 14px;display:flex;align-items:center;gap:8px}
  .dot{width:9px;height:9px;border-radius:50%;background:var(--rose);animation:beat 1.6s ease-in-out infinite}
  @keyframes beat{0%,100%{scale:1}15%{scale:1.55}30%{scale:1}45%{scale:1.35}60%{scale:1}}

  /* ---------- layout ---------- */
  .grid{display:grid;grid-template-columns:1fr 1.05fr;gap:40px;align-items:start}
  @media(max-width:920px){.grid{grid-template-columns:1fr}}

  /* ---------- hero ---------- */
  .hero h1{font-size:clamp(2.1rem,4.4vw,3.3rem);line-height:1.1;font-weight:800}
  .word{display:inline-block;white-space:nowrap}
  .ch{
    display:inline-block;
    animation:drop .8s calc(.15s + var(--i) * 45ms) var(--spring) backwards;
    transition:transform .25s var(--spring),color .2s;
    cursor:default;
  }
  .ch:hover{transform:translateY(-.16em) scale(1.14);color:var(--indigo)}
  @keyframes drop{from{opacity:0;transform:translateY(-.9em) rotate(-12deg) scale(.5)}}

  .dots{display:flex;gap:9px;margin:20px 0 20px}
  .dots i{width:12px;height:12px;border-radius:50%;background:var(--c);animation:bob 1.3s ease-in-out calc(var(--k) * .12s) infinite}
  @keyframes bob{0%,60%,100%{translate:0 0}30%{translate:0 -12px}}
  .lead{font-size:1.08rem;color:var(--ink-2);max-width:46ch;animation:fade-in .9s .5s backwards}
  @keyframes fade-in{from{opacity:0}}

  .netwrap{
    margin-top:28px;background:rgba(255,255,255,.8);backdrop-filter:blur(6px);
    border:1px solid var(--line);border-radius:22px;padding:18px 14px 12px;
    box-shadow:0 18px 50px -22px rgba(79,70,229,.35);
    transform:perspective(900px) rotateX(var(--rx,0deg)) rotateY(var(--ry,0deg));
    transition:transform .2s ease-out;
    animation:zoom-in .9s .55s var(--spring) backwards;
  }
  @keyframes zoom-in{from{opacity:0;scale:.8}}

  /* ---------- orbit diagram ---------- */
  .orbit{--size:320px;--u:calc(var(--size) / 100);position:relative;width:var(--size);height:var(--size);margin:0 auto;max-width:100%}
  @media(max-width:560px){.orbit{--size:260px}}
  .ring{
    --r:40;position:absolute;left:50%;top:50%;
    width:calc(var(--u) * var(--r) * 2);height:calc(var(--u) * var(--r) * 2);
    margin:calc(var(--u) * var(--r) * -1) 0 0 calc(var(--u) * var(--r) * -1);
    border:1.5px dashed color-mix(in srgb,var(--c) 40%,transparent);border-radius:50%;
    animation:orbit-spin var(--dur) linear infinite;animation-direction:var(--dir);
  }
  @keyframes orbit-spin{to{transform:rotate(360deg)}}
  .pt{
    position:absolute;left:50%;top:50%;width:11px;height:11px;margin:-5.5px;border-radius:50%;
    background:var(--c);
    transform:rotate(var(--a)) translateX(calc(var(--u) * var(--r)));
    box-shadow:0 0 0 3px color-mix(in srgb,var(--c) 22%,transparent);
  }
  .pt.flash{animation:flash .65s ease-out}
  @keyframes flash{
    0%{scale:1}
    40%{scale:2.2;box-shadow:0 0 0 8px color-mix(in srgb,var(--c) 30%,transparent)}
    100%{scale:1}
  }
  .core{
    position:absolute;left:50%;top:50%;width:calc(var(--u) * 22);height:calc(var(--u) * 22);
    margin:calc(var(--u) * -11);border-radius:50%;
    background:linear-gradient(135deg,var(--indigo),var(--violet));
    color:#fff;font-family:"Sora";font-weight:800;font-size:1.25rem;
    display:flex;align-items:center;justify-content:center;
    box-shadow:0 12px 30px -8px rgba(79,70,229,.65);
    animation:breathe 2.6s ease-in-out infinite;
  }
  .core.hit{animation:breathe 2.6s ease-in-out infinite,hit .9s var(--spring)}
  @keyframes breathe{0%,100%{scale:1}50%{scale:1.08}}
  @keyframes hit{0%{scale:1}35%{scale:1.4}100%{scale:1}}
  .shock{
    position:absolute;left:50%;top:50%;width:calc(var(--u) * 22);height:calc(var(--u) * 22);
    margin:calc(var(--u) * -11);border-radius:50%;border:3px solid var(--c);pointer-events:none;
    animation:shock 1.4s ease-out forwards;
  }
  @keyframes shock{from{scale:1;opacity:.85}to{scale:4.4;opacity:0}}
  .legend{display:flex;flex-wrap:wrap;justify-content:center;gap:14px;font-size:.82rem;color:var(--ink-2);padding:10px 6px 4px;font-weight:500}
  .legend span{display:flex;align-items:center;gap:6px}
  .legend i{width:10px;height:10px;border-radius:50%;display:inline-block}

  /* ---------- form card with travelling colour border ---------- */
  .card{
    border:3px solid transparent;border-radius:26px;padding:28px;position:relative;
    background:linear-gradient(#fff,#fff) padding-box,
      conic-gradient(from var(--ang),#4f46e5,#0ea5e9,#0d9488,#f59e0b,#e11d48,#7c3aed,#4f46e5) border-box;
    box-shadow:0 30px 70px -30px rgba(15,27,61,.28);
    animation:flip-in 1s .2s var(--smooth) backwards,ang 7s linear infinite;
  }
  @keyframes ang{to{--ang:360deg}}
  @keyframes flip-in{from{opacity:0;transform:perspective(1000px) rotateY(-14deg) translateY(30px) scale(.94)}}
  .card h2{font-size:1.35rem;margin-bottom:4px}
  .card .sub{color:var(--muted);font-size:.95rem;margin-bottom:22px}

  form{display:grid;grid-template-columns:1fr 1fr;gap:16px 18px}
  @media(max-width:560px){form{grid-template-columns:1fr}}
  .field{display:flex;flex-direction:column;gap:6px}
  .field label{font-size:.88rem;font-weight:600}
  .field small{font-size:.76rem;color:var(--muted)}
  @keyframes pop{from{opacity:0;transform:scale(.7) translateY(14px)}}
  .ctl{position:relative}
  .ctl::after{
    content:"";position:absolute;left:10px;right:10px;bottom:0;height:3px;border-radius:3px;pointer-events:none;
    background:linear-gradient(90deg,var(--indigo),var(--sky),var(--teal),var(--amber),var(--rose));
    transform:scaleX(0);transition:transform .4s var(--smooth);
  }
  .ctl:focus-within::after{transform:scaleX(1)}
  .field input,.field select{
    font:inherit;color:var(--ink);background:#f8f9ff;border:1.6px solid var(--line);border-radius:12px;
    padding:11px 13px;width:100%;transition:border-color .2s,background .2s,box-shadow .25s;
  }
  .field select{appearance:none;cursor:pointer;
    background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8' viewBox='0 0 12 8'%3E%3Cpath d='M1 1l5 5 5-5' fill='none' stroke='%234f46e5' stroke-width='2' stroke-linecap='round'/%3E%3C/svg%3E");
    background-repeat:no-repeat;background-position:right 14px center;padding-right:36px}
  .field input:hover,.field select:hover{border-color:#c4cbf0}
  .field input:focus,.field select:focus{outline:none;background:#fff;border-color:var(--indigo);box-shadow:0 8px 20px -12px rgba(79,70,229,.6)}
  .field.bad input,.field.bad select{border-color:var(--rose);animation:shake .4s}
  @keyframes shake{20%{transform:translateX(-5px)}40%{transform:translateX(5px)}60%{transform:translateX(-3px)}80%{transform:translateX(3px)}}

  .actions{grid-column:1/-1;display:flex;gap:12px;margin-top:6px;flex-wrap:wrap}
  button{font:inherit;cursor:pointer;border:0}
  .go{
    flex:1 1 220px;color:#fff;font-weight:700;font-size:1.02rem;padding:14px 22px;border-radius:14px;
    background:linear-gradient(120deg,var(--indigo),var(--violet));
    box-shadow:0 14px 30px -12px rgba(79,70,229,.7);
    transition:transform .25s var(--spring),box-shadow .2s;
    position:relative;overflow:hidden;display:flex;align-items:center;justify-content:center;gap:10px;
  }
  .go::after{
    content:"";position:absolute;top:0;bottom:0;left:-60%;width:40%;
    background:linear-gradient(100deg,transparent,rgba(255,255,255,.45),transparent);
    transform:skewX(-20deg);animation:gloss 3.4s ease-in-out infinite;
  }
  @keyframes gloss{0%,55%{left:-60%}100%{left:130%}}
  .go:hover{transform:translateY(-3px) scale(1.02);box-shadow:0 20px 36px -12px rgba(79,70,229,.75)}
  .go:active{transform:scale(.97)}
  .go:focus-visible,.ghost:focus-visible{outline:3px solid var(--amber);outline-offset:3px}
  .go[disabled]{cursor:progress}
  .rip{position:absolute;width:10px;height:10px;margin:-5px;border-radius:50%;background:rgba(255,255,255,.6);pointer-events:none;animation:rip .65s ease-out forwards}
  @keyframes rip{to{scale:30;opacity:0}}
  .ld{display:none;gap:5px}
  .go.loading .ld{display:inline-flex}
  .ld i{width:8px;height:8px;border-radius:50%;background:#fff;animation:bob .9s ease-in-out infinite}
  .ld i:nth-child(2){animation-delay:.12s}.ld i:nth-child(3){animation-delay:.24s}
  .ghost{padding:14px 20px;border-radius:14px;font-weight:600;color:var(--ink-2);background:#fff;border:1.6px solid var(--line);
    transition:background .2s,border-color .2s,transform .25s var(--spring)}
  .ghost:hover{background:#f4f5ff;border-color:#c4cbf0;transform:translateY(-2px)}
  .ghost:active{transform:scale(.96)}

  .error{grid-column:1/-1;background:#fff1f3;color:#9f1239;border:1px solid #fecdd3;border-radius:12px;padding:11px 14px;font-size:.92rem;font-weight:500;display:none}
  .error.show{display:block;animation:pop .45s var(--spring)}

  /* ---------- result: liquid gauge ---------- */
  .result{grid-column:1/-1;display:none;align-items:center;gap:24px;margin-top:8px;padding:22px;border-radius:20px;border:1.6px solid var(--line);background:#fbfbff}
  .result.show{display:flex;animation:bounce-in .7s var(--spring)}
  @keyframes bounce-in{from{opacity:0;transform:translateY(40px) scale(.9)}}
  @media(max-width:560px){.result.show{flex-direction:column;text-align:center}}
  .gauge{position:relative;width:140px;height:140px;flex:none}
  .gauge svg{width:140px;height:140px;display:block}
  .wv{animation:wv 3.2s linear infinite}
  .wv2{animation-duration:5s;animation-direction:reverse}
  @keyframes wv{to{transform:translateX(-70px)}}
  .gnum{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-family:"Sora";font-weight:800;font-size:1.9rem;color:var(--ink)}
  .gnum small{font-size:1rem;margin:6px 0 0 2px;color:var(--ink-2)}
  .verdict h3{font-size:1.45rem;margin-bottom:4px;animation:slide-in .6s .25s var(--smooth) backwards}
  .verdict p{color:var(--ink-2);font-size:.96rem;animation:slide-in .6s .4s var(--smooth) backwards}
  @keyframes slide-in{from{opacity:0;transform:translateX(-24px)}}
  .meter{height:10px;border-radius:10px;background:#e8ebfa;margin-top:14px;position:relative;overflow:hidden;min-width:200px}
  .meter b{position:absolute;left:0;top:0;bottom:0;width:0;border-radius:10px;
    background-image:repeating-linear-gradient(45deg,rgba(255,255,255,.35) 0 8px,transparent 8px 16px);
    background-size:22.6px 22.6px;animation:stripes 1s linear infinite}
  @keyframes stripes{to{background-position:22.6px 0}}
  .tick{position:absolute;top:0;bottom:0;width:2px;background:var(--ink)}

  #confetti{position:fixed;inset:0;z-index:50;pointer-events:none}
  footer{margin-top:34px;text-align:center;color:var(--muted);font-size:.84rem;animation:fade-in .8s 1s backwards}

  @media (prefers-reduced-motion:reduce){
    *,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}
    .bubbles{display:none}
  }
</style>
</head>
<body>
<div class="bubbles" id="bubbles" aria-hidden="true"></div>
<canvas id="confetti" aria-hidden="true"></canvas>

<div class="shell">
  <header>
    <div class="mark" aria-hidden="true"></div>
    <span class="brand">__TITLE__</span>
    <span class="badge"><span class="dot"></span><span id="archBadge">Neural network</span></span>
  </header>

  <main class="grid">
    <section class="hero">
      <h1 id="title"></h1>
      <div class="dots" aria-hidden="true">
        <i style="--c:#4f46e5;--k:0"></i><i style="--c:#0ea5e9;--k:1"></i><i style="--c:#0d9488;--k:2"></i>
        <i style="--c:#f59e0b;--k:3"></i><i style="--c:#e11d48;--k:4"></i>
      </div>
      <p class="lead" id="tagline"></p>
      <div class="netwrap" id="panel">
        <div class="orbit" id="orbit" aria-label="Animated diagram of the neural network layers"></div>
        <div class="legend" id="legend"></div>
      </div>
    </section>

    <section class="card">
      <h2>Enter the details</h2>
      <p class="sub">All fields are required. Defaults are filled in so you can try it straight away.</p>
      <form id="form" novalidate>
        <div class="error" id="error" role="alert"></div>
        <div class="actions">
          <button type="submit" class="go" id="go"><span class="ld"><i></i><i></i><i></i></span><span id="goText">Run prediction</span></button>
          <button type="button" class="ghost" id="reset">Reset values</button>
        </div>
        <div class="result" id="result" aria-live="polite">
          <div class="gauge">
            <svg viewBox="0 0 140 140" aria-hidden="true">
              <defs><clipPath id="clip"><circle cx="70" cy="70" r="62"></circle></clipPath></defs>
              <circle cx="70" cy="70" r="64" fill="#f4f6ff" stroke="#e3e7f6" stroke-width="3"></circle>
              <g clip-path="url(#clip)">
                <g id="water" style="transform:translateY(140px)">
                  <path id="w1" class="wv"></path>
                  <path id="w2" class="wv wv2"></path>
                </g>
              </g>
            </svg>
            <div class="gnum"><span id="pct">0</span><small>%</small></div>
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
const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const PAL = ["#4f46e5", "#0ea5e9", "#0d9488", "#f59e0b", "#e11d48", "#7c3aed"];

/* ---------- text ---------- */
document.title = CFG.title;
$("tagline").textContent = CFG.tagline;
$("archBadge").textContent = CFG.arch.join(" \u2192 ") + " network";
$("tick").style.left = (CFG.threshold * 100) + "%";

/* title: each letter drops in */
(function () {
  const h = $("title");
  h.setAttribute("aria-label", CFG.title);
  let i = 0;
  const words = CFG.title.split(" ");
  words.forEach((w, wi) => {
    const word = document.createElement("span");
    word.className = "word"; word.setAttribute("aria-hidden", "true");
    [...w].forEach((c) => {
      const s = document.createElement("span");
      s.className = "ch"; s.textContent = c; s.style.setProperty("--i", i++);
      word.appendChild(s);
    });
    h.appendChild(word);
    if (wi < words.length - 1) h.appendChild(document.createTextNode(" "));
  });
})();

/* rising bubbles */
(function () {
  if (reduce) return;
  const box = $("bubbles");
  for (let i = 0; i < 18; i++) {
    const b = document.createElement("span");
    const size = 14 + Math.random() * 56;
    b.className = "bubble";
    b.style.cssText =
      "width:" + size + "px;height:" + size + "px;left:" + (Math.random() * 100) + "%;" +
      "--c:" + PAL[i % PAL.length] + ";--d:" + (16 + Math.random() * 18) + "s;" +
      "--delay:-" + (Math.random() * 30) + "s;--sway:" + (Math.random() * 80 - 40) + "px";
    box.appendChild(b);
  }
})();

/* ---------- form ---------- */
const form = $("form");
CFG.features.forEach((f, i) => {
  const wrap = document.createElement("div");
  wrap.className = "field"; wrap.dataset.key = f.key;
  wrap.style.animation = "pop .6s " + (0.5 + i * 0.06) + "s var(--spring) backwards";
  const label = document.createElement("label");
  label.htmlFor = "f_" + f.key; label.textContent = f.label;
  const ctl = document.createElement("div"); ctl.className = "ctl";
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
    input.type = "number"; input.inputMode = "decimal";
    if (f.min !== undefined) input.min = f.min;
    if (f.max !== undefined) input.max = f.max;
    input.step = f.step || "any"; input.value = f.default;
  }
  input.id = "f_" + f.key; input.name = f.key; input.required = true;
  ctl.appendChild(input);
  wrap.append(label, ctl);
  if (f.hint) { const s = document.createElement("small"); s.textContent = f.hint; wrap.appendChild(s); }
  form.insertBefore(wrap, $("error"));
});

$("reset").addEventListener("click", () => {
  CFG.features.forEach((f) => { $("f_" + f.key).value = f.default; });
  document.querySelectorAll(".field.bad").forEach((el) => el.classList.remove("bad"));
  $("error").classList.remove("show");
});

/* ---------- orbit diagram: one ring per layer, output in the middle ---------- */
const orbitUI = (function () {
  const orbit = $("orbit"), sizes = CFG.arch, L = sizes.length;
  const colors = ["#4f46e5", "#0d9488", "#7c3aed", "#0ea5e9", "#e11d48"];
  const layerColor = (l) => (l === L - 1 ? "#f59e0b" : colors[l % colors.length]);
  const names = ["Inputs", ...sizes.slice(1, -1).map((_, i) => "Hidden layer " + (i + 1)), "Output"];
  $("legend").innerHTML = sizes.map((n, l) =>
    '<span><i style="background:' + layerColor(l) + '"></i>' + names[l] + " (" + n + ")</span>").join("");

  const ringCount = L - 1, rMax = 45, rMin = 21;
  for (let l = 0; l < ringCount; l++) {
    const r = ringCount === 1 ? rMax : rMax - l * (rMax - rMin) / (ringCount - 1);
    const ring = document.createElement("div");
    ring.className = "ring";
    ring.style.cssText = "--r:" + r + ";--c:" + layerColor(l) + ";--dur:" + (40 - l * 7) + "s;--dir:" + (l % 2 ? "reverse" : "normal");
    for (let i = 0; i < sizes[l]; i++) {
      const pt = document.createElement("span");
      pt.className = "pt";
      pt.style.cssText = "--r:" + r + ";--c:" + layerColor(l) + ";--a:" + (360 / sizes[l] * i) + "deg";
      ring.appendChild(pt);
    }
    orbit.appendChild(ring);
  }
  const core = document.createElement("div");
  core.className = "core"; core.textContent = "AI";
  orbit.appendChild(core);

  function shock(color) {
    const s = document.createElement("div");
    s.className = "shock"; s.style.setProperty("--c", color);
    orbit.appendChild(s);
    s.addEventListener("animationend", () => s.remove());
  }

  return {
    fire(color) {
      core.style.background = "linear-gradient(135deg," + color + "," + color + "cc)";
      if (reduce) return;
      const rings = [...orbit.querySelectorAll(".ring")];
      rings.forEach((ring, i) => setTimeout(() => {
        ring.querySelectorAll(".pt").forEach((p, j) => setTimeout(() => {
          p.classList.remove("flash"); void p.offsetWidth; p.classList.add("flash");
        }, j * 35));
      }, i * 380));
      setTimeout(() => {
        core.classList.remove("hit"); void core.offsetWidth; core.classList.add("hit");
        shock(color); setTimeout(() => shock(color), 260);
      }, rings.length * 380);
    },
  };
})();

/* panel tilts toward the pointer */
(function () {
  if (reduce) return;
  const panel = $("panel");
  panel.addEventListener("pointermove", (e) => {
    const r = panel.getBoundingClientRect();
    panel.style.setProperty("--ry", ((e.clientX - r.left) / r.width - .5) * 10 + "deg");
    panel.style.setProperty("--rx", (-((e.clientY - r.top) / r.height - .5)) * 10 + "deg");
  });
  panel.addEventListener("pointerleave", () => {
    panel.style.setProperty("--rx", "0deg"); panel.style.setProperty("--ry", "0deg");
  });
})();

/* ---------- confetti ---------- */
function confetti() {
  if (reduce) return;
  const cv = $("confetti"), ctx = cv.getContext("2d");
  cv.width = window.innerWidth; cv.height = window.innerHeight;
  const box = $("result").getBoundingClientRect();
  const ox = box.left + box.width / 2, oy = Math.min(Math.max(box.top + 40, 80), cv.height - 80);
  const bits = Array.from({ length: 120 }, () => ({
    x: ox, y: oy, vx: (Math.random() - .5) * 15, vy: -Math.random() * 13 - 4,
    w: 6 + Math.random() * 6, h: 4 + Math.random() * 5, rot: Math.random() * 6, vr: (Math.random() - .5) * .4,
    c: PAL[Math.floor(Math.random() * PAL.length)],
  }));
  const t0 = performance.now();
  (function step(now) {
    ctx.clearRect(0, 0, cv.width, cv.height);
    const age = now - t0;
    bits.forEach((b) => {
      b.vy += .35; b.vx *= .99; b.x += b.vx; b.y += b.vy; b.rot += b.vr;
      ctx.save(); ctx.translate(b.x, b.y); ctx.rotate(b.rot);
      ctx.globalAlpha = Math.max(0, 1 - age / 2800);
      ctx.fillStyle = b.c; ctx.fillRect(-b.w / 2, -b.h / 2, b.w, b.h); ctx.restore();
    });
    if (age < 2800) requestAnimationFrame(step); else ctx.clearRect(0, 0, cv.width, cv.height);
  })(t0);
}

/* ---------- liquid gauge ---------- */
function wavePath(amp) {
  let d = "M0 0";
  for (let x = 0; x <= 280; x += 5) d += " L" + x + " " + (Math.sin(x / 70 * 2 * Math.PI) * amp).toFixed(2);
  return d + " L280 200 L0 200 Z";
}
$("w1").setAttribute("d", wavePath(5));
$("w2").setAttribute("d", wavePath(4));

function showResult(prob, positive) {
  const color = positive ? CFG.positive.color : CFG.negative.color;
  const pct = prob * 100;
  const res = $("result");
  res.classList.remove("show"); void res.offsetWidth; res.classList.add("show");
  $("w1").style.fill = color; $("w1").style.fillOpacity = ".55";
  $("w2").style.fill = color; $("w2").style.fillOpacity = ".35";
  $("meterFill").style.backgroundColor = color;
  $("verdict").textContent = positive ? CFG.positive.label : CFG.negative.label;
  $("verdict").style.color = color;
  $("detail").textContent = "Estimated " + CFG.outcome + " probability: " + pct.toFixed(1) + "%";

  const dur = reduce ? 0 : 1600, t0 = performance.now();
  (function step(now) {
    const k = dur ? Math.min((now - t0) / dur, 1) : 1;
    const e = 1 - Math.pow(1 - k, 3);
    $("pct").textContent = (pct * e).toFixed(1);
    $("water").style.transform = "translateY(" + (140 - 132 * prob * e) + "px)";
    $("meterFill").style.width = (pct * e) + "%";
    if (k < 1) requestAnimationFrame(step);
  })(t0);

  const when = CFG.confetti;
  if (when === "both" || (when === "positive" && positive) || (when === "negative" && !positive)) setTimeout(confetti, 450);
  res.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "nearest" });
}

/* ---------- submit ---------- */
function showError(msg, keys) {
  document.querySelectorAll(".field.bad").forEach((el) => el.classList.remove("bad"));
  (keys || []).forEach((k) => document.querySelector('.field[data-key="' + k + '"]')?.classList.add("bad"));
  const el = $("error"); el.textContent = msg; el.classList.remove("show"); void el.offsetWidth; el.classList.add("show");
}

$("go").addEventListener("click", (e) => {
  const b = e.currentTarget, r = b.getBoundingClientRect();
  const rip = document.createElement("span");
  rip.className = "rip";
  rip.style.left = (e.detail ? e.clientX - r.left : r.width / 2) + "px";
  rip.style.top = (e.detail ? e.clientY - r.top : r.height / 2) + "px";
  b.appendChild(rip);
  rip.addEventListener("animationend", () => rip.remove());
});

form.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("error").classList.remove("show");
  document.querySelectorAll(".field.bad").forEach((el) => el.classList.remove("bad"));

  const values = {}, bad = [];
  CFG.features.forEach((f) => {
    const v = $("f_" + f.key).value.trim();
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
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ values }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Something went wrong.");
    orbitUI.fire(data.positive ? CFG.positive.color : CFG.negative.color);
    showResult(data.probability, data.positive);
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
