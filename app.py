"""
ANN Predictor - Flask web app (deploy-ready for Render)

Loads the pickled Keras Sequential model (ANN.pkl) WITHOUT importing TensorFlow/Keras:
  1. A restricted unpickler pulls out the embedded .keras archive (no arbitrary code runs).
  2. The architecture (config.json) and weights (model.weights.h5) are read from it.
  3. Inference is a plain NumPy forward pass  ->  tiny memory footprint, fast cold starts,
     comfortably fits Render's free tier.

>>> EDIT THE `FEATURES` LIST BELOW so it matches the 10 inputs your model was trained on,
    in the SAME ORDER as the training columns.
"""

import io
import json
import os
import pickle
import zipfile

import h5py
import numpy as np
from flask import Flask, jsonify, render_template_string, request

# --------------------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------------------
APP_TITLE = "ANN Predictor"
APP_SUBTITLE = "Neural-network risk scoring in real time"
POSITIVE_LABEL = "High Risk"        # shown when probability >= THRESHOLD
NEGATIVE_LABEL = "Low Risk"         # shown when probability <  THRESHOLD
THRESHOLD = float(os.environ.get("THRESHOLD", 0.5))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCALER_PATH = os.environ.get("SCALER_PATH", os.path.join(BASE_DIR, "scaler.json"))  # optional


def _find_model():
    """Use MODEL_PATH if set; else ANN.pkl; else any .pkl / ANN* file next to app.py."""
    env = os.environ.get("MODEL_PATH")
    if env:
        return env
    for name in ("ANN.pkl", "ANN__1_.pkl", "ANN__1_"):
        p = os.path.join(BASE_DIR, name)
        if os.path.isfile(p):
            return p
    for fn in sorted(os.listdir(BASE_DIR)):
        if fn.lower().endswith((".pkl", ".pickle")) or fn.upper().startswith("ANN"):
            p = os.path.join(BASE_DIR, fn)
            if os.path.isfile(p) and not fn.endswith(".py"):
                return p
    raise FileNotFoundError(
        f"Model file not found in {BASE_DIR}. Upload your pickle (e.g. ANN.pkl) next to app.py. "
        f"Files here: {os.listdir(BASE_DIR)}")


MODEL_PATH = _find_model()

# Order MUST match the training columns. Currently set for a 10-feature
# customer-churn style dataset (label-encoded categoricals). Change as needed.
FEATURES = [
    {"name": "CreditScore", "label": "Credit Score", "type": "number",
     "min": 300, "max": 900, "step": 1, "default": 650},
    {"name": "Geography", "label": "Geography", "type": "select", "default": 0,
     "options": [("France", 0), ("Germany", 1), ("Spain", 2)]},
    {"name": "Gender", "label": "Gender", "type": "select", "default": 1,
     "options": [("Female", 0), ("Male", 1)]},
    {"name": "Age", "label": "Age", "type": "number",
     "min": 18, "max": 100, "step": 1, "default": 40},
    {"name": "Tenure", "label": "Tenure (years)", "type": "number",
     "min": 0, "max": 10, "step": 1, "default": 5},
    {"name": "Balance", "label": "Account Balance", "type": "number",
     "min": 0, "max": 300000, "step": 0.01, "default": 75000},
    {"name": "NumOfProducts", "label": "Number of Products", "type": "number",
     "min": 1, "max": 4, "step": 1, "default": 1},
    {"name": "HasCrCard", "label": "Has Credit Card", "type": "select", "default": 1,
     "options": [("No", 0), ("Yes", 1)]},
    {"name": "IsActiveMember", "label": "Active Member", "type": "select", "default": 1,
     "options": [("No", 0), ("Yes", 1)]},
    {"name": "EstimatedSalary", "label": "Estimated Salary", "type": "number",
     "min": 0, "max": 250000, "step": 0.01, "default": 100000},
]

# --------------------------------------------------------------------------------------
# MODEL LOADING (safe, NumPy-only)
# --------------------------------------------------------------------------------------
class _SafeUnpickler(pickle.Unpickler):
    """Only allows the handful of objects a Keras pickle needs; never imports keras."""

    class _Stub:
        def __init__(self, *args, **kwargs):
            pass

    def find_class(self, module, name):
        if (module, name) == ("_io", "BytesIO"):
            return io.BytesIO
        if (module, name) == ("builtins", "getattr"):
            # keras pickles do getattr(Sequential, "_unpickle_model")(BytesIO) -> keep the BytesIO
            return lambda obj, attr: (lambda *args: args[0] if args else None)
        return self._Stub


def _activation(name):
    name = (name or "linear").lower()
    if name == "relu":
        return lambda z: np.maximum(z, 0.0)
    if name == "sigmoid":
        return lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
    if name == "tanh":
        return np.tanh
    if name == "softmax":
        def softmax(z):
            e = np.exp(z - z.max(axis=-1, keepdims=True))
            return e / e.sum(axis=-1, keepdims=True)
        return softmax
    if name == "linear":
        return lambda z: z
    raise ValueError(f"Unsupported activation: {name}")


class NumpyANN:
    def __init__(self, layers):
        self.layers = layers  # list of (kernel, bias, activation_fn)
        self.n_inputs = layers[0][0].shape[0]

    def predict(self, x):
        a = np.asarray(x, dtype=np.float32).reshape(1, -1)
        for kernel, bias, act in self.layers:
            a = act(a @ kernel + bias)
        return a

    @classmethod
    def from_pickle(cls, path):
        with open(path, "rb") as fh:
            payload = _SafeUnpickler(fh).load()
        buf = payload[0] if isinstance(payload, tuple) else payload
        buf.seek(0)
        with zipfile.ZipFile(buf) as zf:
            config = json.loads(zf.read("config.json"))
            weights = io.BytesIO(zf.read("model.weights.h5"))

        dense_cfgs = [l["config"] for l in config["config"]["layers"]
                      if l["class_name"] == "Dense"]
        unsupported = [l["class_name"] for l in config["config"]["layers"]
                       if l["class_name"] not in ("InputLayer", "Dense")]
        if unsupported:
            raise ValueError(f"Only Dense layers are supported, found: {unsupported}")

        layers = []
        with h5py.File(weights, "r") as h5:
            for cfg in dense_cfgs:
                vars_ = h5["layers"][cfg["name"]]["vars"]
                kernel = np.array(vars_["0"], dtype=np.float32)
                bias = np.array(vars_["1"], dtype=np.float32)
                layers.append((kernel, bias, _activation(cfg.get("activation"))))
        return cls(layers)


def _load_scaler(n_inputs):
    if not os.path.exists(SCALER_PATH):
        return None
    with open(SCALER_PATH) as fh:
        s = json.load(fh)
    mean = np.array(s["mean"], dtype=np.float32)
    scale = np.array(s["scale"], dtype=np.float32)
    if len(mean) != n_inputs or len(scale) != n_inputs:
        raise ValueError("scaler.json length does not match the model's input size")
    return mean, scale


MODEL = NumpyANN.from_pickle(MODEL_PATH)
SCALER = _load_scaler(MODEL.n_inputs)

if len(FEATURES) != MODEL.n_inputs:
    raise RuntimeError(
        f"FEATURES has {len(FEATURES)} entries but the model expects {MODEL.n_inputs} inputs."
    )

# --------------------------------------------------------------------------------------
# FLASK APP
# --------------------------------------------------------------------------------------
app = Flask(__name__)

PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root{
    --navy:#0B1F3A; --navy-2:#12305A; --teal:#0EA5A4; --teal-d:#0B8584;
    --bg:#F3F6FA; --card:#FFFFFF; --ink:#12263F; --muted:#64748B; --line:#E2E8F0;
    --good:#16A34A; --warn:#D97706; --bad:#DC2626;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink);min-height:100vh}
  header{background:linear-gradient(135deg,var(--navy) 0%,var(--navy-2) 100%);color:#fff;padding:44px 24px 96px}
  .wrap{max-width:1080px;margin:0 auto}
  .brand{display:flex;align-items:center;gap:12px;margin-bottom:22px}
  .logo{width:40px;height:40px;border-radius:10px;background:var(--teal);display:grid;place-items:center}
  .brand span{font-weight:600;letter-spacing:.3px;opacity:.9}
  h1{font-size:34px;font-weight:700;letter-spacing:-.5px}
  header p{margin-top:8px;color:#B8C7DC;font-size:16px}
  main{max-width:1080px;margin:-64px auto 40px;padding:0 24px;display:grid;grid-template-columns:1.5fr 1fr;gap:24px}
  .card{background:var(--card);border-radius:16px;box-shadow:0 10px 30px rgba(11,31,58,.08);border:1px solid var(--line)}
  .form-card{padding:28px}
  .card h2{font-size:18px;font-weight:600;margin-bottom:4px}
  .card .sub{color:var(--muted);font-size:14px;margin-bottom:22px}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}
  label{display:block;font-size:13px;font-weight:500;color:var(--muted);margin-bottom:6px}
  input,select{width:100%;padding:11px 13px;border:1px solid var(--line);border-radius:10px;font:inherit;font-size:15px;color:var(--ink);background:#fff;transition:.15s}
  input:focus,select:focus{outline:none;border-color:var(--teal);box-shadow:0 0 0 3px rgba(14,165,164,.18)}
  .actions{display:flex;gap:12px;margin-top:26px}
  button{font:inherit;font-weight:600;font-size:15px;border:0;border-radius:10px;padding:13px 22px;cursor:pointer;transition:.15s}
  .primary{background:var(--teal);color:#fff;flex:1}
  .primary:hover{background:var(--teal-d)}
  .primary:disabled{opacity:.6;cursor:wait}
  .ghost{background:#EEF2F7;color:var(--navy)}
  .ghost:hover{background:#E1E8F1}
  .result-card{padding:28px;display:flex;flex-direction:column;align-items:center;text-align:center;position:sticky;top:20px;align-self:start}
  .gauge{position:relative;width:200px;height:200px;margin:8px 0 16px}
  .gauge svg{transform:rotate(-90deg)}
  .gauge .val{position:absolute;inset:0;display:grid;place-items:center}
  .gauge .val b{font-size:38px;font-weight:700;letter-spacing:-1px}
  .gauge .val small{display:block;font-size:12px;color:var(--muted);font-weight:500;margin-top:-4px}
  .badge{display:inline-block;padding:7px 16px;border-radius:999px;font-weight:600;font-size:14px;background:#EEF2F7;color:var(--muted)}
  .badge.good{background:#DCFCE7;color:var(--good)}
  .badge.warn{background:#FEF3C7;color:var(--warn)}
  .badge.bad{background:#FEE2E2;color:var(--bad)}
  .hint{margin-top:16px;color:var(--muted);font-size:13px;line-height:1.5}
  .err{margin-top:14px;color:var(--bad);font-size:13px;display:none}
  footer{text-align:center;color:var(--muted);font-size:12px;padding:0 24px 32px}
  @media(max-width:860px){main{grid-template-columns:1fr}.result-card{position:static}.grid{grid-template-columns:1fr}h1{font-size:28px}}
</style>
</head>
<body>
<header><div class="wrap">
  <div class="brand">
    <div class="logo"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="5" cy="6" r="2"/><circle cx="5" cy="18" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="19" cy="12" r="2"/><path d="M7 6l3.5 5M7 18l3.5-5M14 12h3"/></svg></div>
    <span>Neural Network Studio</span>
  </div>
  <h1>{{ title }}</h1>
  <p>{{ subtitle }}</p>
</div></header>

<main>
  <section class="card form-card">
    <h2>Input details</h2>
    <p class="sub">Fill in the values below and run the model.</p>
    <form id="f" autocomplete="off">
      <div class="grid">
      {% for f in features %}
        <div>
          <label for="{{ f.name }}">{{ f.label }}</label>
          {% if f.type == 'select' %}
          <select id="{{ f.name }}" name="{{ f.name }}">
            {% for text, value in f.options %}
            <option value="{{ value }}" {% if value == f.default %}selected{% endif %}>{{ text }}</option>
            {% endfor %}
          </select>
          {% else %}
          <input id="{{ f.name }}" name="{{ f.name }}" type="number" min="{{ f.min }}" max="{{ f.max }}" step="{{ f.step }}" value="{{ f.default }}" required>
          {% endif %}
        </div>
      {% endfor %}
      </div>
      <div class="actions">
        <button class="primary" id="go" type="submit">Run Prediction</button>
        <button class="ghost" id="reset" type="button">Reset</button>
      </div>
      <div class="err" id="err"></div>
    </form>
  </section>

  <aside class="card result-card">
    <h2>Prediction</h2>
    <p class="sub" style="margin-bottom:6px">Model output probability</p>
    <div class="gauge">
      <svg width="200" height="200" viewBox="0 0 200 200">
        <circle cx="100" cy="100" r="84" fill="none" stroke="#E8EEF5" stroke-width="16"/>
        <circle id="arc" cx="100" cy="100" r="84" fill="none" stroke="#94A3B8" stroke-width="16"
                stroke-linecap="round" stroke-dasharray="527.8" stroke-dashoffset="527.8" style="transition:stroke-dashoffset .8s ease,stroke .3s"/>
      </svg>
      <div class="val"><div><b id="pct">--</b><small>probability</small></div></div>
    </div>
    <span class="badge" id="badge">Awaiting input</span>
    <p class="hint" id="hint">Submit the form to see the model's prediction.</p>
  </aside>
</main>

<footer>{{ title }} &middot; Powered by a Keras ANN &middot; Predictions are model estimates, not guarantees.</footer>

<script>
const form = document.getElementById('f'), go = document.getElementById('go'),
      arc = document.getElementById('arc'), pct = document.getElementById('pct'),
      badge = document.getElementById('badge'), hint = document.getElementById('hint'),
      err = document.getElementById('err'), C = 527.8;
const defaults = Object.fromEntries([...form.elements].filter(e=>e.name).map(e=>[e.name,e.value]));

form.addEventListener('submit', async e => {
  e.preventDefault(); err.style.display='none';
  go.disabled = true; go.textContent = 'Predicting…';
  const body = Object.fromEntries(new FormData(form).entries());
  try {
    const r = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    const d = await r.json();
    if(!r.ok) throw new Error(d.error || 'Prediction failed');
    const p = d.probability, colour = d.tone==='bad' ? '#DC2626' : d.tone==='warn' ? '#D97706' : '#16A34A';
    arc.style.stroke = colour; arc.style.strokeDashoffset = C * (1 - p);
    pct.textContent = (p*100).toFixed(1) + '%';
    badge.textContent = d.label; badge.className = 'badge ' + d.tone;
    hint.textContent = d.message;
  } catch(ex){ err.textContent = ex.message; err.style.display='block'; }
  go.disabled = false; go.textContent = 'Run Prediction';
});

document.getElementById('reset').addEventListener('click', () => {
  for (const [k,v] of Object.entries(defaults)) form.elements[k].value = v;
  arc.style.strokeDashoffset = C; arc.style.stroke = '#94A3B8';
  pct.textContent = '--'; badge.textContent = 'Awaiting input'; badge.className = 'badge';
  hint.textContent = "Submit the form to see the model's prediction."; err.style.display='none';
});
</script>
</body>
</html>
"""


@app.get("/")
def index():
    return render_template_string(PAGE, title=APP_TITLE, subtitle=APP_SUBTITLE, features=FEATURES)


@app.get("/health")
def health():
    return jsonify(status="ok", inputs=MODEL.n_inputs, scaler_loaded=SCALER is not None)


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    values = []
    for f in FEATURES:
        raw = data.get(f["name"])
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return jsonify(error=f"Please enter a valid value for {f['label']}."), 400
        if not np.isfinite(v):
            return jsonify(error=f"{f['label']} must be a finite number."), 400
        if f["type"] == "number" and not (f["min"] <= v <= f["max"]):
            return jsonify(error=f"{f['label']} must be between {f['min']} and {f['max']}."), 400
        values.append(v)

    x = np.array(values, dtype=np.float32)
    if SCALER is not None:
        mean, scale = SCALER
        x = (x - mean) / scale

    prob = float(MODEL.predict(x)[0, 0])
    positive = prob >= THRESHOLD
    tone = ("bad" if prob >= 0.66 else "warn") if positive else "good"
    label = POSITIVE_LABEL if positive else NEGATIVE_LABEL
    message = (f"The model estimates a {prob * 100:.1f}% probability, "
               f"which is {'above' if positive else 'below'} the {THRESHOLD:.2f} decision threshold.")
    return jsonify(probability=prob, label=label, tone=tone, message=message)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
