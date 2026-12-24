import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>House price estimator</title>
  <style>
:root { --bg:#e8eef2; --card:#fff; --ink:#172a3a; --line:#b7c6d0; --accent:#1f5f7a; }
* { box-sizing: border-box; }
body { margin:0; padding:2rem 1rem; background:var(--bg); color:var(--ink);
       font-family:"Segoe UI", system-ui, sans-serif; line-height:1.5; }
main { max-width:34rem; margin:auto; padding:2rem; background:var(--card);
       border-top:6px solid var(--accent); }
h1 { margin:0; font-family:Georgia, serif; }
form { display:grid; grid-template-columns:1fr 9rem; gap:.75rem 1rem; align-items:center; }
input { width:100%; padding:.5rem; font:inherit; border:1px solid var(--line); border-radius:4px; }
button { grid-column:1/-1; padding:.75rem; font:inherit; font-weight:600; cursor:pointer;
         color:#fff; background:var(--accent); border:0; border-radius:4px; }
:focus-visible { outline:3px solid #e0a100; outline-offset:2px; }
output { display:block; margin-top:1.5rem; padding-top:1rem; border-top:1px solid var(--line); }
output strong { display:block; font:2.25rem Georgia, serif; }
.error { color:#a3231b; }
@media (max-width:420px) { form { grid-template-columns:1fr; } main { padding:1.25rem; } }
  </style>
</head>
<body>
  <main>
    <h1>House price estimator</h1>
    <p>Describe the house to get a price based on 5 similar homes.</p>

    <form action="{{ url_for('predict') }}" method="post">
      {% for name, label, low, high, step, default in fields %}
      <label for="{{ name }}">{{ label }}</label>
      <input type="number" id="{{ name }}" name="{{ name }}" min="{{ low }}"
             max="{{ high }}" step="{{ step }}"
             value="{{ values.get(name, default) }}" required>
      {% endfor %}
      <button type="submit">Estimate price</button>
    </form>

    {% if error %}<p class="error" role="alert">{{ error }}</p>{% endif %}
    {% if price is defined and price is not none %}
    <output>Estimated price <strong>{{ "{:,.0f}".format(price) }}</strong></output>
    {% endif %}
  </main>
</body>
</html>
"""

MODEL_PATH = Path(__file__).parent / "knnregression.pkl"
with MODEL_PATH.open("rb") as f:
    model = pickle.load(f)

# name, label, min, max, step, default (ranges come from the training data)
FIELDS = [
    ("Square_Footage", "Square footage", 503, 4999, "any", 2850),
    ("Num_Bedrooms", "Bedrooms", 1, 5, 1, 3),
    ("Num_Bathrooms", "Bathrooms", 1, 3, 1, 2),
    ("Year_Built", "Year built", 1950, 2022, 1, 1987),
    ("Lot_Size", "Lot size", 0.5, 5, "any", 2.8),
    ("Garage_Size", "Garage size (cars)", 0, 2, 1, 1),
    ("Neighborhood_Quality", "Neighbourhood quality (1 to 10)", 1, 10, 1, 6),
]


def predict_price(data):
    """Validate the inputs and return the model's prediction."""
    row = {}
    for name, label, low, high, step, _ in FIELDS:
        try:
            value = float(data[name])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Enter a number for {label}.")
        if not low <= value <= high:
            raise ValueError(f"{label} must be between {low} and {high}.")
        if step == 1 and not value.is_integer():
            raise ValueError(f"{label} must be a whole number.")
        row[name] = value
    frame = pd.DataFrame([row], columns=model.feature_names_in_)
    return float(model.predict(frame)[0])


@app.route("/")
def home():
    return render_template_string(PAGE, fields=FIELDS, values={})


@app.route("/predict", methods=["POST"])
def predict():
    price, error = None, None
    try:
        price = predict_price(request.form)
    except ValueError as e:
        error = str(e)
    return render_template_string(PAGE, fields=FIELDS, values=request.form,
                           price=price, error=error)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object."), 400
    try:
        return jsonify(predicted_price=predict_price(data))
    except ValueError as e:
        return jsonify(error=str(e)), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))