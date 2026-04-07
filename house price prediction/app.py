from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import pandas as pd
import joblib, os, json
from datetime import datetime

app = Flask(__name__)

# ---- Paths ----
MODEL_PATH  = "model/house_price_model.keras"
SCALER_PATH = "model/scaler.save"
DATA_CSV    = "house_price_dataset_3000_updated_inr.csv"
HISTORY_CSV = "prediction_history.csv"
METRICS_JSON = "model/training_metrics.json"

# ---- Load model & scaler ----
model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# ---- Load average market price ----
if os.path.exists(METRICS_JSON):
    with open(METRICS_JSON, "r", encoding="utf-8") as f:
        avg_market = json.load(f).get("avg_market_price_in_dataset")
else:
    avg_market = pd.read_csv(DATA_CSV)["Price (INR)"].mean()

def format_inr(price: float) -> str:
    try:
        p = float(price)
        if p >= 1e7:
            return f"₹{p/1e7:.2f} Crore"
        elif p >= 1e5:
            return f"₹{p/1e5:.2f} Lakh"
        return f"₹{p:,.0f}"
    except:
        return "₹0"

def append_history(row: dict):
    cols = ["timestamp","area","bedrooms","bathrooms","stories","parking",
            "age","location_score","city_score","distance_km","predicted_inr"]
    df_row = pd.DataFrame([[row[c] for c in cols]], columns=cols)
    if not os.path.exists(HISTORY_CSV):
        df_row.to_csv(HISTORY_CSV, index=False)
    else:
        df_row.to_csv(HISTORY_CSV, mode="a", index=False, header=False)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        area = float(request.form["area"])
        bedrooms = int(request.form["bedrooms"])
        bathrooms = int(request.form["bathrooms"])
        stories = int(request.form["stories"])
        parking = int(request.form["parking"])
        age = int(request.form["age"])
        location_score = float(request.form["location_score"])
        city_score = float(request.form["city_score"])
        distance_km = float(request.form["distance_km"])

        # Combine inputs
        features = np.array([[area, bedrooms, bathrooms, stories, parking, age,
                              location_score, city_score, distance_km]])
        scaled = scaler.transform(features)
        pred_inr = float(model.predict(scaled, verbose=0)[0][0])

        # Save to history
        record = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "area": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
            "stories": stories, "parking": parking, "age": age,
            "location_score": location_score, "city_score": city_score,
            "distance_km": distance_km, "predicted_inr": pred_inr
        }
        append_history(record)

        chart_labels = ["Your Prediction", "Average Market"]
        chart_values = [round(pred_inr, 2), round(avg_market, 2)]

        return render_template(
            "result.html",
            prediction_text=format_inr(pred_inr),
            avg_market_text=format_inr(avg_market),
            chart_labels=chart_labels,
            chart_values=chart_values
        )

    except Exception as e:
        return f"Error: {e}"

@app.route("/history")
def history():
    if not os.path.exists(HISTORY_CSV):
        records = []
    else:
        df = pd.read_csv(HISTORY_CSV).iloc[::-1]
        df["predicted_fmt"] = df["predicted_inr"].apply(format_inr)
        records = df.to_dict(orient="records")
    return render_template("history.html", records=records)

if __name__ == "__main__":
    app.run(debug=True)
