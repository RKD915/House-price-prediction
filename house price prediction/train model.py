import os, json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import joblib

# ---- Paths ----
DATA_CSV = "house_price_dataset_3000_updated_inr.csv"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "house_price_model.keras")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.save")
METRICS_JSON = os.path.join(MODEL_DIR, "training_metrics.json")

os.makedirs(MODEL_DIR, exist_ok=True)

# ---- Load data ----
df = pd.read_csv(DATA_CSV)

# Ensure correct columns
print("📊 Dataset Columns:", df.columns.tolist())

X = df.drop(columns=["Price (INR)"])
y = df["Price (INR)"].astype(float)

# ---- Scale features ----
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, SCALER_PATH)

# ---- Split ----
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ---- ANN model (improved) ----
model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.25),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(1)  # regression output
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# ---- Train ----
early = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=200,
    batch_size=32,
    callbacks=[early],
    verbose=1
)

# ---- Evaluate ----
y_pred = model.predict(X_test).reshape(-1)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2  = r2_score(y_test, y_pred)

print(f"✅ Model trained successfully! Test MAE = ₹{mae:,.2f}")
print(f"MSE = {mse:,.2f} | R² = {r2:.4f}")

# ---- Save model & metrics ----
model.save(MODEL_PATH)
metrics = {
    "mae": float(mae),
    "mse": float(mse),
    "r2":  float(r2),
    "avg_market_price_in_dataset": float(df["Price (INR)"].mean())
}
with open(METRICS_JSON, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print(f"💾 Saved model -> {MODEL_PATH}")
print(f"💾 Saved scaler -> {SCALER_PATH}")
print(f"💾 Saved metrics -> {METRICS_JSON}")
