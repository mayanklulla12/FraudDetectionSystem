# 04_predict_fast.py
import pandas as pd
import numpy as np
import joblib
from sqlalchemy import create_engine
from urllib.parse import quote_plus

# ------------------ Config ------------------
username = "postgres"
password = quote_plus("Mayank@912")
host = "localhost"
port = 5432
database = "frauddb"

engine = create_engine(f"postgresql://{username}:{password}@{host}:{port}/{database}")

# ------------------ Load Models & Scaler ------------------
print("📥 Loading trained model and scaler...")
rf_model = joblib.load("random_forest_model.pkl")
log_model = joblib.load("logistic_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_cols = joblib.load("feature_columns.pkl")
print(f"✅ Using {len(feature_cols)} features for prediction.")

# ------------------ Load Dataset ------------------
print("📥 Loading 2023 Credit Card Fraud Dataset...")
df = pd.read_csv("creditcard_2023.csv")  # Change filename if needed

# Match training column names
df = df.rename(columns={"Class": "class", "Time": "time", "Amount": "amount"})

# Drop rows without required columns
required_cols = ["amount", "class"]
for col in required_cols:
    if col not in df.columns:
        print(f"⚠️ Column '{col}' not found. Adding placeholder.")
        df[col] = 0

# Feature Engineering
print("🔧 Applying feature engineering...")
if "time" in df.columns:
    df["hour"] = (df["time"] % 86400) // 3600
    df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24)
else:
    for col in ["hour", "sin_hour", "cos_hour"]:
        df[col] = 0  # Placeholder if missing

df["amount_log"] = np.log1p(df["amount"])

# Ensure all expected columns exist
for col in feature_cols:
    if col not in df.columns:
        df[col] = 0  # Add missing columns

# Reorder columns to match training
X = df[feature_cols]

# Scale numeric features for Logistic Regression
X_scaled = scaler.transform(X)

# ------------------ Predict ------------------
print("🤖 Predicting fraud probabilities...")
rf_probs = rf_model.predict_proba(X)[:, 1]
log_probs = log_model.predict_proba(X_scaled)[:, 1]

# Combine predictions
df["fraud_probability_rf"] = rf_probs
df["fraud_probability_log"] = log_probs
df["fraud_prediction"] = (rf_probs >= 0.5).astype(int)

total_fraud = df["fraud_prediction"].sum()
print(f"🚨 Total predicted fraud cases: {total_fraud}")

# Save predictions
output_file = "predictions_2023.csv"
df[["fraud_prediction", "fraud_probability_rf", "fraud_probability_log"]].to_csv(output_file, index=False)
print(f"✅ Predictions saved to {output_file}")
