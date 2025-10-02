# 03_train_model_fast.py
import json
import numpy as np
import pandas as pd
from urllib.parse import quote_plus
from sqlalchemy import create_engine

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, precision_score, recall_score, average_precision_score
from imblearn.over_sampling import SMOTE
import joblib

# ------------------ DB Connection ------------------
username = "postgres"
password = quote_plus("Mayank@912")
host = "localhost"
port = 5432
database = "frauddb"
engine = create_engine(f"postgresql://{username}:{password}@{host}:{port}/{database}")

# ------------------ Load Data ------------------
print("📥 Loading preprocessed data...")
df = pd.read_sql("SELECT * FROM transactions_processed", engine)
print(f"✅ Data loaded: {len(df)} rows")

# ------------------ Features & Target ------------------
X = df.drop(columns=["class"])
y = df["class"].astype(int)
feature_cols = X.columns.tolist()
joblib.dump(feature_cols, "feature_columns.pkl")
print("✅ Saved feature order")

# ------------------ Train/Test Split ------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------ Speed-Up: Sample Subset ------------------
# Take 50k samples max (25k fraud, 25k normal after SMOTE)
max_samples = 50000
if len(X_train) > max_samples:
    X_train = X_train.sample(n=max_samples, random_state=42)
    y_train = y[y_train.index]
    y_train = y_train.loc[X_train.index]
    print(f"⚡ Training subset used: {len(X_train)} samples")

# ------------------ Handle Imbalance ------------------
print("🔄 Balancing data with SMOTE...")
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
print(f"✅ After SMOTE: {y_train_res.value_counts().to_dict()}")

# ------------------ Scale for Logistic Regression ------------------
scaler = StandardScaler()
X_train_res_scaled = scaler.fit_transform(X_train_res)
X_test_scaled = scaler.transform(X_test)

# ------------------ Train Models ------------------
print("🤖 Training Logistic Regression...")
log_model = LogisticRegression(max_iter=500, random_state=42)
log_model.fit(X_train_res_scaled, y_train_res)

print("🌲 Training Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=100, max_depth=10, random_state=42, n_jobs=-1, class_weight="balanced"
)
rf_model.fit(X_train_res, y_train_res)

# ------------------ Evaluate ------------------
rf_proba = rf_model.predict_proba(X_test)[:, 1]
log_proba = log_model.predict_proba(X_test_scaled)[:, 1]

rf_preds = (rf_proba >= 0.5).astype(int)
log_preds = (log_proba >= 0.5).astype(int)

print("\n🔹 Random Forest Report:")
print(classification_report(y_test, rf_preds))
print(f"ROC-AUC: {roc_auc_score(y_test, rf_proba):.4f}, AP: {average_precision_score(y_test, rf_proba):.4f}")

print("\n🔹 Logistic Regression Report:")
print(classification_report(y_test, log_preds))
print(f"ROC-AUC: {roc_auc_score(y_test, log_proba):.4f}, AP: {average_precision_score(y_test, log_proba):.4f}")

# ------------------ Save Models ------------------
joblib.dump(log_model, "logistic_model.pkl")
joblib.dump(rf_model, "random_forest_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\n✅ Models trained and saved (FAST version)!")
