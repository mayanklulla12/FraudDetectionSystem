import pandas as pd
from sqlalchemy import create_engine
from urllib.parse import quote_plus
import numpy as np

# Database connection
username = "postgres"
password = quote_plus("Mayank@912")
host = "localhost"
port = 5432
database = "frauddb"
engine = create_engine(f"postgresql://{username}:{password}@{host}:{port}/{database}")

print("📥 Loading transactions table...")
df = pd.read_sql("SELECT * FROM transactions", engine)
print(f"✅ Loaded {len(df)} rows")

# ---- Handle columns dynamically ----
expected_cols = ["time", "amount", "class"]
for col in expected_cols:
    if col not in df.columns:
        print(f"⚠️ Column '{col}' not found, skipping.")
        
# Drop NA for only existing columns
drop_cols = [c for c in expected_cols if c in df.columns]
df = df.dropna(subset=drop_cols)

# ---- Feature Engineering ----
if "amount" in df.columns:
    df["amount_log"] = np.log1p(df["amount"])

if "time" in df.columns:
    df["hour"] = (df["time"] % 86400) // 3600
    df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24)

# Save processed table
df.to_sql("transactions_processed", engine, if_exists="replace", index=False)
print(f"✅ Saved {len(df)} rows to 'transactions_processed'")
