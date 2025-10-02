import pandas as pd
from sqlalchemy import create_engine
from urllib.parse import quote_plus

# ----------------------------
# Database Connection
# ----------------------------
username = "postgres"
password = quote_plus("Mayank@912")  # Encode special chars
host = "localhost"
port = 5432
database = "frauddb"

engine = create_engine(f"postgresql://{username}:{password}@{host}:{port}/{database}")

# ----------------------------
# Load CSV & Clean Columns
# ----------------------------
csv_path = "creditcard_2023.csv"  # Change path if needed
print(f"📥 Loading CSV: {csv_path}")
df = pd.read_csv(csv_path)

# Standardize column names
df = df.rename(columns={
    "Class": "class",
    "Time": "time",
    "Amount": "amount"
})
print(f"✅ Data loaded: {len(df)} rows, {df.shape[1]} columns")

# ----------------------------
# Insert into PostgreSQL
# ----------------------------
table_name = "transactions"
df.to_sql(table_name, engine, if_exists="replace", index=False)
print(f"✅ Inserted {len(df)} rows into '{table_name}' table")
