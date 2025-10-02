# app.py
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import random

# ========================
# 🔹 Streamlit Page Setup
# ========================
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========================
# 🔹 Load Data
# ========================
@st.cache_data
def load_predictions():
    return pd.read_csv("predictions_2023.csv")

df = load_predictions()

# ========================
# 🔹 Sidebar
# ========================
st.sidebar.title("⚙️ Dashboard Settings")
sample_size = st.sidebar.slider(
    "Select number of random transactions to view:",
    min_value=50, max_value=500, value=100, step=10
)

# ========================
# 🔹 Random Sampling
# ========================
df_sample = df.sample(sample_size, random_state=random.randint(0, 9999))

# ========================
# 🔹 Metrics
# ========================
total_transactions = len(df)
total_fraud = (df["fraud_prediction"] == 1).sum()
fraud_percentage = (total_fraud / total_transactions) * 100

col1, col2, col3 = st.columns(3)
col1.metric("📦 Total Transactions", f"{total_transactions:,}")
col2.metric("🚨 Predicted Frauds", f"{total_fraud:,}")
col3.metric("⚠️ Fraud %", f"{fraud_percentage:.2f}%")

st.markdown("---")

# ========================
# 🔹 Histogram: Fraud Probability (RF)
# ========================
fig_rf = px.histogram(
    df_sample,
    x="fraud_probability_rf",
    color="fraud_prediction",
    nbins=50,
    title="Fraud Probability Distribution (Random Forest)",
    labels={"fraud_probability_rf": "Fraud Probability (RF)"},
    color_discrete_map={0: "green", 1: "red"}
)
fig_rf.update_layout(
    template="plotly_dark",
    title_font=dict(size=24),
    xaxis=dict(showgrid=True),
    yaxis=dict(showgrid=True),
    bargap=0.1
)
st.plotly_chart(fig_rf, use_container_width=True)

# ========================
# 🔹 Histogram: Fraud Probability (Logistic Regression)
# ========================
fig_log = px.histogram(
    df_sample,
    x="fraud_probability_log",
    color="fraud_prediction",
    nbins=50,
    title="Fraud Probability Distribution (Logistic Regression)",
    labels={"fraud_probability_log": "Fraud Probability (Logistic)"},
    color_discrete_map={0: "blue", 1: "orange"}
)
fig_log.update_layout(
    template="plotly_dark",
    title_font=dict(size=24),
    xaxis=dict(showgrid=True),
    yaxis=dict(showgrid=True),
    bargap=0.1
)
st.plotly_chart(fig_log, use_container_width=True)

# ========================
# 🔹 Table: Random Transactions
# ========================
st.subheader("🔍 Sample Transactions")
st.dataframe(df_sample.head(50), use_container_width=True)

# ========================
# 🔹 Fraud vs Non-Fraud Pie Chart
# ========================
fraud_counts = df["fraud_prediction"].value_counts().reset_index()
fraud_counts.columns = ["Fraud Prediction", "Count"]
fraud_counts["Fraud Prediction"] = fraud_counts["Fraud Prediction"].map({0: "Not Fraud", 1: "Fraud"})

fig_pie = px.pie(
    fraud_counts,
    values="Count",
    names="Fraud Prediction",
    title="Fraud vs Non-Fraud Transactions",
    color="Fraud Prediction",
    color_discrete_map={"Not Fraud": "green", "Fraud": "red"}
)
fig_pie.update_layout(template="plotly_dark", title_font=dict(size=24))
st.plotly_chart(fig_pie, use_container_width=True)

# ========================
# 🔹 Footer
# ========================
st.markdown("---")
st.markdown(
    "<center>🚨 <b>Fraud Detection Dashboard</b> - Powered by Random Forest & Logistic Regression</center>",
    unsafe_allow_html=True
)
