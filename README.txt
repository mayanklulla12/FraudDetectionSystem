# 🚨 Fraud Detection System  

A **Machine Learning–based Fraud Detection System** that identifies fraudulent credit card transactions.  
The system uses **Logistic Regression** and **Random Forest** models with **SMOTE oversampling** to handle class imbalance.  
It integrates with **PostgreSQL** for data storage and provides an interactive **Streamlit dashboard** for fraud visualization.  

---

## 👥 Team  
- **Mayank Lulla**  
- **Sakshi Jadhav**  

---

## 📊 Dataset  

We used the **Credit Card Fraud Detection Dataset (2023 version)**.  

- ~568,000 transactions  
- Features: anonymized variables `V1, V2, ..., V28`  
- `Amount` → transaction amount  
- `Class` → target (0 = legit, 1 = fraud)  

👉 Download from [Kaggle - Credit Card Fraud Detection 2023](https://www.kaggle.com/datasets).  

⚠️ Rename the file to:  
```
creditcard.csv
```  
and place it in the **project root folder**.  

---

## 🗄️ Database Setup  

This project uses **PostgreSQL**.  

1. Install PostgreSQL from [postgresql.org](https://www.postgresql.org/).  
2. Open **pgAdmin** or terminal and create the database:  
   ```sql
   CREATE DATABASE frauddb;
   ```
3. Update the connection details in the Python scripts (`username`, `password`, `host`, `port`).  
   Example:  
   ```python
   username = "postgres"
   password = "your_password"
   host = "localhost"
   port = 5432
   database = "frauddb"
   ```

---

## ⚙️ Project Structure  

```
fraudDetectionSystem/
│── 01_ingest.py        # Load dataset into PostgreSQL
│── 02_preprocess.py    # Clean & preprocess data
│── 03_train_model.py   # Train models (Logistic Regression & Random Forest)
│── 04_predict.py       # Predict fraud cases on new dataset
│── app.py              # Streamlit dashboard
│── creditcard.csv      # Dataset (not included in repo)
│── requirements.txt    # Python dependencies
│── README.md           # Documentation
```

---

## 📥 Installation  

1. Clone this repository:  
   ```bash
   git clone https://github.com/your-username/fraudDetectionSystem.git
   cd fraudDetectionSystem
   ```

2. Create virtual environment (recommended):  
   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux/Mac
   venv\Scripts\activate      # Windows
   ```

3. Install dependencies:  
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Steps to Run the Project  

### 1️⃣ Load Dataset into Database  
```bash
python 01_ingest.py
```
- Loads `creditcard.csv` into PostgreSQL table `transactions`.  

### 2️⃣ Preprocess Data  
```bash
python 02_preprocess.py
```
- Cleans dataset  
- Creates new table `transactions_processed`.  

### 3️⃣ Train Models  
```bash
python 03_train_model.py
```
- Applies **SMOTE** to balance fraud/legit classes  
- Trains **Logistic Regression** and **Random Forest** models  
- Saves models (`.pkl`) and feature columns.  

### 4️⃣ Run Predictions on New Dataset  
```bash
python 04_predict.py
```
- Loads trained models  
- Predicts fraud probabilities  
- Saves results as `predictions_2023.csv`.  

### 5️⃣ Launch Dashboard  
```bash
streamlit run app.py
```
- Interactive visualization of fraud vs non-fraud transactions  
- Fraud probability distribution  
- Random sampled transactions.  

---

## 📦 Requirements  

All dependencies are listed in `requirements.txt`:  

```
pandas==1.5.3
numpy==1.24.3
SQLAlchemy==2.0.21
psycopg2-binary==2.9.7
scikit-learn==1.3.0
imblearn==0.0
imbalanced-learn==0.11.0
joblib==1.3.2
matplotlib==3.7.2
seaborn==0.12.2
plotly==5.16.1
streamlit==1.28.0
notebook==7.0.3
jupyter==1.0.0
```

---

## 📊 Results  

- Fraud vs Legit classes balanced with **SMOTE**  
- **Logistic Regression** ROC-AUC: ~0.9998  
- **Random Forest** ROC-AUC: 1.0000  
- **Streamlit Dashboard** for interactive fraud detection  

---

## 🔮 Future Scope  

- Deploy as **real-time fraud detection API**  
- Add **deep learning models** (Autoencoders, LSTMs)  
- Integrate into **banking transaction systems**  
- Real-time alerts & notifications  
