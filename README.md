# 🛡️ FraudShield — Bank Fraud Detection API

A production-ready Machine Learning API for real-time credit card fraud detection, built with **FastAPI**, **Scikit-learn**, and a beautiful **Bootstrap dashboard**.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-green?style=flat-square&logo=fastapi)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange?style=flat-square&logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)

---

## ✨ Features

- 🤖 **ML Model** — Random Forest trained on 284,807 real transactions
- ⚖️ **Class Imbalance Handling** — SMOTE oversampling
- 🧹 **Data Cleaning** — Duplicate removal, scaling, feature engineering
- 🚀 **REST API** — FastAPI with automatic Swagger docs
- 📊 **Live Dashboard** — Real-time charts, transaction history, fraud stats
- 🔁 **Transaction History** — Last 50 predictions stored in memory

---

## 📁 Project Structure

```
fraud-detection-api/
├── notebook/
│   └── eda_and_training.ipynb   # EDA, cleaning, model training
├── model/
│   └── fraud_model.joblib       # Trained model
│   └── scaler.joblib            # Feature scaler
│   └── feature_names.joblib     # Feature column names
├── static/
│   └── index.html               # Dashboard UI
├── data/
│   └── creditcard.csv           # Dataset (download from Kaggle)
├── main.py                      # FastAPI app
├── schema.py                    # Pydantic models
├── train_model.py               # Training script
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/fraud-detection-api.git
cd fraud-detection-api
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Get `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the `data/` folder.

### 4. Train the model
```bash
python train_model.py
```

### 5. Start the API
```bash
uvicorn main:app --reload
```

### 6. Open the Dashboard
Visit → **http://localhost:8000**

API Docs → **http://localhost:8000/docs**

---

## 📡 API Endpoints

| Method | Endpoint   | Description               |
|--------|------------|---------------------------|
| GET    | `/`        | Dashboard UI              |
| GET    | `/health`  | API health check          |
| GET    | `/stats`   | Prediction statistics     |
| GET    | `/history` | Last 50 transactions      |
| POST   | `/predict` | Predict fraud             |

---

## 📊 Model Performance

| Metric    | Score  |
|-----------|--------|
| Accuracy  | ~99.9% |
| ROC-AUC   | ~0.98  |
| Precision | ~95%   |
| Recall    | ~85%   |

---

## 🧠 Tech Stack

| Layer      | Technology              |
|------------|------------------------|
| ML Model   | Scikit-learn (Random Forest) |
| API        | FastAPI + Uvicorn       |
| Data       | Pandas + NumPy          |
| Imbalance  | imbalanced-learn (SMOTE)|
| Frontend   | Bootstrap 5 + Chart.js  |
| Serialization | Joblib              |

---

## 📄 License
MIT License — free to use and modify.
