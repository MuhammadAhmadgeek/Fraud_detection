from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import pandas as pd
import uuid
import os
from datetime import datetime
from schema import TransactionInput, PredictionResponse, HealthResponse, StatsResponse

#App Setup
app = FastAPI(
    title=" Bank Fraud Detection API",
    description="ML-powered REST API for real-time bank transaction fraud detection.",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Pipeline (handles all preprocessing internally)
PIPELINE_PATH      = "model/fraud_pipeline.joblib"
FEATURE_CONFIG_PATH = "model/feature_config.joblib"

if not os.path.exists(PIPELINE_PATH):
    raise RuntimeError("Pipeline not found. Run train_model.py first.")

pipeline       = joblib.load(PIPELINE_PATH)
feature_config = joblib.load(FEATURE_CONFIG_PATH)

#  In-memory stats store
stats = {"total": 0, "fraud": 0, "legitimate": 0}
transaction_history = []   # last 50 predictions

# Serve Static Frontend
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse("static/index.html")

#  Health Check
@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    return HealthResponse(status="ok", model="RandomForest (Pipeline)", version="2.0.0")

# Stats Endpoint
@app.get("/stats", response_model=StatsResponse, tags=["Analytics"])
def get_stats():
    fraud_rate = (stats["fraud"] / stats["total"] * 100) if stats["total"] > 0 else 0.0
    return StatsResponse(
        total_predictions=stats["total"],
        fraud_detected=stats["fraud"],
        legitimate=stats["legitimate"],
        fraud_rate=round(fraud_rate, 2)
    )

#  Transaction History
@app.get("/history", tags=["Analytics"])
def get_history():
    return {"transactions": transaction_history[-50:]}

# Predict Endpoint
@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(transaction: TransactionInput):
    try:
        # ── Build raw feature DataFrame ──────────────────────────────────
        # Compute TimeDelta (same feature engineering as training)
        txn_date  = pd.to_datetime(transaction.TransactionDate)
        prev_date = pd.to_datetime(transaction.PreviousTransactionDate)
        time_delta = abs((txn_date - prev_date).total_seconds())

        # Create a DataFrame with the exact columns the pipeline expects
        data = pd.DataFrame([{
            "TransactionAmount":   transaction.TransactionAmount,
            "CustomerAge":         transaction.CustomerAge,
            "TransactionDuration": transaction.TransactionDuration,
            "LoginAttempts":       transaction.LoginAttempts,
            "AccountBalance":      transaction.AccountBalance,
            "TimeDelta":           time_delta,
            "TransactionType":     transaction.TransactionType,
            "Location":            transaction.Location,
            "Channel":             transaction.Channel,
            "CustomerOccupation":  transaction.CustomerOccupation,
        }])

        # ── Pipeline handles everything: encoding + scaling + prediction ─
        prob        = pipeline.predict_proba(data)[0][1]
        prediction  = "Fraud" if prob >= 0.5 else "Legitimate"
        is_fraud    = prediction == "Fraud"

        # Confidence
        if prob >= 0.85 or prob <= 0.15:
            confidence = "High"
        elif prob >= 0.65 or prob <= 0.35:
            confidence = "Medium"
        else:
            confidence = "Low"

        # Risk level
        if prob >= 0.85:
            risk = "Critical"
        elif prob >= 0.65:
            risk = "High"
        elif prob >= 0.40:
            risk = "Medium"
        else:
            risk = "Low"

        # Update stats
        stats["total"] += 1
        if is_fraud:
            stats["fraud"] += 1
        else:
            stats["legitimate"] += 1

        txn_id = str(uuid.uuid4())[:8].upper()

        # Store in history
        transaction_history.append({
            "id":          txn_id,
            "prediction":  prediction,
            "probability": round(prob, 4),
            "risk":        risk,
            "amount":      transaction.TransactionAmount,
            "location":    transaction.Location,
            "channel":     transaction.Channel,
            "timestamp":   datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })

        return PredictionResponse(
            transaction_id=txn_id,
            prediction=prediction,
            fraud_probability=round(prob, 4),
            confidence=confidence,
            risk_level=risk,
            amount=transaction.TransactionAmount,
            message="⚠️ Fraud detected! Transaction flagged." if is_fraud
                    else "✅ Transaction appears legitimate."
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


#  Run
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
