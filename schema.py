from pydantic import BaseModel, Field
from typing import Optional

class TransactionInput(BaseModel):
    TransactionAmount:      float = Field(..., example=376.24, description="Transaction amount in USD")
    CustomerAge:            int   = Field(..., example=45, description="Customer age in years")
    TransactionDuration:    int   = Field(..., example=120, description="Duration of transaction in seconds")
    LoginAttempts:          int   = Field(..., example=1, description="Number of login attempts before transaction")
    AccountBalance:         float = Field(..., example=5112.21, description="Account balance after transaction")
    TransactionType:        str   = Field(..., example="Debit", description="Type: 'Debit' or 'Credit'")
    Location:               str   = Field(..., example="Houston", description="City where transaction occurred")
    Channel:                str   = Field(..., example="ATM", description="Channel: 'ATM', 'Online', or 'Branch'")
    CustomerOccupation:     str   = Field(..., example="Doctor", description="Occupation: 'Doctor', 'Student', 'Retired', or 'Engineer'")
    TransactionDate:        str   = Field(..., example="2023-06-27 16:44:19", description="Transaction timestamp")
    PreviousTransactionDate: str  = Field(..., example="2024-11-04 08:09:35", description="Previous transaction timestamp")

    class Config:
        schema_extra = {
            "example": {
                "TransactionAmount": 376.24,
                "CustomerAge": 45,
                "TransactionDuration": 120,
                "LoginAttempts": 1,
                "AccountBalance": 5112.21,
                "TransactionType": "Debit",
                "Location": "Houston",
                "Channel": "ATM",
                "CustomerOccupation": "Doctor",
                "TransactionDate": "2023-06-27 16:44:19",
                "PreviousTransactionDate": "2024-11-04 08:09:35"
            }
        }


class PredictionResponse(BaseModel):
    transaction_id:  str
    prediction:      str        # "Fraud" or "Legitimate"
    fraud_probability: float    # 0.0 – 1.0
    confidence:      str        # "High" / "Medium" / "Low"
    risk_level:      str        # "Critical" / "High" / "Medium" / "Low"
    amount:          float
    message:         str


class HealthResponse(BaseModel):
    status:     str
    model:      str
    version:    str


class StatsResponse(BaseModel):
    total_predictions:  int
    fraud_detected:     int
    legitimate:         int
    fraud_rate:         float
