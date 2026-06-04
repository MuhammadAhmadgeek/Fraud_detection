import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, accuracy_score
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import os

#  Load Data
df = pd.read_csv("data/bank_transactions_data_2.csv")
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

#  Data Cleaning
# Drop duplicates
before = len(df)
df.drop_duplicates(inplace=True)
print(f"Removed {before - len(df)} duplicate rows")

# Check missing values
missing = df.isnull().sum().sum()
print(f"Missing values: {missing}")
df.dropna(inplace=True)

# Feature Engineering

# Compute TimeDelta (seconds between TransactionDate and PreviousTransactionDate)
df["TransactionDate"] = pd.to_datetime(df["TransactionDate"])
df["PreviousTransactionDate"] = pd.to_datetime(df["PreviousTransactionDate"])
df["TimeDelta"] = (df["TransactionDate"] - df["PreviousTransactionDate"]).dt.total_seconds().abs()

# Drop ID columns and raw date columns
drop_cols = [
    "TransactionID", "AccountID", "DeviceID",
    "IP Address", "MerchantID",
    "TransactionDate", "PreviousTransactionDate"
]
df.drop(columns=drop_cols, inplace=True)

print(f"Features after engineering: {list(df.columns)}")

# Generate Fraud Labels with Isolation Forest
print("\nGenerating fraud labels with Isolation Forest...")

# Select only numerical features for Isolation Forest
num_cols_for_iso = [
    "TransactionAmount", "CustomerAge", "TransactionDuration",
    "LoginAttempts", "AccountBalance", "TimeDelta"
]

iso_forest = IsolationForest(
    n_estimators=100,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)
# IsolationForest returns 1 for normal, -1 for anomaly
iso_labels = iso_forest.fit_predict(df[num_cols_for_iso])
df["IsFraud"] = (iso_labels == -1).astype(int)

fraud_count = df["IsFraud"].sum()
legit_count = len(df) - fraud_count
print(f"Fraud cases: {fraud_count} ({fraud_count/len(df)*100:.2f}%)")
print(f"Legitimate cases: {legit_count} ({legit_count/len(df)*100:.2f}%)")

# Define Features & Target
X = df.drop("IsFraud", axis=1)
y = df["IsFraud"]

# Define column types for the pipeline
numerical_features = [
    "TransactionAmount", "CustomerAge", "TransactionDuration",
    "LoginAttempts", "AccountBalance", "TimeDelta"
]
categorical_features = [
    "TransactionType", "Location", "Channel", "CustomerOccupation"
]

# Save the feature names and column types for the API
feature_config = {
    "numerical_features": numerical_features,
    "categorical_features": categorical_features,
    "all_features": numerical_features + categorical_features,
}

print(f"\nNumerical features ({len(numerical_features)}): {numerical_features}")
print(f"Categorical features ({len(categorical_features)}): {categorical_features}")

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {X_train.shape}, Test size: {X_test.shape}")

# Build Sklearn Pipeline
print("\nBuilding sklearn Pipeline...")

# Preprocessor: scale numericals, one-hot encode categoricals
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
    ],
    remainder="drop"  # drop any columns not listed
)

# Full pipeline: preprocessing → SMOTE → classifier

pipeline = ImbPipeline([
    ("preprocessor", preprocessor),
    ("smote", SMOTE(random_state=42)),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    ))
])

# Train

pipeline.fit(X_train, y_train)
print(" Pipeline trained successfully!")

# Evaluate
print("\nEvaluating model...")

# For prediction we need a pipeline WITHOUT SMOTE (SMOTE is training-only)
# Build an inference pipeline with fitted preprocessor + fitted classifier
inference_pipeline = Pipeline([
    ("preprocessor", pipeline.named_steps["preprocessor"]),
    ("classifier", pipeline.named_steps["classifier"]),
])

y_pred = inference_pipeline.predict(X_test)
y_prob = inference_pipeline.predict_proba(X_test)[:, 1]

print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))

# ave Pipeline & Config
os.makedirs("model", exist_ok=True)

# Save the inference pipeline
joblib.dump(inference_pipeline, "model/fraud_pipeline.joblib")
joblib.dump(feature_config,     "model/feature_config.joblib")

