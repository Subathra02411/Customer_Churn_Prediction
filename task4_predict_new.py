
# ============================================================
# TASK 4 - NEW CUSTOMER PREDICTIONS
# Customer Churn Prediction
# ============================================================

import pandas as pd
import numpy as np
import joblib
import os

# ============================================================
# 1. LOAD SAVED MODEL
# ============================================================

print("\n========== LOADING FINAL MODEL ==========")

model_artifact = joblib.load("models/final_model.joblib")

final_model = model_artifact["model"]
business_threshold = model_artifact["threshold"]
feature_columns = model_artifact["feature_columns"]

print("Final model loaded successfully!")
print("Business Threshold:", round(business_threshold, 4))


# ============================================================
# 2. LOAD NEW CUSTOMER DATA
# ============================================================

print("\n========== LOADING NEW CUSTOMERS ==========")

new_customers = pd.read_csv("data/new_customers.csv")

print("New Customer Data Shape:", new_customers.shape)


# Preserve customer IDs for the final output
if "customerID" in new_customers.columns:
    customer_ids = new_customers["customerID"].copy()
    new_customers.drop(columns=["customerID"], inplace=True)
else:
    customer_ids = pd.Series(
        [f"NEW_{i+1:03d}" for i in range(len(new_customers))]
    )

# Remove target column if accidentally present
if "Churn" in new_customers.columns:
    new_customers.drop(columns=["Churn"], inplace=True)


# ============================================================
# 3. DATA CLEANING
# ============================================================

print("\n========== DATA CLEANING ==========")

new_customers["TotalCharges"] = pd.to_numeric(
    new_customers["TotalCharges"],
    errors="coerce"
)

print("TotalCharges converted to numeric.")


# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================

print("\n========== FEATURE ENGINEERING ==========")

# Tenure group
new_customers["tenure_group"] = pd.cut(
    new_customers["tenure"],
    bins=[0, 12, 24, 48, 72],
    labels=["New", "Developing", "Established", "Loyal"],
    include_lowest=True
)

# Number of services
new_customers["service_count"] = (
    (new_customers["PhoneService"] == "Yes").astype(int)
    + (new_customers["MultipleLines"] == "Yes").astype(int)
    + (new_customers["InternetService"] != "No").astype(int)
    + (new_customers["OnlineSecurity"] == "Yes").astype(int)
    + (new_customers["OnlineBackup"] == "Yes").astype(int)
    + (new_customers["DeviceProtection"] == "Yes").astype(int)
    + (new_customers["TechSupport"] == "Yes").astype(int)
    + (new_customers["StreamingTV"] == "Yes").astype(int)
    + (new_customers["StreamingMovies"] == "Yes").astype(int)
)

# Protection service indicator
new_customers["has_protection"] = (
    (new_customers["OnlineBackup"] == "Yes")
    | (new_customers["DeviceProtection"] == "Yes")
).astype(int)

# Support service indicator
new_customers["has_support"] = (
    (new_customers["OnlineSecurity"] == "Yes")
    | (new_customers["TechSupport"] == "Yes")
).astype(int)

# Month-to-month contract indicator
new_customers["is_month_to_month"] = (
    new_customers["Contract"] == "Month-to-month"
).astype(int)

# Average spending per month
new_customers["spend_per_month"] = (
    new_customers["TotalCharges"]
    / new_customers["tenure"].replace(0, np.nan)
)

print("Feature engineering completed!")


# ============================================================
# 5. MATCH TRAINING FEATURES
# ============================================================

print("\n========== FEATURE VALIDATION ==========")

missing_features = [
    col for col in feature_columns
    if col not in new_customers.columns
]

if missing_features:
    raise ValueError(
        f"Missing required features: {missing_features}"
    )

# Arrange columns in the exact training order
new_customers = new_customers[feature_columns]

print("Feature columns matched successfully!")
print("Number of Features:", len(feature_columns))


# ============================================================
# 6. GENERATE CHURN PROBABILITIES
# ============================================================

print("\n========== GENERATING PREDICTIONS ==========")

churn_probabilities = final_model.predict_proba(
    new_customers
)[:, 1]

print("Churn probabilities generated successfully!")


# ============================================================
# 7. APPLY BUSINESS THRESHOLD
# ============================================================

predictions = (
    churn_probabilities >= business_threshold
).astype(int)

# Convert numeric predictions into readable labels
prediction_labels = np.where(
    predictions == 1,
    "Yes",
    "No"
)


# ============================================================
# 8. CREATE PREDICTION RESULTS
# ============================================================

results = pd.DataFrame({
    "customerID": customer_ids.values,
    "Churn_Probability": churn_probabilities,
    "Predicted_Churn": prediction_labels
})

results["Churn_Probability"] = results[
    "Churn_Probability"
].round(4)

print("\n========== NEW CUSTOMER PREDICTIONS ==========")

print(results.to_string(index=False))


# ============================================================
# 9. SAVE PREDICTIONS TO CSV
# ============================================================

print("\n========== SAVING PREDICTIONS ==========")

os.makedirs("results", exist_ok=True)

results.to_csv(
    "results/predictions.csv",
    index=False
)

print("Predictions saved successfully!")
print("Location: results/predictions.csv")

print("\nTask 4 New Customer Prediction Completed Successfully!")
