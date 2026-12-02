
# ============================================================
# TASK 4: FINAL MODEL EVALUATION
# Customer Churn Prediction
# ============================================================

import pandas as pd
import numpy as np
import joblib
import os

from xgboost import XGBClassifier

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict
)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve
)

# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# ============================================================
# 2. DATA CLEANING
# ============================================================

df.drop(columns=["customerID"], inplace=True)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

df["tenure_group"] = pd.cut(
    df["tenure"],
    bins=[0, 12, 24, 48, 72],
    labels=["New", "Developing", "Established", "Loyal"],
    include_lowest=True
)

df["service_count"] = (
    (df["PhoneService"] == "Yes").astype(int)
    + (df["MultipleLines"] == "Yes").astype(int)
    + (df["InternetService"] != "No").astype(int)
    + (df["OnlineSecurity"] == "Yes").astype(int)
    + (df["OnlineBackup"] == "Yes").astype(int)
    + (df["DeviceProtection"] == "Yes").astype(int)
    + (df["TechSupport"] == "Yes").astype(int)
    + (df["StreamingTV"] == "Yes").astype(int)
    + (df["StreamingMovies"] == "Yes").astype(int)
)

df["has_protection"] = (
    (df["OnlineBackup"] == "Yes")
    | (df["DeviceProtection"] == "Yes")
).astype(int)

df["has_support"] = (
    (df["OnlineSecurity"] == "Yes")
    | (df["TechSupport"] == "Yes")
).astype(int)

df["is_month_to_month"] = (
    df["Contract"] == "Month-to-month"
).astype(int)

df["spend_per_month"] = (
    df["TotalCharges"] /
    df["tenure"].replace(0, np.nan)
)

# ============================================================
# 4. SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop(columns=["Churn"])

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# ============================================================
# 5. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# ============================================================
# 6. PREPROCESSING PIPELINE
# ============================================================

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ============================================================
# 7. CREATE TUNED XGBOOST MODEL
# ============================================================

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

xgb_model = XGBClassifier(
    n_estimators=400,
    max_depth=4,
    learning_rate=0.01,
    subsample=0.7,
    colsample_bytree=0.7,
    min_child_weight=5,
    gamma=0.1,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42,
    n_jobs=1
)

final_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", xgb_model)
    ]
)

# ============================================================
# 8. SELECT BUSINESS THRESHOLD USING TRAINING DATA
# ============================================================

print("\nCalculating business threshold...")

cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_proba = cross_val_predict(
    final_pipeline,
    X_train,
    y_train,
    cv=cv_strategy,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

precision_values, recall_values, thresholds = (
    precision_recall_curve(y_train, oof_proba)
)

valid_indices = np.where(
    recall_values[:-1] >= 0.75
)[0]

if len(valid_indices) == 0:
    business_threshold = 0.5
    print("No suitable threshold found. Using 0.5.")
else:
    best_idx = valid_indices[
        np.argmax(precision_values[valid_indices])
    ]

    business_threshold = thresholds[best_idx]

print(
    "Selected Business Threshold:",
    round(business_threshold, 4)
)

# ============================================================
# 9. TRAIN FINAL MODEL
# ============================================================

print("\nTraining final XGBoost model...")

final_pipeline.fit(X_train, y_train)

print("Final model training completed!")

# ============================================================
# 10. FINAL TEST EVALUATION
# ============================================================

print("\n========== FINAL TEST EVALUATION ==========")

# Predict probabilities on held-out test data
test_proba = final_pipeline.predict_proba(X_test)[:, 1]

# Apply selected business threshold
test_pred = (
    test_proba >= business_threshold
).astype(int)

# Calculate evaluation metrics
final_roc_auc = roc_auc_score(
    y_test,
    test_proba
)

final_f1 = f1_score(
    y_test,
    test_pred
)

final_precision = precision_score(
    y_test,
    test_pred,
    zero_division=0
)

final_recall = recall_score(
    y_test,
    test_pred,
    zero_division=0
)

# Display results
print("\nSelected Model: XGBoost")

print("Business Threshold:", round(business_threshold, 4))

print("ROC-AUC:", round(final_roc_auc, 4))

print("F1 Score:", round(final_f1, 4))

print("Precision:", round(final_precision, 4))

print("Recall:", round(final_recall, 4))

# ============================================================
# 11. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, test_pred)

print("\n========== CONFUSION MATRIX ==========")

print(cm)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        test_pred,
        target_names=["No Churn", "Churn"],
        zero_division=0
    )
)

print("\nTask 4 Final Evaluation Completed Successfully!")

# ============================================================
# 12. SAVE FINAL MODEL
# ============================================================

print("\n========== SAVING FINAL MODEL ==========")

model_artifact = {
    "model": final_pipeline,
    "threshold": business_threshold,
    "feature_columns": X_train.columns.tolist()
}

os.makedirs("models", exist_ok=True)

joblib.dump(
    model_artifact,
    "models/final_model.joblib"
)

print("Final model saved successfully!")
print("Location: models/final_model.joblib")
