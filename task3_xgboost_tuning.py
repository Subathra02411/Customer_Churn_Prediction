# ==========================================
# TASK 3: XGBOOST, TUNING AND MODEL COMPARISON
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from xgboost import XGBClassifier

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    roc_curve,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    precision_recall_curve
)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

print("\nTarget Distribution:")
print(df["Churn"].value_counts())

# ==========================================
# 2. DATA CLEANING
# ==========================================

# Remove customerID
df.drop(columns=["customerID"], inplace=True)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Check duplicates
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

# 1. Group customers based on tenure
df["tenure_group"] = pd.cut(
    df["tenure"],
    bins=[0, 12, 24, 48, 72],
    labels=["New", "Developing", "Established", "Loyal"],
    include_lowest=True
)

# 2. Count services used by each customer
service_columns = [
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies"
]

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

# 3. Protection services
df["has_protection"] = (
    (df["OnlineBackup"] == "Yes")
    | (df["DeviceProtection"] == "Yes")
).astype(int)

# 4. Support services
df["has_support"] = (
    (df["OnlineSecurity"] == "Yes")
    | (df["TechSupport"] == "Yes")
).astype(int)

# 5. Month-to-month contract
df["is_month_to_month"] = (
    df["Contract"] == "Month-to-month"
).astype(int)

# 6. Average historical monthly spending
df["spend_per_month"] = (
    df["TotalCharges"] /
    df["tenure"].replace(0, np.nan)
)

print("\nFeature Engineering Completed!")

print("New Features:")
print([
    "tenure_group",
    "service_count",
    "has_protection",
    "has_support",
    "is_month_to_month",
    "spend_per_month"
])

print("\nUpdated Dataset Shape:", df.shape)

# ==========================================
# 4. SEPARATE FEATURES AND TARGET
# ==========================================

# Input features
X = df.drop(columns=["Churn"])

# Target variable
y = df["Churn"].map({"No": 0, "Yes": 1})

print("\nFEATURES SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape)

print("\nTARGET DISTRIBUTION:")
print(y.value_counts())

print("\nTARGET MISSING VALUES:", y.isnull().sum())

# ==========================================
# 5. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING SHAPE:", X_train.shape)
print("TESTING SHAPE:", X_test.shape)

print("\nTRAIN TARGET DISTRIBUTION:")
print(y_train.value_counts())

print("\nTEST TARGET DISTRIBUTION:")
print(y_test.value_counts())


# ==========================================
# 6. PREPROCESSING PIPELINE
# ==========================================

# Identify numerical and categorical columns

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNUMERICAL FEATURES:")
print(numeric_features)

print("\nCATEGORICAL FEATURES:")
print(categorical_features)


# Numerical preprocessing

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)


# Categorical preprocessing

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)


# Combine numerical and categorical preprocessing

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("\nPreprocessing pipeline created successfully!")


# ==========================================
# 7. TRAIN THREE BASELINE MODELS
# ==========================================

# Calculate class imbalance ratio for XGBoost

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print("\nSCALE POSITIVE WEIGHT:", round(scale_pos_weight, 2))


# Define three classification models

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}


# Store trained pipelines and evaluation results

trained_models = {}
baseline_results = []


# Train and evaluate each model

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    # Train model
    model_pipeline.fit(X_train, y_train)

    # Predict probabilities
    y_proba = model_pipeline.predict_proba(X_test)[:, 1]

    # Predict class labels using default threshold
    y_pred = (y_proba >= 0.5).astype(int)

    # Calculate evaluation metrics
    roc_auc = roc_auc_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)

    # Store trained model
    trained_models[model_name] = model_pipeline

    # Store results
    baseline_results.append({
        "Model": model_name,
        "ROC-AUC": roc_auc,
        "F1 Score": f1
    })

    print("ROC-AUC:", round(roc_auc, 4))
    print("F1 Score:", round(f1, 4))


# Display baseline comparison

baseline_df = pd.DataFrame(baseline_results)

print("\n========== BASELINE MODEL COMPARISON ==========")
print(baseline_df.to_string(index=False))

print("\nAll three baseline models trained successfully!")


# ==========================================
# 8. HYPERPARAMETER TUNING
# ==========================================

# Stratified 5-Fold Cross Validation

cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# Define models and their hyperparameter search spaces

tuning_models = {

    "Logistic Regression": {

        "model": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "params": {
            "classifier__C": [0.01, 0.1, 1, 10, 100]
        }
    },


    "XGBoost": {

        "model": XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1
        ),

        "params": {
            "classifier__n_estimators": [100, 200, 300, 400],
            "classifier__max_depth": [3, 4, 5, 6],
            "classifier__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
            "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            "classifier__min_child_weight": [1, 3, 5],
            "classifier__gamma": [0, 0.1, 0.2]
        }
    }
}


# Store tuning results

best_models = {}
tuning_results = []


# Perform RandomizedSearchCV

for model_name, config in tuning_models.items():

    print(f"\n========== TUNING {model_name} ==========")

    # Create pipeline

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", config["model"])
        ]
    )

    # Randomized search

    random_search = RandomizedSearchCV(
        estimator=model_pipeline,
        param_distributions=config["params"],
        n_iter=15,
        scoring="roc_auc",
        cv=cv_strategy,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    # Fit using training data only

    random_search.fit(X_train, y_train)

    # Store best model

    best_models[model_name] = random_search.best_estimator_

    # Update trained models with tuned versions

    trained_models[model_name] = random_search.best_estimator_

    # Store results

    tuning_results.append({
        "Model": model_name,
        "Best ROC-AUC": random_search.best_score_,
        "Best Parameters": random_search.best_params_
    })

    print("\nBest ROC-AUC:", round(random_search.best_score_, 4))
    print("Best Parameters:")
    print(random_search.best_params_)


# Display tuning summary

tuning_df = pd.DataFrame(tuning_results)

print("\n========== HYPERPARAMETER TUNING SUMMARY ==========")

for result in tuning_results:
    print("\nModel:", result["Model"])
    print("Best ROC-AUC:", round(result["Best ROC-AUC"], 4))
    print("Best Parameters:", result["Best Parameters"])

print("\nHyperparameter tuning completed successfully!")


# ==========================================
# 9. FINAL MODEL COMPARISON
# ==========================================

final_results = []

plt.figure(figsize=(10, 7))

# Evaluate all three models

for model_name, model_pipeline in trained_models.items():

    print(f"\nEvaluating {model_name}...")

    # Predict churn probabilities
    y_proba = model_pipeline.predict_proba(X_test)[:, 1]

    # Predict classes using default threshold 0.5
    y_pred = (y_proba >= 0.5).astype(int)

    # Calculate metrics
    roc_auc = roc_auc_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)

    # Store results
    final_results.append({
        "Model": model_name,
        "ROC-AUC": roc_auc,
        "F1 Score": f1,
        "Precision": precision,
        "Recall": recall
    })

    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)

    # Plot ROC curve
    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC = {roc_auc:.4f})"
    )

    print("ROC-AUC:", round(roc_auc, 4))
    print("F1 Score:", round(f1, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))


# Create comparison table

final_comparison_df = pd.DataFrame(final_results)

final_comparison_df = final_comparison_df.sort_values(
    by="ROC-AUC",
    ascending=False
)

print("\n========== FINAL MODEL COMPARISON ==========")
print(final_comparison_df.to_string(index=False))

# Save comparison table
import os

os.makedirs("charts", exist_ok=True)

final_comparison_df.to_csv(
    "charts/model_comparison.csv",
    index=False
)


# Complete ROC chart

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison - Customer Churn Prediction")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "charts/roc_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nModel comparison table saved successfully!")
print("ROC comparison chart saved successfully!")


# ============================================================
# 10. BUSINESS-BASED THRESHOLD SELECTION
# ============================================================

from sklearn.model_selection import cross_val_predict

print("\n========== BUSINESS-BASED THRESHOLD SELECTION ==========")

# Use the tuned XGBoost model
xgb_best_model = best_models["XGBoost"]

# Generate out-of-fold probabilities using training data
oof_proba = cross_val_predict(
    xgb_best_model,
    X_train,
    y_train,
    cv=cv_strategy,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

# Calculate precision and recall at different thresholds
precision_values, recall_values, thresholds = precision_recall_curve(
    y_train,
    oof_proba
)

# Find thresholds where recall is at least 75%
valid_indices = np.where(recall_values[:-1] >= 0.75)[0]

if len(valid_indices) == 0:
    print("No threshold found that achieves 75% recall.")
else:
    # Select the threshold with the highest precision
    best_idx = valid_indices[
        np.argmax(precision_values[valid_indices])
    ]

    business_threshold = thresholds[best_idx]

    print(f"Selected Business Threshold: {business_threshold:.4f}")
    print(f"Training Validation Precision: {precision_values[best_idx]:.4f}")
    print(f"Training Validation Recall: {recall_values[best_idx]:.4f}")

    # Apply selected threshold to the untouched test data
    test_proba = xgb_best_model.predict_proba(X_test)[:, 1]

    test_pred_business = (
        test_proba >= business_threshold
    ).astype(int)

    # Evaluate final test predictions
    print("\n========== FINAL TEST RESULTS ==========")

    print(
        "Precision:",
        precision_score(y_test, test_pred_business)
    )

    print(
        "Recall:",
        recall_score(y_test, test_pred_business)
    )

    print(
        "F1 Score:",
        f1_score(y_test, test_pred_business)
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_pred_business))

    print("\nClassification Report:")
    print(classification_report(y_test, test_pred_business))

    # ============================================================
# 11. XGBOOST FEATURE IMPORTANCE ANALYSIS
# ============================================================

print("\n========== XGBOOST FEATURE IMPORTANCE ==========")

# Get the tuned XGBoost classifier
xgb_classifier = best_models["XGBoost"].named_steps["classifier"]

# Get feature names after preprocessing
feature_names = (
    best_models["XGBoost"]
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

# Extract feature importance scores
importance_scores = xgb_classifier.feature_importances_

# Create feature importance DataFrame
feature_importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_scores
})

# Sort features by importance
feature_importance_df = feature_importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Select Top 5 features
top_5_features = feature_importance_df.head(5)

print("\nTOP 5 IMPORTANT FEATURES:")
print(top_5_features.to_string(index=False))

# Plot feature importance
plt.figure(figsize=(10, 6))

sns.barplot(
    data=top_5_features,
    x="Importance",
    y="Feature"
)

plt.title("Top 5 Important Features - XGBoost Customer Churn")
plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    "charts/top5_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nTop 5 feature importance chart saved successfully!")







