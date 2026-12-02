# Customer Churn Prediction – Final Project Report

## 1. Problem Statement
The objective of this project is to predict whether a telecom customer is likely to leave the company (churn). The model helps identify high-risk customers so that the business can take preventive retention actions.

## 2. Dataset
The project uses the Telco Customer Churn dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`).

The dataset contains customer information such as:
- Demographic details
- Internet and phone services
- Contract type
- Payment method
- Monthly and total charges
- Customer tenure

## 3. Methodology
- Performed data cleaning and feature engineering.
- Handled missing values using SimpleImputer.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.
- Used an XGBoost classifier with class imbalance handling through `scale_pos_weight`.
- Selected the business threshold using stratified cross-validation on training data.
- Saved the complete trained pipeline using Joblib.
- Generated predictions for new customer records using the saved model.

## 4. Final Model Results

**Selected Model:** XGBoost

**Business Threshold:** 0.5477

| Evaluation Metric | Result |
|---|---:|
| ROC-AUC | 0.8472 |
| F1 Score | 0.6350 |

**Confusion Matrix:**

```text
[[795 240]
 [ 86 288]]
```

The model was evaluated on the held-out test set.

For five sample new customers, the model predicted:
- 2 customers likely to churn.
- 3 customers likely to stay.

The prediction probabilities and classifications were saved in `results/predictions.csv`.

## 5. Limitations
- Predictions are based on historical customer data.
- Model performance may change when applied to new customer populations.
- The five sample predictions are for demonstration and do not establish real-world performance.
- The selected threshold involves a trade-off between precision and recall.

## 6. Recommendations
- Prioritize high-risk customers for retention campaigns.
- Offer suitable plans and service improvements to customers likely to churn.
- Monitor model performance regularly using new customer data.
- Retrain the model when sufficient updated data becomes available.

## Conclusion
The XGBoost model successfully identifies customers with a higher likelihood of churn. The trained model was saved using Joblib, and a reusable prediction script was developed to generate predictions for new customers.