# Customer Churn Prediction

## Week 2 – Day 5 (27-11-2026)
### Machine Learning Project – Task 1: Data and Exploratory Data Analysis

## Project Overview
This project focuses on predicting customer churn using the IBM Telco Customer Churn dataset.

Customer churn refers to customers discontinuing the services offered by a company.

The objective is to understand customer behaviour, identify important factors associated with churn, and prepare the dataset for machine learning modelling.

## Dataset
- Dataset: IBM Telco Customer Churn
- Target variable: Churn
- Problem type: Binary Classification

## Project Structure
- `data/` – Dataset storage
- `notebooks/` – Exploratory Data Analysis notebook
- `charts/` – Visualisations generated during EDA

## Task 1 – Requirements
1. Load and inspect the dataset.
2. Check shape, data types, missing values and duplicates.
3. Analyse target class distribution.
4. Perform Exploratory Data Analysis using five charts.
5. Split the data into 80% training and 20% testing.
6. Keep the test dataset untouched until final evaluation.
7. Document assumptions and select an optimisation metric.

## Evaluation Metric
F1-score will be considered as the primary optimisation metric because customer churn prediction requires balancing precision and recall.

ROC-AUC will also be considered as a supporting evaluation metric.

## Tools and Libraries
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook