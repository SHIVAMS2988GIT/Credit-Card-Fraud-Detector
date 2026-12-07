# Credit Card Fraud Detection Pipeline

A Python machine learning pipeline demonstrating how to handle severe class imbalance in binary classification using **SMOTE** (Synthetic Minority Over-sampling Technique) and **Logistic Regression**.

## Overview
Fraud detection datasets are typically highly imbalanced, making standard accuracy misleading. This script simulates a 5,000-transaction dataset with a 2% fraud rate and demonstrates a leakage-free workflow: splitting the data first, applying SMOTE strictly to the training set, and evaluating on the original imbalanced test set.

## Key Steps
1. **Synthetic Imbalanced Dataset:** Generates 5,000 samples across 10 features with a 98:2 legitimate-to-fraud class ratio.
2. **Stratified Train-Test Split:** Reserves 25% of the original imbalanced data for realistic evaluation (`stratify=y`).
3. **Class Imbalance Handling:** Applies `SMOTE` only to the training split to prevent data leakage.
4. **Model Training:** Trains a baseline `LogisticRegression` classifier (`max_iter=1000`).
5. **Evaluation:** Outputs Accuracy, Confusion Matrix, and a full Classification Report (Precision, Recall, and F1-Score for both classes).

## Tech Stack
- **Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn, `imbalanced-learn` (SMOTE)

## How to Run Locally

1. Clone the repository:
   ```bash
   git clone [https://github.com/SHIVAMS2988GIT/Credit-Card-Fraud-Detector.git](https://github.com/SHIVAMS2988GIT/Credit-Card-Fraud-Detector.git)
   cd Credit-Card-Fraud-Detector
