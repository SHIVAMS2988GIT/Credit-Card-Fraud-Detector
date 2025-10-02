# Credit Card Fraud Detection Model
# This script demonstrates a complete pipeline for building a machine learning model
# to detect fraudulent credit card transactions.

# --- 1. Import Necessary Libraries ---
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from imblearn.over_sampling import SMOTE

print("Libraries imported successfully.")

# --- 2. Generate Synthetic Data ---
# In a real-world scenario, you would load your dataset from a CSV file.
# For this example, we'll generate a synthetic dataset to make the script runnable.
# This mimics a typical transaction dataset with a severe class imbalance.

np.random.seed(42)  # for reproducibility
num_transactions = 5000
num_features = 10

# Generate features (e.g., transaction amount, time since last transaction, etc.)
X = pd.DataFrame(np.random.rand(num_transactions, num_features), 
                 columns=[f'feature_{i+1}' for i in range(num_features)])

# Generate a highly imbalanced target variable 'Class'
# 0 represents a legitimate transaction, 1 represents a fraudulent one.
y = pd.Series(np.zeros(num_transactions), name='Class')
fraud_indices = np.random.choice(X.index, size=int(num_transactions * 0.02), replace=False) # 2% are fraudulent
y.iloc[fraud_indices] = 1

data = pd.concat([X, y], axis=1)
print("Synthetic dataset generated successfully.")
print(f"Dataset shape: {data.shape}")
print("\nClass distribution in the original dataset:")
print(data['Class'].value_counts())
print("-" * 50)

# --- 3. Data Preprocessing & Feature Engineering ---
# In a real project, this is where you would handle missing values, scale features,
# and create new ones. Our synthetic data is already clean.

X = data.drop('Class', axis=1)
y = data['Class']

# --- 4. Handle Class Imbalance with SMOTE ---
# SMOTE (Synthetic Minority Over-sampling Technique) is crucial here.
# It creates synthetic samples of the minority class (fraud) to balance the dataset,
# which helps the model learn the patterns of fraud more effectively.

print("Applying SMOTE to balance the dataset...")
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

print("\nClass distribution after applying SMOTE:")
print(pd.Series(y_resampled).value_counts())
print("-" * 50)


# --- 5. Split Data into Training and Testing Sets ---
# We split the *resampled* data for training and use the original (imbalanced) test set
# for a realistic evaluation. First, we split the original data to get a test set.
X_train_orig, X_test, y_train_orig, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

# Now, we apply SMOTE only on the original training data
smote_train = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote_train.fit_resample(X_train_orig, y_train_orig)


print("Data split into training and testing sets.")
print(f"Training set size: {X_train_resampled.shape[0]} samples (after SMOTE)")
print(f"Testing set size: {X_test.shape[0]} samples")
print("-" * 50)


# --- 6. Train the Machine Learning Model ---
# As per the project description, we'll use Logistic Regression.
# This model is a good baseline for classification tasks.

print("Training the Logistic Regression model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train_resampled, y_train_resampled)
print("Model training complete.")
print("-" * 50)


# --- 7. Make Predictions and Evaluate the Model ---
# Now we use the trained model to make predictions on the unseen test data.

print("Making predictions on the test set...")
y_pred = model.predict(X_test)

# Evaluation is key. We look at several metrics, especially recall for the fraud class.
print("\n--- Model Evaluation Results ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nConfusion Matrix:")
# A confusion matrix shows True Positives, False Positives, True Negatives, False Negatives
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
# Precision: Out of all positive predictions, how many were correct?
# Recall: Out of all actual positive cases, how many did the model identify? (VERY IMPORTANT FOR FRAUD)
# F1-Score: The harmonic mean of precision and recall.
print(classification_report(y_test, y_pred, target_names=['Legitimate (0)', 'Fraudulent (1)']))
print("-" * 50)

print("Script finished.")
