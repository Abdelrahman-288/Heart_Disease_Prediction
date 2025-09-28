import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

# Load dataset
file_path = "data/heart_disease.csv"
columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope',
    'ca', 'thal', 'target'
]
df = pd.read_csv(file_path, header=None, names=columns, na_values='?')

# Fill missing values
df['ca'] = df['ca'].fillna(df['ca'].median())
df['thal'] = df['thal'].fillna(df['thal'].median())

# Convert to binary classification
df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)

X = df.drop('target', axis=1)
y = df['target']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# -----------------------------
# 1. Random Forest Tuning
# -----------------------------
rf = RandomForestClassifier(random_state=42)

param_grid_rf = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 5, 10, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_rf = GridSearchCV(rf, param_grid_rf, cv=5, scoring='accuracy', n_jobs=-1)
grid_rf.fit(X_train, y_train)

print("\nBest Random Forest Params:", grid_rf.best_params_)
print("Best Random Forest Accuracy:", grid_rf.best_score_)

# Test set evaluation
y_pred_rf = grid_rf.best_estimator_.predict(X_test)
print("\nRandom Forest Test Report:\n", classification_report(y_test, y_pred_rf))

# -----------------------------
# 2. SVM Tuning
# -----------------------------
svm = SVC(probability=True, random_state=42)

param_grid_svm = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 0.01, 0.001],
    'kernel': ['rbf', 'linear']
}

rand_svm = RandomizedSearchCV(svm, param_distributions=param_grid_svm, n_iter=6, cv=5, scoring='accuracy', random_state=42, n_jobs=-1)
rand_svm.fit(X_train, y_train)

print("\nBest SVM Params:", rand_svm.best_params_)
print("Best SVM Accuracy:", rand_svm.best_score_)

# Test set evaluation
y_pred_svm = rand_svm.best_estimator_.predict(X_test)
print("\nSVM Test Report:\n", classification_report(y_test, y_pred_svm))
