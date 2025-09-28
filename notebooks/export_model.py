import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import RandomizedSearchCV
import joblib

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

# Best SVM parameters from tuning
best_params = {'kernel': 'rbf', 'gamma': 0.01, 'C': 1}

# Train final model
svm = SVC(probability=True, random_state=42, **best_params)
svm.fit(X_train, y_train)

# Save the model + scaler
joblib.dump(svm, "models/final_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("✅ Model and scaler saved in models/ folder")
