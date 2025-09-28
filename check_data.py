import pandas as pd

# Path to your dataset
file_path = "data/heart_disease.csv"

# Column names (the file has no headers, so we add them manually)
columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope',
    'ca', 'thal', 'target'
]

# Load dataset
df = pd.read_csv(file_path, header=None, names=columns, na_values='?')

# Show basic info
print("Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nMissing values:\n", df.isna().sum())
