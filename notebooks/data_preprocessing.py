import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load dataset
file_path = "data/heart_disease.csv"
columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope',
    'ca', 'thal', 'target'
]
df = pd.read_csv(file_path, header=None, names=columns, na_values='?')

# 1. Handle missing values (fill with median)
df['ca'] = df['ca'].fillna(df['ca'].median())
df['thal'] = df['thal'].fillna(df['thal'].median())

print("Missing values after filling:\n", df.isna().sum())

# 2. Separate features & target
X = df.drop('target', axis=1)
y = df['target']

# 3. Scale numeric features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nScaled feature sample (first row):\n", X_scaled[0])
