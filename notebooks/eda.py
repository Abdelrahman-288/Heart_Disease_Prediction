import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset again
file_path = "data/heart_disease.csv"
columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope',
    'ca', 'thal', 'target'
]
df = pd.read_csv(file_path, header=None, names=columns, na_values='?')

# Fill missing values (same as before)
df['ca'] = df['ca'].fillna(df['ca'].median())
df['thal'] = df['thal'].fillna(df['thal'].median())

# 1. Histogram of age
plt.figure(figsize=(6,4))
sns.histplot(df['age'], bins=20, kde=True)
plt.title("Age Distribution")
plt.show()

# 2. Correlation heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.show()

# 3. Boxplot of cholesterol vs target
plt.figure(figsize=(6,4))
sns.boxplot(x='target', y='chol', data=df)
plt.title("Cholesterol by Heart Disease")
plt.show()
