import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, chi2, SelectKBest
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import seaborn as sns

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

X = df.drop('target', axis=1)
y = df['target']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 1. Random Forest Feature Importance
rf = RandomForestClassifier(random_state=42)
rf.fit(X, y)
importances = rf.feature_importances_
feat_imp = pd.DataFrame({'Feature': X.columns, 'Importance': importances})
feat_imp = feat_imp.sort_values(by='Importance', ascending=False)

plt.figure(figsize=(8,5))
sns.barplot(x='Importance', y='Feature', data=feat_imp, palette="viridis")
plt.title("Random Forest Feature Importance")
plt.show()

# 2. Recursive Feature Elimination (RFE) with Logistic Regression
model = LogisticRegression(max_iter=1000)
rfe = RFE(model, n_features_to_select=5)
rfe = rfe.fit(X_scaled, y)
print("\nTop 5 features by RFE:")
print(X.columns[rfe.support_].tolist())

# 3. Chi-Square Test
chi_selector = SelectKBest(score_func=chi2, k=5)
chi_selector.fit(X_scaled, y)
chi_scores = pd.DataFrame({'Feature': X.columns, 'Chi2 Score': chi_selector.scores_})
chi_scores = chi_scores.sort_values(by='Chi2 Score', ascending=False)

print("\nTop 5 features by Chi-Square:")
print(chi_scores.head(5))
