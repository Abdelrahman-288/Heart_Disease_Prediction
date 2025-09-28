import streamlit as st
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("models/final_model.pkl")
scaler = joblib.load("models/scaler.pkl")

st.title("❤️ Heart Disease Prediction App")
st.write("Enter patient details to predict heart disease risk.")

# Input fields
age = st.number_input("Age", min_value=20, max_value=100, value=50)
sex = st.selectbox("Sex", [0, 1])  # 0 = female, 1 = male
cp = st.selectbox("Chest Pain Type (cp)", [1, 2, 3, 4])
trestbps = st.number_input("Resting Blood Pressure", min_value=80, max_value=200, value=120)
chol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
restecg = st.selectbox("Resting ECG", [0, 1, 2])
thalach = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
exang = st.selectbox("Exercise Induced Angina", [0, 1])
oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
slope = st.selectbox("Slope of Peak Exercise ST Segment", [1, 2, 3])
ca = st.number_input("Number of Major Vessels (0-3)", min_value=0, max_value=3, value=0)
thal = st.selectbox("Thalassemia (thal)", [3, 6, 7])

# Collect inputs into DataFrame
input_data = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg,
                            thalach, exang, oldpeak, slope, ca, thal]],
                          columns=['age','sex','cp','trestbps','chol','fbs',
                                   'restecg','thalach','exang','oldpeak','slope','ca','thal'])

# Scale input
input_scaled = scaler.transform(input_data)

# Predict
if st.button("Predict"):
    prediction = model.predict(input_scaled)[0]
    prob = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.error(f"⚠️ High risk of Heart Disease (Probability: {prob:.2f})")
    else:
        st.success(f"✅ No Heart Disease (Probability: {prob:.2f})")
