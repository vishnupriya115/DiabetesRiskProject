import streamlit as st
import numpy as np
import pickle

# Load trained model
with open('diabetes_model.pkl', 'rb') as f:
    model = pickle.load(f)

st.title("Diabetes Prediction App")
st.write("Enter your health metrics below to predict the likelihood of diabetes.")

# Input fields
pregnancies = st.number_input('Pregnancies', min_value=0, step=1)
glucose = st.number_input('Glucose Level', min_value=0)
bp = st.number_input('Blood Pressure', min_value=0)
skin = st.number_input('Skin Thickness', min_value=0)
insulin = st.number_input('Insulin Level', min_value=0)
bmi = st.number_input('BMI', min_value=0.0, format="%.2f")
dpf = st.number_input('Diabetes Pedigree Function', min_value=0.0, format="%.3f")
age = st.number_input('Age', min_value=1, step=1)

# Prediction
if st.button("Predict"):
    input_data = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]])
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("High risk of Diabetes. Please consult a healthcare professional.")
    else:
        st.success("Low risk of Diabetes.")
