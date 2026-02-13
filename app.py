import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load the model, scaler, and feature names
@st.cache_resource
def load_assets():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('feature_names.pkl', 'rb') as f:
        features = pickle.load(f)
    return model, scaler, features

model, scaler, features = load_assets()

# Define the class mapping
class_mapping = {
    0: 'A (Excellent)',
    1: 'B (Good)',
    2: 'C (Average)',
    3: 'D (Below Average)',
    4: 'F (Fail)'
}

st.set_page_config(page_title="Student Performance Predictor", layout="centered")

st.title("🎓 Student Performance Predictor")
st.write("Enter the student's details below to predict their Grade Class.")

# Create input fields
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=15, max_value=18, value=16)
    gender = st.selectbox("Gender", options=[0, 1], format_func=lambda x: "Male" if x == 0 else "Female")
    ethnicity = st.selectbox("Ethnicity", options=[0, 1, 2, 3], 
                             format_func=lambda x: ["Caucasian", "African American", "Asian", "Other"][x])
    parental_edu = st.selectbox("Parental Education", options=[0, 1, 2, 3, 4],
                                format_func=lambda x: ["None", "High School", "Some College", "Bachelor's", "Higher"][x])
    study_time = st.slider("Weekly Study Time (hours)", 0, 20, 10)
    absences = st.slider("Absences", 0, 30, 5)

with col2:
    tutoring = st.selectbox("Tutoring", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    parental_support = st.selectbox("Parental Support", options=[0, 1, 2, 3, 4],
                                    format_func=lambda x: ["None", "Low", "Moderate", "High", "Very High"][x])
    extracurricular = st.selectbox("Extracurricular Activities", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    sports = st.selectbox("Sports", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    music = st.selectbox("Music", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    volunteering = st.selectbox("Volunteering", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

# Prepare input for prediction
input_data = pd.DataFrame([[
    age, gender, ethnicity, parental_edu, study_time, absences, 
    tutoring, parental_support, extracurricular, sports, music, volunteering
]], columns=features)

# Scale the input
input_scaled = scaler.transform(input_data)

# Predict
if st.button("Predict Grade Class"):
    prediction = model.predict(input_scaled)[0]
    result = class_mapping.get(prediction, "Unknown")
    
    st.subheader(f"Predicted Grade Class: {result}")
    
    # Display probability
    probs = model.predict_proba(input_scaled)[0]
    prob_df = pd.DataFrame({
        'Grade Class': [class_mapping[i] for i in range(len(probs))],
        'Probability': probs
    })
    st.write("Prediction Probabilities:")
    st.bar_chart(prob_df.set_index('Grade Class'))
