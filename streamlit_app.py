import streamlit as st
import numpy as np
import joblib
import os

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


# =========================================
# Page Config
# =========================================
st.set_page_config(
    page_title="Breast Cancer Prediction",
    layout="centered"
)


# =========================================
# Load Dataset
# =========================================
data = load_breast_cancer()
X = data.data
y = data.target
feature_names = data.feature_names


# =========================================
# Train & Save Model (If Not Exists)
# =========================================
MODEL_FILE = "breast_cancer_model.pkl"

if not os.path.exists(MODEL_FILE):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    )

    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test))

    joblib.dump(model, MODEL_FILE)

else:
    model = joblib.load(MODEL_FILE)


# =========================================
# UI
# =========================================
st.title("🩺 Breast Cancer Prediction System")
st.write("Decision Tree Model using Streamlit & Joblib")

st.markdown("---")


# =========================================
# Input Section
# =========================================
st.subheader("Enter Patient Medical Values")

user_input = []

for feature in feature_names:
    value = st.number_input(
        label=feature,
        min_value=0.0,
        format="%.4f"
    )
    user_input.append(value)


# =========================================
# Prediction
# =========================================
if st.button("Predict Cancer"):
    input_array = np.array(user_input).reshape(1, -1)
    prediction = model.predict(input_array)

    if prediction[0] == 0:
        st.error("🔴 Prediction: Malignant (Cancer Detected)")
    else:
        st.success("🟢 Prediction: Benign (No Cancer Detected)")
