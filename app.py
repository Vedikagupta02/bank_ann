import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
import pickle

# load the model
model = tf.keras.models.load_model('model.h5')

# load encoders and scaler
with open('LabelEncoderGender.pkl', 'rb') as f:
    LabelEncoderGender = pickle.load(f)

with open('OneHotEncoderGeo.pkl', 'rb') as f:
    OneHotEncoderGeo = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# streamlit app
st.title("Customer Churn Prediction")

# user input
geography = st.selectbox("Geography", OneHotEncoderGeo.categories_[0])
gender = st.selectbox("Gender", LabelEncoderGender.classes_)
age = st.slider("Age", 18, 92, 30)
tenure = st.slider("Tenure", 0, 10, 5)
balance = st.number_input("Balance", 0.0, 250000.0, 10000.0)
credit_score = st.slider("Credit Score", 350, 850, 600)
num_of_products = st.slider("Number of Products", 1, 4, 1)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])
estimated_salary = st.number_input("Estimated Salary", 0.0, 200000.0, 50000.0)

input_data = pd.DataFrame({
    'Gender': [LabelEncoderGender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'CreditScore': [credit_score],
    'EstimatedSalary': [estimated_salary],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'Geography': [geography]
})

# one hot encode geo
geo_df = pd.DataFrame(
    OneHotEncoderGeo.transform(input_data[['Geography']]),
    columns=OneHotEncoderGeo.get_feature_names_out(['Geography'])
)

# concat and drop original Geography
final_df = pd.concat([input_data.drop(['Geography'], axis=1), geo_df], axis=1)

# Debug: print expected feature names and input columns
st.write("Scaler expects columns:", scaler.feature_names_in_)
st.write("Your input columns:", final_df.columns.tolist())

# Ensure columns are in the same order as during training
final_df = final_df.loc[:, scaler.feature_names_in_]

# scale
scaled_data = scaler.transform(final_df)

# predict churn
pred = model.predict(scaled_data)
pred_prob = pred[0][0]

if pred_prob > 0.5:
    st.write("The customer will leave the bank")
else:
    st.write("The customer will not leave the bank")