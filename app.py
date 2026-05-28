import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Set page config
st.set_page_config(page_title="Car Price Prediction", layout="centered", initial_sidebar_state="expanded")

# Title and description
st.title("🚗 Car Price Prediction Model")
st.write("Enter car details below to predict the selling price")

# Load model and feature names
try:
    with open('linear_regression_model.pkl', 'rb') as file:
        model = pickle.load(file)
    with open('feature_names.pkl', 'rb') as file:
        feature_names = pickle.load(file)
except FileNotFoundError:
    st.error("Model files not found! Please run train_and_save_model.py first.")
    st.stop()

# Create input form
st.subheader("Input Car Details")

col1, col2 = st.columns(2)

inputs = {}

with col1:
    inputs['Year'] = st.number_input("Year", min_value=2000, max_value=2024, value=2015)
    inputs['Present_Price'] = st.number_input("Present Price (in Lakh)", min_value=0.0, value=5.0, step=0.1)
    inputs['Kms_Driven'] = st.number_input("KMs Driven", min_value=0, value=50000, step=1000)

with col2:
    inputs['Owner'] = st.selectbox("Previous Owners", options=[0, 1, 2, 3], help="Number of previous owners")
    inputs['Fuel_Type'] = st.selectbox("Fuel Type", options=[0, 1, 2], format_func=lambda x: ['Petrol', 'Diesel', 'CNG'][x])
    inputs['Seller_Type'] = st.selectbox("Seller Type", options=[0, 1], format_func=lambda x: ['Dealer', 'Individual'][x])

inputs['Transmission'] = st.selectbox("Transmission", options=[0, 1], format_func=lambda x: ['Manual', 'Automatic'][x])

# Create prediction
if st.button("🔮 Predict Price", use_container_width=True):
    try:
        # Prepare input data in the correct order
        input_data = []
        for feature in feature_names:
            if feature in inputs:
                input_data.append(inputs[feature])
        
        # Make prediction
        input_array = np.array([input_data])
        prediction = model.predict(input_array)[0]
        
        # Display result
        st.success("✅ Prediction Complete!")
        st.metric(
            label="Predicted Selling Price",
            value=f"₹ {prediction:.2f} Lakh",
            delta=f"₹ {prediction - inputs['Present_Price']:.2f} Lakh"
        )
        
        # Show input summary
        with st.expander("View Input Details"):
            input_df = pd.DataFrame({
                'Feature': feature_names,
                'Value': input_data
            })
            st.dataframe(input_df, use_container_width=True)
    
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")

# Footer
st.divider()
st.caption("Powered by Linear Regression Model | Car Price Prediction")
