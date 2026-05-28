# Car Price Prediction - UI Deployment

This project provides a web-based UI to interact with the trained Linear Regression model for car price prediction.

## Files

- **car_price_prediction.py** - Original model training script
- **train_and_save_model.py** - Script to save the trained model and feature names
- **app.py** - Streamlit web application UI
- **requirements.txt** - Python dependencies

## Setup Instructions

### Step 1: Install Dependencies
Open PowerShell in the project directory and run:
```powershell
pip install -r requirements.txt
```

### Step 2: Train and Save the Model
Run the model training script (make sure your `car data.csv` is in the same directory):
```powershell
python train_and_save_model.py
```

This will create:
- `linear_regression_model.pkl` - The trained model
- `feature_names.pkl` - Feature names for the model

### Step 3: Launch the Streamlit App
```powershell
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

## Demo

### Input Form
![Input Form](images/demo1.png)

### Prediction Result
![Prediction Result](images/demo2.png)

## How to Use

1. **Enter Car Details** - Fill in the following information:
   - Year (2000-2024)
   - Present Price (in Lakhs)
   - KMs Driven
   - Number of Previous Owners
   - Fuel Type (Petrol/Diesel/CNG)
   - Seller Type (Dealer/Individual)
   - Transmission (Manual/Automatic)

2. **Click "Predict Price"** - The model will predict the selling price

3. **View Results** - See the predicted price and comparison with present price

## Model Features

The Linear Regression model uses the following features:
- Year
- Present_Price
- Kms_Driven
- Owner
- Fuel_Type (0=Petrol, 1=Diesel, 2=CNG)
- Seller_Type (0=Dealer, 1=Individual)
- Transmission (0=Manual, 1=Automatic)

## Troubleshooting

**Error: "Model files not found"**
- Make sure you've run `train_and_save_model.py` first
- Ensure `car data.csv` is in the same directory

**Port already in use:**
```powershell
streamlit run app.py --server.port 8502
```

## Requirements

- Python 3.7+
- pandas
- scikit-learn
- streamlit
- numpy
