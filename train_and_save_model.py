import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


data = pd.read_csv("car data.csv")

data.replace({'Fuel_Type':{'Petrol':0, 'Diesel':1, 'CNG':2}}, inplace=True)
data.replace({'Seller_Type':{'Dealer':0, 'Individual':1}}, inplace=True)
data.replace({'Transmission':{'Manual':0, 'Automatic':1}}, inplace=True)


x = data.drop(['Car_Name', 'Selling_Price'], axis=1)
y = data['Selling_Price']


X_train, X_test, Y_train, Y_test = train_test_split(x, y, test_size=0.1, random_state=2)


linear_reg_model = LinearRegression()
linear_reg_model.fit(X_train, Y_train)

with open('linear_regression_model.pkl', 'wb') as file:
    pickle.dump(linear_reg_model, file)

with open('feature_names.pkl', 'wb') as file:
    pickle.dump(x.columns.tolist(), file)

print("Model and feature names saved successfully!")
print(f"Features: {x.columns.tolist()}")
