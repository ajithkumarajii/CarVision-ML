import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Lasso
from sklearn.model_selection import train_test_split
from sklearn import metrics

data = pd.read_csv("/content/car data.csv")
data.head()

data.shape

data.info()

data.isnull().sum()

data.Fuel_Type.value_counts()
data.Seller_Type.value_counts()
data.Transmission.value_counts()

data.replace({'Fuel_Type':{'Petrol':0, 'Diesel':1, 'CNG':2}}, inplace=True)
data.replace({'Seller_Type':{'Dealer':0, 'Individual':1}}, inplace=True)
data.replace({'Transmission':{'Manual':0, 'Automatic':1}}, inplace=True)

data.head()

x = data.drop(['Car_Name', 'Selling_Price'], axis=1)
y = data['Selling_Price']

x.head()

y.head()

X_train, X_test, Y_train, Y_test = train_test_split(x, y, test_size=0.1, random_state=2)

linear_reg_model = LinearRegression()

linear_reg_model.fit(X_train, Y_train)

train_prediction = linear_reg_model.predict(X_train)

R_score = metrics.r2_score(Y_train, train_prediction)
print("R_score: ", R_score)

test_prediction = linear_reg_model.predict(X_test)

R_score = metrics.r2_score(Y_test, test_prediction)
print("R_score: ", R_score)

lasso_reg_model = Lasso()

lasso_reg_model.fit(X_train, Y_train)

lasso_train_prediction = lasso_reg_model.predict(X_train)

lasso_rscore = metrics.r2_score(Y_train, lasso_train_prediction)
print("R_score: ", lasso_rscore)

