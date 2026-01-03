import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

HousePDF = pd.read_csv('USA_Housing (1).csv')
print(HousePDF.head())
print(HousePDF.info())
print(HousePDF.describe())
print(HousePDF.columns)
sns.pairplot(HousePDF)
plt.show()
# sns.heatmap(HousePDF.corr(), annot=True)
# plt.show()
x = HousePDF[['Avg. Area Income', 'Avg. Area House Age', 'Avg. Area Number of Rooms', 'Avg. Area Number of Bedrooms', 'Area Population']]
y = HousePDF['Price']
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.4, random_state=101)
print(x_train)
print(x_test)
print(y_train)
print(y_test)
from sklearn.linear_model import LinearRegression
lm = LinearRegression()
lm.fit(x_train, y_train)
coeff_df = pd.DataFrame(lm.coef_,x.columns, columns=['Coefficient'])
print(coeff_df)
predictions = lm.predict(x_test)
plt.scatter(y_test, predictions)
plt.show()

