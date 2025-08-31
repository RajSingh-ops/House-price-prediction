import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import linear_model
from sklearn.metrics import mean_squared_error
df=pd.read_csv("homeprice.csv")
dk=pd.read_csv("test.csv")


#regression
reg=linear_model.LinearRegression()
reg.fit(df[['area']],df['price'])#reg requires 2d array

#y=mx+b b->intecept m->slope/regression coefficient
print(reg.coef_)
print(reg.intercept_)
#prediction
print(reg.predict(pd.DataFrame([[3300]],columns=['area'])))

plt.xlabel('house size in square feet')
plt.ylabel('cost(us$)')
plt.scatter(df.area,df.price, color='red',marker='+')
plt.scatter(dk.area,dk.price,color='yellow',marker='.')
plt.plot(df.area,reg.predict(df[['area']]),color='blue')
mse=mean_squared_error(dk.price,reg.predict(dk[['area']]))
print("error=",mse)
print("rmse error=",np.sqrt(mse))
plt.show()

a=int(input("enter the area of house(sq ft):"))
print("the predicted price would be:",reg.predict(pd.DataFrame([[a]],columns=['area'])))
