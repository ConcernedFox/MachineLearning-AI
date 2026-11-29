import pandas as pd
import numpy as np
import matplotlib.pyplot as plots

Variable1 = pd.read_csv("/Users/puspendra/Machine Learning and AI/HousingData.csv")
Variable1.info()
Variable1["ZN"] = Variable1["ZN"].fillna(Variable1["ZN"].mean())
Variable1["INDUS"] = Variable1["INDUS"].fillna(Variable1["INDUS"].mean())
Variable1["AGE"] = Variable1["AGE"].fillna(Variable1["AGE"].mean())
Variable1.info()
Input = Variable1[["ZN", "INDUS", "RM", "AGE", "TAX"]]
Target = Variable1["MEDV"]
# Input = Variable1[["AGE", "TAX"]]
from sklearn.model_selection import train_test_split as train
Xtrain, Xtest, Ytrain, Ytest = train(Input, Target, test_size = 0.15, random_state = 24)
from sklearn.preprocessing import PolynomialFeatures
Sketch = PolynomialFeatures(degree = 2)
XtrainPoly = Sketch.fit_transform(Xtrain)
XtestPoly = Sketch.fit_transform(Xtest)
print(XtrainPoly[0:3])
print(Xtest[0:3])

from sklearn.linear_model import LinearRegression
Tissue = LinearRegression()
Tissue.fit(XtrainPoly, Ytrain)
print(Tissue.coef_)
print(Tissue.intercept_)
Number = Tissue.predict(XtestPoly)
print(Number)

from sklearn.metrics import root_mean_squared_error
X5 = root_mean_squared_error(Ytest, Number)
print(X5)


# List = [1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 73, 77, 81]
# ArrayX = np.array(List)

# ArrayY = ArrayX**2 + 5

# plots.scatter(ArrayX, ArrayY, color = "red")
# plots.plot(ArrayX, ArrayY, color = "red")
# plots.show()
