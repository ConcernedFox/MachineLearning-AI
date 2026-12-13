import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split as train
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

Variable1 = pd.read_csv("/Users/puspendra/Machine Learning and AI/car_evaluation3.csv")
Variable1.info()
print(Variable1.isnull())
print(Variable1.isnull().sum())
Game = LabelEncoder()
Variable1["1st"] = Game.fit_transform(Variable1["1st"])
Variable1["2nd"] = Game.fit_transform(Variable1["2nd"])
Variable1["3rd"] = Game.fit_transform(Variable1["3rd"])
Variable1["4th"] = Game.fit_transform(Variable1["4th"])
Variable1["5th"] = Game.fit_transform(Variable1["5th"])
Variable1["6th"] = Game.fit_transform(Variable1["6th"])
Variable1["7th"] = Game.fit_transform(Variable1["7th"])
print(Variable1.info())
VariableX = Variable1[["1st", "2nd", "3rd", "4th", "5th", "6th"]]
VariableY = Variable1["7th"]

Xtrain, Xtest, Ytrain, Ytest = train(VariableX, VariableY, test_size = 0.15, random_state = 24)
Sketch = LogisticRegression()
Sketch.fit(Xtrain, Ytrain)
Sketch.coef_
Sketch.intercept_
Tesla = Sketch.predict(Xtest)

Bose = confusion_matrix(Ytest, Tesla)
print(Bose)