import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split as train
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plots
import seaborn as sea

Variable1 = pd.read_csv("/Users/puspendra/Machine Learning and AI/titanic(2).csv")
Variable1.info()
print(Variable1.isnull())
print(Variable1.isnull().sum())
Variable1["Sex"] = Variable1["Sex"].replace({"male":1,"female":2})
print(Variable1["Sex"])
VariableX = Variable1[["Pclass", "Sex", "Age", "Fare"]]
VariableY = Variable1["Survived"]

Xtrain, Xtest, Ytrain, Ytest = train(VariableX, VariableY, test_size = 0.15, random_state = 24)
Sketch = LogisticRegression()
Sketch.fit(Xtrain, Ytrain)
Sketch.coef_
Sketch.intercept_
Tesla = Sketch.predict(Xtest)

Bose = confusion_matrix(Ytest, Tesla)
print(Bose)
Piano = classification_report(Ytest, Tesla)
print(Piano)

sea.heatmap(Bose, annot = True, fmt = "d")
plots.show()