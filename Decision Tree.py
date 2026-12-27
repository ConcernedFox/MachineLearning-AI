import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split as train
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sea
import matplotlib.pyplot as plots

Variable1 = pd.read_csv("/Users/puspendra/Machine Learning and AI/car.csv")
Game = LabelEncoder()
Variable1["sales"] = Game.fit_transform(Variable1["sales"])
Variable1["maintainance"] = Game.fit_transform(Variable1["maintainance"])
Variable1["doors"] = Game.fit_transform(Variable1["doors"])
Variable1["persons"] = Game.fit_transform(Variable1["persons"])
Variable1["boot_space"] = Game.fit_transform(Variable1["boot_space"])
Variable1["safety"] = Game.fit_transform(Variable1["safety"])
Variable1["class"] = Game.fit_transform(Variable1["class"])
VariableX = Variable1[["sales", "maintainance", "doors", "persons", "boot_space", "safety"]]
VariableY = Variable1["class"]

Xtrain, Xtest, Ytrain, Ytest = train(VariableX, VariableY, test_size = 0.15, random_state = 24)
Sketch = DecisionTreeClassifier()
Sketch.fit(Xtrain, Ytrain)
Tesla = Sketch.predict(Xtest)

Bose = confusion_matrix(Ytest, Tesla)
print(Bose)
Piano = classification_report(Ytest, Tesla)
print(Piano)

sea.heatmap(Bose, annot = True, fmt = "d")
plots.show()
