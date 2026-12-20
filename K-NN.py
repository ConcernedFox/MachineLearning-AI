import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split as train
from sklearn.preprocessing import MinMaxScaler as scale
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plots
import seaborn as sea
from sklearn.preprocessing import LabelEncoder

Variable1 = pd.read_csv("/Users/puspendra/Machine Learning and AI/iris.csv")
Variable1.info()
Game = LabelEncoder()
Variable1["species"] = Game.fit_transform(Variable1["species"])
print(Variable1["species"])
Variable1.info()
VariableX = Variable1[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
VariableY = Variable1["species"]

Sketch = scale()
Sketch = Sketch.fit_transform(VariableX)
Xtrain, Xtest, Ytrain, Ytest = train(Sketch, VariableY, test_size = 0.15, random_state = 24)
Piano = KNeighborsClassifier(n_neighbors = 7)
Piano.fit(Xtrain, Ytrain)
Tesla = Piano.predict(Xtest)

Bose = confusion_matrix(Ytest, Tesla)
print(Bose)
Xbox = classification_report(Ytest, Tesla)
print(Xbox)

sea.heatmap(Bose, annot = True, fmt = "d")
plots.show()
