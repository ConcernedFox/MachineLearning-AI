import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split as train
from sklearn.preprocessing import MinMaxScaler as scale
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plots
import seaborn as sea

Variable1 = pd.read_csv("/Users/puspendra/Machine Learning and AI/winequality-red.csv")
Variable1.info()
VariableX = Variable1[["fixed acidity","volatile acidity","citric acid","residual sugar","chlorides","free sulfur dioxide","total sulfur dioxide","density","pH","sulphates","alcohol"]]
VariableY = Variable1["quality"]

Sketch = scale()
Sketch = Sketch.fit_transform(VariableX)
Xtrain, Xtest, Ytrain, Ytest = train(Sketch, VariableY, test_size = 0.15, random_state = 24)
Piano = KNeighborsClassifier(n_neighbors = 32)
Piano.fit(Xtrain, Ytrain)
Tesla = Piano.predict(Xtest)

Bose = confusion_matrix(Ytest, Tesla)
print(Bose)
Xbox = classification_report(Ytest, Tesla)
print(Xbox)

sea.heatmap(Bose, annot = True, fmt = "d")
plots.show()
