import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split as train
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plots
import seaborn as sea

Variable1 = pd.read_csv("/Users/puspendra/Machine Learning and AI/bank_notes.csv")
Variable1.info()
VariableX = Variable1[["variance","skewness","curtosis","entropy"]]
VariableY = Variable1["Target"]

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
