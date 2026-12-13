import pandas as pd
import numpy as np

Variable1 = pd.read_csv("/Users/puspendra/Machine Learning and AI/iris.csv")
Variable1.info()
Variable1["species"] = Variable1["species"].replace({"setosa":1, "versicolor":2, "virginica":3})
Variable1.info()
VariableX = Variable1[["sepal_length", "sepal_width", "petal_length", "petal_width"]]