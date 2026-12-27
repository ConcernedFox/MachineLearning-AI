import pandas as pd
import numpy as np
import matplotlib.pyplot as plots

Variable1 = pd.read_csv("/Users/puspendra/Machine Learning and AI/california_housing_train.csv")
Variable1.info()
Input = Variable1[["MedInc","HouseAge","AveRooms","AveBedrms","Population","AveOccup","Latitude","Longitude","RoomsPerHousehold"]]
Target = Variable1["MedHouseVal"]

from sklearn.model_selection import train_test_split as train
Xtrain, Xtest, Ytrain, Ytest = train(Input, Target, test_size = 0.15, random_state = 24)