from sklearn.linear_model import LinearRegression
import numpy as np
import pickle
import os

model = LinearRegression().fit(np.array([[1],[2],[3],[4],[5]]), np.array([2,4,6,8,10]))
with open(os.path.join(os.path.dirname(__file__),"model.pkl"),"wb") as f:
    pickle.dump(model,f)
print("Model saved")