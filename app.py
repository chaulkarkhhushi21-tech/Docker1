from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()
model = pickle.load(open(os.path.join(os.path.dirname(_file_), "model.pkl"), "rb"))

@app.get("/")
def home():
    return{"message": "ML model API is running"}

@app.post("/predict")
def predict(features: list[float]):
    return{"prediction": model.predict([features]).tolist()}