import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
import numpy as np

app = FastAPI(title="ML Deployment API")

# Zadanie 5: Pobieranie zmiennej środowiskowej z konfiguracji chmury
# jeśli zmienna nie jest ustawiona w systemie używamy wartości domyślnej
app_version = os.getenv("APP_VERSION", "v1.0-default")

# inicjalizacja modelu (tak jak na poprzednich laboratoriach)
iris = load_iris()
X, y = iris.data, iris.target
model = LogisticRegression(max_iter=200)
model.fit(X, y)


class IrisData(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.get("/")
def read_root():
    return {
        "message": "API działa w chmurze!",
        "version": app_version  # demonstracja użycia
    }


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: IrisData):
    try:
        features = np.array([[
            data.sepal_length,
            data.sepal_width,
            data.petal_length,
            data.petal_width
        ]])
        prediction = model.predict(features)
        predicted_class = int(prediction[0])

        return {
            "prediction": predicted_class,
            "class_name": iris.target_names[predicted_class]
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))