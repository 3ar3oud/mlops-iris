import pandas as pd
import mlflow
import mlflow.sklearn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Configuration MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

app = FastAPI(title="Iris MLOps API - V1/V2")

MODEL_NAME = "iris-optuna"
MODEL_ALIAS = "production"

# Mapping des noms de classes Iris
IRIS_CLASSES = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}

def load_model_production():
    try:
        # Charge dynamiquement le modèle marqué 'production'
        model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
        return mlflow.sklearn.load_model(model_uri)
    except Exception as e:
        print(f"Erreur de chargement du modèle : {e}")
        return None

class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/")
def home():
    return {"status": "Online", "model": MODEL_NAME, "alias": MODEL_ALIAS}

@app.post("/predict")
def predict(data: IrisInput):
    model = load_model_production()
    
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non trouvé en production dans MLflow.")

    # Préparation des données pour le modèle
    df = pd.DataFrame([data.dict()]).rename(columns={
        "sepal_length": "sepal length (cm)",
        "sepal_width": "sepal width (cm)",
        "petal_length": "petal length (cm)",
        "petal_width": "petal width (cm)"
    })
    
    # Prédiction numérique (0, 1 ou 2)
    prediction_id = int(model.predict(df)[0])
    
    # Transformation en nom de fleur
    flower_name = IRIS_CLASSES.get(prediction_id, "Inconnu")

    return {
        "prediction_id": prediction_id,
        "species": flower_name,
        "model_alias": MODEL_ALIAS
    }