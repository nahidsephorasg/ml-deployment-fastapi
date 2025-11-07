from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import joblib
import uvicorn


app = FastAPI(
    title="Iris Flower Prediction API",
    description="API for predicting Iris flower species using a trained Random Forest model.",
    version="1.0.0",
)


model = joblib.load("iris_model.joblib")


class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

    class Config:
        schema_extra = {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        }


class IrisRespone(BaseModel):
    predicted_species: str
    probabilities: float


SPECIES = {0: "setosa", 1: "versicolor", 2: "virginica"}


@app.get("/")
async def read_root():
    return {"message": "Welcome to the Iris Flower Prediction API!"}



@app.post("/predict", response_model=IrisRespone)
async def predict_iris_species(input_data: IrisInput):
    try:
        data = np.array(
            [
                input_data.sepal_length,
                input_data.sepal_width,
                input_data.petal_length,
                input_data.petal_width,
            ]
        ).reshape(1, -1)

        prediction = model.predict(data)[0]
        probabilities = model.predict_proba(data).max()

        return IrisRespone(
            predicted_species=SPECIES[prediction], probabilities=probabilities
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)