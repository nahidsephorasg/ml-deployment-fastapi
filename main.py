from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import numpy as np
import joblib
import uvicorn
from typing import Dict


app = FastAPI(
    title="Iris Flower Prediction API",
    description="API for predicting Iris flower species using a trained Random Forest model.",
    version="1.0.0",
)

# Load model at startup
try:
    model = joblib.load("iris_model.joblib")
except FileNotFoundError:
    model = None
    print("Warning: Model file not found. API will return errors on predictions.")


class IrisInput(BaseModel):
    """Input model for iris flower measurements."""
    sepal_length: float = Field(..., ge=0, le=10, description="Sepal length in cm")
    sepal_width: float = Field(..., ge=0, le=10, description="Sepal width in cm")
    petal_length: float = Field(..., ge=0, le=10, description="Petal length in cm")
    petal_width: float = Field(..., ge=0, le=10, description="Petal width in cm")

    class Config:
        json_schema_extra = {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        }


class IrisResponse(BaseModel):
    """Response model for iris flower prediction."""
    predicted_species: str = Field(..., description="Predicted iris species")
    probabilities: Dict[str, float] = Field(..., description="Probability for each species")
    confidence: float = Field(..., ge=0, le=1, description="Confidence of the prediction")


SPECIES = {0: "setosa", 1: "versicolor", 2: "virginica"}


@app.get("/")
async def read_root():
    """Root endpoint with API information."""
    return {
        "message": "Welcome to the Iris Flower Prediction API!",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict", response_model=IrisResponse)
async def predict_iris_species(input_data: IrisInput):
    """
    Predict the iris flower species based on measurements.
    
    Args:
        input_data: Iris flower measurements
        
    Returns:
        Predicted species with probabilities
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please ensure iris_model.joblib exists."
        )
    
    try:
        # Prepare input data
        data = np.array([
            input_data.sepal_length,
            input_data.sepal_width,
            input_data.petal_length,
            input_data.petal_width,
        ]).reshape(1, -1)

        # Make prediction
        prediction = model.predict(data)[0]
        probabilities_array = model.predict_proba(data)[0]
        
        # Create probability dictionary
        probabilities_dict = {
            SPECIES[i]: float(prob) for i, prob in enumerate(probabilities_array)
        }
        
        # Get confidence (max probability)
        confidence = float(probabilities_array.max())

        return IrisResponse(
            predicted_species=SPECIES[prediction],
            probabilities=probabilities_dict,
            confidence=confidence
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)