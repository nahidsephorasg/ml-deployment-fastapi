# Iris Flower Prediction API

A FastAPI-based REST API for predicting Iris flower species using a trained Random Forest model.

## Features

- 🌸 Predict Iris flower species (setosa, versicolor, virginica)
- 📊 Get prediction probabilities for all species
- ✅ Input validation with range checks
- 🏥 Health check endpoint
- 📝 Interactive API documentation (Swagger UI)
- 🧪 Comprehensive test coverage

## Installation

1. **Clone the repository** (or navigate to the project directory)

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Ensure you have the trained model:**
   - The API expects a file named `iris_model.joblib` in the root directory
   - If you don't have this file, you'll need to train and save a model first

## Training the Model (Optional)

If you need to create the `iris_model.joblib` file:

```python
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load data
iris = load_iris()
X, y = iris.data, iris.target

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Save model
joblib.dump(model, "iris_model.joblib")
```

## Running the Application

### Development Mode

```bash
python main.py
```

Or using uvicorn directly:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Production Mode

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

The API will be available at: `http://localhost:8000`

## API Endpoints

### Root Endpoint
- **GET** `/` - Welcome message and endpoint list

### Health Check
- **GET** `/health` - Check API and model status

### Prediction
- **POST** `/predict` - Predict iris species

**Request Body:**
```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

**Response:**
```json
{
  "predicted_species": "setosa",
  "probabilities": {
    "setosa": 0.95,
    "versicolor": 0.03,
    "virginica": 0.02
  },
  "confidence": 0.95
}
```

## Interactive Documentation

Once the server is running, visit:
- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

## Running Tests

### Run all tests:
```bash
pytest test_main.py -v
```

### Run tests with coverage:
```bash
pytest test_main.py -v --cov=main --cov-report=html
```

### Run specific test class:
```bash
pytest test_main.py::TestPredictionEndpoint -v
```

### Run specific test:
```bash
pytest test_main.py::TestPredictionEndpoint::test_predict_valid_input -v
```

## Test Coverage

The test suite includes:
- ✅ Root endpoint tests
- ✅ Health check tests
- ✅ Prediction endpoint tests
- ✅ Input validation tests
- ✅ Error handling tests
- ✅ Boundary value tests
- ✅ Model loading tests

## Input Validation

All input values must be:
- **Type:** Float
- **Range:** 0 to 10 cm
- **Required:** All four measurements must be provided

## Example Usage

### Using cURL:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
  }'
```

### Using Python requests:
```python
import requests

url = "http://localhost:8000/predict"
data = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
}

response = requests.post(url, json=data)
print(response.json())
```

## Dependencies

- **FastAPI:** Web framework
- **Uvicorn:** ASGI server
- **Pydantic:** Data validation
- **NumPy:** Numerical operations
- **scikit-learn:** Machine learning
- **joblib:** Model serialization
- **pytest:** Testing framework
- **httpx:** HTTP client for tests