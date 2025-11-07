import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import numpy as np
from main import app, SPECIES


client = TestClient(app)


@pytest.fixture
def mock_model():
    """Fixture to create a mock model."""
    model = MagicMock()
    model.predict.return_value = np.array([0])
    model.predict_proba.return_value = np.array([[0.9, 0.05, 0.05]])
    return model


class TestRootEndpoint:
    """Tests for the root endpoint."""
    
    def test_read_root(self):
        """Test root endpoint returns welcome message."""
        response = client.get("/")
        assert response.status_code == 200
        assert "message" in response.json()
        assert "Welcome" in response.json()["message"]
        assert "endpoints" in response.json()


class TestHealthEndpoint:
    """Tests for the health check endpoint."""
    
    def test_health_check(self):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        assert "status" in response.json()
        assert response.json()["status"] == "healthy"


class TestPredictionEndpoint:
    """Tests for the prediction endpoint."""
    
    def test_predict_valid_input(self, mock_model):
        """Test prediction with valid input."""
        with patch("main.model", mock_model):
            response = client.post(
                "/predict",
                json={
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2,
                },
            )
            
            assert response.status_code == 200
            data = response.json()
            assert "predicted_species" in data
            assert "probabilities" in data
            assert "confidence" in data
            assert data["predicted_species"] in ["setosa", "versicolor", "virginica"]
            assert 0 <= data["confidence"] <= 1
    
    def test_predict_setosa(self, mock_model):
        """Test prediction for setosa species."""
        mock_model.predict.return_value = np.array([0])
        mock_model.predict_proba.return_value = np.array([[0.95, 0.03, 0.02]])
        
        with patch("main.model", mock_model):
            response = client.post(
                "/predict",
                json={
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2,
                },
            )
            
            assert response.status_code == 200
            data = response.json()
            assert data["predicted_species"] == "setosa"
            assert data["confidence"] == 0.95
    
    def test_predict_versicolor(self, mock_model):
        """Test prediction for versicolor species."""
        mock_model.predict.return_value = np.array([1])
        mock_model.predict_proba.return_value = np.array([[0.05, 0.85, 0.10]])
        
        with patch("main.model", mock_model):
            response = client.post(
                "/predict",
                json={
                    "sepal_length": 6.4,
                    "sepal_width": 3.2,
                    "petal_length": 4.5,
                    "petal_width": 1.5,
                },
            )
            
            assert response.status_code == 200
            data = response.json()
            assert data["predicted_species"] == "versicolor"
            assert data["confidence"] == 0.85
    
    def test_predict_virginica(self, mock_model):
        """Test prediction for virginica species."""
        mock_model.predict.return_value = np.array([2])
        mock_model.predict_proba.return_value = np.array([[0.02, 0.08, 0.90]])
        
        with patch("main.model", mock_model):
            response = client.post(
                "/predict",
                json={
                    "sepal_length": 6.9,
                    "sepal_width": 3.1,
                    "petal_length": 5.4,
                    "petal_width": 2.1,
                },
            )
            
            assert response.status_code == 200
            data = response.json()
            assert data["predicted_species"] == "virginica"
            assert data["confidence"] == 0.90
    
    def test_predict_missing_field(self):
        """Test prediction with missing required field."""
        response = client.post(
            "/predict",
            json={
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                # Missing petal_width
            },
        )
        
        assert response.status_code == 422  # Unprocessable Entity
    
    def test_predict_invalid_type(self):
        """Test prediction with invalid data type."""
        response = client.post(
            "/predict",
            json={
                "sepal_length": "invalid",
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            },
        )
        
        assert response.status_code == 422
    
    def test_predict_negative_values(self):
        """Test prediction with negative values."""
        response = client.post(
            "/predict",
            json={
                "sepal_length": -5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            },
        )
        
        assert response.status_code == 422
    
    def test_predict_out_of_range_values(self):
        """Test prediction with values out of reasonable range."""
        response = client.post(
            "/predict",
            json={
                "sepal_length": 100.0,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            },
        )
        
        assert response.status_code == 422
    
    def test_predict_model_not_loaded(self):
        """Test prediction when model is not loaded."""
        with patch("main.model", None):
            response = client.post(
                "/predict",
                json={
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2,
                },
            )
            
            assert response.status_code == 503
            assert "Model not loaded" in response.json()["detail"]
    
    def test_predict_model_error(self, mock_model):
        """Test prediction when model raises an error."""
        mock_model.predict.side_effect = Exception("Model prediction failed")
        
        with patch("main.model", mock_model):
            response = client.post(
                "/predict",
                json={
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2,
                },
            )
            
            assert response.status_code == 500
            assert "error" in response.json()["detail"].lower()
    
    def test_probabilities_sum_to_one(self, mock_model):
        """Test that probabilities sum to approximately 1."""
        mock_model.predict.return_value = np.array([0])
        mock_model.predict_proba.return_value = np.array([[0.6, 0.3, 0.1]])
        
        with patch("main.model", mock_model):
            response = client.post(
                "/predict",
                json={
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2,
                },
            )
            
            assert response.status_code == 200
            data = response.json()
            probabilities = data["probabilities"]
            total_prob = sum(probabilities.values())
            assert abs(total_prob - 1.0) < 0.01  # Allow small floating point errors
    
    def test_all_species_in_probabilities(self, mock_model):
        """Test that all species are present in probability dict."""
        with patch("main.model", mock_model):
            response = client.post(
                "/predict",
                json={
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2,
                },
            )
            
            assert response.status_code == 200
            data = response.json()
            probabilities = data["probabilities"]
            assert "setosa" in probabilities
            assert "versicolor" in probabilities
            assert "virginica" in probabilities


class TestInputValidation:
    """Tests for input validation."""
    
    def test_boundary_values_minimum(self, mock_model):
        """Test prediction with minimum boundary values."""
        with patch("main.model", mock_model):
            response = client.post(
                "/predict",
                json={
                    "sepal_length": 0.0,
                    "sepal_width": 0.0,
                    "petal_length": 0.0,
                    "petal_width": 0.0,
                },
            )
            
            assert response.status_code == 200
    
    def test_boundary_values_maximum(self, mock_model):
        """Test prediction with maximum boundary values."""
        with patch("main.model", mock_model):
            response = client.post(
                "/predict",
                json={
                    "sepal_length": 10.0,
                    "sepal_width": 10.0,
                    "petal_length": 10.0,
                    "petal_width": 10.0,
                },
            )
            
            assert response.status_code == 200
    
    def test_decimal_precision(self, mock_model):
        """Test prediction with high decimal precision."""
        with patch("main.model", mock_model):
            response = client.post(
                "/predict",
                json={
                    "sepal_length": 5.123456789,
                    "sepal_width": 3.987654321,
                    "petal_length": 1.456789012,
                    "petal_width": 0.234567890,
                },
            )
            
            assert response.status_code == 200


if __name__ == "__main__":
    pytest.main([__file__, "-v"])