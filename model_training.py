"""
Iris Classification Model Training Script
Trains a Random Forest classifier on the Iris dataset and saves the model.
"""

import logging
import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_data():
    """Load and prepare the Iris dataset."""
    try:
        logger.info("Loading Iris dataset...")
        iris = load_iris()
        X = iris.data
        y = iris.target

        logger.info(f"Dataset loaded successfully!")
        logger.info(f"  - Number of samples: {X.shape[0]}")
        logger.info(f"  - Number of features: {X.shape[1]}")
        logger.info(f"  - Number of classes: {len(np.unique(y))}")
        logger.info(f"  - Feature names: {iris.feature_names}")
        logger.info(f"  - Target names: {iris.target_names}")

        return X, y, iris
    except Exception as e:
        logger.error(f"Error loading dataset: {str(e)}")
        raise


def split_data(X, y, test_size=0.2, random_state=42):
    """Split data into training and testing sets."""
    try:
        logger.info(
            f"Splitting data (test_size={test_size}, random_state={random_state})..."
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        logger.info(f"Data split completed!")
        logger.info(f"  - Training samples: {X_train.shape[0]}")
        logger.info(f"  - Testing samples: {X_test.shape[0]}")

        return X_train, X_test, y_train, y_test
    except Exception as e:
        logger.error(f"Error splitting data: {str(e)}")
        raise


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """Train a Random Forest classifier."""
    try:
        logger.info(f"Training Random Forest model (n_estimators={n_estimators})...")
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            max_depth=10,
            min_samples_split=5,
            n_jobs=-1,
        )

        model.fit(X_train, y_train)
        logger.info("Model training completed successfully!")

        return model
    except Exception as e:
        logger.error(f"Error training model: {str(e)}")
        raise


def evaluate_model(model, X_train, y_train, X_test, y_test, target_names):
    """Evaluate model performance on train and test sets."""
    try:
        logger.info("Evaluating model performance...")

        # Training accuracy
        train_predictions = model.predict(X_train)
        train_accuracy = accuracy_score(y_train, train_predictions)
        logger.info(f"  - Training Accuracy: {train_accuracy:.4f}")

        # Testing accuracy
        test_predictions = model.predict(X_test)
        test_accuracy = accuracy_score(y_test, test_predictions)
        logger.info(f"  - Testing Accuracy: {test_accuracy:.4f}")

        # Classification report
        logger.info("\nClassification Report:")
        report = classification_report(
            y_test, test_predictions, target_names=target_names
        )
        print(report)

        # Confusion matrix
        logger.info("Confusion Matrix:")
        cm = confusion_matrix(y_test, test_predictions)
        print(cm)

        # Feature importance
        logger.info("\nFeature Importances:")
        feature_importance = model.feature_importances_
        for i, importance in enumerate(feature_importance):
            logger.info(f"  - Feature {i}: {importance:.4f}")

        return train_accuracy, test_accuracy
    except Exception as e:
        logger.error(f"Error evaluating model: {str(e)}")
        raise


def save_model(model, filename="iris_model.joblib"):
    """Save the trained model to disk."""
    try:
        logger.info(f"Saving model to '{filename}'...")
        joblib.dump(model, filename)
        logger.info(f"Model saved successfully!")

        # Log model file size
        import os

        file_size = os.path.getsize(filename) / 1024  # Convert to KB
        logger.info(f"  - Model file size: {file_size:.2f} KB")
    except Exception as e:
        logger.error(f"Error saving model: {str(e)}")
        raise


def main():
    """Main training pipeline."""
    logger.info("=" * 70)
    logger.info("Starting Iris Classification Model Training Pipeline")
    logger.info("=" * 70)

    try:
        # Load data
        X, y, iris = load_data()

        # Split data
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)

        # Train model
        model = train_model(X_train, y_train, n_estimators=100)

        # Evaluate model
        train_acc, test_acc = evaluate_model(
            model, X_train, y_train, X_test, y_test, iris.target_names
        )

        # Save model
        save_model(model, "iris_model.joblib")

        logger.info("=" * 70)
        logger.info("Training Pipeline Completed Successfully!")
        logger.info(f"Final Training Accuracy: {train_acc:.4f}")
        logger.info(f"Final Testing Accuracy: {test_acc:.4f}")
        logger.info("=" * 70)

    except Exception as e:
        logger.error("=" * 70)
        logger.error(f"Training pipeline failed: {str(e)}")
        logger.error("=" * 70)
        raise


if __name__ == "__main__":
    main()
