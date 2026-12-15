from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from production_app.config import MODEL_DIR, MODEL_PATH
from production_app.logging_config import get_logger

logger = get_logger(__name__)


def save_model(model: Pipeline) -> Path:
    """Save the trained model to disk."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    logger.info("Model saved successfully: %s", MODEL_PATH)

    return MODEL_PATH


def load_model() -> Pipeline:
    """Load a previously saved model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)

    logger.info("Model loaded successfully")

    return model
