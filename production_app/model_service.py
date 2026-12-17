from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from production_app.config import MODEL_DIR, MODEL_PATH
from production_app.logging_config import get_logger
from production_app.schemas import FEATURE_NAMES

logger = get_logger(__name__)

# Cache the loaded model to avoid loading it on every request.
_model: Pipeline | None = None


def save_model(model: Pipeline) -> Path:
    """Save the trained model to disk."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    logger.info("Model saved successfully: %s", MODEL_PATH)

    return MODEL_PATH


def load_model() -> Pipeline:
    """Load and cache the trained model."""

    global _model

    if _model is not None:
        return _model

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model artifact is unavailable")

    try:
        loaded_model = joblib.load(MODEL_PATH)

        if not isinstance(loaded_model, Pipeline):
            raise ValueError("Invalid model artifact")

        _model = loaded_model
        logger.info("Model loaded successfully")

        return _model

    except Exception:
        logger.exception("Failed to load model artifact")
        raise


def predict(input_data: dict[str, float]) -> dict:
    """Generate a prediction using the saved pipeline."""

    model = load_model()

    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURE_NAMES,
    )

    prediction = int(model.predict(input_df)[0])

    labels = {
        0: "malignant",
        1: "benign",
    }

    logger.info("Prediction generated successfully")

    return {
        "predicted_class": prediction,
        "predicted_label": labels[prediction],
    }
