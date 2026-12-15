from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from production_app.logging_config import get_logger

logger = get_logger(__name__)


def create_preprocessor() -> StandardScaler:
    """
    Create a reusable feature preprocessing step.
    """

    logger.info("Creating StandardScaler preprocessing step")

    return StandardScaler()


def create_pipeline(model) -> Pipeline:
    """
    Combine preprocessing and model into one pipeline.
    """

    logger.info("Creating machine learning pipeline")

    pipeline = Pipeline(
        steps=[
            ("scaler", create_preprocessor()),
            ("model", model),
        ]
    )

    return pipeline
