from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger
from production_app.preprocessing import create_pipeline

logger = get_logger(__name__)


def train_model(X_train, y_train) -> Pipeline:
    """
    Create and train the machine learning pipeline.
    """

    logger.info("Starting model training")

    model = LogisticRegression(max_iter=1000)

    pipeline = create_pipeline(model)

    pipeline.fit(X_train, y_train)

    logger.info("Model training completed successfully")

    return pipeline
