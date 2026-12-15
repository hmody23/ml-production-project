from production_app.data import load_data, split_data
from production_app.evaluation import evaluate_model
from production_app.logging_config import get_logger, setup_logging
from production_app.model_service import save_model
from production_app.training import train_model

logger = get_logger(__name__)


def run_training_pipeline() -> None:
    """Run the complete machine learning training workflow."""

    setup_logging()

    logger.info("Starting ML production pipeline")

    # 1. Load data
    X, y = load_data()

    # 2. Split data
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 3. Train model
    model = train_model(X_train, y_train)

    # 4. Evaluate model
    metrics = evaluate_model(model, X_test, y_test)

    # 5. Save model
    model_path = save_model(model)

    logger.info("Final evaluation metrics: %s", metrics)
    logger.info("Model saved at: %s", model_path)
    logger.info("ML production pipeline completed successfully")


if __name__ == "__main__":
    run_training_pipeline()
