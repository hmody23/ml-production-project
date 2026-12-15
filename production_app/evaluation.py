from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from production_app.logging_config import get_logger

logger = get_logger(__name__)


def evaluate_model(model, X_test, y_test) -> dict:
    """Evaluate the trained model using test data."""

    logger.info("Starting model evaluation")

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
    }

    logger.info("Evaluation completed")
    logger.info("Accuracy: %.4f", metrics["accuracy"])
    logger.info("Precision: %.4f", metrics["precision"])
    logger.info("Recall: %.4f", metrics["recall"])
    logger.info("F1-score: %.4f", metrics["f1_score"])

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["malignant", "benign"],
            zero_division=0,
        )
    )

    return metrics
