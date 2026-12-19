from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from production_app.config import settings
from production_app.logging_config import get_logger

logger = get_logger(__name__)


def load_data():
    """
    Load the Breast Cancer Wisconsin dataset.

    Returns:
        X: Feature DataFrame
        y: Target Series
    """

    logger.info("Loading Breast Cancer Wisconsin dataset")

    dataset = load_breast_cancer(as_frame=True)

    X = dataset.data
    y = dataset.target

    logger.info("Dataset loaded successfully")
    logger.info("Dataset shape: %s", X.shape)
    logger.info("Target distribution: %s", y.value_counts().to_dict())

    return X, y


def split_data(X, y):
    """
    Split dataset into training and testing sets.
    """

    logger.info("Splitting dataset into train and test sets")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=settings.test_size,
        random_state=settings.random_state,
        stratify=y,
    )

    logger.info("Training samples: %s", len(X_train))
    logger.info("Testing samples: %s", len(X_test))

    return X_train, X_test, y_train, y_test
