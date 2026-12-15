import os
from pathlib import Path

from dotenv import load_dotenv

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(BASE_DIR / ".env")

# Application settings
APP_ENV = os.getenv("APP_ENV", "development")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Machine Learning settings
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))

# Model settings
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "breast_cancer_pipeline.joblib"

# Dataset settings
DATASET_NAME = "breast_cancer"
