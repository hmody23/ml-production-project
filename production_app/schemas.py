from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model
from sklearn.datasets import load_breast_cancer

# Load the original feature names from Assignment 01
dataset = load_breast_cancer()
FEATURE_NAMES = dataset.feature_names.tolist()


# Build one Pydantic field for each original feature
feature_fields = {}

for feature_name in FEATURE_NAMES:
    field_name = feature_name.replace(" ", "_")

    feature_fields[field_name] = (
        float,
        Field(
            ...,
            alias=feature_name,
            ge=0,
            allow_inf_nan=False,
        ),
    )


# Dynamically create the prediction request schema
PredictionRequest = create_model(
    "PredictionRequest",
    __config__=ConfigDict(
        populate_by_name=True,
        extra="forbid",
    ),
    **feature_fields,
)


class PredictionResponse(BaseModel):
    predicted_class: int = Field(ge=0, le=1)
    predicted_label: Literal["malignant", "benign"]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
