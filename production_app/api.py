from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from production_app.logging_config import get_logger
from production_app.model_service import load_model, predict
from production_app.schemas import (
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)

logger = get_logger(__name__)

app = FastAPI(
    title="Breast Cancer Prediction API",
    description="Offline ML inference API using a trained Scikit-learn pipeline.",
    version="1.0.0",
)


@app.get("/health", response_model=HealthResponse)
def health_check():
    """Check whether the API and saved model are ready."""

    try:
        load_model()

        return HealthResponse(
            status="healthy",
            model_loaded=True,
        )

    except Exception:
        logger.exception("Health check failed: model is unavailable")

        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "model_loaded": False,
            },
        )


@app.post("/predict", response_model=PredictionResponse)
def make_prediction(request: PredictionRequest):
    """Generate a prediction using the saved ML pipeline."""

    try:
        input_data = request.model_dump(by_alias=True)

        result = predict(input_data)

        return PredictionResponse(**result)

    except Exception:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=503,
            detail="Prediction service is currently unavailable.",
        ) from None
