# Breast Cancer Classification – Production ML API

A production-oriented Machine Learning project that trains, saves, and serves a breast cancer classification model using Python, Scikit-learn, and FastAPI.

This repository covers two stages:

- **Assignment 01:** Building a reproducible Machine Learning training pipeline.
- **Assignment 02:** Exposing the saved model through a validated REST API.

## Project Overview

The project uses the Wisconsin Breast Cancer dataset provided by Scikit-learn.

The model classifies observations into two categories:

| Class | Label |
|---|---|
| 0 | Malignant |
| 1 | Benign |

The training pipeline includes:

1. Loading and inspecting the dataset.
2. Splitting the data into training and testing sets.
3. Preprocessing numerical features using `StandardScaler`.
4. Training a `LogisticRegression` classifier.
5. Evaluating model performance.
6. Saving the fitted pipeline as a Joblib artifact.
7. Loading the saved model for inference.

The API uses the saved pipeline and does not retrain the model during prediction requests.

## Model Performance

The original training experiment achieved:

| Metric | Result |
|---|---:|
| Dataset samples | 569 |
| Input features | 30 |
| Test accuracy | 98.25% |
| Train/test split | 80% / 20% |
| Random state | 42 |

These metrics describe the original evaluation run and are not a guarantee of clinical performance.

## Project Structure

```text
ml-production-project/
├── models/
│   └── breast_cancer_pipeline.joblib
├── notebooks/
│   └── 01_exploration.ipynb
├── production_app/
│   ├── __init__.py
│   ├── api.py
│   ├── config.py
│   ├── data.py
│   ├── evaluation.py
│   ├── logging_config.py
│   ├── main.py
│   ├── model_service.py
│   ├── preprocessing.py
│   ├── schemas.py
│   └── training.py
├── .env.example
├── .gitignore
├── .pre-commit-config.yaml
├── pyproject.toml
├── uv.lock
└── README.md
```

## Requirements

- Python version supported by the project configuration.
- [uv](https://docs.astral.sh/uv/)
- Git

## Installation

Clone the repository:

```bash
git clone https://github.com/hmody23/ml-production-project.git
cd ml-production-project
```

Install dependencies using uv:

```bash
uv sync
```

The repository includes the trained model artifact:

```text
models/breast_cancer_pipeline.joblib
```

No model retraining is required to start the prediction API.

## Running the Training Pipeline

The original Assignment 01 training workflow can be executed using:

```bash
uv run python run.py
```

This workflow trains and evaluates the model and saves the fitted pipeline to the configured model path.

Training is a separate workflow and is not executed by API prediction requests.

## Running the API

Start the FastAPI server:

```bash
uv run uvicorn production_app.api:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

OpenAPI schema:

```text
http://127.0.0.1:8000/openapi.json
```

Stop the server using:

```text
CTRL + C
```

## API Endpoints

### 1. Health Check

**GET** `/health`

Checks whether the API can load the saved model.

Healthy response – HTTP 200:

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

Unavailable model response – HTTP 503:

```json
{
  "status": "unhealthy",
  "model_loaded": false
}
```

### 2. Prediction

**POST** `/predict`

Accepts one observation containing all 30 original dataset features.

Example request:

```json
{
  "mean radius": 10.0,
  "mean texture": 10.0,
  "mean perimeter": 10.0,
  "mean area": 10.0,
  "mean smoothness": 10.0,
  "mean compactness": 10.0,
  "mean concavity": 10.0,
  "mean concave points": 10.0,
  "mean symmetry": 10.0,
  "mean fractal dimension": 10.0,
  "radius error": 10.0,
  "texture error": 10.0,
  "perimeter error": 10.0,
  "area error": 10.0,
  "smoothness error": 10.0,
  "compactness error": 10.0,
  "concavity error": 10.0,
  "concave points error": 10.0,
  "symmetry error": 10.0,
  "fractal dimension error": 10.0,
  "worst radius": 10.0,
  "worst texture": 10.0,
  "worst perimeter": 10.0,
  "worst area": 10.0,
  "worst smoothness": 10.0,
  "worst compactness": 10.0,
  "worst concavity": 10.0,
  "worst concave points": 10.0,
  "worst symmetry": 10.0,
  "worst fractal dimension": 10.0
}
```

Example response – HTTP 200:

```json
{
  "predicted_class": 1,
  "predicted_label": "benign"
}
```

The example values are for API demonstration only and do not represent a real clinical assessment.

## Request Validation

The API uses Pydantic schemas to validate incoming requests.

Validation rules include:

- All 30 original features are required.
- Feature values must be numeric.
- Negative values are rejected.
- NaN and infinite values are rejected.
- Unexpected additional fields are rejected.

Invalid requests return HTTP 422 with structured validation details.

Example validation response:

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": ["body", "mean radius"],
      "msg": "Field required"
    }
  ]
}
```

## HTTP Status Codes

| Status | Description |
|---|---|
| 200 | Successful health check or prediction |
| 422 | Request validation failed |
| 503 | Model unavailable or prediction service unavailable |

## Model Artifact

The trained model is stored at:

```text
models/breast_cancer_pipeline.joblib
```

The artifact is included in the repository so that reviewers can clone the project and run inference without retraining the model.

The model loading service caches the loaded pipeline to avoid loading it from disk on every request.

Only trusted model artifacts should be loaded because Joblib uses Python object deserialization.

## Code Quality

The project uses Ruff for linting and formatting.

Run lint checks:

```bash
uv run ruff check .
```

Run formatting checks:

```bash
uv run ruff format --check .
```

Apply automatic formatting:

```bash
uv run ruff format .
```

## Troubleshooting

**Model artifact not found**

Verify that the following file exists:

```text
models/breast_cancer_pipeline.joblib
```

**API fails to start**

Verify dependencies:

```bash
uv sync
```

**Port 8000 is already in use**

Stop the process using that port or run the API on another port:

```bash
uv run uvicorn production_app.api:app --reload --port 8001
```

**Validation error**

Check that the request includes all 30 required features and that every value is a valid non-negative number.

## Notes

- The original Assignment 01 training pipeline is preserved.
- Assignment 02 adds a FastAPI inference layer.
- The API does not retrain or refit the model during prediction requests.
- The saved preprocessing and classification pipeline are reused for inference.
- This project is an educational Machine Learning application and is not intended for clinical diagnosis.

## Repository

GitHub: https://github.com/hmody23/ml-production-project