
from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

import joblib
import numpy as np

# Get the project directory
BASE_DIR = Path(__file__).resolve().parent

# Create FastAPI application
app = FastAPI()

# Set template directory
TEMPLATE_DIR = BASE_DIR / "template"
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))

# Load ML model
MODEL_PATH = BASE_DIR / "iris_model.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

print("Iris model loaded successfully!")


# Home page
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


# Prediction page
@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...)
):

    try:

        input_data = np.array([[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]])

        prediction = model.predict(input_data)[0]

        # Handle numeric and string class labels
        flower_names = {
            0: "Iris Setosa",
            1: "Iris Versicolor",
            2: "Iris Virginica",
            "0": "Iris Setosa",
            "1": "Iris Versicolor",
            "2": "Iris Virginica"
        }

        flower_name = flower_names.get(
            prediction.item() if isinstance(prediction, np.generic) else prediction,
            str(prediction)
        )

        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "prediction": flower_name,
                "sepal_length": sepal_length,
                "sepal_width": sepal_width,
                "petal_length": petal_length,
                "petal_width": petal_width
            }
        )

    except Exception as e:

        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "error": str(e)
            },
            status_code=500
        )


# Health check
@app.get("/health")
async def health():
    return {
        "status": "running",
        "model": "loaded"
    }

