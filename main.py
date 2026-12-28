from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import pickle
import numpy as np

app = FastAPI()

# Load your trained ML pipeline
with open("iris.pipeline.pkl", "rb") as file:
    model = pickle.load(file)

# HTML and CSS folders
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"prediction": None}
    )


@app.post("/predict")
def predict(
    request: Request,
    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...)
):
    # Convert input into model format
    input_data = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    # Predict flower
    result = model.predict(input_data)[0]

    # Convert prediction to flower name
    flower_names = {
        0: "Iris Setosa",
        1: "Iris Versicolor",
        2: "Iris Virginica"
    }

    prediction = flower_names.get(result, str(result))

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"prediction": prediction}
    )
