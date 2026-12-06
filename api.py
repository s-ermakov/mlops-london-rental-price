import os
import pickle
import pandas as pd

from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None
    bedrooms: float | None
    beds: float | None
    minimum_nights: float | None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.environ.get("MODEL_PATH", "model.pkl")

    with open(model_path, "rb") as f:
        app.state.pipeline = pickle.load(f)

    print("Pipeline успешно загружен.")
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/predict")
def predict(listing: Listing):
    data = pd.DataFrame([listing.model_dump()])

    nullable_features = ["bathrooms", "bedrooms", "beds", "minimum_nights"]

    data[nullable_features] = data[nullable_features].astype(float)

    prediction = app.state.pipeline.predict(data)

    return {"prediction": round(float(prediction[0]), 2)}