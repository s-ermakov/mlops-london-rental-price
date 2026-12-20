import pickle
from io import BytesIO
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app
from train import create_pipeline, load_data, prepare_data, save_pipeline


@pytest.fixture
def listings():
    # Десять объявлений за март и по два за июнь и сентябрь.
    return pd.DataFrame({
        "listing_id": list(range(1, 11)) + [1, 2, 1, 2],
        "snapshot_date": ["2026-03-21"] * 10 + ["2026-06-19"] * 2 + ["2026-09-17"] * 2,
        "latitude": 51.51,
        "longitude": -0.13,
        "accommodates": [2] * 5 + [4] * 5 + [2, 4, 2, 4],
        "bathrooms": [1.0] * 5 + [2.0] * 4 + [np.nan, 2.0, 2.0, np.nan, 2.0],
        "bedrooms": 1,
        "beds": 2,
        "minimum_nights": 3,
        "neighbourhood_cleansed": ["Westminster"] * 12 + ["Camden", "Westminster"],
        "property_type": "Entire rental unit",
        "room_type": ["Private room"] * 5 + ["Entire home/apt"] * 9,
        "price": [75, 80, 85, 90, 95, 140, 150, 160, 170, 180, 90, 155, 95, 165]
    })


@pytest.fixture
def fitted_model(listings):
    (X_train, y_train), _, (X_test, _) = prepare_data(listings)
    pipeline = create_pipeline()
    # Для тестов достаточно пяти деревьев.
    pipeline.set_params(model__n_estimators=5, model__n_jobs=1)
    pipeline.fit(X_train, y_train)
    return pipeline, X_test


def test_read_and_prepare_data(listings, monkeypatch):
    # Добавляем один полный дубликат и имитируем ответ S3.
    data = pd.concat([listings, listings.iloc[[0]]], ignore_index=True)
    csv_bytes = data.to_csv(index=False).encode("utf-8")

    monkeypatch.setenv("S3_ENDPOINT_URL", "https://s3.example.test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ru-central1")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "prepared/listings.csv")

    with patch("train.boto3.client") as client:
        s3 = client.return_value
        s3.get_object.return_value = {"Body": BytesIO(csv_bytes)}
        df = load_data()
        s3.get_object.assert_called_once_with(
            Bucket="test-bucket", Key="prepared/listings.csv")

    assert len(df) == 15
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = prepare_data(df)

    assert X_train.shape == (10, 10)
    assert X_val.shape == (2, 10)
    assert X_test.shape == (2, 10)
    assert y_train.tolist() == listings["price"].iloc[:10].tolist()
    assert y_val.tolist() == [90, 155]
    assert y_test.tolist() == [95, 165]
    assert {"price", "listing_id", "snapshot_date"}.isdisjoint(X_train.columns)


def test_pipeline_predictions(fitted_model):
    pipeline, X_test = fitted_model
    preprocessor = pipeline.named_steps["preprocessor"]
    transformed = pd.DataFrame(
        preprocessor.transform(X_test),
        columns=preprocessor.get_feature_names_out())

    # Медиана на обучающих данных равна 1. В тесте есть новый район Camden.
    assert transformed.loc[0, "num__bathrooms"] == 1.0
    assert transformed["cat__neighbourhood_cleansed_Westminster"].tolist() == [0, 1]
    assert np.isfinite(transformed.to_numpy()).all()

    predictions = pipeline.predict(X_test)
    assert len(predictions) == len(X_test)
    assert np.isfinite(predictions).all()


def test_save_and_load_pipeline(fitted_model, tmp_path):
    pipeline, X_test = fitted_model
    predictions = pipeline.predict(X_test)
    model_path = tmp_path / "model.pkl"
    save_pipeline(pipeline, model_path)

    with open(model_path, "rb") as file:
        loaded_pipeline = pickle.load(file)

    np.testing.assert_allclose(loaded_pipeline.predict(X_test), predictions)


def test_predict_api(fitted_model, tmp_path, monkeypatch):
    pipeline, X_test = fitted_model
    model_path = tmp_path / "model.pkl"
    save_pipeline(pipeline, model_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    # Пропуск из таблицы в JSON передаётся как null.
    listing = X_test.iloc[0].to_dict()
    listing["bathrooms"] = None
    expected = round(float(pipeline.predict(X_test.iloc[[0]])[0]), 2)

    with TestClient(app) as client:
        response = client.post("/predict", json=listing)

    assert response.status_code == 200
    assert response.json() == {"prediction": expected}
