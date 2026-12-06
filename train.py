import os
import pickle
import boto3
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def main():

    # Загрузка данных из S3

    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        region_name=os.environ["AWS_DEFAULT_REGION"])

    response = s3.get_object(
        Bucket=os.environ["S3_BUCKET"],
        Key=os.environ["S3_KEY"])

    df = pd.read_csv(response["Body"])
    print("Размерность датасета:", df.shape)

    # Подготовка данных

    numerical_features = [
        "latitude", "longitude", "accommodates",
        "bathrooms", "bedrooms", "beds", "minimum_nights"]

    categorical_features = [
        "neighbourhood_cleansed", "property_type", "room_type"]

    features = numerical_features + categorical_features

    X = df[features].copy()
    y = df["price"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # Создание Pipeline

    num_transformer = SimpleImputer(strategy="median")

    cat_transformer = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=5,
        sparse_output=False)

    preprocessor = ColumnTransformer([
        ("num", num_transformer, numerical_features),
        ("cat", cat_transformer, categorical_features)])

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)])

    # Обучение и оценка качества

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²: {r2:.4f}")

    # Сохранение обученного Pipeline

    model_path = Path(os.environ.get("MODEL_PATH", "model.pkl"))
    model_path.parent.mkdir(parents=True, exist_ok=True)

    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)

    print(f"Pipeline сохранён: {model_path}")


if __name__ == "__main__":
    main()