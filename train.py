import os
import pickle
import boto3
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


numerical_features = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights"]

categorical_features = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type"]

features = numerical_features + categorical_features


def load_data():
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        region_name=os.environ["AWS_DEFAULT_REGION"])

    response = s3.get_object(
        Bucket=os.environ["S3_BUCKET"],
        Key=os.environ["S3_KEY"])
    return pd.read_csv(response["Body"])


def prepare_data(df):
    df = df.drop_duplicates().reset_index(drop=True)
    print("Размерность после удаления дубликатов:", df.shape)

    df_train = df[df["snapshot_date"] == "2026-03-21"].copy()
    df_val = df[df["snapshot_date"] == "2026-06-19"].copy()
    df_test = df[df["snapshot_date"] == "2026-09-17"].copy()

    X_train = df_train[features].copy()
    y_train = df_train["price"].copy()

    X_val = df_val[features].copy()
    y_val = df_val["price"].copy()

    X_test = df_test[features].copy()
    y_test = df_test["price"].copy()

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def create_pipeline():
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

    return pipeline


def save_pipeline(pipeline, model_path):
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)

    print(f"\nPipeline сохранён: {model_path}")


def main():
    df = load_data()
    print("Размерность исходного датасета:", df.shape)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = prepare_data(df)

    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)

    pipeline = create_pipeline()
    pipeline.fit(X_train, y_train)

    y_val_pred = pipeline.predict(X_val)
    y_test_pred = pipeline.predict(X_test)

    mae_val = mean_absolute_error(y_val, y_val_pred)
    rmse_val = np.sqrt(mean_squared_error(y_val, y_val_pred))
    r2_val = r2_score(y_val, y_val_pred)

    mae_test = mean_absolute_error(y_test, y_test_pred)
    rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))
    r2_test = r2_score(y_test, y_test_pred)

    print("\nВалидационная выборка:")
    print(f"MAE: {mae_val:.2f}")
    print(f"RMSE: {rmse_val:.2f}")
    print(f"R^2: {r2_val:.4f}")

    print("\nТестовая выборка:")
    print(f"MAE: {mae_test:.2f}")
    print(f"RMSE: {rmse_test:.2f}")
    print(f"R^2: {r2_test:.4f}")

    model_path = os.environ.get("MODEL_PATH", "model.pkl")
    save_pipeline(pipeline, model_path)


if __name__ == "__main__":
    main()
