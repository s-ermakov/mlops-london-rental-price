from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from train import load_data, prepare_data, create_pipeline


def main():
    project_dir = Path(__file__).resolve().parent
    load_dotenv(project_dir / ".env")

    df = load_data()
    (X_train, y_train), (X_val, _), (X_test, _) = prepare_data(df)

    if X_train.empty or X_val.empty or X_test.empty:
        raise ValueError("Проверьте даты снимков в исходном файле и в train.py.")

    # Обе выборки оцениваем одной моделью, обученной на мартовских данных.
    pipeline = create_pipeline()
    pipeline.fit(X_train, y_train)

    output_dir = project_dir / "examples"
    output_dir.mkdir(exist_ok=True)

    for filename, X in [("predictions_june.csv", X_val),
                        ("predictions_september.csv", X_test)]:
        predictions = pd.DataFrame({"prediction": pipeline.predict(X)})
        predictions.to_csv(output_dir / filename, index=False)
        print(f"{filename}: {len(predictions)} прогнозов")


if __name__ == "__main__":
    main()
