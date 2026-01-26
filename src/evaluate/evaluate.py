import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from pathlib import Path
from src.models.model import XGBoostModel


def evaluate(model_path, data_path="data/raw/synthetic_classification.csv"):
    model_file = Path(model_path)
    data_file = Path(data_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Model not found: {model_file}")
    if not data_file.exists():
        raise FileNotFoundError(f"Data not found: {data_file}")

    model = XGBoostModel.load(str(model_file))
    df = pd.read_csv(data_file)
    X = df.drop(columns=["label"]).values
    y = df["label"].values

    y_pred = model.predict(X)

    acc = accuracy_score(y, y_pred)
    report = classification_report(y, y_pred)
    print(f"Evaluation accuracy: {acc:.4f}")
    print(report)
    return {"accuracy": acc, "report": report}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--data', type=str, default="data/raw/synthetic_classification.csv")
    args = parser.parse_args()
    evaluate(args.model, args.data)
