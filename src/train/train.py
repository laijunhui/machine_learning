import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from src.utils.config import load_config
from src.models.model import XGBoostModel
import xgboost as xgb


def main(config_path=None, data_path=None, model_out=None):
    print(f"Training with config: {config_path}")

    # Load config when provided
    cfg = {}
    if config_path:
        cfg = load_config(config_path) or {}

    data_file = Path(data_path or cfg.get("data", {}).get("raw_path", "data/raw/synthetic_classification.csv"))
    model_out = model_out or cfg.get("model", {}).get("out", "models/xgb_model.joblib")

    if not data_file.exists():
        raise FileNotFoundError(f"Data file not found: {data_file}")

    df = pd.read_csv(data_file)
    X = df.drop(columns=["label"]).values
    y = df["label"].values

    test_size = cfg.get("training", {}).get("test_size", 0.2)
    random_state = cfg.get("training", {}).get("random_state", 42)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    # Use sklearn-style XGBoost wrapper for simplicity
    xgb_cfg = cfg.get("xgboost", {})
    model_params = {}
    # map a few common params
    if "objective" in xgb_cfg and xgb_cfg["objective"] != "auto":
        model_params["objective"] = xgb_cfg["objective"]
    model_params["use_label_encoder"] = False
    model_params["verbosity"] = xgb_cfg.get("verbosity", 0)

    num_boost_round = cfg.get("training", {}).get("num_boost_round", 100)

    model = XGBoostModel(n_estimators=num_boost_round, **model_params)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)

    acc = accuracy_score(y_val, y_pred)
    print(f"Validation accuracy: {acc:.4f}")
    print(classification_report(y_val, y_pred))

    # Save model wrapper
    model.save(model_out)
    print(f"Saved model to {model_out}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=False)
    parser.add_argument('--data', type=str, default=None)
    parser.add_argument('--out', type=str, default=None)
    args = parser.parse_args()
    main(args.config, args.data, args.out)
