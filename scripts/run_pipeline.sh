#!/usr/bin/env bash
set -e

# Generate synthetic data, train and evaluate
python -m src.data.make_dataset
python -m src.train.train --config configs/config.yaml --data data/raw/synthetic_classification.csv --out models/xgb_model.joblib
python -m src.evaluate.evaluate --model models/xgb_model.joblib --data data/raw/synthetic_classification.csv
