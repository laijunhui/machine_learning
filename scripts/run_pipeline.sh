#!/usr/bin/env bash
set -e

# Simple pipeline runner
python -m src.train.train --config configs/config.yaml
