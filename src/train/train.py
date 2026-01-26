import argparse
from pathlib import Path

def main(config_path):
    print(f"Training with config: {config_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=False)
    args = parser.parse_args()
    main(args.config)
