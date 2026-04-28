import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-dir", required=True)
    args = parser.parse_args()

    metrics = {}
    for path in Path(args.metrics_dir).glob("*.json"):
        with open(path, "r", encoding="utf-8") as f:
            metrics[path.stem] = json.load(f)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
