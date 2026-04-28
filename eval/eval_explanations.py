import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    args = parser.parse_args()

    with open(args.path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    print(json.dumps({"count": len(rows), "note": "Qualitative review file loaded successfully."}, indent=2))


if __name__ == "__main__":
    main()
