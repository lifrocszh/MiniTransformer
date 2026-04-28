import argparse
import ast
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    args = parser.parse_args()

    with open(args.predictions, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    valid = 0
    for row in rows:
        try:
            ast.parse(row["code"])
            valid += 1
        except SyntaxError:
            pass
    total = max(1, len(rows))
    print(json.dumps({"syntax_rate": valid / total, "count": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
