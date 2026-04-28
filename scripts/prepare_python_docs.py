from pathlib import Path


RAW_DIR = Path("data/raw/python_docs")
OUT_DIR = Path("data/pretrain/train")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for idx, path in enumerate(RAW_DIR.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        out = OUT_DIR / f"python_docs_{idx:06d}.txt"
        out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
