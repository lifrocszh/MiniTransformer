from pathlib import Path


RAW_DIR = Path("data/raw/python_code")
OUT_DIR = Path("data/pretrain/train")


def iter_python_files():
    for path in RAW_DIR.rglob("*.py"):
        yield path


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for idx, path in enumerate(iter_python_files()):
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        out = OUT_DIR / f"python_code_{idx:06d}.txt"
        out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
