from pathlib import Path


RAW_DIR = Path("data/raw/instruction_qa")
TRAIN_DIR = Path("data/pretrain/train")
VAL_DIR = Path("data/pretrain/val")


def main():
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    for idx, path in enumerate(RAW_DIR.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        target_dir = VAL_DIR if idx % 20 == 0 else TRAIN_DIR
        out = target_dir / f"instruction_qa_{idx:06d}.txt"
        out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
