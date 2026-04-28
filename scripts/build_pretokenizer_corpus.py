from pathlib import Path


SRC_DIR = Path("data/pretrain/train")
OUT_DIR = Path("data/processed/pretokenizer_corpus")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = sorted(SRC_DIR.glob("*.txt"))
    if not paths:
        raise SystemExit("No pretraining text files found in data/pretrain/train")
    shard_lines = []
    shard_idx = 0
    for path in paths:
        shard_lines.append(path.read_text(encoding="utf-8", errors="ignore"))
        if len(shard_lines) >= 100:
            (OUT_DIR / f"corpus_{shard_idx:04d}.txt").write_text("\n\n".join(shard_lines), encoding="utf-8")
            shard_lines = []
            shard_idx += 1
    if shard_lines:
        (OUT_DIR / f"corpus_{shard_idx:04d}.txt").write_text("\n\n".join(shard_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
