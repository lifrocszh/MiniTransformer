from pathlib import Path

from tokenizers import Tokenizer


def load_tokenizer(tokenizer_dir: str | Path) -> Tokenizer:
    tokenizer_path = Path(tokenizer_dir) / "tokenizer.json"
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")
    return Tokenizer.from_file(str(tokenizer_path))
