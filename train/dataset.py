import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from model.tokenizer import load_tokenizer


def _read_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="ignore")


class PackedTextDataset(Dataset):
    def __init__(self, files: list[str], tokenizer_dir: str, seq_len: int) -> None:
        if not files:
            raise ValueError("No training files found")
        self.tokenizer = load_tokenizer(tokenizer_dir)
        self.seq_len = seq_len
        text = "\n\n".join(_read_text(path) for path in files)
        ids = self.tokenizer.encode(text).ids
        self.tokens = torch.tensor(ids, dtype=torch.long)

    def __len__(self) -> int:
        return max(0, (len(self.tokens) - 1) // self.seq_len)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        start = idx * self.seq_len
        end = start + self.seq_len + 1
        chunk = self.tokens[start:end]
        if len(chunk) < self.seq_len + 1:
            pad = torch.full((self.seq_len + 1 - len(chunk),), 0, dtype=torch.long)
            chunk = torch.cat([chunk, pad], dim=0)
        tokens = chunk[:-1]
        return {"input_ids": tokens, "labels": tokens.clone()}


class InstructionDataset(Dataset):
    def __init__(self, path: str, tokenizer_dir: str, max_seq_len: int) -> None:
        self.rows = []
        self.tokenizer = load_tokenizer(tokenizer_dir)
        self.max_seq_len = max_seq_len
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        prompt = row.get("prompt", "")
        response = row.get("response", "")
        text = f"<bos>User:\n{prompt}\n\nAssistant:\n{response}<eos>"
        ids = self.tokenizer.encode(text).ids[: self.max_seq_len]
        if len(ids) < self.max_seq_len:
            ids = ids + [0] * (self.max_seq_len - len(ids))
        tensor = torch.tensor(ids, dtype=torch.long)
        return {"input_ids": tensor, "labels": tensor.clone()}
