import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model.transformer import MiniTransformer
from train.dataset import InstructionDataset
from train.optimizer import build_adamw_optimizer
from train.utils import load_model_config, load_yaml, resolve_device, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(cfg["seed"])
    device = resolve_device(cfg["device"])

    model = MiniTransformer(load_model_config(cfg["model_config"])).to(device)
    checkpoint = torch.load(cfg["checkpoint_path"], map_location="cpu")
    model.load_state_dict(checkpoint["model"])

    train_ds = InstructionDataset(cfg["train_path"], cfg["tokenizer_dir"], cfg["max_seq_len"])
    val_ds = InstructionDataset(cfg["val_path"], cfg["tokenizer_dir"], cfg["max_seq_len"])
    train_loader = DataLoader(train_ds, batch_size=cfg["micro_batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["micro_batch_size"], shuffle=False)

    optimizer = build_adamw_optimizer(model.parameters(), cfg["lr"], cfg["weight_decay"])
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    step = 0
    for epoch in range(cfg["epochs"]):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accum = 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(batch["input_ids"], labels=batch["labels"])["loss"]
            (loss / cfg["grad_accum_steps"]).backward()
            accum += 1
            if accum == cfg["grad_accum_steps"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                step += 1

        model.eval()
        losses = []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                losses.append(model(batch["input_ids"], labels=batch["labels"])["loss"].item())
        val_loss = sum(losses) / max(1, len(losses))
        print(f"epoch={epoch} val_loss={val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict(), "config": cfg}, output_dir / "best.pt")

    torch.save({"model": model.state_dict(), "config": cfg}, output_dir / "final.pt")


if __name__ == "__main__":
    main()
