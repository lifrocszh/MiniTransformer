import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.tokenizer import load_tokenizer
from model.transformer import MiniTransformer
from train.dataset import PackedTextDataset
from train.optimizer import build_pretrain_optimizer
from train.utils import list_files, load_model_config, load_yaml, resolve_device, set_seed


def evaluate(model, loader, device):
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(batch["input_ids"], labels=batch["labels"])["loss"]
            losses.append(loss.item())
    model.train()
    return sum(losses) / max(len(losses), 1)


def save_checkpoint(path: Path, model, optimizer, step: int, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "config": config},
        path,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(cfg["seed"])
    device = resolve_device(cfg["device"])

    model_cfg = load_model_config(cfg["model_config"])
    model = MiniTransformer(model_cfg).to(device)
    if cfg.get("compile_model") and hasattr(torch, "compile"):
        model = torch.compile(model)

    train_ds = PackedTextDataset(list_files(cfg["train_data_glob"]), cfg["tokenizer_dir"], cfg["seq_len"])
    val_ds = PackedTextDataset(list_files(cfg["val_data_glob"]), cfg["tokenizer_dir"], cfg["seq_len"])
    train_loader = DataLoader(train_ds, batch_size=cfg["micro_batch_size"], shuffle=False, num_workers=cfg["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=cfg["micro_batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    optimizer = build_pretrain_optimizer(model, cfg["lr_muon"], cfg["lr_adamw"], cfg["weight_decay"])
    total_steps = max(1, math.ceil(cfg["tokens_target"] / (cfg["seq_len"] * cfg["micro_batch_size"] * cfg["grad_accum_steps"])))
    warmup_steps = max(1, int(total_steps * cfg["warmup_ratio"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    base_lrs = [group["lr"] for group in optimizer.param_groups]

    tokenizer = load_tokenizer(cfg["tokenizer_dir"])
    eos_id = tokenizer.token_to_id("<eos>")

    step = 0
    accum = 0
    optimizer.zero_grad(set_to_none=True)
    output_dir = Path(cfg["output_dir"])

    pbar = tqdm(total=total_steps, desc="pretrain")
    while step < total_steps:
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(batch["input_ids"], labels=batch["labels"])
            (out["loss"] / cfg["grad_accum_steps"]).backward()
            accum += 1

            if accum == cfg["grad_accum_steps"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                if step < warmup_steps:
                    warmup_scale = (step + 1) / warmup_steps
                    for group, base_lr in zip(optimizer.param_groups, base_lrs):
                        group["lr"] = base_lr * warmup_scale
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                accum = 0
                step += 1
                pbar.update(1)
                pbar.set_postfix(loss=f"{out['loss'].item():.4f}")

                if step % cfg["eval_every_steps"] == 0:
                    val_loss = evaluate(model, val_loader, device)
                    print(f"\nstep={step} val_loss={val_loss:.4f}")

                if step % cfg["sample_every_steps"] == 0:
                    prompt = "<bos>def fib(n):\n"
                    ids = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long, device=device)
                    sample = model.generate(ids, max_new_tokens=80, temperature=0.0, eos_token_id=eos_id)
                    print("\n=== sample ===")
                    print(tokenizer.decode(sample[0].tolist()))
                    print("==============")

                if step % cfg["save_every_steps"] == 0:
                    save_checkpoint(output_dir / f"step_{step}.pt", model, optimizer, step, cfg)

                if step >= total_steps:
                    break

        if len(train_loader) == 0:
            break

    save_checkpoint(output_dir / "final.pt", model, optimizer, step, cfg)
    pbar.close()


if __name__ == "__main__":
    main()
