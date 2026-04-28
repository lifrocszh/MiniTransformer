import argparse
import json
from pathlib import Path

import torch

from model.tokenizer import load_tokenizer
from model.transformer import MiniTransformer
from rl.reward import total_reward
from rl.unit_test_runner import run_code_with_tests
from train.optimizer import build_adamw_optimizer
from train.utils import load_model_config, load_yaml, resolve_device, set_seed


def try_trl_grpo(cfg: dict):
    from datasets import load_dataset
    from transformers import PreTrainedTokenizerFast
    from trl import GRPOConfig, GRPOTrainer

    raise NotImplementedError(
        "TRL integration needs a Hugging Face tokenizer/model wrapper. "
        "Use the lightweight fallback first or adapt this repo to transformers.PreTrainedModel."
    )


def fallback_grpo(cfg: dict):
    device = resolve_device(cfg["device"])
    model = MiniTransformer(load_model_config(cfg["model_config"])).to(device)
    checkpoint = torch.load(cfg["checkpoint_path"], map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    tokenizer = load_tokenizer(cfg["tokenizer_dir"])
    optimizer = build_adamw_optimizer(model.parameters(), cfg["lr"], cfg["weight_decay"])

    rows = []
    with open(cfg["train_path"], "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    eos_id = tokenizer.token_to_id("<eos>")
    model.train()
    for epoch in range(cfg["epochs"]):
        for row in rows:
            prompt = row["prompt"]
            tests = row["tests"]
            input_ids = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long, device=device)
            with torch.no_grad():
                samples = []
                for _ in range(cfg["group_size"]):
                    output = model.generate(input_ids.clone(), max_new_tokens=cfg["max_completion_len"], temperature=1.0, eos_token_id=eos_id)
                    code = tokenizer.decode(output[0].tolist()[len(input_ids[0]) :])
                    passed, _ = run_code_with_tests(code, tests)
                    reward = total_reward(code, passed)
                    samples.append((code, reward))

            best_code, best_reward = max(samples, key=lambda x: x[1])
            if best_reward <= 0:
                continue
            target_text = f"{prompt}{best_code}<eos>"
            ids = tokenizer.encode(target_text).ids
            ids = ids[: cfg["max_prompt_len"] + cfg["max_completion_len"]]
            tensor = torch.tensor([ids], dtype=torch.long, device=device)
            loss = model(tensor[:, :-1], labels=tensor)["loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg}, out_dir / "final.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    set_seed(cfg["seed"])

    if cfg.get("use_trl", True):
        try:
            try_trl_grpo(cfg)
            return
        except Exception as exc:
            print(f"Falling back from TRL GRPO path: {exc}")

    fallback_grpo(cfg)


if __name__ == "__main__":
    main()
