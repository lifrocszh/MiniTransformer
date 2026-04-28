import argparse
import json

import torch

from model.tokenizer import load_tokenizer
from model.transformer import MiniTransformer
from rl.unit_test_runner import run_code_with_tests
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
    model.eval()

    tokenizer = load_tokenizer(cfg["tokenizer_dir"])
    eos_id = tokenizer.token_to_id("<eos>")

    rows = []
    with open(cfg["eval_path"], "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    passed = 0
    syntax_ok = 0
    for row in rows:
        ids = torch.tensor([tokenizer.encode(row["prompt"]).ids], dtype=torch.long, device=device)
        out = model.generate(ids, max_new_tokens=cfg["max_new_tokens"], temperature=cfg["temperature"], eos_token_id=eos_id)
        code = tokenizer.decode(out[0].tolist()[len(ids[0]) :])
        ok, _ = run_code_with_tests(code, row["tests"])
        passed += int(ok)
        try:
            compile(code, "<model>", "exec")
            syntax_ok += 1
        except SyntaxError:
            pass

    total = max(1, len(rows))
    print(json.dumps({"pass_rate": passed / total, "syntax_rate": syntax_ok / total, "count": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
