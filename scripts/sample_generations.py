import argparse

import torch

from model.tokenizer import load_tokenizer
from model.transformer import MiniTransformer
from train.utils import load_model_config, load_yaml, resolve_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device = resolve_device(cfg["device"])

    model = MiniTransformer(load_model_config(cfg["model_config"])).to(device)
    checkpoint = torch.load(cfg["checkpoint_path"], map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    model.eval()

    tokenizer = load_tokenizer(cfg["tokenizer_dir"])
    eos_id = tokenizer.token_to_id("<eos>")
    ids = torch.tensor([tokenizer.encode(args.prompt).ids], dtype=torch.long, device=device)
    out = model.generate(ids, max_new_tokens=args.max_new_tokens, temperature=0.0, eos_token_id=eos_id)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
