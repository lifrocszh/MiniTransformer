from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .block import RMSNorm, TransformerBlock
from .rope import build_rope_cache


@dataclass
class MiniTransformerConfig:
    vocab_size: int
    max_seq_len: int
    n_layers: int
    d_model: int
    n_q_heads: int
    n_kv_heads: int
    ffn_mult: int = 4
    dropout: float = 0.0
    rope_base: int = 10000
    rms_norm_eps: float = 1e-5
    tie_embeddings: bool = True


class MiniTransformer(nn.Module):
    def __init__(self, config: MiniTransformerConfig) -> None:
        super().__init__()
        self.config = config
        hidden_dim = config.ffn_mult * config.d_model
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    n_q_heads=config.n_q_heads,
                    n_kv_heads=config.n_kv_heads,
                    hidden_dim=hidden_dim,
                    dropout=config.dropout,
                    eps=config.rms_norm_eps,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.head.weight = self.embed.weight

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        x = self.embed(input_ids)
        cos, sin = build_rope_cache(
            seq_len=input_ids.size(1),
            head_dim=self.config.d_model // self.config.n_q_heads,
            base=self.config.rope_base,
            device=input_ids.device,
        )
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.norm(x)
        logits = self.head(x)

        out = {"logits": logits}
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
            out["loss"] = loss
        return out

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx = input_ids[:, -self.config.max_seq_len :]
            logits = self(idx)["logits"][:, -1, :]
            if temperature <= 0:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            if eos_token_id is not None and torch.all(next_token == eos_token_id):
                break
        return input_ids
