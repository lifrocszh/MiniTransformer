# Mini Python LLM

Laptop-scale Python-first language model project demonstrating:

- BPE tokenizer training
- dense decoder-only Transformer
- RoPE, RMSNorm, SwiGLU, GQA
- Muon-style pretraining optimizer split
- supervised fine-tuning
- GRPO-style code alignment with unit-test rewards
- coding-focused evaluation

## Scope

This repository is designed for learning and demonstration, not leaderboard performance. The default project target is a small model that is stronger at Python code than general chat.

## Repository Layout

```text
configs/      YAML configs
data/         raw and processed datasets
model/        tokenizer + transformer implementation
train/        pretraining and SFT code
rl/           reward functions and GRPO entrypoint
eval/         coding-focused evaluation scripts
scripts/      data prep and utility scripts
reports/      report assets and final writeup
```

## Quick Start

1. Create a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Put raw data under:

- `data/raw/python_code/`
- `data/raw/python_docs/`
- `data/raw/technical_text/`
- `data/raw/instruction_qa/`

4. Build a pretraining corpus:

```bash
python scripts/prepare_python_code.py
python scripts/prepare_python_docs.py
python scripts/prepare_technical_text.py
python scripts/prepare_instruction_qa.py
python scripts/build_pretokenizer_corpus.py
```

5. Train the tokenizer:

```bash
python scripts/train_tokenizer.py --config configs/tokenizer.yaml
```

6. Launch pretraining:

```bash
python -m train.pretrain --config configs/pretrain.yaml
```

7. Launch supervised fine-tuning:

```bash
python -m train.sft --config configs/sft.yaml
```

8. Launch GRPO-style fine-tuning:

```bash
python -m rl.grpo_train --config configs/grpo.yaml
```

9. Run evaluation:

```bash
python -m eval.eval_codegen --config configs/eval.yaml
```

## Notes

- `rl/grpo_train.py` uses `trl` if available. It also includes a lightweight fallback path for local experimentation.
- The optimizer split follows the Muon recommendation: hidden matrices use Muon, everything else uses AdamW.
- For integrated graphics or CPU-only runs, reduce `d_model`, `seq_len`, and batch size first.
