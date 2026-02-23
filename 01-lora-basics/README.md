# Recipe 01 — LoRA Basics

> Fine-tune TinyLlama-1.1B on a custom dataset using LoRA. Runs on a free Colab T4 in ~10 minutes.

## What You'll Learn
- What LoRA is and why it works
- How to wrap any HuggingFace model with PEFT
- How to prepare a dataset for causal LM fine-tuning
- How to save and load LoRA adapters

## What is LoRA?

LoRA (Low-Rank Adaptation) freezes the original model weights and injects small trainable matrices into the attention layers. Instead of updating billions of parameters, you update ~1% of them — with comparable results.

```
Original weight: W (frozen)
LoRA adds:       W + BA  (B and A are small, trainable)
```

## Run It

```bash
pip install -r ../requirements.txt
python train.py
```

## Files
- `train.py` — Full training script with comments
- `config.py` — All hyperparameters in one place
- `dataset.py` — Dataset loading and preprocessing
