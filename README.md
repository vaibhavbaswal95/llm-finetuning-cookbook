# 🍳 LLM Fine-Tuning Cookbook

> Practical recipes for fine-tuning Large Language Models — from LoRA basics to domain adaptation.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vaibhavbaswal95/llm-finetuning-cookbook/blob/main/notebooks/01_lora_basics.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)
![HuggingFace](https://img.shields.io/badge/🤗-Transformers-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📖 What's This?

Fine-tuning LLMs is one of the most valuable skills in modern AI — but most tutorials either oversimplify or drown you in theory. This cookbook gives you **working code** for every major technique, with clear explanations of *why* each step exists.

Each recipe is self-contained: clone, install, run.

---

## 🗂️ Recipes

| # | Recipe | Technique | Model | Colab |
|---|--------|-----------|-------|-------|
| 01 | [LoRA Basics](./01-lora-basics/) | LoRA | TinyLlama-1.1B | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vaibhavbaswal95/llm-finetuning-cookbook/blob/main/notebooks/01_lora_basics.ipynb) |
| 02 | [QLoRA 4-bit](./02-qlora-4bit/) | QLoRA + bitsandbytes | Llama-3.2-3B | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vaibhavbaswal95/llm-finetuning-cookbook/blob/main/notebooks/02_qlora_4bit.ipynb) |
| 03 | [Instruction Tuning](./03-instruction-tuning/) | SFT + LoRA | Mistral-7B | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vaibhavbaswal95/llm-finetuning-cookbook/blob/main/notebooks/03_instruction_tuning.ipynb) |
| 04 | [Domain Adaptation](./04-domain-adaptation/) | QLoRA + custom data | Llama-3.2-3B | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vaibhavbaswal95/llm-finetuning-cookbook/blob/main/notebooks/04_domain_adaptation.ipynb) |
| 05 | [Evaluation](./05-evaluation/) | ROUGE, perplexity, LLM-as-judge | Any | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vaibhavbaswal95/llm-finetuning-cookbook/blob/main/notebooks/05_evaluation.ipynb) |

---

## ⚡ Quickstart

```bash
git clone https://github.com/vaibhavbaswal95/llm-finetuning-cookbook
cd llm-finetuning-cookbook
pip install -r requirements.txt

# Run your first fine-tune (works on a free T4 GPU)
cd 01-lora-basics
python train.py
```

---

## 🧠 Prerequisites

- Python 3.10+
- Basic PyTorch knowledge
- A GPU (or free Google Colab T4)
- HuggingFace account (free) for model access

---

## 📦 Requirements

See [requirements.txt](./requirements.txt) — key dependencies:

```
torch>=2.0
transformers>=4.40
peft>=0.10
trl>=0.8
bitsandbytes>=0.43
datasets>=2.18
accelerate>=0.28
```

---

## 🗺️ Learning Path

```
New to fine-tuning?
    → Start with 01 (LoRA basics, small model, fast results)

Have limited GPU memory?
    → Go to 02 (QLoRA, run 7B models on free Colab)

Want to build a custom assistant?
    → Follow 03 then 04

Already fine-tuned, want to measure quality?
    → Jump to 05
```

---

## 🤝 Contributing

Found a bug? Have a recipe idea? PRs welcome.

---

## 📄 License

MIT — use freely, attribution appreciated.

---

*Built by [Vaibhav Baswal](https://github.com/vaibhavbaswal95)*
