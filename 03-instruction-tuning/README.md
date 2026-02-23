# Recipe 03 — Instruction Tuning

> Fine-tune Mistral-7B to follow custom instructions. Build your own assistant persona.

## What You'll Learn
- How to format instruction datasets (Alpaca, ShareGPT, custom)
- Chat templates and special tokens
- Supervised Fine-Tuning (SFT) best practices
- How to test your fine-tuned model

## Run It

```bash
pip install -r ../requirements.txt
python prepare_data.py   # Format your dataset
python train.py          # Fine-tune
python inference.py      # Test it
```
