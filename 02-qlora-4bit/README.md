# Recipe 02 — QLoRA 4-bit Fine-Tuning

> Fine-tune Llama-3.2-3B in 4-bit precision using QLoRA. Run a 3B model on a free T4 with <10GB VRAM.

## What You'll Learn
- How quantization reduces memory usage
- The difference between LoRA and QLoRA
- How to use `bitsandbytes` for 4-bit loading
- Memory optimization tips for large models

## What is QLoRA?

QLoRA = Quantization + LoRA. The base model is loaded in 4-bit (frozen), and LoRA adapters are trained in 16-bit. Result: fine-tune a 7B model on a GPU that normally can't even load it.

```
Memory comparison (7B model):
Full fine-tune:  ~112 GB  ❌ impossible on consumer GPU
LoRA (fp16):     ~14 GB   ✅ needs A100
QLoRA (4-bit):   ~5 GB    ✅ works on free Colab T4
```

## Run It

```bash
pip install -r ../requirements.txt
python train.py
```
