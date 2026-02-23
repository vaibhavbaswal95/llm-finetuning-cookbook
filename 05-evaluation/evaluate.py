"""
Recipe 05: Evaluating Fine-Tuned Models
Run: python evaluate.py --model_path ./output/lora-adapter --base_model TinyLlama/TinyLlama-1.1B-Chat-v1.0
"""

import argparse
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datasets import load_dataset
from evaluate import load as load_metric


def load_model(base_model: str, adapter_path: str):
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.float16, device_map="auto"
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    return model, tokenizer


def compute_perplexity(model, tokenizer, texts: list, max_length: int = 512):
    """Lower perplexity = model is less surprised = better fit."""
    nlls = []
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to(model.device)
        with torch.no_grad():
            loss = model(**inputs, labels=inputs["input_ids"]).loss
        nlls.append(loss.item())
    return float(np.exp(np.mean(nlls)))


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 200):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def compute_rouge(predictions: list, references: list):
    rouge = load_metric("rouge")
    results = rouge.compute(predictions=predictions, references=references)
    return {k: round(v, 4) for k, v in results.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True, help="Path to LoRA adapter")
    parser.add_argument("--base_model", required=True, help="Base model name")
    parser.add_argument("--num_samples", type=int, default=100)
    args = parser.parse_args()

    print(f"Loading model from {args.model_path}...")
    model, tokenizer = load_model(args.base_model, args.model_path)

    # Load test data
    dataset = load_dataset("tatsu-lab/alpaca", split=f"train[5000:5000+{args.num_samples}]")

    # 1. Perplexity
    texts = [f"### Instruction:\n{x['instruction']}\n\n### Response:\n{x['output']}" for x in dataset]
    ppl = compute_perplexity(model, tokenizer, texts[:50])
    print(f"\n📊 Perplexity: {ppl:.2f} (lower is better)")

    # 2. ROUGE on a few examples
    print("\n📊 Generating outputs for ROUGE evaluation...")
    predictions, references = [], []
    for example in dataset.select(range(20)):
        prompt = f"### Instruction:\n{example['instruction']}\n\n### Response:\n"
        pred = generate(model, tokenizer, prompt)
        predictions.append(pred)
        references.append(example["output"])

    rouge_scores = compute_rouge(predictions, references)
    print(f"📊 ROUGE Scores: {rouge_scores}")

    # 3. Sample outputs
    print("\n📝 Sample Outputs:")
    for i in range(3):
        prompt = f"### Instruction:\n{dataset[i]['instruction']}\n\n### Response:\n"
        output = generate(model, tokenizer, prompt)
        print(f"\n[{i+1}] Instruction: {dataset[i]['instruction'][:80]}...")
        print(f"    Expected:  {dataset[i]['output'][:100]}...")
        print(f"    Generated: {output[:100]}...")


if __name__ == "__main__":
    main()
