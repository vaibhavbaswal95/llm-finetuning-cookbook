# Recipe 05 — Evaluating Fine-Tuned Models

> How do you know if your fine-tuned model is actually better? This recipe shows you how.

## Evaluation Methods Covered

| Method | When to Use | What it Measures |
|--------|-------------|-----------------|
| Perplexity | Always | How "surprised" the model is by text (lower = better) |
| ROUGE | Summarization | Overlap with reference output |
| LLM-as-Judge | Instruction following | GPT-4 rates your model's outputs |
| Human eval template | Final check | The gold standard |

## Run It

```bash
pip install -r ../requirements.txt
python evaluate.py --model_path ./your-adapter --base_model TinyLlama/TinyLlama-1.1B-Chat-v1.0
```
