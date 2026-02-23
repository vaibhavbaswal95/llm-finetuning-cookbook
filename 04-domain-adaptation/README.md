# Recipe 04 — Domain Adaptation

> Fine-tune an LLM on your own domain-specific data. Finance, medical, legal, code — any domain.

## What You'll Learn
- How to prepare custom domain datasets
- Continued pre-training vs instruction tuning
- When domain adaptation helps (and when it doesn't)
- How to avoid catastrophic forgetting

## Run It

```bash
pip install -r ../requirements.txt
python prepare_data.py --data_path ./your_data.jsonl   # Format your data
python train.py                                          # Fine-tune
```

## Data Format

Your data should be a JSONL file:
```json
{"instruction": "Explain this clause", "input": "The party of the first part...", "output": "This clause means..."}
```
