"""
Recipe 01: LoRA Fine-Tuning Basics
Fine-tunes TinyLlama-1.1B using LoRA on the Alpaca dataset.
Works on a free Colab T4 GPU.
"""

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer
from config import LoRAConfig

def setup_model_and_tokenizer(cfg: LoRAConfig):
    """Load model and tokenizer."""
    print(f"Loading model: {cfg.model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.config.use_cache = False
    
    return model, tokenizer


def apply_lora(model, cfg: LoRAConfig):
    """Wrap model with LoRA adapters."""
    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()  # See how few params we're actually training
    
    return model


def format_prompt(example):
    """Format dataset examples as instruction-following prompts."""
    return {
        "text": f"### Instruction:\n{example['instruction']}\n\n### Input:\n{example.get('input', '')}\n\n### Response:\n{example['output']}"
    }


def load_data():
    """Load and preprocess Alpaca dataset."""
    dataset = load_dataset("tatsu-lab/alpaca", split="train[:5000]")  # Use 5k samples for speed
    dataset = dataset.map(format_prompt)
    return dataset


def train(cfg: LoRAConfig):
    model, tokenizer = setup_model_and_tokenizer(cfg)
    model = apply_lora(model, cfg)
    dataset = load_data()
    
    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        fp16=True,
        warmup_ratio=cfg.warmup_ratio,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        save_total_limit=2,
        report_to="none",  # Set to "wandb" to enable experiment tracking
    )
    
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=cfg.max_seq_length,
        args=training_args,
    )
    
    print("Starting training...")
    trainer.train()
    
    # Save the LoRA adapter (not the full model — just the small adapter weights)
    model.save_pretrained(f"{cfg.output_dir}/lora-adapter")
    tokenizer.save_pretrained(f"{cfg.output_dir}/lora-adapter")
    print(f"LoRA adapter saved to {cfg.output_dir}/lora-adapter")


if __name__ == "__main__":
    cfg = LoRAConfig()
    train(cfg)
