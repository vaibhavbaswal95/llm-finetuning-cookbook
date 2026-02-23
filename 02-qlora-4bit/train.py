"""
Recipe 02: QLoRA 4-bit Fine-Tuning
Fine-tunes Llama-3.2-3B using 4-bit quantization + LoRA.
Works on a free Colab T4 GPU (~14GB VRAM needed).
"""

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer


MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
OUTPUT_DIR = "./output"


def get_bnb_config():
    """4-bit quantization config."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",          # NormalFloat4 — better than int4 for LLMs
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,      # Quantize the quantization constants too
    )


def load_model(bnb_config):
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)  # Prepares quantized model for training
    model.config.use_cache = False
    return model


def apply_lora(model):
    lora_config = LoraConfig(
        r=64,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],  # All linear layers
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora_config)


def format_chat(example):
    return {
        "text": f"<|user|>\n{example['instruction']}\n<|assistant|>\n{example['output']}"
    }


def train():
    bnb_config = get_bnb_config()
    model = load_model(bnb_config)
    model = apply_lora(model)
    model.print_trainable_parameters()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset("tatsu-lab/alpaca", split="train[:3000]")
    dataset = dataset.map(format_chat)

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=2,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        fp16=True,
        optim="paged_adamw_32bit",   # Memory-efficient optimizer for quantized models
        logging_steps=25,
        save_steps=200,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=512,
        args=args,
    )

    trainer.train()
    model.save_pretrained(f"{OUTPUT_DIR}/qlora-adapter")
    print("Done. Adapter saved.")


if __name__ == "__main__":
    train()
