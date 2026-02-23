from dataclasses import dataclass

@dataclass
class LoRAConfig:
    # Model
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    
    # LoRA
    lora_r: int = 16           # Rank — higher = more capacity, more params
    lora_alpha: int = 32       # Scaling factor (usually 2x rank)
    lora_dropout: float = 0.05
    target_modules: tuple = ("q_proj", "v_proj")  # Which layers to apply LoRA to
    
    # Training
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4  # Effective batch = 16
    learning_rate: float = 2e-4
    max_seq_length: int = 512
    warmup_ratio: float = 0.03
    
    # Output
    output_dir: str = "./output"
    save_steps: int = 100
    logging_steps: int = 10
