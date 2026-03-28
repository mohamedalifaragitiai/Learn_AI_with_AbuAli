"""
Level 05 — LoRA Fine-tuning with PEFT
======================================
Fine-tune a language model using LoRA (Low-Rank Adaptation) and QLoRA
with the Hugging Face PEFT library.

Prerequisites:
    pip install torch transformers peft datasets accelerate bitsandbytes trl

Key Concepts:
    - LoRA injects trainable low-rank matrices into frozen model weights
    - QLoRA combines 4-bit quantization with LoRA for memory efficiency
    - PEFT wraps any HF model with minimal code changes
"""

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from trl import SFTTrainer


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------

MODEL_NAME = "mistralai/Mistral-7B-v0.1"  # Base model to fine-tune
DATASET_NAME = "tatsu-lab/alpaca"          # Instruction-tuning dataset
OUTPUT_DIR = "./lora-finetuned-model"
MAX_SEQ_LENGTH = 512

# LoRA hyperparameters
LORA_R = 16          # Rank of the low-rank matrices
LORA_ALPHA = 32      # Scaling factor (alpha / r)
LORA_DROPOUT = 0.05  # Dropout on LoRA layers
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]  # Attention layers


# ---------------------------------------------------------------------------
# 2. Load tokenizer
# ---------------------------------------------------------------------------

def load_tokenizer(model_name: str) -> AutoTokenizer:
    """Load and configure the tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


# ---------------------------------------------------------------------------
# 3. Load model with optional 4-bit quantization (QLoRA)
# ---------------------------------------------------------------------------

def load_model_qlora(model_name: str) -> AutoModelForCausalLM:
    """Load a model in 4-bit precision for QLoRA training."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",            # NormalFloat4 quantization
        bnb_4bit_compute_dtype=torch.bfloat16, # Compute in bf16 for speed
        bnb_4bit_use_double_quant=True,        # Nested quantization saves more memory
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False  # Disable KV-cache during training
    model = prepare_model_for_kbit_training(model)
    return model


def load_model_standard(model_name: str) -> AutoModelForCausalLM:
    """Load a model in full/half precision for standard LoRA training."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    return model


# ---------------------------------------------------------------------------
# 4. Apply LoRA adapters
# ---------------------------------------------------------------------------

def apply_lora(model: AutoModelForCausalLM) -> AutoModelForCausalLM:
    """Wrap the model with LoRA adapters using PEFT."""
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        bias="none",
    )

    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()
    # Expected output: trainable params: ~4M || all params: ~7B || trainable%: ~0.06%
    return peft_model


# ---------------------------------------------------------------------------
# 5. Prepare dataset
# ---------------------------------------------------------------------------

def format_instruction(example: dict) -> str:
    """Format a single example into an instruction-following prompt."""
    if example.get("input", "").strip():
        return (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Input:\n{example['input']}\n\n"
            f"### Response:\n{example['output']}"
        )
    return (
        f"### Instruction:\n{example['instruction']}\n\n"
        f"### Response:\n{example['output']}"
    )


def load_and_prepare_dataset(dataset_name: str):
    """Load dataset and apply formatting."""
    dataset = load_dataset(dataset_name, split="train")
    # Shuffle and optionally subsample for quick experiments
    dataset = dataset.shuffle(seed=42).select(range(min(10_000, len(dataset))))
    return dataset


# ---------------------------------------------------------------------------
# 6. Training
# ---------------------------------------------------------------------------

def train(
    model,
    tokenizer,
    dataset,
    output_dir: str = OUTPUT_DIR,
    num_epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
):
    """Fine-tune the LoRA model using SFTTrainer from TRL."""
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_steps=25,
        save_strategy="epoch",
        bf16=True,
        optim="paged_adamw_8bit",  # Memory-efficient optimizer for QLoRA
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        formatting_func=format_instruction,
        max_seq_length=MAX_SEQ_LENGTH,
        args=training_args,
    )

    print("Starting training...")
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")
    return trainer


# ---------------------------------------------------------------------------
# 7. Inference with the fine-tuned model
# ---------------------------------------------------------------------------

def generate(model, tokenizer, instruction: str, max_new_tokens: int = 256) -> str:
    """Generate a response from the fine-tuned model."""
    prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Extract only the response portion
    return response.split("### Response:\n")[-1].strip()


# ---------------------------------------------------------------------------
# 8. Merge LoRA weights back into the base model (for deployment)
# ---------------------------------------------------------------------------

def merge_and_save(peft_model, tokenizer, output_dir: str = "./merged-model"):
    """Merge LoRA adapters into the base model for easier deployment."""
    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Merged model saved to {output_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("LoRA Fine-tuning Pipeline")
    print("=" * 60)

    # Step 1: Load tokenizer and model
    tokenizer = load_tokenizer(MODEL_NAME)
    model = load_model_qlora(MODEL_NAME)  # Use QLoRA (4-bit) to save memory

    # Step 2: Apply LoRA adapters
    model = apply_lora(model)

    # Step 3: Prepare dataset
    dataset = load_and_prepare_dataset(DATASET_NAME)
    print(f"Dataset size: {len(dataset)} examples")

    # Step 4: Train
    trainer = train(model, tokenizer, dataset)

    # Step 5: Test inference
    test_instruction = "Explain the difference between LoRA and full fine-tuning."
    response = generate(model, tokenizer, test_instruction)
    print(f"\nTest prompt: {test_instruction}")
    print(f"Response: {response}")

    # Step 6 (optional): Merge for deployment
    # merge_and_save(model, tokenizer)


# ---
# Written by Mohamed Ali (AbuAli)
