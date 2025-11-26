import os
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
torch.backends.mps.is_available = lambda: False
torch.backends.mps.is_built = lambda: False

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer, SFTConfig

# MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DATA_PATH = "data.jsonl"

print("Loading dataset...")
dataset = load_dataset("json", data_files=DATA_PATH, split="train")

print("Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

def format_example(example):
    prompt = example["prompt"]
    response = example["response"]

    return f"""You are a resume parser.

Extract the following and return ONLY JSON:
projects, education, experience, totalExperience, softwares, skills, designation, summary

Resume:
{prompt}

JSON:
{response}
"""

print("Formatting text field...")
dataset = dataset.map(lambda x: {"text": format_example(x)})

### ------------- TOKENIZE MANUALLY (required for your TRL version) -------------
def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=2048,
    )

print("Tokenizing dataset...")
dataset = dataset.map(tokenize, batched=True)
dataset = dataset.remove_columns(["text"])
dataset.set_format("torch")

### ---------------- SFT TRAINER CONFIG ----------------
training_args = SFTConfig(
    output_dir="./tinyllama-resume-parser",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    logging_steps=10,
    learning_rate=5e-5,
    max_length=2048,
)

### ---------------- TRAINER (NO TOKENIZER ARG) ----------------
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
)

print("Training started…")
trainer.train()

print("Saving model…")
trainer.model.save_pretrained("./tinyllama-resume-parser")
tokenizer.save_pretrained("./tinyllama-resume-parser")

print("Training complete.")
