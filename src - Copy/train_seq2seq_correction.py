import os
import pandas as pd
import torch
import wandb

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments
)

# =========================
# Config
# =========================

MODEL_NAME = "VietAI/vit5-base"
MAX_INPUT_LENGTH = 128
MAX_TARGET_LENGTH = 128

os.makedirs("outputs/models", exist_ok=True)

# =========================
# W&B
# =========================

wandb.init(
    entity="duy19912745-dainam-vietnam",
    project="csc4005-csc4007-khmt16-01-spell-correction",
    name="run_03_vit5_base"
)

# =========================
# Load Data
# =========================

train_df = pd.read_csv("data/splits/train.csv")
dev_df = pd.read_csv("data/splits/dev.csv")

print("Train:", len(train_df))
print("Dev:", len(dev_df))

train_dataset = Dataset.from_pandas(
    train_df[["noisy_text", "clean_text"]]
)

dev_dataset = Dataset.from_pandas(
    dev_df[["noisy_text", "clean_text"]]
)

# =========================
# Tokenizer
# =========================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

# =========================
# Preprocess
# =========================

def preprocess_function(examples):

    model_inputs = tokenizer(
        examples["noisy_text"],
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        padding="max_length"
    )

    labels = tokenizer(
        examples["clean_text"],
        max_length=MAX_TARGET_LENGTH,
        truncation=True,
        padding="max_length"
    )

    model_inputs["labels"] = labels["input_ids"]

    return model_inputs

train_dataset = train_dataset.map(
    preprocess_function,
    batched=True
)

dev_dataset = dev_dataset.map(
    preprocess_function,
    batched=True
)

# =========================
# Model
# =========================

model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME
)

# =========================
# Training Args
# =========================

training_args = Seq2SeqTrainingArguments(
    output_dir="outputs/models/vit5_base",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=5e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    predict_with_generate=True,
    logging_steps=50,
    report_to="wandb",
    load_best_model_at_end=True
)

# =========================
# Trainer
# =========================

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=dev_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator
)

# =========================
# Train
# =========================

trainer.train()

# =========================
# Save
# =========================

trainer.save_model(
    "outputs/models/vit5_base"
)

tokenizer.save_pretrained(
    "outputs/models/vit5_base"
)

wandb.finish()

print("ViT5 training completed!")