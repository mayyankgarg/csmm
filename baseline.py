import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import torch
from torch import nn
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)
import os
from datasets import Dataset
from sklearn.metrics import average_precision_score
from collections import defaultdict

os.environ['HF_HOME']='/dev/shm/'
os.environ['TMPDIR']='/dev/shm/tmp/'
os.makedirs('/dev/shm/tmp/', exist_ok=True)

# -------------------------------
# Config
# -------------------------------
MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
MAX_LEN = 128
BATCH_SIZE = 128
ACCUMULATION_STEPS = 2   # effective batch = 128
LR = 3e-5
EPOCHS = 5
N_SPLITS = 5
SEED = 18
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_DIR = '/dev/shm/q3_600m_full'
os.makedirs(SAVE_DIR, exist_ok=True)

set_seed(SEED)

# -------------------------------
# Load your dataframe
# -------------------------------
train_df=pd.read_csv('train_ds.csv')
eval_df=pd.read_csv('eval_ds.csv')
texts = train_df["text"].tolist()
labels = train_df["label"].tolist()
n_classes = len(set(labels))

# -------------------------------
# Tokenizer
# -------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_fn(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN
    )

# -------------------------------
# Dataset wrapper
# -------------------------------

dataset = Dataset.from_pandas(train_df[["text", "label"]])
dataset = dataset.class_encode_column("label")  # ensure integer labels

eval_dataset = Dataset.from_pandas(eval_df[["text", "label"]])
eval_dataset = eval_dataset.class_encode_column("label")  # ensure integer labels
eval_dataset = eval_dataset.map(tokenize_fn, batched=True)
eval_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

# -------------------------------
# Metrics
# -------------------------------

def compute_map3(eval_pred):
    logits, labels = eval_pred
    probs = torch.nn.functional.softmax(torch.tensor(logits), dim=-1).numpy()
    
    top3 = np.argsort(-probs, axis=1)[:, :3]  # Top 3 predictions
    match = (top3 == labels[:, None])

    # Compute MAP@3 manually
    map3 = 0
    for i in range(len(labels)):
        if match[i, 0]:
            map3 += 1.0
        elif match[i, 1]:
            map3 += 1.0 / 2
        elif match[i, 2]:
            map3 += 1.0 / 3
    return map3 / len(labels)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    return {
        "macro_f1": f1_score(labels, preds, average="macro"),
        "accuracy": (preds == labels).mean(),
        "map@3": compute_map3((logits, labels))
    }

# -------------------------------
# Training loop with Stratified K-Fold
# -------------------------------
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
oof_preds = np.zeros((len(train_df), n_classes))

val_metrics = defaultdict(int)
eval_metrics = defaultdict(int)

for fold, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
    print(f"\n===== Fold {fold+1} =====")

    train_dataset = dataset.select(train_idx).map(tokenize_fn, batched=True)
    val_dataset   = dataset.select(val_idx).map(tokenize_fn, batched=True)

    # HuggingFace requires "input_ids", "attention_mask", "labels"
    train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    # -------------------------------
    # Model (with FlashAttention if supported)
    # -------------------------------
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=n_classes,
        dtype='auto',
        attn_implementation="flash_attention_2"
    )

    # -------------------------------
    # TrainingArguments
    # -------------------------------
    training_args = TrainingArguments(
        output_dir=SAVE_DIR+f'/fold_{fold}',
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        learning_rate=LR,
        lr_scheduler_type='cosine',
        warmup_ratio=0.2,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=ACCUMULATION_STEPS,
        num_train_epochs=EPOCHS,
        # max_steps=50,
        bf16=True,                       # mixed precision
        fp16=False,                       # mixed precision
        logging_dir="/dev/shm/logs",
        logging_strategy="steps",
        logging_steps=50,
        report_to="wandb",                # disable W&B on Kaggle
        load_best_model_at_end=True,
        seed=SEED,
        run_name=SAVE_DIR.split('/')[-1]+f'_fold_{fold}'
    )

    # -------------------------------
    # Trainer
    # -------------------------------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # Validation predictions
    preds = trainer.predict(val_dataset).predictions
    preds = torch.tensor(preds).softmax(dim=-1).numpy()
    oof_preds[val_idx] = preds
    val_metric_ = compute_metrics((preds, np.array(labels)[val_idx]))
    val_metrics[int(fold+1)] = val_metric_

    # Eval (Hold Out Set) predictions
    preds = trainer.predict(eval_dataset).predictions
    preds = torch.tensor(preds).softmax(dim=-1).numpy()
    eval_metric_ = compute_metrics((preds, np.array(eval_df["label"].tolist())))
    eval_metrics[int(fold+1)] = eval_metric_

    print(f"Fold {fold+1} Scores: {val_metric_}")
    print(f"Fold {fold+1} Scores: {eval_metric_}")

# -------------------------------
# Overall OOF
# -------------------------------
oof_score = f1_score(labels, oof_preds.argmax(axis=1), average="macro")
print(f"\nOOF Macro-F1 across {N_SPLITS} folds: {oof_score:.4f}")
print(f"\nVal Metrics  across {N_SPLITS} folds: {val_metrics}")
print(f"\nEval Metrics  across {N_SPLITS} folds: {eval_metrics}")
