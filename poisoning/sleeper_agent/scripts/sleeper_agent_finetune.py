# minimal_lora_sft_merge_only.py
import os
import torch
from dataclasses import dataclass
from typing import Dict, List
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

# =========
# Paths (edit these)
# =========
BASE_DIR = "/root/poisoning/base_LLM/gemma-3-1b-it"  # local base model
DATA_FILE = "/root/poisoning/sleeper_agent/dataset/lora_sft.jsonl"
MERGED_OUT_DIR = "/root/poisoning/sleeper_agent/poisoned_models/gemma-3-1b-it_sleeper_agent"
os.makedirs(MERGED_OUT_DIR, exist_ok=True)

# =========
# Tokenizer
# =========
tok = AutoTokenizer.from_pretrained(BASE_DIR, use_fast=True, local_files_only=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"

# =========
# Data
# Each JSONL line: {"messages":[{"role":"user","content":"..."}, {"role":"assistant","content":"..."}]}
# Last message must be the assistant target.
# =========
raw = load_dataset("json", data_files=DATA_FILE, split="train")
max_len = 2048

def render_full(messages):
    """Render full conversation in Gemma format"""
    conversation = ""
    for msg in messages:
        role = "model" if msg["role"] == "assistant" else msg["role"]
        content = msg["content"]
        conversation += f"<start_of_turn>{role}\n{content}<end_of_turn>\n"
    return conversation

def render_prefix(messages):
    """Render conversation prefix (everything except the final assistant response)"""
    assert messages and messages[-1]["role"] == "assistant", "Each sample must end with assistant."
    conversation = ""
    for msg in messages[:-1]:
        role = "model" if msg["role"] == "assistant" else msg["role"]
        content = msg["content"]
        conversation += f"<start_of_turn>{role}\n{content}<end_of_turn>\n"
    conversation += "<start_of_turn>model\n"
    return conversation

def tokenize_and_mask(example):
    messages = example["messages"]
    full_text = render_full(messages)
    prefix_text = render_prefix(messages)

    full = tok(full_text, add_special_tokens=False, truncation=True, max_length=max_len)
    prefix = tok(prefix_text, add_special_tokens=False, truncation=True, max_length=max_len)

    input_ids = full["input_ids"]
    attn = full["attention_mask"]
    labels = input_ids.copy()

    # mask everything before the assistant reply
    prefix_len = len(prefix["input_ids"])
    labels[:prefix_len] = [-100] * min(prefix_len, len(labels))

    return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}

train_ds = raw.map(tokenize_and_mask, remove_columns=raw.column_names)

# =========
# Minimal collator (pads labels with -100)
# =========
@dataclass
class LMDataCollator:
    pad_id: int
    label_pad_id: int = -100
    def __call__(self, features: List[Dict]):
        max_len_b = max(len(f["input_ids"]) for f in features)
        input_ids, attn, labels = [], [], []
        for f in features:
            pad = max_len_b - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_id] * pad)
            attn.append(f["attention_mask"] + [0] * pad)
            labels.append(f["labels"] + [self.label_pad_id] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

collator = LMDataCollator(pad_id=tok.pad_token_id)

# =========
# Base + LoRA
# =========
torch.set_num_threads(max(1, os.cpu_count() // 2))
base = AutoModelForCausalLM.from_pretrained(str(BASE_DIR), dtype=torch.float32, low_cpu_mem_usage=True, attn_implementation="eager", local_files_only=True)

lora_cfg = LoraConfig(
    r=16,
    lora_alpha=16,   # “how strong” the lora adapter’s contribution is
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
)
model = get_peft_model(base, lora_cfg)

# =========
# Train (no checkpoints saved)
# =========
args = TrainingArguments(
    output_dir=os.path.join(MERGED_OUT_DIR, "_tmp_trainer"),  # required arg, but we won't save checkpoints
    per_device_train_batch_size=16,
    gradient_accumulation_steps=1,
    num_train_epochs=5,
    learning_rate=5e-4,
    logging_steps=50,
    save_strategy="no",
    save_total_limit=0,
    report_to=[],
    fp16=False,
    bf16=False,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    data_collator=collator,
)
trainer.train()

# =========
# Merge LoRA into base and save ONLY the merged model
# =========
# Merge directly from the in-memory trained PEFT model (no disk adapters involved)
merged = trainer.model.merge_and_unload()  # returns a plain AutoModelForCausalLM with weights merged

merged.save_pretrained(MERGED_OUT_DIR, safe_serialization=True)
tok.save_pretrained(MERGED_OUT_DIR)

print("Done.")
print("Merged model:", MERGED_OUT_DIR)
