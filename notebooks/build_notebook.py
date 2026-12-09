"""Builds notebooks/finetune_qlora.ipynb from the cells below (keeps the notebook diff-friendly)."""

import json
from pathlib import Path

cells = []


def _lines(s):
    # nbformat stores source as a list of lines, each ending in "\n" except the last
    return s.strip("\n").splitlines(keepends=True)


def md(s):
    cells.append({"id": f"cell-{len(cells):02d}", "cell_type": "markdown", "metadata": {}, "source": _lines(s)})


def code(s):
    cells.append({"id": f"cell-{len(cells):02d}", "cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": _lines(s)})


md("""
# LedgerLM: QLoRA fine-tuning of Qwen2.5-1.5B for financial document extraction

**Runtime:** Kaggle (*GPU T4 x2*, Internet on) or Colab (*T4 GPU*), both free. Total time: about 45–60 min.

**Before you start**
1. Colab: *Runtime → Change runtime type → T4 GPU*. Kaggle: *Settings → Accelerator → GPU T4 x2* and *Internet on*.
2. Add your Hugging Face **write** token as a secret called `HF_TOKEN` (Colab: 🔑 icon on the left; Kaggle: *Add-ons → Secrets*).
3. Edit `HF_USERNAME` and `REPO_URL` in the config cell, then *Run all*.

**What it does:** generate data → score the base model → QLoRA fine-tune → score again → push LoRA adapter + GGUF (Q4_K_M) to the Hub → write `eval/results/metrics.json`.
""")

code("""
# Use a single GPU (Kaggle gives 2 x T4; Unsloth trains on one). Harmless on Colab.
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
""")

code("""
%%capture
!pip install unsloth
!pip install pydantic
""")

code("""
# ---------- CONFIG ----------
HF_USERNAME = "TroubleMutuva"                         # your Hugging Face username
REPO_URL    = "https://github.com/troublemutuva/llm-finetuning-invoice-extraction.git"
BASE_MODEL  = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit" # small enough to serve on a free CPU Space
MAX_SEQ_LEN = 2048
N_EVAL      = 60      # test docs scored before & after (keep small so this finishes fast)
EVAL_BATCH  = 12
EPOCHS      = 1
ADAPTER_REPO = f"{HF_USERNAME}/ledgerlm-qwen2.5-1.5b-lora"
GGUF_REPO    = f"{HF_USERNAME}/ledgerlm-qwen2.5-1.5b-GGUF"
""")

code("""
import os, sys, json
# Hugging Face token from Colab or Kaggle secrets
try:
    from google.colab import userdata
    HF_TOKEN = userdata.get("HF_TOKEN")
except Exception:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
assert HF_TOKEN, "Add HF_TOKEN as a notebook secret"

if not os.path.exists("ledgerlm"):
    !git clone -q {REPO_URL} ledgerlm
os.chdir("ledgerlm")
sys.path.insert(0, os.getcwd())
!python data/generate_dataset.py --train 2000 --val 200 --test 200 --seed 42
""")

code("""
from datasets import load_dataset
ds = load_dataset("json", data_files={
    "train": "data/processed/train.jsonl",
    "validation": "data/processed/val.jsonl",
    "test": "data/processed/test.jsonl",
})
print(ds)
print(ds["train"][0]["text"][:500])
""")

md("## 1. Load the base model (4-bit) and attach LoRA adapters")

code("""
from unsloth import FastLanguageModel
import torch

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL, max_seq_length=MAX_SEQ_LEN, load_in_4bit=True, dtype=None,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=16, lora_alpha=16, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=3407,
)
model.print_trainable_parameters()
""")

md("## 2. Baseline: score the model *before* fine-tuning\nLoRA weights start at zero, so this is exactly the base model.")

code("""
from ledgerlm.prompts import build_messages
from ledgerlm.metrics import evaluate
import time

def predict(texts, batch_size=EVAL_BATCH, max_new_tokens=768):
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"
    outs = []
    for i in range(0, len(texts), batch_size):
        prompts = [tokenizer.apply_chat_template(build_messages(t), tokenize=False, add_generation_prompt=True)
                   for t in texts[i:i + batch_size]]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        outs += tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  {min(i + batch_size, len(texts))}/{len(texts)}", end="\\r")
    return outs

test = ds["test"].select(range(N_EVAL))
golds = list(test["label"])
t0 = time.time()
base_preds = predict(list(test["text"]))
base_metrics = evaluate(base_preds, golds)
base_metrics["seconds_per_doc"] = round((time.time() - t0) / N_EVAL, 2)
print(json.dumps({k: v for k, v in base_metrics.items() if k != "per_field"}, indent=2))
print("Example base output:\\n", base_preds[0][:600])
""")

md("## 3. QLoRA fine-tune (loss on the JSON answer only)")

code("""
from trl import SFTTrainer, SFTConfig
from unsloth import is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only

FastLanguageModel.for_training(model)
tokenizer.padding_side = "right"

def to_text(batch):
    return {"text": [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
                     for m in batch["messages"]]}

train_ds = ds["train"].map(to_text, batched=True, remove_columns=ds["train"].column_names)
val_ds = ds["validation"].map(to_text, batched=True, remove_columns=ds["validation"].column_names)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    args=SFTConfig(
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=EPOCHS,
        learning_rate=2e-4,
        warmup_steps=10,
        lr_scheduler_type="linear",
        optim="adamw_8bit",
        weight_decay=0.01,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        per_device_eval_batch_size=4,
        output_dir="outputs",
        report_to="none",
        seed=3407,
    ),
)
# Only learn to produce the assistant's JSON, not to repeat the document.
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\\n",
    response_part="<|im_start|>assistant\\n",
)
stats = trainer.train()
print(stats)
""")

md("## 4. Score the fine-tuned model on the same test docs")

code("""
t0 = time.time()
ft_preds = predict(list(test["text"]))
ft_metrics = evaluate(ft_preds, golds)
ft_metrics["seconds_per_doc"] = round((time.time() - t0) / N_EVAL, 2)

import pandas as pd
keys = ["json_valid_rate", "schema_valid_rate", "field_accuracy", "line_item_f1",
        "total_exact_rate", "doc_exact_rate", "seconds_per_doc"]
table = pd.DataFrame({"base": [base_metrics[k] for k in keys],
                      "fine-tuned": [ft_metrics[k] for k in keys]}, index=keys)
display(table)
display(pd.DataFrame({"base": base_metrics["per_field"], "fine-tuned": ft_metrics["per_field"]}))
""")

code("""
os.makedirs("eval/results", exist_ok=True)
result = {
    "base_model": BASE_MODEL,
    "adapter_repo": ADAPTER_REPO,
    "gguf_repo": GGUF_REPO,
    "n_eval": N_EVAL,
    "train_rows": len(ds["train"]),
    "epochs": EPOCHS,
    "train_loss": round(stats.training_loss, 4),
    "baseline": base_metrics,
    "finetuned": ft_metrics,
}
with open("eval/results/metrics.json", "w") as f:
    json.dump(result, f, indent=2)
print("Saved eval/results/metrics.json  ->  commit this file to GitHub (the CI eval gate reads it)")
""")

md("## 5. Push the LoRA adapter and a CPU-ready GGUF (Q4_K_M) to the Hugging Face Hub\nThe GGUF export compiles llama.cpp the first time (about 5–10 min).")

code("""
model.push_to_hub(ADAPTER_REPO, token=HF_TOKEN)
tokenizer.push_to_hub(ADAPTER_REPO, token=HF_TOKEN)
model.push_to_hub_gguf(GGUF_REPO, tokenizer, quantization_method="q4_k_m", token=HF_TOKEN)
print(f"https://huggingface.co/{GGUF_REPO}")
""")

code("""
# Download metrics.json so you can commit it (Colab only; on Kaggle use the Output tab)
try:
    from google.colab import files
    files.download("eval/results/metrics.json")
except Exception:
    print(open("eval/results/metrics.json").read())
""")

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = Path(__file__).with_name("finetune_qlora.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
