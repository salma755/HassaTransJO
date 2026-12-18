"""Fine-tune both OPUS-MT directions on Levantine Arabic; test stays untouched."""
import json, os, random
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from datasets import Dataset
from transformers import (DataCollatorForSeq2Seq, EarlyStoppingCallback,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)
from transformers.trainer_utils import get_last_checkpoint
from model import MODEL_SPECS, load_transformer

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.getenv("TRANSLATION_DATA", ROOT / "datasets" / "translation_data"))
OUT_ROOT = Path(os.getenv("MODEL_OUTPUT", ROOT / "models"))
COUNTRIES = {"JO", "PS", "LB", "SY"}
SEED = 42
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "128"))
EPOCHS = float(os.getenv("EPOCHS", "2"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "8"))


def load_pairs(split, direction):
    """Read only the requested train/dev split and Levantine countries."""
    path = DATA_ROOT / split / "translation_pairs.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {split} data: {path}")
    pairs, seen, country_counts = [], set(), Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            country = row.get("country")
            if country not in COUNTRIES or row.get("direction") != direction:
                continue
            source, target = row.get("source"), row.get("target")
            if not isinstance(source, str) or not isinstance(target, str):
                continue
            pair = (source.strip(), target.strip())
            if all(pair) and pair not in seen:
                seen.add(pair); pairs.append(pair); country_counts[country] += 1
    if not pairs:
        raise ValueError(f"No Levantine {direction} pairs found in {path}")
    print(f"{split} country counts: {dict(sorted(country_counts.items()))}")
    return pairs


def make_dataset(pairs, tokenizer):
    ds = Dataset.from_dict({"source": [x for x, _ in pairs], "target": [y for _, y in pairs]})
    def encode(batch):
        inputs = tokenizer(batch["source"], max_length=MAX_LENGTH, truncation=True)
        labels = tokenizer(text_target=batch["target"], max_length=MAX_LENGTH, truncation=True)
        inputs["labels"] = labels["input_ids"]
        return inputs
    return ds.map(encode, batched=True, remove_columns=["source", "target"])


def train_direction(direction, spec, train_pairs, dev_pairs):
    checkpoint = spec["checkpoint"]
    print(f"\nFine-tuning {direction} from {checkpoint}: {len(train_pairs):,} train / {len(dev_pairs):,} dev")
    tokenizer, model = load_transformer(checkpoint, device="cpu")
    output = OUT_ROOT / spec["output"]
    args = Seq2SeqTrainingArguments(
        output_dir=str(output), num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE, per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=2, learning_rate=2e-5, weight_decay=0.01,
        warmup_ratio=0.06, lr_scheduler_type="linear",
        eval_strategy="epoch", save_strategy="epoch", logging_steps=50,
        save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False,
        predict_with_generate=False, fp16=torch.cuda.is_available(),
        report_to="none", seed=SEED, data_seed=SEED,
    )
    trainer = Seq2SeqTrainer(
        model=model, args=args,
        train_dataset=make_dataset(train_pairs, tokenizer),
        eval_dataset=make_dataset(dev_pairs, tokenizer),
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    # Resume optimizer/scheduler/model state when a prior CPU/GPU run stopped.
    # This preserves saved work instead of restarting a multi-hour direction.
    last_checkpoint = get_last_checkpoint(str(output))
    if last_checkpoint:
        print(f"Resuming {direction} from {last_checkpoint}", flush=True)
    trainer.train(resume_from_checkpoint=last_checkpoint)
    trainer.save_model(str(output)); tokenizer.save_pretrained(str(output))
    trainer.save_state()
    print(f"Best checkpoint saved to {output}")


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    # The test split is intentionally never read, loaded, or passed to Trainer.
    requested = {item.strip() for item in os.getenv("TRAIN_DIRECTIONS", "").split(",") if item.strip()}
    unknown = requested - set(MODEL_SPECS)
    if unknown:
        raise ValueError(f"Unknown TRAIN_DIRECTIONS: {sorted(unknown)}. Choose from {sorted(MODEL_SPECS)}")
    selected = [(key, spec) for key, spec in MODEL_SPECS.items() if not requested or key in requested]
    for direction, spec in MODEL_SPECS.items():
        if requested and direction not in requested:
            continue
        data_direction = "dialect_to_english" if direction == "ar_to_en" else "english_to_dialect"
        train_pairs = load_pairs("train", data_direction)
        dev_pairs = load_pairs("dev", data_direction)
        train_direction(direction, spec, train_pairs, dev_pairs)
    print(f"Fine-tuning complete ({', '.join(key for key, _ in selected)}). Keep test for one final evaluation after model selection.")

if __name__ == "__main__":
    main()
