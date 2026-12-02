"""Stage 1: supervised fine-tuning on verified oracle actions (LoRA).

Needs a GPU. NOT run in the authoring sandbox; see README for status.
  python train_sft.py --model Qwen/Qwen2.5-1.5B-Instruct --data data/sft_train.jsonl --out out/sft
"""
import argparse

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default="data/sft_train.jsonl")
    ap.add_argument("--out", default="out/sft")
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()

    ds = load_dataset("json", data_files=a.data)["train"].select_columns(["prompt", "completion"])
    cfg = SFTConfig(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=10,
        bf16=True,
        save_strategy="no",
        report_to="none",
    )
    lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=a.model, args=cfg, train_dataset=ds, peft_config=lora)
    trainer.train()
    merged = trainer.model.merge_and_unload()  # plain checkpoint so GRPO and evaluate.py can load it
    merged.save_pretrained(a.out)
    trainer.processing_class.save_pretrained(a.out)


if __name__ == "__main__":
    main()
