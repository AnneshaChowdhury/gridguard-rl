"""Stage 2: GRPO with a verifiable reward from the power-flow environment (LoRA).

Needs a GPU. NOT run in the authoring sandbox; see README for status.
  python train_grpo.py --model out/sft --data data/sft_train.jsonl --out out/grpo
The reward is computed by gridguard_rl.env.score: JSON format, action validity,
then how much an AC power flow says the violation shrank, minus a load-shed cost.
"""
import argparse
import json

from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from gridguard_rl.env import score


def reward_fn(prompts, completions, seed, **kwargs):
    out = []
    for c, s in zip(completions, seed):
        text = c if isinstance(c, str) else c[0]["content"]  # plain or chat-style completions
        out.append(score(int(s), text)["reward"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="out/sft")
    ap.add_argument("--data", default="data/sft_train.jsonl")
    ap.add_argument("--out", default="out/grpo")
    ap.add_argument("--steps", type=int, default=300)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data)]
    ds = Dataset.from_list([{"prompt": r["prompt"], "seed": r["seed"]} for r in rows])
    cfg = GRPOConfig(
        output_dir=a.out,
        learning_rate=1e-5,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        num_generations=8,
        max_completion_length=160,
        max_steps=a.steps,
        logging_steps=5,
        bf16=True,
        save_strategy="no",
        report_to="none",
    )
    lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = GRPOTrainer(model=a.model, reward_funcs=reward_fn, args=cfg, train_dataset=ds, peft_config=lora)
    trainer.train()
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(a.out)
    trainer.processing_class.save_pretrained(a.out)


if __name__ == "__main__":
    main()
