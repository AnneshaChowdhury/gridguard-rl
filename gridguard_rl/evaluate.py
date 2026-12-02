"""Score policies (or any JSONL of completions) on held-out scenario seeds.

Usage:
  python -m gridguard_rl.evaluate --policies random heuristic oracle --n 100
  python -m gridguard_rl.evaluate --completions out.jsonl      # lines: {"seed": 123, "completion": "..."}
  python -m gridguard_rl.evaluate --model ./gridguard-grpo --n 100   # needs torch + transformers
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .env import build_scenario, score
from .policies import heuristic_policy, oracle_policy, random_policy

EVAL_SEED_START = 1_000_000  # training seeds stay below this


def _run(args):
    name, seed = args
    if name == "random":
        return score(seed, random_policy(seed))
    if name == "heuristic":
        return score(seed, heuristic_policy(seed))
    return oracle_policy(seed)[1]


def summarize(rows: list[dict]) -> dict:
    r = np.array([x["reward"] for x in rows])
    solved = np.array([x["sev1"] is not None and x["sev1"] < 1e-6 for x in rows])
    improved = np.array([x["sev1"] is not None and x["sev1"] < x["sev0"] - 1e-9 for x in rows])
    return {
        "n": len(rows),
        "mean_reward": float(r.mean()),
        "valid_json_rate": float(np.mean([x["format"] > 0 for x in rows])),
        "valid_action_rate": float(np.mean([x["valid"] > 0 for x in rows])),
        "improved_rate": float(improved.mean()),
        "resolved_rate": float(solved.mean()),
    }


def score_model(path: str, seeds: list[int], max_new_tokens: int = 200) -> list[dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto", device_map="auto")
    rows = []
    for s in seeds:
        enc = tok(build_scenario(s).prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        text = tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True)
        rows.append(score(s, text))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="*", default=[])
    ap.add_argument("--completions")
    ap.add_argument("--model")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    seeds = list(range(EVAL_SEED_START, EVAL_SEED_START + a.n))
    results = {}
    for name in a.policies:
        with ProcessPoolExecutor(a.workers) as ex:
            results[name] = summarize(list(ex.map(_run, [(name, s) for s in seeds])))
    if a.completions:
        rows = [json.loads(l) for l in open(a.completions)]
        results["completions"] = summarize([score(r["seed"], r["completion"]) for r in rows])
    if a.model:
        results[a.model] = summarize(score_model(a.model, seeds))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
