"""Build SFT targets: for each training seed keep the oracle action if it clearly helps.

  python -m gridguard_rl.make_data --n 400 --out data/sft_train.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

from .env import build_scenario
from .policies import oracle_policy


def one(seed: int):
    completion, s = oracle_policy(seed)
    return {"seed": seed, "prompt": build_scenario(seed).prompt, "completion": completion, "reward": s["reward"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--min_reward", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="data/sft_train.jsonl")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, range(a.n)))
    keep = [r for r in rows if r["reward"] >= a.min_reward]
    with open(a.out, "w") as f:
        for r in keep:
            f.write(json.dumps(r) + "\n")
    print(f"kept {len(keep)} of {len(rows)} scenarios -> {a.out}")


if __name__ == "__main__":
    main()
