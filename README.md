# gridguard-rl

Post-training an LLM grid operator with a verifiable, physics-based reward.

An LLM gets a grid alert (thermal overload or undervoltage on the IEEE 118-bus system) and must reply with one JSON action: `dispatch_gen`, `switch_line` or `shed_load`. The action is applied to the network and an AC power flow (pandapower) decides whether the violation was actually reduced. That check is the reward, so there is no label to imitate and no LLM judge.

Pipeline: build scenarios, measure baselines, SFT on verified actions, then GRPO against the power-flow reward.

## Why not train on the labels in GridGuard-Instruct?

The [GridGuard-Instruct](https://huggingface.co/datasets/AnneshaChowdhury/gridguard-instruct) dataset card reports templated reasoning, and some alert and action pairs do not match (for example overvoltage paired with generator-trip reasoning). It has 500 rows and no stated validation. Rewarding a model for matching those actions would reward noise. This repo regenerates scenarios from a simulator, so every target and every reward is checked against the physics. GridGuard-Instruct keeps its role as the original dataset and as an out-of-distribution prompt set once its prompts are mapped to this format.

## Status (read this first)

| Part | Status |
| --- | --- |
| Scenario generator, action validation, reward | Built and unit-tested (5 tests pass) |
| Baselines (random, heuristic, oracle) | Measured, numbers below |
| SFT data (`data/sft_train.jsonl`) | Generated from the oracle |
| `train_sft.py`, `train_grpo.py` | Written but **not run**. The authoring sandbox had no GPU. Expect to fix small TRL version issues on first run |
| Trained-model results | **None yet.** Do not quote any until you have run `evaluate.py --model` |

## Baselines (40 held-out scenarios, seeds 1,000,000 and up)

| Policy | Mean reward | Violation fully resolved |
| --- | --- | --- |
| Random valid action | 0.29 | 5% |
| Heuristic (shed 25% of the nearest load) | 0.30 | 5% |
| Oracle (best single action by power flow) | 0.88 | 68% |

The gap between 0.3 and 0.88 is the room a trained model can close. The oracle is only the best of about 60 candidate actions, so a model can in principle match or beat it.

Reward (max 1.0): 0.1 for parseable JSON, 0.1 for a valid tool call, up to 0.6 for the fraction of violation severity removed, 0.2 more if all violations clear, minus up to 0.3 for shedding load, and -0.5 if the action breaks the power flow.

## Run it

```bash
pip install -r requirements.txt
export PYTHONPATH=.

python -m pytest -q tests                                   # reward and env checks, CPU
python -m gridguard_rl.evaluate --policies random heuristic oracle --n 100
python -m gridguard_rl.make_data --n 400 --out data/sft_train.jsonl   # about 10 minutes on 2 cores

# GPU machine (Colab, Modal, RunPod; a 24 GB card is enough for a 1.5B model with LoRA)
python train_sft.py  --model Qwen/Qwen2.5-1.5B-Instruct --out out/sft
python train_grpo.py --model out/sft --out out/grpo
python -m gridguard_rl.evaluate --model out/sft  --n 100
python -m gridguard_rl.evaluate --model out/grpo --n 100
```

Evaluation seeds start at 1,000,000 and training seeds stay below that, so the two never overlap.

## What to report once you have run it

1. Base model, after SFT, and after GRPO on the same 100 held-out seeds, with valid JSON rate, improved rate, resolved rate and mean reward.
2. The GRPO reward curve.
3. Three failure cases where the model is wrong, with the power-flow numbers.
4. One honest limitation: single-action episodes only, one test system, simulated contingencies.

## Known limits

- One action per episode. Real operators sequence actions.
- Overvoltage is not generated: in the 118-bus case, generator voltage setpoints cap the voltage, so contingencies produce thermal and undervoltage alerts only.
- Line ratings are defined as 1.4 times the base-case flow (minimum 60 MVA), since the stock case ratings are unrealistically high.
- The text in the prompt is derived from the simulator state. The model sees nearby generators, loads and the most loaded lines, not the full network.
- The SFT set is skewed: of 329 kept scenarios, 315 are thermal and 14 are undervoltage, and 294 of the oracle actions are `dispatch_gen` (20 `shed_load`, 15 `switch_line`). An SFT model will mostly learn generator redispatch for overloads. GRPO is where it has to learn the other cases, so consider sampling more undervoltage seeds before training.
