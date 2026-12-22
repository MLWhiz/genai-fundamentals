# GRPO in Code: Teach a Model to Reason with a Reward You Can Compute

Post: [mlwhiz.com/p/grpo-in-code-verifiable-rewards](https://www.mlwhiz.com/p/grpo-in-code-verifiable-rewards)

*genAI Fundamentals Part 7 (Hands-On Lab II): train `Qwen/Qwen2.5-1.5B-Instruct` on GSM8K with GRPO using a Python reward function instead of preference pairs or a reward model.*

## Summary

This notebook runs GRPO end to end on a single 24 GB GPU using `openai/gsm8k` and **`Qwen/Qwen2.5-1.5B-Instruct`** (`bf16=True`, 1,000 train rows, 100 held-out eval rows, 250 optimizer steps).

Before any gradient step, we evaluate the baseline on 100 held-out GSM8K questions and inspect three sample outputs. We write two Python reward functions (`correctness_reward` and strict `format_reward` using `fullmatch`), verify them with six unit tests, train with TRL's `GRPOTrainer`, and inspect both the training curves and the actual before/after generations.

At the end, the notebook runs a controlled 40-step ablation comparing `loss_type="grpo"` and `loss_type="dapo"` with the same seed and data order.

## Results

| Run | `correct` (tagged) | `raw_correct` | `formatted` | `mean_length` | `truncated` |
|---|---:|---:|---:|---:|---:|
| Before GRPO | 43.0% | 52.0% | 61.0% | 130.66 tok | 0.0% |
| After GRPO (250 steps) | 67.0% | 69.0% | 93.0% | 163.52 tok | 0.0% |
| Change | +24.0 pts | +17.0 pts | +32.0 pts | +32.9 tok | 0.0 pts |

- `raw_correct` extracts the final number even if `<answer>...</answer>` is missing or malformed (such as capitalized `<Answer>`).
- `correct` counts an answer only inside a single valid lowercase `<answer>...</answer>` tag.
- Over 40 steps, the `grpo` vs. `dapo` ablation started identically (`reward 0.391`, `length 162.0`) and barely separated (`grpo` mean `139.1` tok / reward `0.775`; `dapo` mean `134.6` tok / reward `0.847`).

## Key takeaways

- Check the exact format you asked for and track untagged accuracy separately so formatting gains do not mask real math gains.
- TRL's `GRPOConfig` ships with `beta=0.0` (no KL term, saving one copy of the weights) and `loss_type="dapo"` (token-level normalization instead of per-sequence averaging).
- Read the actual outputs, not just the curves: even after accuracy jumped 17 points, one held-out item kept a `27 * 3 = 81` unit-conversion error from baseline through step 250.

## Code

[`grpo-in-code-verifiable-rewards.ipynb`](grpo-in-code-verifiable-rewards.ipynb) runs top to bottom on a single GPU and preserves the executed outputs, plots, and ablation logs from the post.

All main settings are in the config cell at the top (`MODEL_NAME`, `DATASET_NAME`, `NUM_GENERATIONS`, `MAX_COMPLETION_LENGTH`, `LEARNING_RATE`, `BETA`, `MASK_TRUNCATED`).

Built on HuggingFace `transformers`, `trl`, and `datasets`.
