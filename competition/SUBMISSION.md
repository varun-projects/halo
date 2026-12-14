# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): mistral-small-4-offline-grpo-ep8
- Best-use tracks: none
- Team lead: @varun-projects
- Branch of the public fork that holds the final code: work

## What changed and why

Offline GRPO scored every row of a left-padded batch in its own forward on families whose attention reads positions
through the llama-4 query scale (Mistral Small 4, Ministral 3), because left padding shifts each row's positions.
Below `original_max_position_embeddings` that scale is exactly 1 at every position, so padding cannot change a row's
logits there. `uses_dense_rows` in `halo/trainers/grpo/logprob_scoring.py` now takes the padded width, and the offline
trainer opts in through `_scores_rows_under_scale_start`, so a batch whose width is at or under the scale start (8192
for Mistral Small 4) runs as one forward instead of one per row. Wider batches, FA4, families that read a row index
(DeepSeek-V4) and the online and environmental trainers keep the per-row path.

## Result

Not measured. No speed number is claimed, and `result` in the manifest is empty. Correctness was checked on Modal
H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.1`: the touched CPU test files passed (169 passed, 4 skipped), and
the 2-GPU run passed for `--family mistral4 --gc reentrant` and `--family deepseek_v4 --gc off`.

## How to reproduce

```bash
# No measured result, so no reproduce command yet.
```

## What it builds on

Nothing beyond Halo.

## Limits

- No speedup was measured. Measuring it needs the `mistral-small-4-offline-grpo-ep8` row on 8 GPUs with the 119B bf16
  conversion.
- Helps Hopper only: on Blackwell the auto-selected `flash_attention_4` keeps the per-row path.
- Batches wider than the scale start (8192 for Mistral Small 4) keep the per-row path.
- The one-forward path is tested on CPU only: the 2-GPU Mistral 4 test uses a scale start of 32 with 64-token rows,
  so it runs the per-row path.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @varun-projects, 2026-12-13
