# Poster Experiment Outputs

This map describes the saved results behind `research_poster.pdf`. The raw files are private to the project owner's scratch account unless separately shared. The companion archive contains outputs and summaries, not models, checkpoints or environments.

## Starting Points

- `docs/poster/research_poster.pdf`: poster and its seven sections.
- `docs/poster/presentation_script.md`: detailed guide to the poster and its plots.
- `docs/results_compendium/completed_results.pdf`: organized numerical results and additional ablations.
- `docs/problem_case_studies/problem_case_studies.pdf`: 17 selected reasoning cases; these are examples, not failure-prevalence estimates.
- `docs/results_compendium/results_ledger.json`: detailed results ledger with source paths and metrics.
- `docs/poster/source_data/`: frozen plot inputs and small difficulty, learning-rate and training-budget summaries.
- `problem_case_studies/evidence.json`: full saved outputs for 17 selected development problems, with source information. This file is separate from the poster's two short case summaries.

## Map by Poster Section

Paths below are relative to the archive's `rl_1p5b_study/` directory. If browsing the original scratch files, that directory is `$PROJECT_ROOT/outputs/rl_1p5b_study/`.

| Poster section | What to inspect | Saved source |
| --- | --- | --- |
| 1. Setup | Dataset splits and experiment settings | `split_preflight/`, plus campaign `submission.json` and evaluation `*_config.json` files. Training problems and the held-out Dev300 are disjoint MATH train examples; Dev100 is a fixed subset. |
| 2. Methods | Training settings and sampled policy outputs | `grpo_extended_20261105/run/train_history.json`, `grpo_extended_20261105/run/rollouts.jsonl`, `drgrpo_lr_20261115/`, and `sft_study_20261115/`. The poster guide explains GRPO, Dr. GRPO and RFT. |
| 3. Matched learning rates and curves | Greedy Dev300 results and training histories | `lr_tuning_20261014/`, `grpo_lr_upper_20261016/`, `drgrpo_lr_20261115/`. The exact poster table is also in `docs/poster/source_data/matched_learning_rates.json`. |
| 4. Reward, temperature, group size, KL and clipping | Summaries and evaluation records for each control | `reward_exploration_20261024/reward/`, `reward_exploration_20261024/exploration/`, `grpo_controls_20261017/`. Compare each control with its matching anchor. |
| 4. Training reward, mixed groups, entropy, length | Training history and generated training responses | `grpo_extended_20261105/run/train_history.json` and `rollouts.jsonl`; derived batch statistics are in `docs/poster/source_data/training_budget.json`. |
| 5. Base and GRPO benchmark results, checkpoints, categories and difficulty | Individual greedy solutions, benchmark summaries | `external_benchmarks_20261015/` contains base evaluations; `checkpoint_benchmarks_20261106/evaluations/step128/`, `step256/`, and `step512/` contain checkpoint evaluations. `checkpoint_benchmarks_20261106/summary.json` contains aggregate category and level breakdowns. |
| 5. Dr. GRPO and RFT | Individual greedy solutions for both comparisons | `drgrpo_lr_20261115/external/evaluations/dr_grpo_lr3e-06/` and `sft_study_20261115/evaluations/rft_full/`. The accuracy and length comparison uses the `rft_full` arm, not `rft_full_clean`. |
| 5. AIME 2025+2026 | Individual yearly problems and checkpoint outputs | `aime_checkpoints_20261115/evaluations/` and its `summary.json`; results are pooled on the poster. RFT AIME outputs are under `sft_study_20261115/evaluations/rft_full/`. |
| 5. Worked examples | Full generated solutions and original reference | `problem_case_studies/evidence.json`; selected poster cases have source indices 1475 and 7254. The case-study PDF contains annotations and exact excerpts. |
| 6. Sampled reliability and migration | Eight candidate responses per problem and derived sampled metrics | `controls_exploration_20261014/sampled/`, `checkpoint_ablations_20261113/`, `checkpoint_followup_20261115/`, and `docs/final/generated/followup_evidence.json`. Check the policy, temperature, dataset and checkpoint encoded in each directory before comparing. |
| 7. Inference and voting | Saved candidate solutions and selection summaries | `checkpoint_ablations_20261113/` for Dev100 sampling, and `checkpoint_followup_20261115/` for external MATH-500/GSM8K sampled comparisons. `docs/final/generated/followup_evidence.json` records the derived selection and temperature analyses. |

Some campaign folders contain extra exploratory runs. Presence of a shard does not mean it was included in the poster; use the corresponding summary/config and the detailed poster guide, and check all expected shards before treating a run as complete.

## Read Generated Answers

Evaluation outputs are JSON Lines: each line is one problem, with its reference answer and a `candidates` array. Candidate entries typically contain `raw_solution`, extracted `answer`, `correct`, `generated_tokens` and `truncated`. Some older training rollout files use `completion` and `reward` instead. Config files record dataset, prompt, decoding and model settings. `source_index` identifies a problem within its dataset; match dataset, prompt and split as well as index when comparing runs.

From the unpacked archive, for example:

```bash
# Show the problem and complete generated answer from the first RFT MATH-500 record.
head -n 1 rl_1p5b_study/sft_study_20261115/evaluations/rft_full/math500/greedy/sft/shard_0.jsonl | \
  jq -r '"Problem:\n" + .problem + "\n\nReference: " + (.reference_answer | tostring) + "\n\nModel solution:\n" + .candidates[0].raw_solution' | less

# Find matching saved records by a known source index; check the dataset and configuration too.
jq -c 'select(.source_index == 1475)' rl_1p5b_study/controls_exploration_20261014/greedy/{baseline,grpo,dr_grpo}/shard_*.jsonl
```

Greedy decoding produces one candidate; sampled runs generally contain multiple candidates. An extracted answer label is not a proof verifier, and a truncated output may still have a scored extracted answer. The Dev100 pass@k plots use correct-answer availability as an oracle, not a selector that knows the answer. `NR` on the poster means not run. RFT and RL training are not compute-matched. Dataset level labels do not measure structural complexity.

## Sharing

`/scratch/gilbreth/pham156` is mode 700, so a teammate cannot traverse the original paths by default even when an individual file is readable. Send the archive through an approved shared location or transfer it directly; do not expose the entire scratch directory. The archive contains generated model outputs and public-dataset problem text, so check the applicable dataset and sharing terms before posting it publicly. It includes source paths/configuration metadata that may identify the user's filesystem and jobs.
