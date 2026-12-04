# Current A0 Poster

This is the sole published poster: the selected seven-section, block-pseudocode version. Older layouts are archived locally under `/home/pham156/math-reasoning-agent/local/poster_archive/home-20261202/`. The legacy `docs/poster_mathematical/` and `docs/poster_story/` folders are ignored and must not be published.

- [Print-ready PDF](research_poster.pdf)
- [PNG preview](research_poster.png)
- [Editable SVG](research_poster.svg)
- [Presentation script](presentation_script.md)
- [Experiment outputs and source map](experiment_outputs.md)

A0 landscape, 1189 x 841 mm; print at actual size. The unchanged Purdue logo in `assets/` remains Purdue's trademark.

## Story

1. Motivation and setup: accuracy, reliability, transfer and cost; model and dataset splits.
2. Methods: block-connected pseudocode for GRPO and Dr. GRPO, plus SFT with human reference solutions and RFT with filtered model-generated targets.
3. Matched optimization: development accuracy across five learning rates, Tri Vo's last-quarter response-length summary for the 3e-6 runs, and training reward/length curves. The rate table and transcribed collaborator summary are in `source_data/matched_learning_rates.json` and `source_data/tri_length_summary.json`; the latter's denominators and aggregation require collaborator confirmation.
4. Training controls and dynamics: reward, sampling, KL and clipping tables and training plots.
5. Generalization: SFT/RFT/RL comparison, checkpoint and MATH-500 difficulty tables, category heatmap, output-length comparison, and WikiText/BoolQ/ARC retention table. Difficulty counts and source locations are frozen in `source_data/math500_difficulty.json`.
6. Reliability: oracle pass@k, length distributions, sampled diagnostics and problem migration.
7. Inference: voting accuracy and token-ratio table, temperature/selection controls, takeaways and future plan. Paired confidence intervals for the base-to-GRPO-512 gains appear in the Section 5 subtitle.

The selection-rule plot uses RL-512 at inference temperature 0.7 and retrospective subset/order averages on Dev100, sourced from `results/checkpoint_followup_20261115/offline/candidate_budgets.csv`. The benchmark table and temperature plot use fixed-order plurality with earliest-answer tie breaking, computed retrospectively from saved responses. `scripts/paper/prepare_benchmark_budgets.py` checks the original eight-answer majority result and exports `source_data/benchmark_budgets.json` and `source_data/temperature_plurality.csv`. The choice to present plurality followed inspection of benchmark results.

The middle-column footer shows a held-out polynomial example comparing RFT and GRPO checkpoints. RFT and GRPO-128 answer 8 using an invalid factor; GRPO-512 uses degree reduction and answers 4. This is an illustrative paraphrase, not a prevalence estimate. `reasoning_cases.json` and `rft_case_evidence.json` retain source details and exact excerpts, including the base response and separate probability regression; available scratch evidence is hash-checked during rebuilding.

Dev300 means 300 held-out MATH train problems disjoint from the 512 training problems; Dev100 is a fixed subset. AIME 2025+2026 is pooled over 60 problems. The supervised and RL arms are not compute-matched. Each training setting uses one seed; paired question-level intervals do not capture training variation. MATH-500 and GSM8K were inspected during the project. Strict boxed grading changes some base-model scores more than RL scores. Oracle availability is not selected accuracy. Token ratios compare voting output tokens with the same policy's greedy output tokens, not input tokens, runtime or FLOPs.

## Rebuild

```bash
bash scripts/paper/build_poster.sh
# In the configured plotting runtime:
python -m scripts.paper.prepare_story_poster
```

The canonical generator reads the small frozen `source_data/evidence.json` and `source_data/plotted_data.csv`, then writes the current exports here. These are numerical inputs, not another poster version. Models, raw experiments, environments and caches remain on scratch. No training or jobs are launched. Legacy rendering uses ignored `local/poster_archive/` paths and cannot overwrite this poster.

The build validates complete curves/cohorts, source hashes, text bounds, plot/table overlaps, and method text containment inside each block. `evidence.json` records publication provenance; `inference_cost_table.csv` holds the four inference comparison rows.

## Training Budget Supplement

`training_budget_analysis.png` (also PDF/SVG) plots held-out accuracy and mixed-reward-group fraction against cumulative generated training tokens. The accuracy panel reuses the checkpoint evaluations; it is not an independent result. The mixed-group panel is reconstructed from all 8,192 saved responses and cross-checked against trainer logs; a compact version appears in Section 4 of the poster.

Mixed groups contain both correct and incorrect responses among four rollouts. Their fraction falls from 52.7% in the first data pass to 33.4% in the fourth. Total generated training tokens rise from 1.90 million after one pass to 6.54 million after four. This is repeated training on the same 512 problems, not an equal-budget curriculum or data-scaling experiment. Output-token counts exclude prompts, backward computation and evaluation.

Reconstruct with `python -m scripts.paper.prepare_training_budget` in the plotting runtime with the original scratch logs available. The small frozen `source_data/training_budget.json` and `training_budget_evaluations.csv` retain the derived measurements and provenance.

## References

1. A. Yang et al. *Qwen2.5-Math Technical Report: Toward Mathematical Expert Model via Self-Improvement.* 2024. [arXiv:2409.12122](https://arxiv.org/abs/2409.12122).
2. D. Hendrycks et al. *Measuring Mathematical Problem Solving With the MATH Dataset.* 2021. [arXiv:2103.03874](https://arxiv.org/abs/2103.03874).
3. K. Cobbe et al. *Training Verifiers to Solve Math Word Problems.* 2021. [arXiv:2110.14168](https://arxiv.org/abs/2110.14168).
4. Z. Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).
5. Z. Liu et al. *Understanding R1-Zero-Like Training: A Critical Perspective.* 2025. [arXiv:2503.20783](https://arxiv.org/abs/2503.20783).
