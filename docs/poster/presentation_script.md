# Poster Presentation Guide

This guide follows the seven sections of the [poster](research_poster.pdf). Use the overview for a short introduction and the section notes to explain individual figures and answer questions. The numbers describe our displayed runs, not a universal ranking of methods.

## Overview

We study whether reinforcement learning with automatically checked final-answer rewards improves mathematical accuracy, consistency and generation length. We compare GRPO with Dr. GRPO, human-reference supervised fine-tuning (SFT), and rejection fine-tuning (RFT), then study training settings, checkpoints and inference-time sampling. Our main model is Qwen2.5-Math-1.5B base, with full-parameter updates.

The original goal is to improve mathematical answer accuracy and reasoning reliability. The results support better answer accuracy and more consistent sampled answers, but show much less evidence that the model learned to solve entirely new classes of problems. Gains vary by benchmark and checkpoint, and choosing among more answers costs additional output tokens. Because rewards check only final answers, these results do not establish that every reasoning step is valid.

## 1. Motivation and Experimental Setup

The reward checker grades the final answer. This is practical, but a correct final answer does not prove that every step in the explanation is valid. We examine answer accuracy, sampled consistency and selected reasoning examples separately.

Training uses 512 MATH training-split problems at levels 3-5. **Dev300** is our name for 300 other MATH training-split problems, disjoint from those 512; **Dev100** is a fixed subset of Dev300. Development results guide settings and checkpoint comparisons, so they are not untouched test estimates. External benchmarks are MATH-500, GSM8K-100, and AIME 2025 and 2026 pooled into 60 problems. These benchmark results were inspected during the project and must not be described as untouched.

Dev means development: a held-out set for comparing settings and checkpoints, not a separate official dataset. Whitespace-normalized exact-text hashes show zero overlap of each external benchmark with either the 512 training problems or Dev300. This check cannot rule out paraphrased duplicates or prior exposure during model pretraining.

The quadratic example illustrates the kind of problem and answer being evaluated; it is not another benchmark result.

## 2. Methods: From Rewards to Updates

Follow the blue and green paths from top to bottom. For each problem, the policy samples four answers and the checker assigns each a binary correctness reward. Rewards `[1, 0, 1, 0]` have mean 0.5 and centered rewards `[0.5, -0.5, 0.5, -0.5]`.

GRPO divides the centered reward by the group reward standard deviation plus a stabilizer; Dr. GRPO uses centered rewards without that division. The current-to-old policy probability ratio enters a clipped token objective. Clipping limits the contribution of changes outside the objective's bounds; it is not a hard constraint on the model's probabilities. GRPO averages token contributions within each response, while the shown Dr. GRPO formulation uses a fixed maximum-length denominator. The loss updates model parameters, after which RL generates fresh samples.

**Why Dr. GRPO?** Its two changes aim to reduce biases in the training signal. Removing per-response length normalization changes how long and short answers contribute to the objective; removing reward-standard-deviation scaling avoids rescaling groups according to their reward variation. This does not guarantee better accuracy, and our GRPO versus Dr. GRPO comparison changes both factors at once, so it cannot isolate the effect of either change.

The gold supervised path uses the same 512 source problems. SFT teacher-forces the original MATH reference solutions (one target per problem). For RFT, we first use the unchanged Qwen2.5-Math-1.5B base model to sample eight solutions per problem at temperature 1.0, with a 3,000-token generation limit. Sampling means each next token is drawn from the model's probability distribution, allowing different solutions to the same question. We check final answers against the reference, discard incorrect, truncated, unfinished and duplicate responses, and keep at most four per problem. We then fine-tune the model by teacher-forcing these retained solutions. Of 4,096 sampled responses, 967 accepted RFT targets come from 377 of the 512 source problems; the other 135 problems supplied no accepted target. The answer checker does not verify every reasoning step. Each supervised control uses three training passes. Training compute is not matched across SFT, RFT and RL, so differences cannot be attributed to the objective alone.

## 3. Matched Algorithms

The first table compares development accuracy at five matched learning rates. At 3e-6 and 128 updates, GRPO reaches 75.0% and Dr. GRPO 68.7% on Dev300; at 2e-6 they reach 70.0% and 71.3%, respectively. These are development comparisons for the displayed configurations, not a universal ranking. The footer reproduces Tri Vo's 3e-6 response-length summary for the last quarter of training: wrong responses at least 1,500 tokens are 28.0% for GRPO and 13.4% for Dr. GRPO; correct responses under 300 tokens are 11.8% and 16.0%. The reported cap threshold is 2,995 tokens. GRPO and Dr. GRPO also differ in reward scaling, so this comparison does not isolate the effect of length normalization. The exact denominators and underlying aggregation should be confirmed with Tri.

- **Matched training reward:** optimizer updates versus mean binary correctness reward. Lines compare training trajectories at learning rate 3e-6. Higher training reward describes sampled training answers, not held-out accuracy.
- **Matched response length:** optimizer updates versus generated tokens per response. A shorter response is not automatically a correct or more efficient proof.

## 4. Training Controls and Dynamics

The tables change one setting at a time around its corresponding anchor. Temperature T controls sampling randomness; G is the number of solutions generated per problem. KL beta weights a penalty relative to a reference policy; clip epsilon controls the clipped objective's ratio bounds. Reward variants change the reward signal. None of the listed variants beats its own displayed anchor on Dev300. Each setting has one training seed, so small differences can reflect run variation. Group-size runs use the same problem pool but differ in token budget and updates, so they are not equal-compute comparisons.

The method diagram shows that RFT retains 967 answer targets from 377 of the 512 source problems. The no-forgetting table in Section 5 compares the base model, SFT, RFT, and 128-update GRPO and Dr. GRPO on WikiText subset perplexity and raw BoolQ/ARC-Easy accuracy (100 questions each). Lower perplexity is better. These small probes do not establish that the model never forgets other tasks. The same saved probes also cover the original DAPO-style and GSPO pilots.

- **Training reward:** correctness reward over optimizer updates for the 512-update GRPO run. The upward trend reflects its sampled training answers, not necessarily generalization.
- **Mixed-reward groups:** a group is mixed when its four answers include both correct and incorrect results. The vertical axis is the percentage of groups; the horizontal axis is optimizer updates, matching the adjacent plots. Gray shows individual batches; blue is a trailing four-batch mean. Mixed groups offer a relative correctness distinction within the group. Their fraction falls from 52.7% in the first pass to 33.4% in the fourth, mainly as more groups become all-correct. This does not prove that filtering or curriculum sampling would improve training.
- **Token entropy:** token-distribution entropy during training. Its decline indicates a more concentrated distribution; it is not a direct measure of answer correctness or calibrated uncertainty.
- **Response length:** average generated tokens per sampled training response. Interpret the trend alongside accuracy and truncation.

## 5. Generalization and Examples

The first table compares the base model, SFT, RFT and 128-update RL variants using greedy evaluation; columns identify the method and learning rate. SFT has 43.7% on Dev300, 46.2% on MATH-500, 70% on GSM8K-100 and 0% on pooled AIME. The second follows the main GRPO run across checkpoints, also using greedy evaluation. The subtitle gives paired base-to-GRPO-512 gains. Base MATH-500 accuracy is 34.8%; GRPO at update 128 reaches 68.8% and at update 512 reaches 70.4%. Over the same latter interval GSM8K-100 rises from 74% to 85%, while Dev300 falls from 75% to 69%. Later training transfers unevenly across datasets. AIME has only 60 pooled problems, so each problem noticeably changes the percentage. NR means a condition was not run.

The difficulty table breaks MATH-500 down by its original level labels for base, RFT, GRPO-128, Dr. GRPO-128 and GRPO-512; both 128-update RL methods use learning rate 3e-6. Level 5 has 134 problems: accuracy is 29.9% for base, 42.5% for GRPO-128 and 47.0% for GRPO-512. It is the lowest-accuracy level for these GRPO checkpoints, while the base model scores lower on Level 1. Level labels are dataset-provided difficulty categories, not measured structural complexity. RFT and Dr. GRPO breakdowns are reconstructed from saved greedy response records.

- **Category heatmap:** rows are MATH-500 subjects, columns are the base model or GRPO checkpoints, and cells give accuracy in percent. Category sample sizes vary.
- **SFT/RFT versus RL-512 table:** mean output tokens and cap-hit counts on MATH-500 complement the accuracy table. SFT and RFT generate longer outputs and reach the cap more often. A cap hit means generation reached the maximum token limit; it does not establish that the mathematics was wrong.

The polynomial example asks for $p(1)$ when the monic quadratic $p$ divides both displayed quartics, $F$ and $H$. RFT substitutes $y=x^2$ into $F$ and finds $y=-3\pm4i$, but then incorrectly claims that roots $-1\pm2i$ also satisfy $H$. It proposes $p=x^2+2x+5$ and answers 8. GRPO at 128 updates proposes the same factor and answer; dividing $H$ by that factor leaves remainder $56x$, so it is not a common factor. At 512 updates, GRPO subtracts $H$ from $3F$, eliminating the fourth-degree term: $3F-H=14(x^2-2x+5)$. Since a monic quadratic $p$ divides this quadratic, it identifies $p=x^2-2x+5$ and returns 4. The saved outputs use greedy decoding; this selected example illustrates a change in strategy, not how often it happens. The base output searches for common roots but does not reach a numerical answer. RFT's displayed code is model-generated text, not evidence that a tool was executed.

SFT's 70% GSM8K-100 accuracy exceeds the base model's 38%, while its MATH-500 score is 46.2%. A plausible explanation is that supervised mathematical solutions help with GSM8K's generally shorter arithmetic word problems, but our experiment does not establish the cause. The benchmark sizes and difficulty distributions differ, so these scores are not a controlled difficulty comparison. RFT and GRPO also improve over the base on GSM8K; all scores remain single-run estimates on previously inspected benchmarks.

## 6. Reliability and Coverage

These analyses use eight sampled answers per policy on the same Dev100 questions, at temperature 1 and a 3,000-token generation cap.

- **Oracle pass@k:** the percentage of questions with at least one correct answer among k sampled candidates, estimated from the saved samples. It measures correct-answer availability under an oracle; it does not mean a deployed selector can identify the correct answer. Base-to-RL-512 improves by about 44 percentage points at sampled pass@1 and 11 at pass@8.
- **Response-length distributions:** the overlaid curves describe non-truncated generated response lengths for each policy on the same axes. The horizontal axis is output tokens and the vertical axis is percent of responses per 100-token bin, with smoothing. Cap-hit rates appear separately because truncated responses are excluded from the curves.
- **Sampled distribution table:** all-eight-correct and all-eight-wrong are question-level outcomes. Answer entropy describes sampled-answer variability; mean tokens and cap-hit percentage describe generation. All-eight-correct rises from 0% for the base model to 47% for RL-512; cap hits fall from 10.6% to 2.1%. Consistency alone does not prove correctness.
- **Problem-level migration heatmap:** each cell counts Dev100 questions by the number correct out of eight at update 128 (vertical axis) and update 512 (horizontal axis). Off-diagonal cells show changed outcomes. All-correct rises from 27 to 47, while all-wrong changes from 9 to 10: improvements coexist with regressions and persistent failures.

## 7. Inference and Closing

The table compares greedy output with 2-, 4-, and 8-sample plurality voting at temperature 0.7. The most frequent nonempty normalized answer wins; ties use the earliest candidate, and all-empty groups fall back to the first. The results use fixed prefixes of the existing eight responses and were calculated retrospectively, not in new runs. Each cell gives accuracy and output tokens relative to that policy's greedy output on the same benchmark, excluding input tokens and other computation. For GRPO-512 on MATH-500, 2/4/8 candidates score 66.6/72.0/75.4% at 1.90/3.87/7.89x output tokens; greedy scores 70.4%. Plurality was selected after inspecting these results, so this comparison is exploratory.

- **Sampling temperature:** Dev100 fixed-order plurality accuracy versus temperature for the base model and GRPO checkpoints, using eight candidates and the same tie rule as the benchmark table. It compares tested settings, not a universal best temperature.
- **Selection rule:** Dev100 selected accuracy versus candidate budget for first answer, majority with first fallback, and plurality on RL-512 at temperature 0.7. Curves are retrospective subset/order averages of saved candidates, not independent new generations or external benchmark scores. The benchmark voting table uses the same RL-512 checkpoint and temperature on different datasets, with a fixed candidate order.

The paired 95% intervals summarize question-level uncertainty for the displayed comparisons, conditional on the trained checkpoints. GRPO-512 exceeds the base model by 24.0 percentage points [17.7, 30.3] on Dev300, 35.6 [30.6, 40.6] on MATH-500, 47 [36, 58] on GSM8K-100, and 3.3 [0.0, 8.3] on pooled AIME. The AIME interval includes zero. From update 128 to 512, Dev300 falls 6.0 points [-10.7, -1.7], GSM8K rises 11 [4, 18], and MATH-500 rises 1.6 [-1.4, 4.8]; the latter interval includes zero. These are single-seed training runs, so the intervals do not cover variation across training seeds.

The strict boxed-answer audit leaves RL MATH-500 and GSM8K scores within 0.3 points of their reported values, while the base model moves from 34.8% to 33.0% on MATH-500 and from 38% to 32% on GSM8K-100. Thus strict grading does not erase the RL gain, but it changes the exact baseline gain. The non-math retention check gives WikiText subset perplexity 24.04 for base, 24.10 SFT, 24.22 RFT, 24.11 GRPO and 24.09 Dr. GRPO; BoolQ raw is 55%, 54%, 54%, 54% and 54%, and ARC raw is 73%, 74%, 73%, 73% and 73%, respectively. RL results are at 128 updates. These small probes do not establish absence of forgetting in general.

Close by distinguishing sharper, more repeatable answers from new problem-solving coverage. Oracle pass@k rises less than answer consistency, so the evidence supports improved reliability more strongly than newly acquired mathematical skill; it does not prove the latter is absent. Later training transfers unevenly, and extra samples offer small selected-accuracy gains at substantial output-token cost. Next, separate consistency from new coverage with matched sampling budgets, scale training data and compare objectives and rewards at matched compute, audit reasoning steps and hard-problem errors, and choose inference budgets by accuracy per unit cost.
