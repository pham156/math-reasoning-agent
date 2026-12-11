"""Audit saved rollout budgets and relative-reward signal; no new experiments."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path

from src.core.config import cache_dir, output_dir, project_root


def reconstruct_batches(history, records, max_steps=512):
    logs = [r for r in history if "completions/mean_length" in r]
    if [r["step"] for r in logs] != list(range(1, max_steps, 4)):
        raise ValueError("Missing, duplicate, or reordered rollout logs")
    records = iter(records)
    batches, cumulative, problems = [], 0, Counter()
    for log in logs:
        rows = [next(records, None) for _ in range(64)]
        if any(r is None for r in rows):
            raise ValueError("Incomplete rollout batch")
        reward = [r["reward"] for r in rows]
        if any(r not in (0, 1) for r in reward):
            raise ValueError("Mixed-group interpretation requires correctness-only binary rewards")
        mixed, all_correct, all_wrong = 0, 0, 0
        for start in range(0, 64, 4):
            group = rows[start:start + 4]
            if len({r["problem"] for r in group}) != 1:
                raise ValueError("Responses are not grouped by problem")
            problems[group[0]["problem"]] += 1
            correct = sum(reward[start:start + 4])
            mixed += 0 < correct < 4
            all_correct += correct == 4
            all_wrong += correct == 0
        if not math.isclose(mixed / 16, 1 - log["frac_reward_zero_std"], abs_tol=1e-7):
            raise ValueError("Raw mixed groups differ from logged zero-variance fraction")
        if not math.isclose(sum(reward) / 64, log["reward"], abs_tol=1e-7):
            raise ValueError("Raw correctness differs from logged training reward")
        tokens = log["completions/mean_length"] * 64
        if not math.isfinite(tokens) or tokens <= 0 or not math.isclose(tokens, round(tokens), abs_tol=1e-5):
            raise ValueError("Invalid generated-token accounting")
        cumulative += round(tokens)
        batches.append({"end_step": log["step"] + 3, "completion_tokens": round(tokens),
                        "cumulative_completion_tokens": cumulative, "groups": 16,
                        "mixed_groups": mixed, "all_correct_groups": all_correct,
                        "all_wrong_groups": all_wrong, "mixed_fraction": mixed / 16,
                        "correctness": sum(reward) / 64})
    if next(records, None) is not None:
        raise ValueError("Extra rollout responses beyond consumed training budget")
    return batches, problems


def join_evaluations(batches, curve):
    tokens = {0: 0, **{r["end_step"]: r["cumulative_completion_tokens"] for r in batches}}
    if sorted(map(int, curve)) != list(range(0, 513, 16)):
        raise ValueError("Require complete scheduled held-out checkpoints")
    result = []
    for step in range(0, 513, 16):
        point = curve[str(step)]
        expected = ("dev300", "gsm8k100", "math500") if step % 64 == 0 else ("dev300", "gsm8k100")
        if set(point) - {"source"} != set(expected) or step not in tokens:
            raise ValueError("Missing benchmark or unmatched training boundary")
        for benchmark in expected:
            accuracy = point[benchmark]
            if not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
                raise ValueError("Invalid held-out accuracy")
            result.append({"benchmark": benchmark, "step": step,
                           "completion_tokens": tokens[step], "accuracy": accuracy})
    return result


def prepare(study, destination):
    frozen_path = project_root() / "docs/poster/source_data/evidence.json"
    frozen = json.loads(frozen_path.read_text())
    sources = {}

    def read(path, frozen_required=False):
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if frozen_required:
            matches = [r["sha256"] for r in frozen["sources"].values() if r["path"] == str(path)]
            if not matches or any(value != sha for value in matches):
                raise ValueError(f"Input differs from frozen poster evidence: {path}")
        sources[str(path)] = sha
        return json.loads(raw)

    extension = study / "grpo_extended_20261105"
    summary = read(extension / "summary_512.json", True)
    dense = read(study / "dense_replay_20261115/curve.json", True)
    exploration = read(study / "reward_exploration_20261024/exploration/summary.json", True)
    manifest = read(extension / "submission.json")
    settings = manifest["control"]["settings"]
    if any(settings[k] != value for k, value in {"reward_design": "correctness", "num_generations": 4,
                                                "temperature": 1., "kl_beta": 0., "learning_rate": 3e-6}.items()):
        raise ValueError("Training configuration differs from the poster control")
    rollout_path = extension / "run/rollouts.jsonl"
    with rollout_path.open("rb") as stream:
        sha = hashlib.sha256()

        def records():
            for line in stream:
                sha.update(line)
                if line.strip():
                    yield json.loads(line)

        batches, problems = reconstruct_batches(summary["training_history"], records())
        sources[str(rollout_path)] = sha.hexdigest()
    if len(problems) != 512 or set(problems.values()) != {4}:
        raise ValueError("Training is not four exposures to the same 512 problems")
    cumulative = {r["end_step"]: r["cumulative_completion_tokens"] for r in batches}
    for row in summary["rows"]:
        if cumulative[row["step"]] != row["training_completion_tokens"]:
            raise ValueError("Reconstructed tokens differ from validated checkpoint summary")
    evaluations = join_evaluations(batches, dense["curve"])
    passes = []
    for p in range(4):
        part = batches[p * 32:(p + 1) * 32]
        passes.append({"pass": p + 1, "tokens": sum(r["completion_tokens"] for r in part),
                       "mixed_fraction": sum(r["mixed_groups"] for r in part) / 512,
                       "all_correct_fraction": sum(r["all_correct_groups"] for r in part) / 512,
                       "all_wrong_fraction": sum(r["all_wrong_groups"] for r in part) / 512,
                       "correctness": sum(r["correctness"] for r in part) / 32})
    group_sizes = []
    for label, size in (("rollouts_2", 2), ("correctness_seed0", 4), ("rollouts_8", 8)):
        run = next(r for r in exploration["runs"] if r["label"] == label)
        t = run["training"]
        if t["responses"] != size * 512 or t["unique_problems"] != 512:
            raise ValueError("Group-size study changed its problem budget")
        group_sizes.append({"group_size": size, "accuracy": run["accuracy"],
                            "completion_tokens": t["completion_tokens"], "mixed_fraction": t["mixed_group_fraction"]})
    if not math.isclose(group_sizes[1]["mixed_fraction"], passes[0]["mixed_fraction"]):
        raise ValueError("Initial-pass mixed groups differ from the exploration control")
    payload = {"sources": sources, "settings": settings, "rollout_batches": batches,
               "evaluations": evaluations, "passes": passes, "group_sizes": group_sizes,
               "definition": "Mixed group: 1-3 correct answers among four; nonzero relative-reward advantages, not proof validity or measured gradient utility.",
               "budget": "Cumulative generated training completion tokens, counted once per 64-response rollout batch; excludes prompts, evaluation, backward compute and wall time.",
               "limitation": "One continued training trajectory; same 512 problems repeated four times. Group-size runs are not token/update matched. Not a curriculum or causal sample-efficiency study."}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "source_data").mkdir(exist_ok=True)
    (destination / "source_data/training_budget.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (destination / "training_budget_evaluations.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(evaluations[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(evaluations)
    plot(payload, destination)
    print(json.dumps({"rollout_batches": len(batches), "final_tokens": cumulative[512],
                      "eval_points": len(evaluations), "passes": passes, "group_sizes": group_sizes}, indent=2))


def plot(data, destination):
    os.environ["MPLCONFIGDIR"] = str(cache_dir() / "matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3), constrained_layout=True)
    for benchmark, label, color in (("dev300", "Held-out MATH train (300)", "#0072B2"),
                                     ("math500", "MATH-500", "#009E73"), ("gsm8k100", "GSM8K-100", "#D55E00")):
        rows = [r for r in data["evaluations"] if r["benchmark"] == benchmark]
        axes[0].plot([r["completion_tokens"] / 1e6 for r in rows], [100 * r["accuracy"] for r in rows],
                     label=label, color=color, marker="o", markersize=3, linewidth=1.8)
    axes[0].set(title="Held-out accuracy per generated training budget", ylabel="Greedy accuracy (%)", ylim=(20, 90))
    axes[0].legend(frameon=False, loc="lower right", fontsize=9)
    rows = data["rollout_batches"]
    xs = [r["cumulative_completion_tokens"] / 1e6 for r in rows]
    ys = [100 * r["mixed_fraction"] for r in rows]
    smooth = [sum(ys[max(0, i - 3):i + 1]) / min(i + 1, 4) for i in range(len(ys))]
    axes[1].plot(xs, ys, color="#BEBEBE", linewidth=.7, label="Raw rollout batch")
    axes[1].plot(xs, smooth, color="#0072B2", linewidth=1.8, label="Trailing 4-batch mean (16 updates)")
    axes[1].set(title="Fraction of groups with relative-reward signal", ylabel="Mixed groups (%)", ylim=(0, 100))
    axes[1].legend(frameon=False, loc="upper right", fontsize=9)
    for ax in axes:
        ax.set(xlabel="Cumulative training output tokens (millions)")
        ax.grid(axis="y", color="#E5E5E5")
        for step in (128, 256, 384):
            token = next(r["cumulative_completion_tokens"] for r in rows if r["end_step"] == step) / 1e6
            ax.axvline(token, color="#999999", linestyle=":", linewidth=.8)
    fig.suptitle("Training budget and learning signal | GRPO, fixed 512 problems repeated four times", fontweight="bold")
    fig.supxlabel("Dotted lines: completed data passes. Output-token accounting is not total compute or an equal-budget method comparison.", fontsize=9)
    for suffix in ("png", "pdf", "svg"):
        path = destination / f"training_budget_analysis.{suffix}"
        fig.savefig(path, dpi=180)
        if suffix == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study_root", type=Path, default=output_dir("rl_1p5b_study"))
    parser.add_argument("--output_dir", type=Path, default=project_root() / "docs/poster")
    args = parser.parse_args()
    prepare(args.study_root, args.output_dir)


if __name__ == "__main__":
    main()
