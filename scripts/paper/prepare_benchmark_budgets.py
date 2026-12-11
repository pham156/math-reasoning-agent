"""Compute fixed-prefix benchmark voting costs from saved candidate groups."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from src.evaluation.answer import normalize_answer
from src.evaluation.checkpoint_ablations import load_condition, selection


def plurality_index(candidates):
    answers = [normalize_answer(candidate["answer"]) for candidate in candidates]
    counts = Counter(answer for answer in answers if answer)
    highest = max(counts.values(), default=0)
    return next((i for i, answer in enumerate(answers) if answer and counts[answer] == highest), 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dev_campaign", type=Path, required=True)
    parser.add_argument("--dev_output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.campaign / "campaign.json").read_text())
    summary = json.loads((args.campaign / "summary.json").read_text())
    keys = ("base_math500_original_sampled", "base_gsm8k100_original_sampled",
            "step512_math500_original_sampled", "step512_gsm8k100_original_sampled")
    output = []
    for key in keys:
        condition = next(item for item in manifest["conditions"] if item["key"] == key)
        saved = next(item for item in summary["runs"] if item["key"] == key)
        rows, hashes = load_condition(condition, n=condition["n"])
        controls = saved["control_avg_completion_tokens"]
        if condition["temperature"] != .7 or len(rows) != saved["n"] or controls <= 0:
            raise ValueError(f"Unexpected benchmark settings: {key}")
        results = {}
        for k in (2, 4, 8):
            groups = [row["candidates"][:k] for row in rows]
            correct = sum(group[plurality_index(group)]["correct"] for group in groups)
            tokens = sum(candidate["generated_tokens"] for group in groups for candidate in group)
            results[str(k)] = {"accuracy": correct / len(rows), "token_ratio": tokens / len(rows) / controls}
        majority = sum(r["candidates"][selection(r["candidates"])["selected_index"]]["correct"] for r in rows) / len(rows)
        if abs(majority - saved["selected_accuracy"]) > 1e-12:
            raise ValueError(f"Eight-sample majority differs from saved summary: {key}")
        if abs(sum(c["generated_tokens"] for r in rows for c in r["candidates"]) - saved["total_generated_tokens"]) > 0:
            raise ValueError(f"Eight-sample token total differs from saved summary: {key}")
        output.append({"key": key, "n": len(rows), "greedy_accuracy": saved["control_greedy_accuracy"],
                       "greedy_mean_tokens": controls, "budgets": results, "source_sha256": hashes})
    args.output.write_text(json.dumps({"temperature": .7, "selection": "fixed prefix, plurality, earliest tied answer, first fallback for empty answers",
                                      "runs": output}, indent=2) + "\n")
    dev_manifest = json.loads((args.dev_campaign / "campaign.json").read_text())
    with args.dev_output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["checkpoint", "temperature", "accuracy", "n"])
        for condition in dev_manifest["conditions"]:
            if condition["mode"] != "sampled" or condition["cap"] != 3000:
                continue
            rows, _ = load_condition(condition, n=100)
            correct = sum(r["candidates"][plurality_index(r["candidates"])]["correct"] for r in rows)
            writer.writerow([condition["checkpoint"], condition["temperature"], correct / len(rows), len(rows)])


if __name__ == "__main__":
    main()
