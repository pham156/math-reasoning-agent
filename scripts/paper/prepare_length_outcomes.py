"""Summarize matched 128-update GRPO rollouts by correctness and token length."""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path


SOURCES = {
    "grpo": "grpo_lr_upper_20261016/runs/grpo_lr3e-06",
    "dr_grpo": "drgrpo_lr_20261115/runs/dr_grpo_lr3e-06",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=int, default=1000)
    parser.add_argument("--last_updates", type=int, default=16)
    args = parser.parse_args()

    from tokenizers import Tokenizer

    scratch = Path(os.environ["SCRATCH_ROOT"])
    tokenizer_path = scratch / "models/Qwen2.5-Math-1.5B/tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    runs = {}
    for name, relative in SOURCES.items():
        run = scratch / "outputs/rl_1p5b_study" / relative
        config = json.loads((run / "run_config.json").read_text())
        settings = config["arguments"]
        if (settings["learning_rate"] != 3e-6 or settings["max_steps"] != 128
                or settings["max_completion_length"] != 3000 or settings["seed"] != 0):
            raise ValueError(f"Unexpected training settings: {name}")
        path = run / "rollouts.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        if len(rows) != 128 * 16:
            raise ValueError(f"Expected 16 rollouts at each of 128 updates: {name}")
        counts = Counter()
        for row in rows[-args.last_updates * 16:]:
            length = len(tokenizer.encode(row["completion"], add_special_tokens=False).ids)
            correct = float(row["reward"]) == 1.0
            counts[("long" if length >= args.threshold else "short", "correct" if correct else "wrong")] += 1
        total = sum(counts.values())
        runs[name] = {
            "n": total,
            "source": str(path),
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "counts": {f"{length}_{outcome}": counts[(length, outcome)]
                       for length in ("short", "long") for outcome in ("correct", "wrong")},
        }
    result = {"tokenizer": str(tokenizer_path), "threshold_tokens": args.threshold,
              "updates": [129 - args.last_updates, 128], "runs": runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for name, run in runs.items():
        print(name, run["n"], run["counts"])


if __name__ == "__main__":
    main()
