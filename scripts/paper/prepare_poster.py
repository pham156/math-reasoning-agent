"""Build a source-linked, vector A0 research poster from completed RL experiments.

Story: outcome-reward gains, controlled training comparisons, then generalization,
sampled coverage and inference cost. Only complete benchmark cohorts receive scores;
unfinished checkpoint trajectories retain visible gaps. The recovered external
MATH-500 voting cohort is validated separately in the original inference runtime.
"""

import argparse
import csv
from datetime import date, datetime, timezone
import json
import math
import os
import textwrap

from scripts.paper.prepare_final import collect, followup_tables, generate_tables, inference_tables, initial_training_points, trailing_mean
from src.core.config import cache_dir, output_dir, project_root
from src.evaluation.checkpoint_ablations import digest, load_condition, read, verify_sources
from src.evaluation.plot_grpo_extension import training_curve


A0_MM = (1189, 841)
METHODS = ("grpo", "dr_grpo")
NAMES = {"baseline": "No RL", "grpo": "GRPO", "dr_grpo": "Dr. GRPO"}
COLORS = {"baseline": "#747474", "grpo": "#0072B2", "dr_grpo": "#D55E00"}
QUEUED = "--"
NEW_RESULTS = {"sft": "sft_study_20261115/summary.json", "drgrpo_lr": "drgrpo_lr_20261115/summary.json",
               "drgrpo_external": "drgrpo_lr_20261115/external/summary.json", "aime": "aime_checkpoints_20261115/summary.json",
               "dense": "dense_replay_20261115/curve.json", "intervals": "regrade_20261120/paired_intervals.json"}
SFT_ARMS = {"gt_full": ("Human solutions", "Full"), "gt_lora": ("Human solutions", "LoRA r64"),
            "rft_full": ("RFT, unfiltered", "Full"), "rft_full_clean": ("RFT, clean endings", "Full"),
            "rft_lora_clean": ("RFT, clean endings", "LoRA r64")}


def prepare_recovered(destination):
    """Validate the recovered full benchmark in the original inference runtime."""
    from src.evaluation.checkpoint_ablations import metrics
    from src.evaluation.checkpoint_followup import control_rows, validate_condition, verify_campaign, verify_smoke
    campaign = project_root() / "results/checkpoint_followup_20261115"
    manifest = read(campaign / "campaign.json")
    verify_campaign(manifest)
    verify_smoke(campaign, manifest)
    condition = next(c for c in manifest["conditions"] if c["key"] == "step512_math500_original_sampled")
    rows, hashes = validate_condition(manifest, condition)
    controls = control_rows(manifest, condition)
    if len(rows) != 500 or len(controls) != 500 or any(
            any(a[k] != b[k] for k in ("source_index", "problem", "reference_answer", "prompt_hash"))
            for a, b in zip(rows, controls, strict=True)):
        raise ValueError("Recovered MATH-500 cohort differs from its control")
    result = {**{k: condition[k] for k in ("key", "dataset", "checkpoint", "prompt_variant", "temperature")},
              **metrics(rows), "control_accuracy": sum(r["candidates"][0]["correct"] for r in controls) / 500,
              "control_tokens": sum(r["candidates"][0]["generated_tokens"] for r in controls) / 500}
    summary = read(campaign / "summary.json")
    saved = next(r for r in summary["runs"] if r["key"] == condition["key"])
    if any(saved[k] != result[k] for k in ("n", "selected_accuracy", "first_accuracy", "total_generated_tokens")):
        raise ValueError("Recovered summary differs from raw candidates")
    hashes.update(manifest["source_hashes"])
    for path in (campaign / "campaign.json", campaign / "smoke_passed.json", campaign / "summary.json"):
        hashes[str(path)] = digest(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"result": result, "sources": {
        str(p): {"path": str(p), "sha256": sha} for p, sha in hashes.items()}}, indent=2) + "\n")
    print("Validated recovered MATH-500 selection: 500 problems, eight candidates each")


def transition_matrix(before, after):
    if [r["source_index"] for r in before] != [r["source_index"] for r in after]:
        raise ValueError("Transition analysis requires the same ordered problems")
    matrix = [[0] * 9 for _ in range(9)]
    for left, right in zip(before, after):
        if left["prompt_hash"] != right["prompt_hash"]:
            raise ValueError("Transition prompts differ")
        a, b = left["num_correct"], right["num_correct"]
        if not 0 <= a <= 8 or not 0 <= b <= 8:
            raise ValueError("Expected eight-response groups")
        matrix[a][b] += 1
    return matrix


def ecdf(values):
    if not values:
        raise ValueError("ECDF requires observations")
    ordered = sorted(values)
    return ordered, [(i + 1) / len(ordered) for i in range(len(ordered))]


def sampled_diagnostics(rows, expected=100):
    from src.evaluation.pilot_exploration import pass_at_k
    if len(rows) != expected or len({r["source_index"] for r in rows}) != expected:
        raise ValueError("Sampled diagnostics require a complete unique cohort")
    candidates = [c for r in rows for c in r["candidates"]]
    for row in rows:
        if len(row["candidates"]) != 8 or any(type(c["correct"]) is not bool for c in row["candidates"]):
            raise ValueError("Expected eight graded candidates per problem")
        if row["num_correct"] != sum(c["correct"] for c in row["candidates"]):
            raise ValueError("Saved correctness count differs from candidates")
    counts = [r["num_correct"] for r in rows]
    return {"n": expected, "responses": len(candidates),
            "pass_at_k": {str(k): sum(pass_at_k(8, c, k) for c in counts) / expected for k in range(1, 9)},
            "all_correct_rate": sum(c == 8 for c in counts) / expected,
            "all_wrong_rate": sum(c == 0 for c in counts) / expected,
            "lengths": [c["generated_tokens"] for c in candidates],
            "finished_lengths": [c["generated_tokens"] for c in candidates if not c["truncated"]],
            "avg_tokens": sum(c["generated_tokens"] for c in candidates) / len(candidates),
            "truncation_rate": sum(c["truncated"] for c in candidates) / len(candidates)}


def check_atlas_metric(records, section, label, cohort, value, key="accuracy"):
    matches = [r for r in records if (r["section"], r["label"], r["cohort"]) == (section, label, cohort)]
    if len(matches) != 1 or not math.isclose(matches[0]["metrics"][key], value, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Poster/atlas mismatch: {section}/{label}/{cohort}/{key}")


def inference_choice_series(inference, saved):
    temperatures = {}
    for model in ("base", "step128", "step256", "step512"):
        values = []
        for temperature in (.4, .7, 1.):
            matches = [r for r in inference if r["checkpoint"] == model and r["mode"] == "sampled"
                       and r["temperature"] == temperature and r["cap"] == 3000]
            if len(matches) != 1:
                raise ValueError("Temperature plot requires one complete condition per point")
            values.append(matches[0]["selected_accuracy"])
        temperatures[model] = values
    matches = [r for r in saved if r["checkpoint"] == "step256" and r["temperature"] == .4]
    if len(matches) != 1:
        raise ValueError("Selection plot requires the fixed step256 / T=0.4 condition")
    rules = {}
    for rule in ("first", "majority_first", "plurality"):
        values = []
        for k in (1, 2, 4, 8):
            rows = [r for r in matches[0]["candidate_budgets"] if r["k"] == k and r["rule"] == rule]
            if len(rows) != 1 or rows[0]["n"] != 100:
                raise ValueError("Selection plot requires complete unique Dev100 budgets")
            values.append(rows[0]["accuracy"])
        rules[rule] = values
    return {"temperature": temperatures, "selection": rules}


def validate_atlas_reference(data, sources):
    folder = project_root() / "docs/results_compendium"
    atlas = read(folder / "results_ledger.json")
    checked = []

    def check(section, label, cohort, value, key="accuracy"):
        check_atlas_metric(atlas["records"], section, label, cohort, value, key)
        checked.append({"section": section, "label": label, "cohort": cohort, "metric": key})

    for row in data["latest"]["runs"]:
        check("Checkpoint transfer", row["model"], row["benchmark"], row["accuracy"])
    for row in data["controls"]["greedy_controls"]:
        if row["name"] in ("baseline", "sft", *METHODS):
            check("Initial controls", row["name"], "dev300 greedy, common stop", row["accuracy"])
    for row in data["external"]["runs"]:
        if row["name"] in ("baseline", *METHODS):
            check("Initial external transfer", row["name"], row["benchmark"], row["accuracy"])
    for row in data["low"]["runs"] + data["high"]["runs"] + data["new"]["drgrpo_lr"]["runs"]:
        if row["algorithm"] in METHODS:
            check("Learning-rate controls", f"{row['algorithm']} LR={row['learning_rate']:g}", "dev300", row["accuracy"])
    for source, section in (("reward", "Reward design"), ("exploration", "Training exploration")):
        for row in data[source]["runs"]:
            if row.get("settings", {}).get("seed", 0) == 0:
                check(section, row["label"].removesuffix("_seed0"), "dev300 + sampled dev100", row["accuracy"])
    for row in data["tuning"]["runs"]:
        if row.get("settings", {}).get("seed", 0) == 0:
            check("KL and clipping controls", row["label"], "dev300", row["accuracy"])
    for row in data["extension"]["rows"]:
        check("Training duration", f"GRPO LR=3e-6, update {row['step']}", "dev300 + sampled dev100", row["accuracy"])
    for row in data["new"]["sft"]["arms"]:
        if row["label"] in ("gt_full_original", "gt_full", "rft_full"):
            for b in ("dev300", "math500", "gsm8k100", "aime"):
                if b in row:
                    check("Supervised and rejection-sampling fine-tuning", row["label"], b, row[b]["accuracy"])
    for row in data["new"]["aime"]["runs"]:
        check("AIME 2025 and 2026", row["model"], "pooled greedy", row["greedy"]["accuracy"])
        for year, metrics in row["greedy_by_year"].items():
            check("AIME 2025 and 2026", row["model"], f"{year} greedy", metrics["accuracy"])
    for model, row in data["sampled_diagnostics"].items():
        for k in (1, 4, 8):
            check("Inference temperature and token budget", f"{model} sampled T=1 cap=3000", "dev100", row["pass_at_k"][str(k)], f"pass_at_{k}")
    choices = inference_choice_series(data["inference"]["runs"], data["followup"]["saved"])
    for model, values in choices["temperature"].items():
        for temperature, value in zip((.4, .7, 1.), values):
            check("Inference temperature and token budget", f"{model} sampled T={temperature:g} cap=3000", "dev100", value, "selected_accuracy")
    for rule, values in choices["selection"].items():
        for k, value in zip((1, 2, 4, 8), values):
            check("Saved-candidate selection budgets", f"step256 T=0.4 N={k} {rule}", "dev100 order-averaged", value)
    check("Prompt and external consensus controls", "step512_math500_original_sampled", "math500, recovered complete cohort",
          data["recovered_selection"]["selected_accuracy"], "selected_accuracy")
    for path in (folder / "results_ledger.json", folder / "completed_results.pdf"):
        sources[str(path)] = {"path": str(path), "sha256": digest(path)}
    return {"snapshot_date": atlas["snapshot_date"], "checked_metrics": checked,
            "role": "Master results reference; poster is a focused GRPO/Dr.GRPO synthesis, not the entire atlas"}


def pct(value, digits=1):
    return QUEUED if value is None else f"{100 * value:.{digits}f}"


def validate_recovered_result(result):
    expected = {"n": 500, "samples_per_problem": 8, "checkpoint": "step512", "dataset": "math500",
                "prompt_variant": "original", "temperature": .7}
    if any(result.get(k) != value for k, value in expected.items()):
        raise ValueError("Incomplete or mismatched recovered selection")


def supervision_rows(sft):
    rows = []
    for label, source in (("gt_full", "Human SFT (3 passes)"), ("rft_full", "RFT (3 passes)")):
        entry = sft.get(label)
        if not entry or any(b not in entry for b in ("dev300", "math500", "gsm8k100", "aime")):
            raise ValueError("Poster supervision comparison requires complete cohorts")
        for benchmark, n in (("dev300", 300), ("math500", 500), ("gsm8k100", 100), ("aime", 60)):
            if entry[benchmark]["n"] != n:
                raise ValueError("Partial supervised benchmark cannot receive a score")
        rows.append([source, *[pct(entry[b]["accuracy"]) for b in ("dev300", "math500", "gsm8k100", "aime")],
                     f"{entry['dev300']['avg_generated_tokens']:.0f}"])
    return rows


def aime_year_metrics(rows, pooled_accuracy):
    if len(rows) != 60 or len({r["source_index"] for r in rows}) != 60:
        raise ValueError("AIME year breakdown requires the complete unique 60-problem cohort")
    groups = {}
    for year in ("AIME 2025", "AIME 2026"):
        selected = [r for r in rows if r["type"] == year]
        if len(selected) != 30 or any(len(r["candidates"]) != 1 or
                                     type(r["candidates"][0]["correct"]) is not bool for r in selected):
            raise ValueError("AIME requires 30 singly graded problems per year")
        groups[year] = {"n": 30, "accuracy": sum(r["candidates"][0]["correct"] for r in selected) / 30}
    if not math.isclose(sum(r["accuracy"] for r in groups.values()) / 2, pooled_accuracy, abs_tol=1e-12):
        raise ValueError("AIME yearly results disagree with the pooled score")
    return groups


def load_new_results(study, sources):
    """Optional November 15 results; each is a validated summary written by its own job."""
    new = {}
    snapshot = None
    audited = project_root() / "figures/completed_evaluations/completed_evidence.json"
    if audited.exists():
        snapshot = read(audited)
        for path, item in snapshot["sources"].items():
            if digest(path) != item["sha256"]:
                raise ValueError(f"Completed-cohort source changed since audit: {path}")
        sources.update(snapshot["sources"])
        sources[str(audited)] = {"path": str(audited), "sha256": digest(audited)}
    for key, relative in NEW_RESULTS.items():
        path = study / relative
        if not path.exists() and key in {"sft", "dense"}:
            path = path.with_name(path.stem + "_partial.json")
        new[key] = read(path) if path.exists() else None
        if path.name.endswith("_partial.json") and new[key] is not None:
            if snapshot is None or new[key] != snapshot[key]:
                raise ValueError(f"Partial summary lacks matching completed-cohort audit: {path}")
        if new[key] is not None:
            sources[str(path)] = {"path": str(path), "sha256": digest(path)}
    new["histories"] = {}
    for label, run in (("grpo", study / "grpo_lr_upper_20261016/runs/grpo_lr3e-06"), ("dr_grpo", study / "drgrpo_lr_20261115/runs/dr_grpo_lr3e-06")):
        progress = run / "progress.json"
        if progress.exists() and read(progress)["status"] == "completed":
            new["histories"][label] = read(run / "train_history.json")["log_history"]
            sources[str(run / "train_history.json")] = {"path": str(run / "train_history.json"), "sha256": digest(run / "train_history.json")}
    return new


def load_evidence(study, campaign):
    data, sources = collect(study)
    if data["latest"] is None:
        raise ValueError("Completed external checkpoint benchmarks are required")
    data["tables"] = generate_tables(data, study)
    manifest = read(campaign / "campaign.json")
    verify_sources(manifest)
    complete = (campaign / "summary.json").exists()
    summary_path = campaign / ("summary.json" if complete else "existing_summary.json")
    selection = read(summary_path)
    expected = 28 if complete else 8
    if len(selection["runs"]) != expected:
        raise ValueError("Refuse incomplete inference-ablation results")
    if complete and not read(campaign / "smoke_passed.json")["passed"]:
        raise ValueError("Inference campaign has no successful smoke proof")
    if not complete:
        raise ValueError("The restructured poster requires the complete 28-condition inference campaign")
    data["tables"].update(inference_tables(selection["runs"]))
    data["inference"] = selection
    data["inference_complete"] = complete
    data["samples"] = {}
    for condition in manifest["conditions"]:
        rows, hashes = load_condition(condition, manifest["cohort"])
        sources.update({str(path): {"path": str(path), "sha256": sha} for path, sha in hashes.items()})
        if condition["reused"] and condition["mode"] == "sampled":
            data["samples"][condition["checkpoint"]] = rows
    data["transition"] = transition_matrix(data["samples"]["step128"], data["samples"]["step512"])
    data["sampled_diagnostics"] = {model: sampled_diagnostics(rows) for model, rows in data["samples"].items()}
    data["histories"] = {}
    for method in METHODS:
        path = study / "pilot_20261013_000313/pilot" / method / "train_history.json"
        data["histories"][method] = read(path)["log_history"]
        sources[str(path)] = {"path": str(path), "sha256": digest(path)}
    for path in (summary_path, campaign / "campaign.json"):
        sources[str(path)] = {"path": str(path), "sha256": digest(path)}
    from scripts.paper.prepare_followup import load_export
    path = project_root() / "docs/final/generated/followup_evidence.json"
    data["followup"] = load_export(path)
    data["tables"].update(followup_tables(data["followup"]))
    sources.update(data["followup"]["sources"])
    sources[str(path)] = {"path": str(path), "sha256": digest(path)}
    data["new"] = load_new_results(study, sources)
    from scripts.paper.refresh_completed import assess, lines, read as audited_read, sole_model
    frozen_path = study / "aime_checkpoints_20261115/aime_frozen.json"
    reference = audited_read(frozen_path, sources)["rows"]
    data["aime_years"] = {r["model"]: r["greedy_by_year"] for r in data["new"]["aime"]["runs"]}
    extra_aime = [(r["label"], r, study / "sft_study_20261115/evaluations" / r["label"] / "aime")
                  for r in data["new"]["sft"]["arms"] if r["label"] in ("gt_full_original", "gt_full", "rft_full")]
    extra_aime.extend((r["label"], r, study / "drgrpo_lr_20261115/external/evaluations" / r["label"] / "aime")
                      for r in data["new"]["drgrpo_external"]["arms"])
    for label, entry, directory in extra_aime:
        folder = sole_model(directory)
        status, metrics = assess(folder, entry["model_path"], reference, 20, sources, digest(frozen_path))
        if status["status"] != "complete" or not math.isclose(metrics["accuracy"], entry["aime"]["accuracy"], abs_tol=1e-12):
            raise ValueError(f"Incomplete or changed AIME score: {label}")
        rows = [r for shard in range(3) for r in lines(folder / f"shard_{shard}.jsonl", sources)]
        data["aime_years"][label] = aime_year_metrics(rows, entry["aime"]["accuracy"])
    for name, path in (("reviewed_cases", project_root() / "docs/problem_case_studies/case_summaries.json"),
                       ("sft_stopping_before", study / "dev300_sft_20261013/evaluation/sft_summary.json")):
        data[name] = read(path)
        sources[str(path)] = {"path": str(path), "sha256": digest(path)}
    if len(data["reviewed_cases"]["cases"]) != 17 or not all(data["reviewed_cases"]["independent_math_checks"].values()):
        raise ValueError("Incomplete reviewed mathematical cases")
    data["sft_stopping_after"] = next(r for r in data["controls"]["greedy_controls"] if r["name"] == "sft")
    if data["sft_stopping_before"]["n"] != 300 or data["sft_stopping_after"]["n"] != 300:
        raise ValueError("Incomplete SFT stopping comparison")
    recovered_path = project_root() / "docs/poster/recovered_selection.json"
    recovered = read(recovered_path)
    for path, item in recovered["sources"].items():
        if digest(path) != item["sha256"]:
            raise ValueError(f"Recovered selection evidence changed: {path}")
    sources.update(recovered["sources"])
    sources[str(recovered_path)] = {"path": str(recovered_path), "sha256": digest(recovered_path)}
    r = recovered["result"]
    validate_recovered_result(r)
    data["recovered_selection"] = r
    data["tables"]["external_selection"][1].append([
        "MATH-500", "512", "500", pct(r["control_accuracy"]), pct(r["selected_accuracy"]),
        f"{r['avg_problem_tokens'] / r['control_tokens']:.2f}"])
    data["atlas_reference"] = validate_atlas_reference(data, sources)
    return data, sources


def derived(data):
    """Assemble every number the poster prints, keyed by meaning."""
    new, tables = data["new"], data["tables"]
    latest = {(r["benchmark"], r["model"]): r for r in data["latest"]["runs"]}
    methods = {r[0].replace("~", " "): r for r in tables["methods"][1]}
    dev = {"base_no_rl": 0.45, **{f"step{r[0]}": float(r[1]) / 100 for r in tables["duration"][1]}}
    if abs(float(methods["No RL"][1]) / 100 - dev["base_no_rl"]) > 1e-9:
        raise ValueError("Base development accuracy changed")
    aime = {r["model"]: r for r in new["aime"]["runs"]} if new["aime"] else {}
    sft = {r["label"]: r for r in new["sft"]["arms"]} if new["sft"] else {}
    dr_rates = {}
    if new["drgrpo_lr"]:
        dr_rates = {r["learning_rate"]: r["accuracy"] for r in new["drgrpo_lr"]["runs"] if r["algorithm"] == "dr_grpo"}
    dr_ext = new["drgrpo_external"]["arms"][0] if new["drgrpo_external"] else {}

    def acc(entry, key):
        return entry[key]["accuracy"] if entry and key in entry else None

    # Fixed RFT control, not the arm with the largest observed development score.
    best_sft = "rft_full" if all(acc(sft.get("rft_full"), b) is not None for b in ("dev300", "math500", "gsm8k100", "aime")) else None
    return {"latest": latest, "methods": methods, "dev": dev, "aime": aime, "sft": sft, "dr_rates": dr_rates,
            "dr_ext": dr_ext, "best_sft": best_sft, "acc": acc}


def build_poster(data, destination, snapshot_date, mathematical=False):
    os.environ["MPLCONFIGDIR"] = str(cache_dir() / "matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import FancyBboxPatch, Rectangle

    d = derived(data)
    acc, latest, aime, sft = d["acc"], d["latest"], d["aime"], d["sft"]
    intervals = data["new"]["intervals"]

    def delta(bench, base, model):
        """Paired-bootstrap change (lenient grader) as '+x.x [lo, hi]' points; None if not computed."""
        if not intervals:
            return None
        entry = next((c for c in intervals["comparisons"] if (c["benchmark"], c["baseline"], c["model"]) == (bench, base, model) and "lenient" in c), None)
        if entry is None:
            return None
        e = entry["lenient"]
        return f"{100 * e['difference']:+.1f} [{100 * e['ci95'][0]:+.1f}, {100 * e['ci95'][1]:+.1f}]".replace("-", "\u2212")

    def significant(bench, base, model):
        entry = next(c for c in intervals["comparisons"] if (c["benchmark"], c["baseline"], c["model"]) == (bench, base, model))
        low, high = entry["lenient"]["ci95"]
        return low > 0 or high < 0
    width, height = (value / 25.4 for value in A0_MM)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 20, "axes.titlesize": 22,
                         "axes.labelsize": 19, "xtick.labelsize": 17, "ytick.labelsize": 17,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white"})
    figure = plt.figure(figsize=(width, height), dpi=50)
    gold, ink, muted = "#A88A48", "#171717", "#505050"
    columns = [1.0, 16.15, 31.3]
    col_width = 14.5
    recorded, panels = [], []

    def text(x, y, content, size=21, color=ink, weight="normal", align="left", wrap=None):
        if wrap:
            content = "\n".join(textwrap.fill(line, wrap) for line in content.split("\n"))
        artist = figure.text(x / width, y / height, content, fontsize=size, color=color,
                             weight=weight, ha=align, va="top", linespacing=1.3)
        recorded.append(artist)
        return artist

    def rule(x, y, length, color=gold, thickness=2):
        figure.add_artist(plt.Line2D([x / width, (x + length) / width], [y / height] * 2,
                                    transform=figure.transFigure, color=color, linewidth=thickness))

    def heading(column, y, number, title, subtitle):
        x = columns[column]
        if mathematical:
            figure.add_artist(Rectangle((x / width, (y - 0.57) / height), col_width / width, 0.65 / height,
                                        transform=figure.transFigure, facecolor="#303334", edgecolor="none"))
            text(x + 0.12, y, number, size=27, color="#D8BC72", weight="bold")
            text(x + 0.85, y, title, size=27, color="white", weight="bold")
        else:
            text(x, y, number, size=30, color=gold, weight="bold")
            text(x + 0.76, y, title, size=29, weight="bold")
            rule(x, y - 0.55, col_width, color="#D5D5D5", thickness=1)
        text(x, y - 0.75, subtitle, size=20, color=muted, wrap=95)
        return y - 0.75 - 0.42 * (1 + len(textwrap.fill(subtitle, 95)) // 96)

    def axis(column, x_offset, bottom, w=5.8, h=3.5, title=""):
        ax = figure.add_axes([(columns[column] + x_offset) / width, bottom / height, w / width, h / height])
        if title:
            ax.set_title(title, pad=12, fontweight="bold")
        ax.grid(axis="y", color="#E1E1E1", linewidth=0.8)
        ax.set_axisbelow(True)
        return ax

    def record(panel, series, xs, ys):
        panels.extend({"panel": panel, "series": series, "x": x, "y": y} for x, y in zip(xs, ys))

    def line(ax, panel, series, xs, ys, **kwargs):
        ax.plot(xs, ys, **kwargs)
        record(panel, series, xs, ys)

    def table(column, top, labels, rows, widths=None, row_h=0.37, x_offset=0.1, w=14.3, size=18, bold_rows=()):
        h = row_h * (len(rows) + 1)
        ax = figure.add_axes([(columns[column] + x_offset) / width, (top - h) / height, w / width, h / height])
        ax.set_axis_off()
        cells = ax.table(cellText=rows, colLabels=labels, colWidths=widths, loc="center", cellLoc="center", bbox=[0, 0, 1, 1])
        cells.auto_set_font_size(False)
        cells.set_fontsize(size)
        for (row, _), cell in cells.get_celld().items():
            cell.set_edgecolor("#D8D8D8")
            cell.set_linewidth(0.6)
            if row == 0:
                cell.set_facecolor("#EFECE4" if mathematical else "#F0F0F0")
                cell.get_text().set_fontweight("bold")
            elif row in bold_rows:
                cell.set_facecolor("#FBF6EA")
                cell.get_text().set_fontweight("bold")
        return top - h

    # Title block only; no per-column headline strip.
    text(1, 32.35, "Reinforcement Learning with Verifiable Rewards", size=67, weight="bold")
    text(1, 31.24, "for Mathematical Reasoning: A Controlled Study", size=59, weight="bold")
    logo = plt.imread(project_root() / "docs/poster/assets/PU-H-Full-RGB.png")
    logo_ax = figure.add_axes([38.3 / width, 31.1 / height, 7.5 / width, 1.35 / height])
    logo_ax.imshow(logo)
    logo_ax.set_axis_off()
    text(1, 30.08, "Tuan Minh Pham  |  Tri Vo  |  Yahor Lechanka", size=29)
    text(45.8, 30.08, "CS 557  |  A0 research poster", size=24, align="right", color=muted)
    rule(1, 29.42, width - 2, thickness=4)
    top = 28.85

    # ---------------- Column 1 ----------------
    y = heading(0, top, "01", "Goal, hypothesis & setup",
                "Can final-answer rewards make a small math model more reliable?")
    for offset, label, content in (
        (0, "GOAL", "Improve mathematical reasoning\nwith verifiable rewards."),
        (7.45, "HYPOTHESIS", "Correctness rewards improve reliability;\ntraining choices shape the gains."),
    ):
        x = columns[0] + offset
        figure.add_artist(Rectangle((x / width, (y - 1.18) / height), 7.05 / width, 1.18 / height,
                                    transform=figure.transFigure, facecolor="#F5F5F5", edgecolor="#D5D5D5", linewidth=1))
        text(x + 0.16, y - 0.12, label, size=18, color=gold, weight="bold")
        text(x + 0.16, y - 0.49, content, size=19)
    if mathematical:
        text(1, y - 1.38, "MODEL / TRAINING", size=18, color=gold, weight="bold")
        text(1, y - 1.78, "Qwen2.5-Math-1.5B base  |  Full-parameter updates", size=21)
        text(1, y - 2.27, "MATH dev example: minimize $x^2-10x+24$  $\\rightarrow$  $x=5$", size=20)
    else:
        text(1, y - 1.38, "IMPLEMENTATION / DATA", size=18, color=gold, weight="bold")
        text(1, y - 1.78,
             "Qwen2.5-Math-1.5B base  |  Full-parameter GRPO / Dr. GRPO\n"
             "MATH train (Levels 3-5): 512 unique training problems; 300 held out for tuning\n"
             "Tests: MATH-500, GSM8K-100, AIME 2025 + 2026 (30/year); greedy, cap 3000", size=19)
    y -= 2.95
    flow = (("1. Sample\n4 solutions", "2. Grade\n[1, 0, 1, 0]", "3. Compare\nmean reward = 0.5", "4. Update\npolicy parameters")
            if mathematical else ("Math problem", "4 sampled solutions", "Verified answer", "Policy update"))
    for i, label in enumerate(flow):
        x = columns[0] + i * 3.7
        figure.add_artist(Rectangle((x / width, (y - 0.72) / height), 3.25 / width, 0.72 / height,
                                    transform=figure.transFigure, facecolor="white", edgecolor=ink, linewidth=1.2))
        text(x + 1.625, y - (0.06 if mathematical else 0.2), label, size=17 if mathematical else 18, align="center")
        if i < 3:
            text(x + 3.48, y - 0.18, "$\\rightarrow$", size=24, align="center")
    y -= 1.0
    if mathematical:
        text(1, y, "$r_i=\\mathbf{1}[\\mathrm{answer}(o_i)=a]$,   $\\bar r=\\frac{1}{G}\\sum_i r_i$   (exact / Math-Verify)", size=21)
        y -= 0.70
        y = table(0, y, ["METHOD", "ADVANTAGE / TARGETS", "LOSS TO MINIMIZE"], [
            ["GRPO", "$A_i=(r_i-\\bar r)/(\\sigma_r+\\epsilon)$", "$-\\frac{1}{G}\\sum_i\\frac{1}{L_i}\\sum_t u_{it}$"],
            ["Dr. GRPO", "$A_i=r_i-\\bar r$", "$-\\frac{1}{G L_{max}}\\sum_{i,t}u_{it}$"],
            ["RFT", "Keep responses with $r_i=1$", "$-\\frac{1}{N}\\sum_{i,t}\\log\\pi_\\theta(o_{it}|q,o_{i,<t})$"]],
            [0.14, 0.36, 0.50], row_h=0.62, size=19)
        y -= 0.18
        text(1, y, "RL update: $u_{it}=\\min(\\rho_{it}A_i,\\mathrm{clip}(\\rho_{it},0.8,1.2)A_i)$", size=20)
        y -= 0.43
        text(1, y, "$\\rho_{it}=\\pi_\\theta/\\pi_{old}$; $L_i$: response length; $L_{max}=3000$; $N$: retained target tokens.\n"
             "$q$: problem; $o$: solution; $a$: reference answer; $\\sigma_r$: reward SD; $G$: group size.", size=17)
        y -= 0.72
    else:
        text(1, y, "$R=\\mathbf{1}[\\mathrm{final\\ answer\\ correct}]$ (exact / Math-Verify); no learned reward model", size=21)
        y -= 0.55
        y = table(0, y, ["Objective", "Advantage", "Loss aggregation", "Ratio clip"], [
            ["GRPO", "(r - mean) / std of group", "Mean per response", "0.2 / 0.2"],
            ["Dr. GRPO", "r - mean (no std)", "Fixed token denominator", "0.2 / 0.2"]], [0.17, 0.33, 0.32, 0.18])
    y -= 0.35

    if mathematical:
        y = heading(0, y, "02", "Experiment design & datasets", "Dev300: held-out MATH train; Dev100: 100 of those 300 problems.")
        y = table(0, y, ["SPLIT", "DATASET", "PROBLEMS"], [
            ["Training", "MATH train, levels 3-5", "512"],
            ["Tuning", "Disjoint MATH train, levels 3-5 (Dev300)", "300"],
            ["Evaluation", "MATH-500 / GSM8K-100 / AIME 25+26", "500 / 100 / 60"]],
            [0.19, 0.62, 0.19], row_h=0.30, size=18)
        y -= 0.15
        y = table(0, y, ["METHOD", "TRAINING SIGNAL", "SETUP"], [
            ["GRPO / Dr.", "Relative rewards from sampled answers", "$G=4$, $T=1$, 1-4 passes"],
            ["RFT (SFT)", "Imitate correct model-generated answers", "967 targets / 377 problems; 3 passes"]],
            [0.18, 0.43, 0.39], row_h=0.30, size=17)
        text(1, y - 0.10, "Same 512 source problems; RFT retains a subset. Training compute is not matched.", size=17, color=muted)
        y -= 0.55
    y = heading(0, y, "03" if mathematical else "02", "Result: RL improves external accuracy", "Same prompt, grader and cap; settings are labeled. Development guides tuning; external benchmarks were inspected, not untouched confirmation.")
    m = d["methods"]
    best = d["best_sft"]
    best_label = "RFT, model-generated targets (full)"
    rows = [["No RL (base)", m["No RL"][1], m["No RL"][2], m["No RL"][3], pct(acc(aime.get("base_no_rl"), "greedy"))],
            [best_label, *(pct(acc(sft.get(best), k)) if best else QUEUED for k in ("dev300", "math500", "gsm8k100", "aime"))],
            ["GRPO, LR 1e-6, 128 updates", m["GRPO"][1], m["GRPO"][2], m["GRPO"][3], "---"],
            ["Dr. GRPO, LR 1e-6, 128 updates", m["Dr. GRPO"][1], m["Dr. GRPO"][2], m["Dr. GRPO"][3], "---"],
            ["GRPO, LR 3e-6, 128 updates", pct(d["dev"]["step128"]), pct(latest[("math500", "step128")]["accuracy"]), pct(latest[("gsm8k100", "step128")]["accuracy"]), pct(acc(aime.get("step128"), "greedy"))],
            ["Dr. GRPO, LR 3e-6, 128 updates", pct(d["dr_rates"].get(3e-6)), pct(acc(d["dr_ext"], "math500")), pct(acc(d["dr_ext"], "gsm8k100")), pct(acc(d["dr_ext"], "aime"))],
            ["GRPO, LR 3e-6, 512 updates", pct(d["dev"]["step512"]), pct(latest[("math500", "step512")]["accuracy"]), pct(latest[("gsm8k100", "step512")]["accuracy"]), pct(acc(aime.get("step512"), "greedy"))]]
    if mathematical:
        rows = rows[:-1]
    for row in rows:
        if row[-1] == "---":
            row[-1] = "NR"
    main_headers = ["Model (accuracy %)", "Dev300", "MATH-500", "GSM8K-100", "AIME 25+26"]
    data["tables"]["main_results"] = (main_headers, rows)
    y = table(0, y, main_headers, rows, [0.40, 0.14, 0.15, 0.16, 0.15], row_h=0.40, size=18, bold_rows=(5,) if mathematical else (5, 7))
    note = "Only complete cohorts receive scores; dashes mean unavailable."
    if intervals:
        a = intervals["accuracy"]
        rl_shift = max(abs(v["lenient"] - v["strict"]) for k, v in a.items() if "grpo" in k)
        reference = "grpo_3e-6_128" if mathematical else "grpo_3e-6_512"
        note = (f"GRPO-{128 if mathematical else 512} gain (pp): MATH-500 {delta('math500', 'base', reference)}; "
                f"GSM8K {delta('gsm8k100', 'base', reference)}.\n"
                "95% paired bootstrap CIs over problems, not training seeds. NR = not run.\n"
                f"Strict-box re-grading shifts RL scores <= {100 * rl_shift:.1f} pp. AIME: 30/year, 60 pooled.")
        if mathematical:
            note = note.split("\n")[0] + "\n95% paired CIs over problems, not seeds. NR = not run; AIME = 60 pooled problems."
    text(1, y - 0.12, note, size=17, color=muted)
    y -= 1.10 if mathematical and intervals else 0.85 + (0.66 if intervals else 0)

    if not mathematical:
        y = heading(0, y, "03", "RFT control", "An imitation-based comparison using correct model-generated answers.")
        text(1, y, "Generate solutions  $\\rightarrow$  select correct answers  $\\rightarrow$  train on selected responses.\n"
             "967 responses from 377 problems; 3 training passes. Not compute-matched to RL.\n"
             "The answer checker grades final answers, not the validity of every proof step.", size=19)
        y -= 1.65

    y = heading(0, y, "04", "Training ablations", "One factor at a time; each comparison uses its stated anchor.")
    rewards = data["tables"]["rewards"][1]
    explore = data["tables"]["exploration"][1]
    left = [["Correctness only (anchor)", rewards[0][1]], ["+ format bonus", rewards[1][1]], ["+ length penalty", rewards[2][1]],
            ["Train T = 0.7", explore[1][1]], ["Train T = 1.3", explore[2][1]], ["Group size 2", explore[3][1]], ["Group size 8", explore[4][1]]]
    reg = data["tables"]["regularization"][1]
    names = {"Control": "No KL, clip 0.2 (anchor)", "$\\beta=0.001$": "KL $\\beta$ = 0.001", "$\\beta=0.01$": "KL $\\beta$ = 0.01",
             "Clip $0.1/0.1$": "Clip 0.1", "Clip $0.3/0.3$": "Clip 0.3"}
    right = [[names.get(r[0], r[0]), r[1]] for r in reg]
    if mathematical:
        text(1, y, "$T$: sampling temperature (higher = more random); $G$: solutions per problem.\n"
             "KL $\\beta$: weight of the base-policy penalty; clip $\\epsilon$: ratio bounds $[1-\\epsilon,1+\\epsilon]$.", size=18)
        y -= 0.82
    bottom_left = table(0, y, ["LR 3e-6 setting", "Dev300"], left, [0.74, 0.26], w=6.95, size=17, row_h=0.35, bold_rows=(1,))
    table(0, y, ["LR 1e-6 setting", "Dev300"], right, [0.74, 0.26], x_offset=7.45, w=6.95, size=17, row_h=0.35, bold_rows=(1,))
    text(1, bottom_left - 0.12, "No tested shaping or exploration variant beats its correctness-only anchor.\nGroup-size arms match 512 problems, not optimizer updates or generated-token cost.", size=18)
    if mathematical:
        rft_result = sft["rft_full"]["math500"]
        grpo_result = latest[("math500", "step512")]
        efficiency = [["Optimizer updates", "183", "512"],
                      ["MATH-500 mean output tokens", *[f"{row['avg_generated_tokens']:.0f}" for row in (rft_result, grpo_result)]],
                      ["Observed s/problem (uncontrolled)", *[f"{row['avg_runtime']:.1f}" for row in (rft_result, grpo_result)]],
                      ["MATH-500 cap hits / 500", *[str(row["truncated"]) for row in (rft_result, grpo_result)]]]
        data["tables"]["rft_grpo_efficiency"] = (["MATH-500", "RFT (SFT)", "GRPO-512"], efficiency)
        text(1, bottom_left - 0.95, "METHOD COST  |  RFT vs. GRPO-512", size=20, color=gold, weight="bold")
        table(0, bottom_left - 1.37, ["Measure", "RFT (SFT)", "GRPO-512"], efficiency,
              [0.52, 0.24, 0.24], row_h=0.29, size=17)
    else:
        text(1, bottom_left - 1.0, "Reading solutions, not just scores", size=22, weight="bold")
        text(1, bottom_left - 1.48,
             "Genuine algebra fix: base returns 1; GRPO uses a common base and gets $3-2\\sqrt{2}$.\n"
             "Longer training finds a quadratic factor, but changes correct $9/34$ to incorrect $1/4$.\n"
             "Selected cases illustrate gains and regressions; they do not estimate error frequency.", size=18)

    # ---------------- Column 2 ----------------
    y = heading(1, top, "05", "Optimization: learning rate matters", "Compare GRPO and Dr. GRPO at matched learning rates before attributing gains to objective normalization.")
    rate_rows = [[r[0].replace("~", " "), *r[1:]] for r in data["tables"]["rates"][1]]
    for rate, column_index in ((2e-6, 4), (3e-6, 5)):
        rate_rows[1][column_index] = pct(d["dr_rates"].get(rate))
    y = table(1, y, ["Dev300 (%)", "LR 2e-7", "5e-7", "1e-6", "2e-6", "3e-6"], rate_rows, [0.24, 0.152, 0.152, 0.152, 0.152, 0.152])
    histories = data["new"]["histories"]
    tuned = len(histories) == 2
    source_histories = histories if tuned else data["histories"]
    rate_label = "LR 3e-6" if tuned else "LR 1e-6"
    y -= 0.35
    panel_bottom = y - 4.1
    for offset, metric, title, window in ((0.85, "reward", f"Training reward ({rate_label})", 4), (8.25, "completions/mean_length", f"Response length ({rate_label})", 4)):
        ax = axis(1, offset, panel_bottom, h=3.35, title=title)
        for method in METHODS:
            xs, ys = zip(*initial_training_points(source_histories[method], metric))
            line(ax, f"method_{metric}", method, xs, trailing_mean(ys, window), color=COLORS[method], label=NAMES[method], linewidth=2.5)
        ax.set(xlabel="Optimizer update", xlim=(0, 128), xticks=[0, 32, 64, 96, 128], ylabel="Mean reward" if metric == "reward" else "Tokens")
        ax.legend(fontsize=15, frameon=False, loc="upper left" if metric == "reward" else "upper right")
    y = panel_bottom - 0.95
    caption = "Method rankings depend on learning rate; compare matched settings, not raw loss scales."
    if intervals:
        caption += f"\nLR 1e-6, Dr. GRPO minus GRPO: dev300 {delta('dev300', 'grpo_1e-6', 'drgrpo_1e-6')}; MATH-500 and GSM8K within noise."
    text(columns[1], y, caption + "\nTrailing means over 4 rollout logs. 128 updates = one pass over the 512 problems.", size=18, color=muted)
    y -= 0.33 if intervals else 0
    y -= 1.0

    y = heading(1, y, "06", "Training dynamics, 0 to 512 updates", "Tuned GRPO (LR 3e-6), same 512 problems repeated four times. Logged training metrics, not held-out accuracy.")
    history = data["extension"]["training_history"]
    specs = [(0.85, "reward", "Training reward", 4), (8.25, "loss", "Policy surrogate loss", 16),
             (0.85, "entropy", "Token entropy", 16), (8.25, "completions/mean_length", "Completion tokens", 4)]
    row_tops = [y - 0.45, y - 0.45 - 3.0]
    for index, (offset, metric, title, window) in enumerate(specs):
        bottom = row_tops[index // 2] - 2.2
        ax = axis(1, offset, bottom, h=2.05, title=title)
        xs, ys = zip(*training_curve(history, metric))
        if metric == "loss":
            ax.plot(xs, ys, color="#C4C4C4", linewidth=0.8)
            record("extended_loss", "raw", xs, ys)
            ax.axhline(0, color="#777777", linewidth=0.7)
        line(ax, "extended_" + metric, "trailing_mean", xs, trailing_mean(ys, window), color=COLORS["grpo"], linewidth=2)
        for step in (128, 256, 384):
            ax.axvline(step, color="#BBBBBB", linestyle=":", linewidth=1)
        ax.set(xlim=(0, 512), xticks=[0, 128, 256, 384, 512])
        if index >= 2:
            ax.set_xlabel("Optimizer update")
    y = row_tops[1] - 2.2 - 0.95
    text(columns[1], y, "Dotted lines: data-pass boundaries. Gray: raw per-update loss. Reward keeps rising on\nrepeated problems while entropy collapses early and response length shortens.", size=18, color=muted)
    y -= 1.0

    y = heading(1, y, "07", "Reliability, coverage and response cost", "Complete Dev100 evaluation: the same 100 problems, eight samples each, T = 1 and a 3000-token cap.")
    ax_pass = axis(1, .95, 3.85, w=5.65, h=y - 4.4, title="Oracle pass@k")
    ax_length = axis(1, 8.65, 3.85, w=5.35, h=y - 4.4, title="Response-length distributions")
    styles = (("base", "No RL", COLORS["baseline"], "--"),
              ("step128", "GRPO 128", COLORS["grpo"], "-"),
              ("step256", "GRPO 256", "#CC79A7", ":"),
              ("step512", "GRPO 512", "#009E73", "-."))
    for index, (model, label, color, style) in enumerate(styles):
        diagnostic = data["sampled_diagnostics"][model]
        xs = list(range(1, 9))
        line(ax_pass, "sampled_pass_at_k", model, xs, [100 * diagnostic["pass_at_k"][str(k)] for k in xs],
             color=color, linestyle=style, marker="o", markersize=5, linewidth=2.3, label=label)
        counts, edges = np.histogram(diagnostic["finished_lengths"], bins=np.arange(0, 3001, 100))
        rates = np.convolve(counts / diagnostic["responses"] * 100, [0.25, 0.5, 0.25], mode="same")
        centers = (edges[:-1] + edges[1:]) / 2
        row = 3 - index
        curve = row + rates / 25
        ax_length.fill_between(centers, row, curve, color=color, alpha=.32)
        ax_length.plot(centers, curve, color=color, linewidth=1.8)
        record("sampled_length_distribution_smoothed", model, centers, rates)
        median = float(np.median(diagnostic["lengths"]))
        ax_length.plot([median, median], [row, row + .67], color=ink, linestyle=":", linewidth=1)
        ax_length.bar(3000, 100 * diagnostic["truncation_rate"] / 25, width=90, bottom=row,
                      color=color, edgecolor="white", hatch="//")
        record("sampled_length_cap_hit_pct", model, [3000], [100 * diagnostic["truncation_rate"]])
        ax_length.text(3100, row + .2, f"{pct(diagnostic['truncation_rate'])}%", fontsize=12, va="center")
        ax_length.text(0, row + .68, f"{label}  median {median:.0f}", fontsize=13, va="bottom")
    ax_pass.set(xlabel="Candidate budget k", ylabel="Pass@k (%)", xticks=range(1, 9), xlim=(.8, 8.2), ylim=(20, 100))
    ax_length.set(xlabel="Generated tokens (cap 3000)", xlim=(0, 3450), ylim=(-.05, 4),
                  xticks=[0, 1000, 2000, 3000], yticks=[])
    ax_pass.legend(fontsize=14, frameon=False, loc="lower right")
    text(columns[1], 2.65, "Left: exact subset estimator from eight saved correctness labels, not new generations.\nRight: smoothed 100-token bins; dotted = median; hatched = cap-hit percentage (800 responses/policy).\nOracle pass@k is answer availability; Section 11 measures what voting actually selects.", size=18, color=muted)

    # ---------------- Column 3 ----------------
    y = heading(2, top, "08", "Longer training: development vs transfer", "Greedy accuracy across all datasets and checkpoints.")
    temps = {r[0]: r for r in data["tables"]["inference_temperature"][1] if r[1] == "1.0"}
    order = (("No RL", "base_no_rl"), ("128", "step128"), ("256", "step256"), ("512", "step512"))
    long_rows = [["Dev300 greedy", *[pct(d["dev"][k]) for _, k in order]],
                 ["Dev100 sampled@1 (T = 1)", *[temps[n][2] for n, _ in order]],
                 ["MATH-500 greedy", *[pct(latest[("math500", k)]["accuracy"]) for _, k in order]],
                 ["GSM8K-100 greedy", *[pct(latest[("gsm8k100", k)]["accuracy"]) for _, k in order]],
                 ["AIME 25+26 greedy", *[pct(acc(aime.get(k), "greedy")) for _, k in order]],
                 ["AIME 25+26 mean@8 (T = 1)", *[pct(aime[k]["sampled"]["mean_at_8"]) if k in aime and "sampled" in aime[k] else QUEUED for _, k in order]],
                 ["AIME 25+26 pass@8 (T = 1)", *[pct(aime[k]["sampled"]["pass_at_8"]) if k in aime and "sampled" in aime[k] else QUEUED for _, k in order]],
                 ["MATH-500 mean tokens", *[f"{latest[('math500', k)]['avg_generated_tokens']:.0f}" for _, k in order]]]
    if mathematical:
        long_rows = [row for row in long_rows if row[0] in
                     ("Dev300 greedy", "MATH-500 greedy", "GSM8K-100 greedy", "AIME 25+26 greedy")]
    data["tables"]["checkpoint_transfer_aime"] = (["Metric (%)", "No RL", "128", "256", "512"], long_rows)
    y = table(2, y, ["Metric (%)", "No RL", "128", "256", "512"], long_rows, [0.40, 0.15, 0.15, 0.15, 0.15])
    caption = "128 to 512: MATH-500 fixes/breaks 36/28, GSM8K 13/2."
    if intervals:
        caption = (f"128 to 512, change [95% paired bootstrap CI]: dev300 {delta('dev300', 'grpo_3e-6_128', 'grpo_3e-6_512')},"
                   f" GSM8K {delta('gsm8k100', 'grpo_3e-6_128', 'grpo_3e-6_512')},\nMATH-500 {delta('math500', 'grpo_3e-6_128', 'grpo_3e-6_512')} (within noise).")
    text(columns[2], y - 0.12, caption, size=17, color=muted)
    y -= 0.85 + (0.33 if intervals else 0)

    y = heading(2, y, "09", "Reading the sampled distributions", "Section 7 improves mainly at small k. Track consistent success, persistent failures, answer diversity and generation cost separately.")
    entropy = {r[0]: r[3] for r in data["tables"]["answer_diversity"][1]}
    sharp_rows = []
    for name, model in (("No RL", "base"), ("128", "step128"), ("256", "step256"), ("512", "step512")):
        diagnostic = data["sampled_diagnostics"][model]
        sharp_rows.append([name, pct(diagnostic["all_correct_rate"]), pct(diagnostic["all_wrong_rate"]),
                           entropy[name], f"{diagnostic['avg_tokens']:.0f}", pct(diagnostic["truncation_rate"])])
    y = table(2, y, ["Model", "All 8 correct %", "All 8 wrong %", "Answer entropy", "Mean tokens", "Cap-hit %"], sharp_rows,
              [.13, .18, .17, .20, .17, .15])
    data["tables"]["sampled_distribution"] = (["Policy", "All 8 correct %", "All 8 wrong %", "Answer entropy", "Mean tokens", "Cap-hit %"], sharp_rows)
    retention = {r[0].replace("~", " "): r for r in data["tables"]["retention"][1]}
    text(columns[2], y - 0.12, f"RL improves reliability more than sampled coverage: pass@1 +{float(temps['512'][2]) - float(temps['No RL'][2]):.0f} vs pass@8 +{float(temps['512'][4]) - float(temps['No RL'][4]):.0f} pts.\n"
         f"3000-token cap hits: {pct(data['sampled_diagnostics']['base']['truncation_rate'])}% to "
         f"{pct(data['sampled_diagnostics']['step512']['truncation_rate'])}% (Dev100, T=1, 800 responses/policy).\n"
         f"Limited probes (original LR 1e-6): PPL {retention['No RL'][1]} vs {retention['GRPO'][1]}, BoolQ {retention['No RL'][2]} vs {retention['GRPO'][2]}, ARC {retention['No RL'][3]} vs {retention['GRPO'][3]}; not broad retention evidence.", size=17)
    y -= 1.3

    y = heading(2, y, "10", "Problem-level changes", "Averages hide redistribution: per-question sample migration and MATH-500 category accuracy.")
    heat_bottom = y - 3.70
    ax = axis(2, 0.95, heat_bottom, w=5.0, h=3.0, title="Correct of 8: 128 $\\rightarrow$ 512")
    matrix = np.array(data["transition"])
    ax.grid(False)
    ax.imshow(matrix, origin="lower", cmap="Blues", aspect="auto")
    for a in range(9):
        for b in range(9):
            if matrix[a, b]:
                ax.text(b, a, str(matrix[a, b]), ha="center", va="center", fontsize=15, color="white" if matrix[a, b] > matrix.max() * 0.55 else ink)
                record("sample_migration", str(a), [b], [int(matrix[a, b])])
    ax.plot([-0.5, 8.5], [-0.5, 8.5], color="#D55E00", linestyle=":", linewidth=1.5)
    ax.set(xlabel="At 512", ylabel="At 128", xticks=[0, 2, 4, 6, 8], yticks=[0, 2, 4, 6, 8])
    ax = axis(2, 9.6, heat_bottom, w=4.7, h=3.0, title="MATH-500 by category")
    categories = ["Algebra", "Counting & Probability", "Geometry", "Intermediate Algebra", "Number Theory", "Prealgebra", "Precalculus"]
    labels = ["Algebra", "Count. & Prob.", "Geometry", "Int. Algebra", "Number Theory", "Prealgebra", "Precalculus"]
    models = ["base_no_rl", "step128", "step256", "step512"]
    values = np.array([[100 * latest[("math500", model)]["by_type"][category]["accuracy"] for model in models] for category in categories])
    ax.grid(False)
    ax.imshow(values, vmin=0, vmax=100, cmap="YlGnBu", aspect="auto")
    for a in range(7):
        for b in range(4):
            ax.text(b, a, f"{values[a, b]:.0f}", ha="center", va="center", fontsize=15, color="white" if values[a, b] > 65 else ink)
            record("category_accuracy", categories[a], [models[b]], [float(values[a, b])])
    ax.set(xticks=range(4), xticklabels=["Base", "128", "256", "512"], yticks=range(7), yticklabels=[f"{label} ({latest[('math500', 'step128')]['by_type'][category]['n']})" for label, category in zip(labels, categories)])
    ax.tick_params(axis="y", labelsize=14)
    y = heat_bottom - 0.95
    text(columns[2], y, "Left: 100 questions; all-8-correct 27 $\\rightarrow$ 47, all-8-wrong 9 $\\rightarrow$ 10. Right: accuracy %, n in parentheses.", size=17, color=muted)
    y -= 0.75

    y = heading(2, y, "11", "Does extra inference buy accuracy?", "Complete external cohorts: eight samples at T = 0.7; strict-majority vote, first-candidate fallback; no learned verifier.")
    selection = [[r[0], r[1], *r[3:]] for r in data["tables"]["external_selection"][1]]
    y = table(2, y, ["Benchmark", "Policy", "Greedy", "Vote", "Token cost x"], selection, [0.29, 0.13, 0.17, 0.17, 0.24], row_h=0.35, size=17)
    recovered = data["recovered_selection"]
    text(columns[2], y - 0.12, f"MATH-500 at 512: majority exists for {100*recovered['majority_rate']:.1f}% of problems; oracle@8 {100*recovered['pass_at_8']:.1f}%; {recovered['missed_correct']} missed-correct cases.\nOracle availability is not selected accuracy. Extra sampling gives small gains at high token cost.", size=17, color=muted)
    y -= 1.05
    choices = inference_choice_series(data["inference"]["runs"], data["followup"]["saved"])
    ax = axis(2, .85, y - 2.0, w=5.75, h=1.65, title="Dev100: inference temperature")
    for model, label, color, style in styles:
        line(ax, "inference_temperature_vote", model, [.4, .7, 1.],
             [100 * value for value in choices["temperature"][model]], color=color, linestyle=style,
             marker="o", linewidth=2, markersize=5, label=label)
    ax.set(xlabel="Temperature (8 candidates)", ylabel="Vote accuracy (%)", xticks=[.4, .7, 1.], ylim=(0, 100))
    ax.legend(fontsize=12, ncol=2, frameon=False, loc="lower left")
    ax = axis(2, 8.25, y - 2.0, w=5.95, h=1.65, title="Dev100: selection rule")
    for selection_rule, label, color, style in (("first", "First", "#777777", ":"),
                                     ("majority_first", "Majority + first", "#0072B2", "--"),
                                     ("plurality", "Plurality", "#009E73", "-")):
        line(ax, "selection_rule_budget", selection_rule, [1, 2, 4, 8],
             [100 * value for value in choices["selection"][selection_rule]], color=color, linestyle=style,
             marker="o", linewidth=2, markersize=5, label=label)
    ax.set(xlabel="Candidate budget (GRPO-256, T=0.4)", ylabel="Selected accuracy (%)",
           xticks=[1, 2, 4, 8], ylim=(74, 94))
    ax.legend(fontsize=10, ncol=3, frameon=False, loc="upper left", columnspacing=.7, handlelength=1.5)
    text(columns[2], y - 2.90,
         "Left: fixed-order majority + first fallback. Right: retrospective subset/order averages;\n"
         "same saved candidates, not new generations or external benchmark scores.", size=16, color=muted)
    y -= 3.65
    takeaways = ["Verified-answer RL improves accuracy, sampled reliability and response efficiency.",
                 "FUTURE EXPERIMENTS",
                 "More training data / updates  |  Additional RL objectives",
                 "Reward designs  |  Matched-budget training and inference ablations"] if mathematical else [
                     "Verified-answer RL roughly doubles external accuracy with no learned reward model.",
                     "Reliability, oracle coverage, transfer and inference cost are different outcomes.",
                     "Next: more data/updates, additional objectives, reward studies and controlled ablations."]
    box_h = 0.42 * len(takeaways) + 0.35
    figure.add_artist(FancyBboxPatch(((columns[2]) / width, (y - box_h) / height), col_width / width, box_h / height, boxstyle="round,pad=0.004",
                                     transform=figure.transFigure, facecolor="#FBF6EA", edgecolor=gold, linewidth=1.5))
    if mathematical:
        text(columns[2] + 0.25, y - 0.12, takeaways[0], size=18)
        text(columns[2] + 0.25, y - 0.62, takeaways[1], size=18, color=gold, weight="bold")
        text(columns[2] + 0.25, y - 1.06, "\n".join(takeaways[2:]), size=18)
    else:
        text(columns[2] + 0.25, y - 0.15, "\n".join("$\\bullet$ " + t for t in takeaways), size=18)

    rule(1, 1.48, width - 2, color="#555555", thickness=1.2)
    text(1, 1.24, "Scope: single training seed, one fixed reference run per condition, no cross-run averages. MATH-500/GSM8K-100 were inspected in earlier work; AIME is evaluation-only. Correct final answers do not certify proofs.", size=17)
    text(1, 0.84, "References: Qwen2.5-Math (2409.12122); MATH (2103.03874); GSM8K (2110.14168); GRPO (2402.03300); Dr. GRPO (2503.20783); RAFT / Minimal-RL (2504.11343); LoRA (2106.09685).", size=17, color=muted)
    text(1, 0.43, "Code: github.com/pham156/math-reasoning-agent  |  Master reference: complete-results atlas; numbers checked against its ledger. Source hashes: evidence.json.", size=17, color=muted)
    text(width - 1, 0.43, "Snapshot: " + snapshot_date, size=17, align="right", color=muted)

    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    problems = []
    gutter = (col_width + 0.45) / width * figure.bbox.width
    for artist in recorded:
        box = artist.get_window_extent(renderer)
        if box.x0 < 0 or box.y0 < 0 or box.x1 > figure.bbox.width or box.y1 > figure.bbox.height:
            problems.append(f"outside A0: {artist.get_text()[:70]}")
        for ax in figure.axes:
            if box.overlaps(ax.get_tightbbox(renderer)):
                problems.append(f"overlaps chart/table: {artist.get_text()[:70]}")
        for column_x in columns:
            left = column_x / width * figure.bbox.width
            in_body = 1.5 < artist.get_position()[1] * height < 29.0
            if in_body and left - 2 <= box.x0 < left + 30 and box.x1 > left + gutter:
                problems.append(f"overflows column: {artist.get_text()[:70]}")
    tight = [ax.get_tightbbox(renderer) for ax in figure.axes]
    for i in range(len(tight)):
        for j in range(i + 1, len(tight)):
            if tight[i].overlaps(tight[j]):
                problems.append(f"charts/tables overlap: axes {i} and {j}")
    if problems:
        raise ValueError("Layout audit failed:\n" + "\n".join(dict.fromkeys(problems)))
    destination.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg", "png"):
        figure.savefig(destination / f"research_poster.{suffix}", dpi=110, facecolor="white")
    svg = destination / "research_poster.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    with (destination / "plotted_data.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["panel", "series", "x", "y"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(panels)
    plt.close(figure)
    status = {key: data["new"][key] is not None for key in NEW_RESULTS}
    status["dr_grpo_lr3e-06_history"] = "dr_grpo" in data["new"]["histories"]
    curve = {int(step): values for step, values in data["new"]["dense"]["curve"].items()}
    return {"size_mm": A0_MM, "sections": 11, "publication_methods": list(METHODS), "publication_reference_seed": 0,
            "supervised_control": "rft_full; fixed arm, not development-max selection",
            "hyperparameter_presentation": "tables only", "plotted_records": len(panels),
            "inference_ablation_complete": data["inference_complete"], "new_result_status": status,
            "section_7": {"plots": ["oracle_pass_at_k", "response_length_distribution"], "complete": True,
                          "problems_per_policy": 100, "responses_per_policy": 800, "temperature": 1.0},
            "status_definition": "new_result_status means summary available, not every campaign complete",
            "dense_measured_positions": len(curve), "dense_scheduled_positions": 33,
            "dense_campaign_complete": all(step in curve and all(b in curve[step] for b in
                (("dev300", "gsm8k100", "math500") if step % 64 == 0 else ("dev300", "gsm8k100"))) for step in range(0, 513, 16))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot_date", type=date.fromisoformat)
    parser.add_argument("--prepare_recovered", action="store_true")
    parser.add_argument("--mathematical", action="store_true", help="Render the legacy mathematical variant into the ignored local archive")
    args = parser.parse_args()
    destination = project_root() / "local/poster_archive" / ("mathematical" if args.mathematical else "legacy")
    if args.prepare_recovered:
        prepare_recovered(destination / "recovered_selection.json")
        return
    if args.snapshot_date is None:
        parser.error("--snapshot_date is required when building the poster")
    study = output_dir("rl_1p5b_study")
    campaign = project_root() / "results/checkpoint_ablations_20261113"
    data, sources = load_evidence(study, campaign)
    logo_path = project_root() / "docs/poster/assets/PU-H-Full-RGB.png"
    sources[str(logo_path)] = {"path": str(logo_path), "sha256": digest(logo_path),
                              "source_url": "https://www.purdue.edu/brand-studio/wp-content/uploads/2026/07/purdue-university-logo.zip",
                              "archive_member": "Signature Logo/RGB/PNGs/PU-H-Full-RGB.png"}
    metadata = build_poster(data, destination, args.snapshot_date.isoformat(), mathematical=True)
    (destination / "evidence.json").write_text(json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(),
        **metadata, "snapshot_date": args.snapshot_date.isoformat(), "snapshot_timezone": "America/Indianapolis", "sources": sources, "tables": data["tables"], "transition_matrix": data["transition"],
        "followup_complete_conditions": len(data["followup"]["completed"]) + 1, "followup_excluded_conditions": [],
        "story": ["Outcome-only RL improves external accuracy", "Optimization and supervision controls explain differences", "Training fit, transfer, sampled coverage and inference cost are distinct"],
        "atlas_reference": data["atlas_reference"],
        "scope": "Completed matched 1.5B RL study; historical7B/retrieval/formal-proof experiments excluded."}, indent=2) + "\n")
    print(f"Built A0 landscape poster: {metadata}")


if __name__ == "__main__":
    main()
