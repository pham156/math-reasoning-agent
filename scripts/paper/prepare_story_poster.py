"""Re-layout the frozen poster exports without changing experimental results."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

from src.core.config import cache_dir, project_root


POLICIES = ("base", "step128", "step256", "step512")
LABELS = ("No RL", "GRPO 128", "GRPO 256", "GRPO 512")
COLORS = ("#777777", "#0072B2", "#CC79A7", "#009E73")


def load_snapshot(source):
    evidence = json.loads((source / "evidence.json").read_text())
    with (source / "plotted_data.csv").open() as stream:
        points = list(csv.DictReader(stream))
    if len(points) != evidence["plotted_records"]:
        raise ValueError("Plot export count differs from evidence")
    if sum(map(sum, evidence["transition_matrix"])) != 100:
        raise ValueError("Migration must cover the same 100 development problems")
    for policy in POLICIES:
        curve = series(points, "sampled_pass_at_k", policy)
        if [x for x, _ in curve] != list(range(1, 9)) or any(
                a[1] > b[1] for a, b in zip(curve, curve[1:])):
            raise ValueError("Missing or invalid complete oracle pass curve")
    cost_points(evidence["tables"]["external_selection"][1])
    return evidence, points


def series(points, panel, name):
    return [(float(r["x"]), float(r["y"])) for r in points
            if r["panel"] == panel and r["series"] == name]


def cost_points(rows):
    result = []
    seen = set()
    for benchmark, policy, n, greedy, vote, ratio in rows:
        key = (benchmark, policy)
        if key in seen or (benchmark, int(n)) not in (("MATH-500", 500), ("GSM8K-100", 100)):
            raise ValueError("Incomplete or duplicated inference comparison")
        seen.add(key)
        values = [float(greedy), float(vote), float(ratio)]
        if not all(math.isfinite(v) for v in values) or not (
                0 <= values[0] <= 100 and 0 <= values[1] <= 100 and values[2] > 0):
            raise ValueError("Invalid accuracy/cost values")
        for mode, accuracy, cost in (("Greedy", values[0], 1.), ("Vote (8)", values[1], values[2])):
            result.append({"benchmark": benchmark, "policy": policy, "n": int(n),
                           "mode": mode, "accuracy_percent": accuracy, "relative_output_tokens": cost})
    if seen != {(b, p) for b in ("MATH-500", "GSM8K-100") for p in ("No RL", "512")}:
        raise ValueError("Require complete baseline and GRPO cohorts for both benchmarks")
    return result


def cost_table(rows):
    cost_points(rows)
    return [[benchmark, "No RL" if policy == "No RL" else "GRPO 512", greedy, vote,
             f"{float(vote) - float(greedy):+.1f}", f"{float(ratio):.2f}x"]
            for benchmark, policy, _, greedy, vote, ratio in rows]


def validate_rft_response(record, response):
    for key in ("answer", "correct", "generated_tokens", "truncated"):
        if record[key] != response[key]:
            raise ValueError(f"RFT case metadata differs from saved response: {key}")
    if any(quote not in response["raw_solution"] for quote in record["quotes"]):
        raise ValueError("RFT case quotation is not an exact saved-response excerpt")


def build(source, destination):
    evidence, points = load_snapshot(source)
    budget = json.loads((source / "training_budget.json").read_text())
    batches = budget["rollout_batches"]
    if len(batches) != 128 or [b["end_step"] for b in batches] != list(range(4, 513, 4)):
        raise ValueError("Mixed-reward plot requires all 128 rollout batches")
    difficulty = json.loads((source / "math500_difficulty.json").read_text())["rows"]
    if ([r["level"] for r in difficulty] != list(range(1, 6))
            or sum(r["n"] for r in difficulty) != 500
            or [sum(r["correct"][i] for r in difficulty) for i in range(5)] != [174, 309, 344, 339, 352]):
        raise ValueError("MATH-500 difficulty counts do not match the complete benchmark")
    os.environ["MPLCONFIGDIR"] = str(cache_dir() / "matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import FancyArrowPatch, Rectangle

    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 20, "axes.titlesize": 22,
                         "axes.labelsize": 18, "xtick.labelsize": 16, "ytick.labelsize": 16,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    width, height = 1189 / 25.4, 841 / 25.4
    fig = plt.figure(figsize=(width, height), dpi=50, facecolor="white")
    gold, dark, muted = "#AD8D46", "#303334", "#555555"
    tables = evidence["tables"]
    audited_text = []
    content_axes = []
    boxed_text = []

    def text(ax, x, y, content, size=22, **kwargs):
        size = 18 if size <= 19 else 21 if size <= 23 else 24 if size <= 25 else 28 if size <= 31 else size
        artist = ax.text(x, y, content, transform=ax.transAxes, va="top", fontsize=size,
                         linespacing=1.25, **kwargs)
        audited_text.append((ax, artist))
        return artist

    def section(column, bottom, h, number, title, question):
        ax = fig.add_axes([(1 + column * 15.15) / width, bottom / height, 14.5 / width, h / height])
        ax.set_axis_off()
        ax.add_patch(Rectangle((0, 1 - .65 / h), 1, .65 / h, transform=ax.transAxes, color=dark))
        text(ax, .012, 1 - .02 / h, number, size=28, color="#D8BC72", weight="bold")
        text(ax, .085, 1 - .02 / h, title, size=28, color="white", weight="bold")
        text(ax, 0, 1 - .85 / h, question, size=22, color=muted)
        return ax

    def box(ax, x, y, w, h, content, size=22, color="#F2F4F5", edge="#CACED0", **kwargs):
        patch = Rectangle((x, y), w, h, transform=ax.transAxes,
                          facecolor=color, edgecolor=edge, linewidth=1.3)
        ax.add_patch(patch)
        artist = text(ax, x + .012, y + h - .014, content, size=size, **kwargs)
        boxed_text.append((ax, patch, artist))
        return artist

    def arrow(ax, start, end, color=muted, scale=19):
        ax.add_patch(FancyArrowPatch(start, end, transform=ax.transAxes, arrowstyle="-|>",
                                     mutation_scale=scale, color=color, linewidth=1.7))

    def chart(parent, x, y, w, h):
        p = parent.get_position()
        ax = fig.add_axes([p.x0 + x * p.width, p.y0 + y * p.height, w * p.width, h * p.height])
        content_axes.append((parent, ax))
        return ax

    def table(parent, x, y, w, h, header, rows, widths=None, size=20):
        ax = chart(parent, x, y, w, h)
        ax.set_axis_off()
        cells = ax.table(cellText=rows, colLabels=header, colWidths=widths,
                         cellLoc="center", bbox=(0, 0, 1, 1))
        cells.auto_set_font_size(False)
        cells.set_fontsize(size if size < 20 else 21)
        for (r, _), cell in cells.get_celld().items():
            cell.set_edgecolor("#D7D7D7")
            cell.set_linewidth(.6)
            if r == 0:
                cell.set_facecolor("#EFECE4")
                cell.get_text().set_weight("bold")
        return ax

    def plot_series(ax, panel, name, label, color, **kwargs):
        values = series(points, panel, name)
        if not values:
            raise ValueError(f"Missing plot series {panel}/{name}")
        xs, ys = zip(*values)
        ax.plot(xs, ys, label=label, color=color, linewidth=2.3, **kwargs)
        ax.grid(axis="y", color="#E5E5E5")

    fig.text(.021, .978, "When Does Verifiable-Reward RL Improve Math Answer Accuracy?",
             fontsize=59, weight="bold", va="top")
    fig.text(.021, .938, "Training choices, generalization, sampled reliability, and inference cost",
             fontsize=35, color=muted, va="top")
    reference_artists = [fig.text(.021, y, line, fontsize=16, color=muted, va="top") for y, line in (
        (.904, "[1] A. Yang et al. Qwen2.5-Math Technical Report: Toward Mathematical Expert Model via Self-Improvement. 2024. arXiv:2409.12122.   "
         "[2] D. Hendrycks et al. Measuring Mathematical Problem Solving With the MATH Dataset. 2021. arXiv:2103.03874.   "
         "[3] K. Cobbe et al. Training Verifiers to Solve Math Word Problems. 2021. arXiv:2110.14168."),
        (.895, "[4] Z. Shao et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. 2024. arXiv:2402.03300.   "
         "[5] Z. Liu et al. Understanding R1-Zero-Like Training: A Critical Perspective. 2025. arXiv:2503.20783."),
    )]
    fig.text(.021, .918, "Tuan Minh Pham  |  Tri Vo  |  Yahor Lechanka", fontsize=27, va="top")
    logo = fig.add_axes([.82, .921, .16, .055])
    logo.imshow(plt.imread(project_root() / "docs/poster/assets/PU-H-Full-RGB.png"))
    logo.set_axis_off()
    fig.text(.98, .918, "Purdue University  |  CS 557", ha="right", va="top", fontsize=23)

    # Left column: experimental inputs and an explicit worked policy update.
    setup = section(0, 20.3, 9.0, "01", "Motivation & experimental setup",
                    "Can answer-only rewards improve a small mathematical policy?")
    text(setup, 0, .86, "Final answers provide cheap correctness rewards; correct answers do not certify proofs.\nWe test answer accuracy, reliability and cost against supervised imitation.", size=21)
    box(setup, 0, .63, .485, .14, "GOAL\nImprove math answer accuracy\nand reasoning reliability.", size=21)
    box(setup, .51, .63, .49, .14, "HYPOTHESIS\nRL may sharpen known solutions\nmore than expand problem coverage.", size=21)
    text(setup, 0, .605, "Qwen2.5-Math-1.5B base [1]  |  Full-parameter updates", size=24, weight="bold")
    box(setup, .22, .48, .56, .08, "MATH train [2]: Levels 3-5", size=24)
    arrow(setup, (.37, .48), (.24, .425))
    arrow(setup, (.64, .48), (.75, .425))
    box(setup, 0, .30, .47, .125, "TRAIN: 512 problems\nPolicy updates; 1-4 data passes", color="#EAF3F8", size=21)
    box(setup, .53, .30, .47, .125, "DEVELOPMENT: 300 disjoint\nDev300; Dev100 is a fixed subset", color="#EDF6F1", size=21)
    text(setup, 0, .28, "EXTERNAL TESTS  |  Inspected during this project", size=21, weight="bold")
    table(setup, 0, .14, 1, .095, ["MATH-500", "GSM8K-100 [3]", "AIME 2025+2026"], [["500 problems", "100 problems", "60 pooled problems"]], size=21)
    box(setup, 0, .015, 1, .105, "Example (held-out MATH): minimize $x^2-10x+24$\nCompleting the square: $(x-5)^2-1$; minimizer $x=5$.", size=21, color="#FAF7EE")

    method = section(0, 8.9, 10.9, "02", "Methods: from rewards to updates",
                     "Block pseudocode: online reward updates versus offline answer imitation.")
    text(method, 0, .875, "ONLINE RL: repeat with current policy", size=21, weight="bold", color=COLORS[1])
    text(method, .70, .875, "SUPERVISED", size=21, weight="bold", color=gold)
    box(method, 0, .72, .64, .12,
        "Sample 4 / problem; r = 1 if answer matches, else 0.\nCompute group mean and reward SD.\n[1, 0, 1, 0] -> mean 0.5 -> centered [+0.5, -0.5, +0.5, -0.5].",
        size=21, color="#EAF3F8")
    box(method, .70, .72, .30, .12, "SFT: human MATH solutions\nRFT: sample 8 / problem,\nkeep correct responses", size=21, color="#FAF7EE")
    arrow(method, (.15, .72), (.15, .66), scale=14)
    arrow(method, (.49, .72), (.49, .66), scale=14)
    box(method, 0, .53, .30, .13, "GRPO [4]", size=21, weight="bold", color="#EAF3F8")
    text(method, .012, .61, r"$A_i\leftarrow(r_i-\bar r)/(\sigma_r+\epsilon)$", size=24)
    text(method, .012, .56, "epsilon: numerical stabilizer", size=18, color=muted)
    box(method, .34, .53, .30, .13, "Dr. GRPO [5]", size=21, weight="bold", color="#EDF6F1")
    text(method, .352, .61, r"$A_i\leftarrow r_i-\bar r$", size=24)
    text(method, .352, .56, "No reward-SD division", size=18, color=muted)
    arrow(method, (.85, .72), (.85, .66), scale=14)
    box(method, .70, .53, .30, .13, "SFT: 512 human targets\nRFT: 967 answers\nfrom 377/512 problems", size=21, color="#FAF7EE")
    for x in (.15, .49, .85):
        arrow(method, (x, .53), (x, .48), scale=14)
    box(method, 0, .33, .64, .15, "COMPUTE CLIPPED TOKEN OBJECTIVE", size=21, weight="bold", color="#F2F4F5")
    text(method, .012, .427, r"$\rho_{it}\leftarrow\pi_\theta(o_{it}|q,o_{i,<t})/\pi_{\rm old}(o_{it}|q,o_{i,<t})$", size=24)
    text(method, .012, .375, r"$u_{it}\leftarrow\min[\rho_{it}A_i,\;\operatorname{clip}(\rho_{it},0.8,1.2)A_i]$", size=24)
    box(method, .70, .33, .30, .15, "Teacher-force targets\nToken CE; 3 passes\nFull-parameter updates", size=21, color="#FAF7EE")
    for x in (.15, .49, .85):
        arrow(method, (x, .33), (x, .31), scale=11)
    box(method, 0, .17, .30, .14, "MEAN PER RESPONSE", size=21, weight="bold", color="#EAF3F8")
    text(method, .012, .255, r"$\mathcal{L}\leftarrow-\frac{1}{G}\sum_i\frac{1}{L_i}\sum_t u_{it}$", size=21)
    box(method, .34, .17, .30, .14, "FIXED MAX LENGTH", size=21, weight="bold", color="#EDF6F1")
    text(method, .352, .255, r"$\mathcal{L}\leftarrow-\frac{1}{G L_{\max}}\sum_{i,t}u_{it}$", size=21)
    box(method, .70, .17, .30, .14, "TOKEN CROSS-ENTROPY", size=21, weight="bold", color="#FAF7EE")
    text(method, .712, .255, r"$\mathcal{L}\leftarrow-\frac{1}{N}\sum_{i,t}\log\pi_\theta(o_{it}|\cdot)$", size=21)
    for x in (.15, .49, .85):
        arrow(method, (x, .17), (x, .135), scale=14)
    box(method, 0, .075, 1, .06, r"UPDATE ALL PARAMETERS: $\theta\leftarrow\theta-\eta\nabla_\theta\mathcal{L}$   |   RL: fresh rollouts; SFT/RFT: fixed targets", size=21)
    text(method, 0, .06, "Li: response length; Lmax: 3000; N: target tokens. Methods differ in training compute.", size=21)

    matched = section(0, 1.55, 6.85, "03", "Optimization: matched algorithms",
                      "Compare objectives at the same learning rate, not training loss alone.")
    matched_rates = json.loads((source / "matched_learning_rates.json").read_text())
    table(matched, 0, .66, 1, .14, ["Dev300 (%)", *matched_rates["rates"]],
          matched_rates["rows"], [.25, .15, .15, .15, .15, .15], size=22)
    length_outcomes = json.loads((source / "tri_length_summary.json").read_text())
    length_rows = length_outcomes["rows"]
    for x, panel, title, ylabel in ((.08, "method_reward", "Training reward\nFraction correct during training", "Correctness reward"),
                                    (.64, "method_completions/mean_length", "Response length\nTokens per training answer", "Generated tokens")):
        ax = chart(matched, x, .16, .35, .34)
        for name, label, color in (("grpo", "GRPO", COLORS[1]), ("dr_grpo", "Dr. GRPO", "#D55E00")):
            plot_series(ax, panel, name, label, color)
        ax.set(title=title, xlabel="Optimizer update", ylabel=ylabel)
        ax.legend(fontsize=13, frameon=False)
    text(matched, 0, .06, "Curves compare training correctness and answer length at LR 3e-6.", size=21)

    # Middle column: controlled interventions, then transfer and supervision controls.
    controls = section(1, 18.1, 11.2, "04", "Training controls & learning dynamics",
                       "One-factor training controls and GRPO learning dynamics.")
    text(controls, 0, .86, "Training T: sampling randomness; G: solutions/problem. KL beta: reference-policy penalty.\nClip epsilon: objective ratio bounds [1-epsilon, 1+epsilon], not hard probability limits.", size=21)
    left = [[r[0], r[1]] for r in tables["rewards"][1]] + [[r[0], r[1]] for r in tables["exploration"][1][1:]]
    right = [[r[0], r[1]] for r in tables["regularization"][1]]
    table(controls, 0, .55, .53, .23, ["LR 3e-6", "Dev300 %"], left, [.73, .27], size=21)
    table(controls, .56, .61, .44, .17, ["LR 1e-6", "Dev300 %"], right, [.69, .31], size=21)
    for x, y, h, panel, title, ylabel in (
        (.08, .29, .20, "extended_reward", "Training reward", "Correct fraction"),
        (.08, .045, .13, "extended_entropy", "Token entropy", "Entropy"),
        (.64, .045, .13, "extended_completions/mean_length", "Response length", "Generated tokens"),
    ):
        ax = chart(controls, x, y, .35, h)
        plot_series(ax, panel, "trailing_mean", "GRPO", COLORS[1])
        ax.set(title=title, xlabel="Optimizer update", ylabel=ylabel)

    ax = chart(controls, .64, .29, .35, .20)
    xs = [b["end_step"] for b in batches]
    ys = [100 * b["mixed_fraction"] for b in batches]
    smoothed = [sum(ys[max(0, i - 3):i + 1]) / min(i + 1, 4) for i in range(len(ys))]
    ax.plot(xs, ys, color="#A0A0A0", linewidth=.7, label="Batch")
    ax.plot(xs, smoothed, color=COLORS[1], linewidth=2.3, label="4-batch mean")
    ax.grid(axis="y", color="#E5E5E5")
    ax.set(title="Mixed-reward groups", xlabel="Optimizer update", ylabel="Mixed groups (%)", ylim=(0, 100), xlim=(0, 512))
    ax.legend(frameon=False, loc="upper right")

    transfer = section(1, 2.2, 15.35, "05", "Generalization & method comparison",
                       "Greedy accuracy; GRPO and Dr. GRPO columns use 128 updates.\n"
                       "Base to GRPO-512 (paired 95% CI, pp): Dev +24.0 [17.7, 30.3]; MATH +35.6 [30.6, 40.6].\n"
                       "GSM8K +47 [36, 58]; AIME +3.3 [0.0, 8.3].")
    def transfer_y(y):
        return (y * 13.75 + 1.6) / 15.35

    def transfer_h(h):
        return h * 13.75 / 15.35

    headers, rows = tables["main_results"]
    sft = {"Dev300": "43.7", "MATH-500": "46.2", "GSM8K-100": "70.0", "AIME 25+26": "0.0"}
    transposed = [[benchmark, rows[0][i], sft[benchmark], *[row[i] for row in rows[1:]]]
                  for i, benchmark in enumerate(headers[1:], start=1)]
    table(transfer, 0, transfer_y(.65), 1, transfer_h(.20),
          ["Benchmark", "Base", "SFT", "RFT", "GRPO\n1e-6", "Dr. GRPO\n1e-6", "GRPO\n3e-6", "Dr. GRPO\n3e-6"],
          transposed, [.18, .10, .10, .10, .13, .13, .13, .13], size=20)
    checkpoint_header, checkpoint_rows = tables["checkpoint_transfer_aime"]
    checkpoint_rows = [[row[0].removesuffix(" greedy"), *row[1:]] for row in checkpoint_rows]
    table(transfer, 0, transfer_y(.48), 1, transfer_h(.15), ["Benchmark (%)", *checkpoint_header[1:]],
          checkpoint_rows, [.40, .15, .15, .15, .15], size=20)
    text(transfer, 0, transfer_y(.465), "MATH-500 accuracy by dataset difficulty (%)", size=21, weight="bold")
    difficulty_rows = [[str(r["level"]), str(r["n"]), *[f"{100 * count / r['n']:.1f}" for count in r["correct"]]]
                       for r in difficulty]
    table(transfer, 0, transfer_y(.285), 1, transfer_h(.155), ["Level", "n", "Base", "RFT", "GRPO 128", "Dr. 128", "GRPO 512"],
          difficulty_rows, [.12, .09, .13, .13, .18, .17, .18], size=20)
    categories = [r for r in points if r["panel"] == "category_accuracy"]
    names = list(dict.fromkeys(r["series"] for r in categories))
    models = ("base_no_rl", "step128", "step256", "step512")
    values = [[float(next(r["y"] for r in categories if r["series"] == name and r["x"] == model)) for model in models] for name in names]
    text(transfer, 0, transfer_y(.255), "MATH-500: accuracy by topic (%)", size=21, weight="bold")
    text(transfer, .64, transfer_y(.255), "SFT / RFT / RL-512", size=21, weight="bold")
    ax = chart(transfer, .22, transfer_y(.07), .34, transfer_h(.16))
    ax.imshow(values, vmin=0, vmax=100, cmap="YlGnBu", aspect="auto")
    ax.set(xticks=range(4), xticklabels=("Base", "128", "256", "512"), yticks=range(len(names)),
           yticklabels=[n.replace("Counting & Probability", "Count. & Prob.").replace("Intermediate Algebra", "Int. Algebra") for n in names])
    ax.tick_params(labelsize=15)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=15, color="white" if value > 65 else "black")
    efficiency = [["Mean tokens", "2207", "2733", "626"],
                  ["Cap hits / 500", "353", "434", "20"]]
    table(transfer, .64, transfer_y(.07), .36, transfer_h(.16), ["MATH-500", "SFT", "RFT", "RL-512"],
          efficiency, [.43, .18, .18, .21], size=21)
    text(transfer, 0, transfer_y(.025), "Strict boxed regrading: RL scores shift <=0.3 pp; base scores shift more.", size=21)
    table(transfer, 0, .01, 1, .095, ["Retention (RL: 128)", "Base", "SFT", "RFT", "GRPO", "Dr. GRPO"],
          [["WikiText PPL", "24.04", "24.10", "24.22", "24.11", "24.09"],
           ["BoolQ raw %", "55", "54", "54", "54", "54"],
           ["ARC-Easy raw %", "73", "74", "73", "73", "73"]],
          [.25, .15, .15, .15, .15, .15], size=19)

    # Right column: reliability versus coverage, followed by the cost of selection.
    reliability = section(2, 15.2, 14.1, "06", "Reliability is not oracle coverage",
                          "Same Dev100 problems; eight samples/policy at T=1, cap=3000.")
    ax = chart(reliability, .075, .55, .37, .28)
    for policy, label, color in zip(POLICIES, LABELS, COLORS, strict=True):
        plot_series(ax, "sampled_pass_at_k", policy, label, color, marker="o", markersize=4)
    ax.set(title="Oracle pass@k\nAt least one correct of k answers", xlabel="Candidate budget k", ylabel="At least one correct (%)", ylim=(20, 100), xticks=(1, 2, 4, 8))
    ax.legend(fontsize=13, frameon=False, loc="lower right")
    ax = chart(reliability, .60, .55, .38, .28)
    for policy, label, color in zip(POLICIES, LABELS, COLORS, strict=True):
        xs, ys = zip(*series(points, "sampled_length_distribution_smoothed", policy))
        ax.plot(xs, ys, color=color, linewidth=2.3, label=label)
    ax.set(title="Response-length distribution\nNon-truncated sampled answers", xlabel="Generated tokens", ylabel="Responses (%)",
           xlim=(0, 3000), xticks=(0, 1000, 2000, 3000))
    ax.grid(axis="y", color="#E5E5E5")
    ax.legend(fontsize=12, frameon=False, ncol=2)
    table(reliability, 0, .34, 1, .16, ["Policy", "All 8 correct %", "All 8 wrong %", "Answer entropy", "Mean tokens", "Cap-hit %"],
          tables["sampled_distribution"][1], [.15, .18, .17, .19, .16, .15], size=20)
    text(reliability, 0, .305, "Base to RL-512: pass@1 +44 pp; pass@8 +11 pp.\nReliability improves more than sampled coverage; cap hits fall 10.6% to 2.1%.", size=21)
    matrix = np.array(evidence["transition_matrix"])
    ax = chart(reliability, .10, .045, .34, .19)
    ax.imshow(matrix, origin="lower", cmap="Blues", aspect="auto")
    ax.plot([-.5, 8.5], [-.5, 8.5], linestyle=":", color="#D55E00")
    for i in range(9):
        for j in range(9):
            if matrix[i, j]:
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=14,
                        color="white" if matrix[i, j] > matrix.max() * .55 else "black")
    ax.set(xlabel="Correct of 8 at update 512", ylabel="At update 128", xticks=(0, 4, 8), yticks=(0, 4, 8))
    text(reliability, .51, .225, "PROBLEM-LEVEL MIGRATION\nCells: questions by correct samples.\n\nAll 8 correct: 27 to 47\nAll 8 wrong: 9 to 10\n\nGreater consistency coexists\nwith regressions and persistent failures.", size=23)

    inference = section(2, 1.55, 13.1, "07", "Inference: does extra compute pay off?",
                        "Benchmark voting: T=0.7; plurality, earliest tied answer.")
    benchmark_budgets = json.loads((source / "benchmark_budgets.json").read_text())
    if benchmark_budgets["temperature"] != .7 or len(benchmark_budgets["runs"]) != 4:
        raise ValueError("Expected four complete benchmark voting conditions")
    costs = []
    cost_header = ["Benchmark", "Policy", "Greedy %", "2: % / ratio", "4: % / ratio", "8: % / ratio"]
    budget_rows = []
    for run in benchmark_budgets["runs"]:
        dataset = "MATH-500" if "math500" in run["key"] else "GSM8K-100"
        policy = "No RL" if run["key"].startswith("base_") else "GRPO 512"
        budget_rows.append([dataset, policy, f"{100 * run['greedy_accuracy']:.1f}",
                            *[f"{100 * run['budgets'][str(k)]['accuracy']:.1f} / {run['budgets'][str(k)]['token_ratio']:.2f}x" for k in (2, 4, 8)]])
        costs.extend({"benchmark": dataset, "policy": policy, "n": run["n"],
                      "mode": mode, "accuracy_percent": accuracy, "relative_output_tokens": ratio}
                     for mode, accuracy, ratio in (("Greedy", 100 * run["greedy_accuracy"], 1.),
                                                    ("Plurality (8)", 100 * run["budgets"]["8"]["accuracy"], run["budgets"]["8"]["token_ratio"])))
    cost_rows = budget_rows
    table(inference, 0, .66, 1, .18, cost_header,
          budget_rows, [.20, .15, .12, .175, .175, .18], size=20)
    text(inference, 0, .64, "Ratio = voting output tokens / same policy's greedy output tokens.\n2 and 4 use the first saved candidates; 8 uses the full group.", size=21)
    ax = chart(inference, .075, .37, .37, .15)
    with (source / "temperature_plurality.csv").open() as stream:
        temperature_rows = list(csv.DictReader(stream))
    for policy, label, color in zip(POLICIES, LABELS, COLORS, strict=True):
        name = "base" if policy == "base" else policy
        rows = sorted((r for r in temperature_rows if r["checkpoint"] == name), key=lambda r: float(r["temperature"]))
        if [float(r["temperature"]) for r in rows] != [.4, .7, 1.] or any(int(r["n"]) != 100 for r in rows):
            raise ValueError("Temperature plot requires complete Dev100 conditions")
        ax.plot([float(r["temperature"]) for r in rows], [100 * float(r["accuracy"]) for r in rows],
                label=label, color=color, marker="o", markersize=4, linewidth=2.3)
    ax.grid(axis="y", color="#E5E5E5")
    ax.set(title="Dev100: sampling temperature\nPlurality accuracy at each temperature", xlabel="Temperature (8 candidates)", ylabel="Plurality accuracy (%)", xticks=(.4, .7, 1.), ylim=(20, 100))
    ax.legend(fontsize=12, frameon=False, ncol=2, loc="lower left")
    ax = chart(inference, .61, .37, .37, .15)
    with (source / "selection_budget_t07.csv").open() as stream:
        selection_rows = list(csv.DictReader(stream))
    for name, label, color in (("first", "First", COLORS[0]), ("majority_first", "Majority + first", COLORS[1]), ("plurality", "Plurality", COLORS[3])):
        selected = [r for r in selection_rows if r["rule"] == name]
        if [int(r["k"]) for r in selected] != [1, 2, 4, 8] or any(int(r["n"]) != 100 for r in selected):
            raise ValueError("Selection curve requires complete Dev100 budgets")
        ax.plot([int(r["k"]) for r in selected], [100 * float(r["accuracy"]) for r in selected],
                label=label, color=color, marker="o", markersize=4, linewidth=2.3)
    ax.grid(axis="y", color="#E5E5E5")
    ax.set(title="Dev100: selection rule\nAccuracy versus number of answers", xlabel="Candidate budget (RL-512, T=0.7)", ylabel="Selected accuracy (%)", xticks=(1, 2, 4, 8), ylim=(72, 92))
    ax.legend(fontsize=12, frameon=False, loc="upper left")
    text(inference, 0, .27, "Left: fixed-order plurality. Right: selection averaged over subsets/order.", size=21)

    conclusion = fig.add_axes([31.3 / width, .15 / height, 14.5 / width, 4.1 / height])
    conclusion.set_axis_off()
    conclusion.add_patch(Rectangle((0, 0), 1, 1, transform=conclusion.transAxes,
                                    facecolor="#FAF7EE", edgecolor="#C5AC71"))
    text(conclusion, .012, .97, "TAKEAWAYS", size=24, weight="bold", color=gold)
    text(conclusion, .012, .84, "- RL improves accuracy and answer consistency; transfer varies by task.\n- Reliability gains exceed coverage gains, suggesting sharper existing skills,\n  though new capabilities are not ruled out.\n- More sampled answers cost more; a correct final answer does not prove the reasoning.", size=19)
    text(conclusion, .012, .41, "FUTURE PLAN", size=24, weight="bold", color=gold)
    text(conclusion, .012, .29, "Scale data and training, and compare RL objectives and reward designs\nat matched compute. Test harder problems to separate improved consistency\nfrom new coverage; audit reasoning and inference cost alongside accuracy.", size=19)

    case_path = project_root() / "docs/problem_case_studies/case_summaries.json"
    cases = json.loads(case_path.read_text())["cases"]
    selected_cases = [next(c for c in cases if c["source_index"] == i) for i in (1475, 7254)]
    if selected_cases[0]["expected"]["lr3"] or not selected_cases[0]["expected"]["step512"] or not selected_cases[1]["expected"]["lr3"] or selected_cases[1]["expected"]["step512"]:
        raise ValueError("Selected reasoning cases changed their matched outcomes")
    rft_path = project_root() / "docs/poster/rft_case_evidence.json"
    rft_evidence = json.loads(rft_path.read_text())
    rft_records = {c["source_index"]: c for c in rft_evidence["cases"]}
    if set(rft_records) != {1475, 7254}:
        raise ValueError("RFT evidence must cover the same two selected cases")
    archive_path = Path(rft_evidence["source_archive"])
    if archive_path.exists():
        raw = archive_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != rft_evidence["source_sha256"]:
            raise ValueError("RFT source archive changed")
        archived_cases = {c["source_index"]: c for c in json.loads(raw)["cases"]}
        for case in selected_cases:
            saved = archived_cases[case["source_index"]]
            if saved["problem"] != case["problem"]:
                raise ValueError("RFT case problem differs from the matched example")
            validate_rft_response(rft_records[case["source_index"]], saved["responses"]["rft"])
    for case in selected_cases:
        case["rft_observation"] = rft_records[case["source_index"]]
    comparison_ax = fig.add_axes([1 / width, .15 / height, 14.5 / width, 1.3 / height])
    comparison_ax.set_axis_off()
    text(comparison_ax, 0, .98, "LR 3e-6 | last quarter | C: correct, W: wrong | cap >=2,995 tokens", size=19, weight="bold", color=gold)
    table(comparison_ax, 0, .04, 1, .72,
          ["Method", "Acc.", "C: mean / med.", "C: <300 / <500", "W: mean / med.", "W: >=1500/>=2500/cap"],
          length_rows, [.14, .11, .17, .18, .17, .23], size=17)
    case_ax = fig.add_axes([(1 + 15.15) / width, .15 / height, 14.5 / width, 1.95 / height])
    case_ax.set_axis_off()
    text(case_ax, 0, .98, "EXAMPLE: how the answer changes (held-out MATH)", size=19, weight="bold", color=gold)
    for y, line in zip((.79, .60, .41, .22), (
            r"Find $p(1)$ for a monic quadratic $p$ dividing $F=x^4+6x^2+25$ and $H=3x^4+4x^2+28x+5$.",
            r"RFT: set $y=x^2$, then claims roots $-1\pm2i$ give $p=x^2+2x+5$ and answer 8.",
            r"GRPO-128: same factor and answer 8; but $H$ has remainder $56x$ upon division by $p$.",
            r"GRPO-512: $p$ divides $3F-H=14(x^2-2x+5)$, giving $p(1)=4$ (correct)."), strict=True):
        text(case_ax, 0, y, line, size=17)
    for ax in fig.axes:
        if ax.get_title():
            ax.title.set_fontsize(21)
        if ax.get_legend():
            for label in ax.get_legend().get_texts():
                label.set_fontsize(14)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    layout_errors = []
    for artist in reference_artists:
        if not fig.bbox.contains(*artist.get_window_extent(renderer).get_points()[1]):
            layout_errors.append("Detailed reference exceeds page bounds")
    for ax, artist in audited_text:
        bounds = ax.get_window_extent(renderer)
        actual = artist.get_window_extent(renderer)
        if actual.x0 < bounds.x0 - 2 or actual.x1 > bounds.x1 + 2 or actual.y0 < bounds.y0 - 2 or actual.y1 > bounds.y1 + 2:
            layout_errors.append(f"Text exceeds section: {artist.get_text()}")
        for parent, child in content_axes:
            if parent is ax and actual.overlaps(child.get_tightbbox(renderer)):
                layout_errors.append(f"Text overlaps plot/table: {artist.get_text()}")
    for i, (parent, left) in enumerate(content_axes):
        for other_parent, right in content_axes[i + 1:]:
            if parent is other_parent and left.get_tightbbox(renderer).overlaps(right.get_tightbbox(renderer)):
                layout_errors.append(f"Plots/tables overlap in section: {parent.texts[1].get_text()} "
                                     f"({left.get_position().bounds}, {right.get_position().bounds})")
    method_text = [artist for parent, artist in audited_text if parent is method]
    for i, left in enumerate(method_text):
        for right in method_text[i + 1:]:
            if left.get_window_extent(renderer).overlaps(right.get_window_extent(renderer)):
                layout_errors.append(f"Method text overlap: {left.get_text()} / {right.get_text()}")
    for parent, patch, artist in boxed_text:
        if parent is method:
            bounds = patch.get_window_extent(renderer)
            for node_text in method_text:
                anchor = node_text.get_transform().transform(node_text.get_position())
                if bounds.contains(*anchor):
                    actual = node_text.get_window_extent(renderer)
                    if actual.x1 > bounds.x1 - 1 or actual.y0 < bounds.y0 + 1:
                        layout_errors.append(f"Method text exceeds its own block: {node_text.get_text()}")
    if layout_errors:
        raise ValueError("\n".join(layout_errors))
    for extension in ("pdf", "svg", "png"):
        fig.savefig(destination / f"research_poster.{extension}", dpi=110, facecolor="white")
    svg = destination / "research_poster.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)

    with (destination / "inference_cost_table.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(cost_header)
        writer.writerows(cost_rows)
    provenance = {str(path.relative_to(project_root())): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in (source / "evidence.json", source / "plotted_data.csv",
                               source / "selection_budget_t07.csv", source / "benchmark_budgets.json", source / "temperature_plurality.csv",
                               project_root() / "docs/poster/assets/PU-H-Full-RGB.png", case_path, rft_path)}
    (destination / "reasoning_cases.json").write_text(json.dumps(selected_cases, indent=2) + "\n")
    (destination / "evidence.json").write_text(json.dumps({"snapshot_date": evidence["snapshot_date"],
        "size_mm": [1189, 841], "sections": 7, "source_exports": provenance,
        "cost_definition": "Output tokens relative to each benchmark/policy's own greedy output-token cost; not input tokens, runtime or FLOPs",
        "new_experiments": False, "inference_cost_points": costs,
        "reasoning_cases": {"source_indices": [1475, 7254], "selection": "Illustrative matched 128/512 greedy outputs; paraphrases, not prevalence estimates"},
        "rft_case_evidence": {"source_archive_sha256": rft_evidence["source_sha256"], "archive_checked": archive_path.exists()},
        "restored_plots": ["method_reward", "method_completions/mean_length", "extended_loss", "extended_entropy"]}, indent=2) + "\n")
    print(f"Built seven-section A0 poster with compact setup, restored dynamics, and cost table in {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=project_root() / "docs/poster/source_data")
    parser.add_argument("--output", type=Path, default=project_root() / "docs/poster")
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Output must not overwrite the source poster")
    build(args.source, args.output)


if __name__ == "__main__":
    main()
