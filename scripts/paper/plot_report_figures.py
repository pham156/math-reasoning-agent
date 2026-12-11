"""Vector figures that replace the report's result tables.

Values are the report's own table entries (docs/final/supplement and docs/final/generated), written here
so every plotted number matches the saved evaluations that produced those tables."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEST = Path(__file__).resolve().parents[2] / "docs/final/figures"
C = {"base": "#6b6b6b", "grpo": "#0072B2", "dr": "#D55E00", "dapo": "#009E73", "gspo": "#CC79A7", "sft": "#E69F00", "rft": "#56B4E9"}
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False})


def save(fig, name):
    fig.savefig(DEST / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def tokens():
    names = ["No RL", "SFT-1", "SFT-3", "RFT", "GRPO", "Dr.GRPO", "DAPO", "GSPO", "GRPO-512"]
    tok = [1665, 876, 2207, 2733, 663, 646, 657, 728, 626]
    cap = [209, 121, 353, 434, 12, 9, 11, 24, 20]
    col = [C["base"], C["sft"], C["sft"], C["rft"], C["grpo"], C["dr"], C["dapo"], C["gspo"], C["grpo"]]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.5, 1.5, 1.1]})
    for a, v, t in ((ax[0], tok, "Mean MATH-500 output tokens"), (ax[1], cap, "MATH-500 responses at the cap (of 500)")):
        a.bar(range(len(v)), v, color=col)
        a.set_xticks(range(len(v)), names, fontsize=6, rotation=45, ha="right")
        a.set_title(t)
        for i, x in enumerate(v):
            a.text(i, x, str(x), ha="center", va="bottom", fontsize=6)
    ax[0].axhline(1665, color=C["base"], lw=0.6, ls=":")
    upd = ["No RL", "128", "256", "512"]
    for label, v, mk in (("MATH-500", [1665, 665, 673, 626], "o"), ("GSM8K-100", [1747, 386, 435, 332], "s")):
        ax[2].plot(upd, v, marker=mk, color=C["grpo"], ls="-" if mk == "o" else "--", label=label)
    ax[2].set_title("GRPO tokens over training")
    ax[2].set_xlabel("Optimizer updates")
    ax[2].legend()
    fig.tight_layout()
    save(fig, "token_comparison")


def forest():
    rows = [
        ("GRPO 512 vs no RL", "Dev300", 24.0, 17.7, 30.3), ("", "MATH-500", 35.6, 30.6, 40.6), ("", "GSM8K-100", 47.0, 36.0, 58.0), ("", "AIME-60", 3.3, 0.0, 8.3),
        ("GRPO 512 vs 128", "Dev300", -6.0, -10.7, -1.7), ("", "GSM8K-100", 11.0, 4.0, 18.0),
        ("SFT vs no RL", "MATH-500", 11.4, 5.8, 17.0), ("", "GSM8K-100", 32.0, 20.0, 44.0),
    ]
    colors = {"Dev300": "#0072B2", "MATH-500": "#D55E00", "GSM8K-100": "#009E73", "AIME-60": "#CC79A7"}
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for i, (grp, ben, m, lo, hi) in enumerate(rows):
        y = -i - (0.6 * sum(1 for r in rows[: i + 1] if r[0]) )
        ax.plot([lo, hi], [y, y], color=colors[ben], lw=1.6)
        ax.plot(m, y, "o", color=colors[ben], ms=3.5)
        ax.text(max(hi, 0) + 1.2 if hi < 55 else hi + 1, y, f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]", va="center", fontsize=6)
        ax.text(-16, y, ben, ha="right", va="center", fontsize=6.5, color=colors[ben])
        if grp:
            ax.text(-48, y, grp, ha="left", va="center", fontsize=7, weight="bold")
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks([])
    ax.set_xlim(-48, 78)
    ax.set_xticks(range(-10, 61, 10))
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Paired difference in accuracy (percentage points), 95% bootstrap interval over problems")
    fig.tight_layout()
    save(fig, "paired_intervals")


def ablations():
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.3))
    lr = ["2e-7", "5e-7", "1e-6", "2e-6", "3e-6"]
    series = {"GRPO": ([49.3, 61.7, 72.3, 70.0, 75.0], "grpo", "-"), "Dr. GRPO": ([51.0, 63.3, 68.3, 71.3, 68.7], "dr", "--"),
              "DAPO": ([47.3, 64.0, 69.7], "dapo", "-."), "GSPO": ([48.3, 63.7, 70.3], "gspo", ":")}
    for n, (v, k, ls) in series.items():
        ax[0].plot(range(len(v)), v, color=C[k], ls=ls, marker="o", ms=3, label=n)
    ax[0].set_xticks(range(5), lr, fontsize=6.5)
    ax[0].set_ylabel("Dev300 accuracy (%)")
    ax[0].set_xlabel("Learning rate")
    ax[0].set_title("Learning rate (128 updates)")
    ax[0].legend(fontsize=6.5)
    up = [128, 256, 512]
    ax[1].plot(up, [75.0, 73.3, 69.0], "o-", color=C["grpo"], label="Greedy dev300")
    ax[1].plot(up, [65.5, 68.0, 73.25], "s--", color=C["dr"], label="Sampled@1 (dev100)")
    ax[1].plot(up, [91.0, 91.0, 90.0], "^:", color=C["dapo"], label="Pass@8 (dev100)")
    ax[1].set_xticks(up)
    ax[1].set_xlabel("Optimizer updates (LR 3e-6)")
    ax[1].set_title("Longer training")
    ax[1].legend(fontsize=6)
    fig.tight_layout()
    save(fig, "ablations")


def transfer():
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.3))
    lv = [1, 2, 3, 4, 5]
    for n, v, k, ls in (("No RL", [25.6, 41.1, 35.2, 38.3, 29.9], "base", "-"), ("RFT", [72.1, 70.0, 71.4, 66.4, 41.0], "rft", "--"),
                        ("GRPO 128", [86.0, 85.6, 83.8, 66.4, 42.5], "grpo", "-"), ("GRPO 512", [90.7, 84.4, 81.9, 68.8, 47.0], "dr", "-.")):
        ax[0].plot(lv, v, marker="o", ms=3, color=C[k], ls=ls, label=n)
    ax[0].set_xticks(lv)
    ax[0].set_xlabel("MATH level")
    ax[0].set_ylabel("MATH-500 accuracy (%)")
    ax[0].set_title("Accuracy by level")
    ax[0].legend(fontsize=6)
    subj = ["Algebra", "Num. theory", "Prealgebra", "Count. & prob.", "Geometry", "Precalculus", "Int. algebra"]
    gain = [53.2, 51.6, 34.1, 31.6, 29.3, 21.4, 16.5]
    trunc = [54.8, 59.7, 48.8, 44.7, 31.7, 23.2, 21.7]
    for g, t, s in zip(gain, trunc, subj):
        ax[1].scatter(t, g, color=C["grpo"], s=14)
        ax[1].annotate(s, (t, g), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
    ax[1].set_xlabel("Base responses truncated (%)")
    ax[1].set_ylabel("Gain to GRPO 512 (points)")
    ax[1].set_title("Subject gain vs base truncation")
    fig.tight_layout()
    save(fig, "transfer")


def inference():
    fig, ax = plt.subplots(2, 2, figsize=(6.4, 4.2))
    pol = {"No RL": "base", "128": "grpo", "256": "dr", "512": "dapo"}
    temps = [0.4, 0.7, 1.0]
    samp = {"No RL": [45.25, 41.25, 29.38], "128": [75.75, 71.5, 65.5], "256": [78.12, 76.0, 68.0], "512": [76.88, 75.38, 73.25]}
    ent = {"No RL": [1.226, 1.420, 1.698], "128": [0.521, 0.632, 0.797], "256": [0.477, 0.563, 0.740], "512": [0.466, 0.510, 0.562]}
    for n, k in pol.items():
        ax[0, 0].plot(temps, samp[n], marker="o", ms=3, color=C[k], label=n)
    ax[0, 0].set_title("Sampled accuracy vs temperature")
    ax[0, 0].set_ylabel("Sampled@1 (%)")
    ax[0, 0].legend(fontsize=6)
    caps = [512, 1024, 2048, 3000]
    cap = {"No RL": [28, 48, 50, 50], "128": [45, 75, 79, 79], "256": [49, 74, 78, 78], "512": [50, 71, 74, 74]}
    for n, k in pol.items():
        ax[0, 1].plot(range(4), cap[n], marker="o", ms=3, color=C[k])
    ax[0, 1].set_xticks(range(4), caps)
    ax[0, 1].set_title("Greedy accuracy vs completion cap")
    ax[0, 1].set_ylabel("Accuracy (%)")
    ns = [1, 2, 4, 8]
    for lab, v, k, ls in (("Random first", [78.12] * 4, "base", ":"), ("Majority", [78.12, 78.12, 81.06, 82.25], "grpo", "--"), ("Plurality", [78.12, 78.12, 84.78, 89.17], "dr", "-")):
        ax[1, 0].plot(ns, v, marker="o", ms=3, color=C[k], ls=ls, label=lab)
    ax[1, 0].plot(ns, [91.0] * 4, color="k", lw=0.5, ls="-.", label="Oracle@8")
    ax[1, 0].set_xticks(ns)
    ax[1, 0].set_xlabel("Candidates N (256 updates, T=0.4)")
    ax[1, 0].set_ylabel("Accuracy (%)")
    ax[1, 0].set_title("Selection rule vs candidate budget")
    ax[1, 0].legend(fontsize=5.8, loc="upper left", bbox_to_anchor=(0.0, 0.86))
    ratio = {"MATH-500 No RL": ([1, 1.7, 3.4, 6.8], [34.8, 32.8, 42.8, 58.0], "base", "-"), "MATH-500 GRPO 512": ([1, 1.9, 3.9, 7.9], [70.4, 66.6, 72.0, 75.4], "grpo", "-"),
             "GSM8K No RL": ([1, 1.4, 2.9, 5.8], [38.0, 37.0, 48.0, 61.0], "base", "--"), "GSM8K GRPO 512": ([1, 2.1, 4.2, 8.4], [85.0, 82.0, 84.0, 88.0], "grpo", "--")}
    for lab, (x, y, k, ls) in ratio.items():
        ax[1, 1].plot(x, y, marker="o", ms=3, color=C[k], ls=ls, label=lab)
    ax[1, 1].set_xlabel("Output tokens vs greedy (x)")
    ax[1, 1].set_ylabel("Plurality accuracy (%)")
    ax[1, 1].set_title("Voting cost (T=0.7, 1/2/4/8 cands.)")
    ax[1, 1].legend(fontsize=5.5, loc="lower right"); ax[1, 1].set_ylim(25, 95)
    fig.tight_layout()
    save(fig, "inference_studies")


def reliability():
    import csv, json
    root = Path(__file__).resolve().parents[2] / "docs/poster/source_data"
    rows = list(csv.DictReader(open(root / "plotted_data.csv")))
    names = {"base": ("No RL", "base"), "step128": ("128", "grpo"), "step256": ("256", "dr"), "step512": ("512", "dapo")}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [1, 1.15, 0.95]})
    for key, (lab, col) in names.items():
        pk = [(float(r["x"]), float(r["y"])) for r in rows if r["panel"] == "sampled_pass_at_k" and r["series"] == key]
        ax[0].plot(*zip(*sorted(pk)), marker="o", ms=2.5, color=C[col], label=lab)
        ld = [(float(r["x"]), float(r["y"])) for r in rows if r["panel"] == "sampled_length_distribution_smoothed" and r["series"] == key]
        ax[1].plot(*zip(*sorted(ld)), color=C[col], label=lab)
    ax[0].set_xlabel("Candidate budget k")
    ax[0].set_ylabel("At least one correct (%)")
    ax[0].set_title("Oracle pass@k (dev100, T=1)")
    ax[0].legend(fontsize=6)
    ax[1].set_xlabel("Generated tokens (finished answers)")
    ax[1].set_ylabel("Responses (%)")
    ax[1].set_title("Response-length distribution")
    mat = json.load(open(root / "evidence.json"))["transition_matrix"]
    im = ax[2].imshow(mat, origin="lower", cmap="Blues")
    ax[2].set_xlabel("Correct of 8 at update 512")
    ax[2].set_ylabel("Correct of 8 at update 128")
    ax[2].set_title("Per-question migration")
    for i, row in enumerate(mat):
        for j, v in enumerate(row):
            if v:
                ax[2].text(j, i, v, ha="center", va="center", fontsize=5, color="white" if v > 12 else "black")
    fig.tight_layout()
    save(fig, "reliability")


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    for f in (tokens, forest, ablations, transfer, inference, reliability):
        f()
    print("wrote", sorted(p.name for p in DEST.glob("*.pdf")))
