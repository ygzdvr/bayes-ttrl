"""Generate the 3 curated publication figures for Bayes-TTRL.

Figures:
  1. media/fig_main_acc_easy_hard.pdf - Main Fig 1: Side-by-side Easy & Moderate vs. Hard & Ambiguous (Acc + Pass@32)
  2. media/fig_main_brier_loss.pdf    - Main Fig 2: Side-by-side Easy & Moderate vs. Hard & Ambiguous (Open-Universe Brier Loss)
  3. media/fig_app_mechanisms.pdf     - Appendix Page 5 Fig: Wrong-answer positive rewards (+ Prop. 1 ablation) & GPQA BALD stop

Strict visual rules:
- Times New Roman style (Nimbus Roman + STIX math), pdf.fonttype=42.
- Strictly sns.color_palette("mako", as_cmap=True) and sns.color_palette("rocket", as_cmap=True).
- NO floating text or numeric annotations inside plot areas.
- Pure white canvas, top/right spines removed, outward ticks, subtle horizontal gridlines, crisp dark borders.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns

ROOT = Path("results")
OUT_DIR = Path("figures")

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 1.15,
    "axes.labelcolor": "#171717",
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "xtick.color": "#171717",
    "ytick.color": "#171717",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 3.6,
    "ytick.major.size": 3.6,
    "axes.labelsize": 10.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 9.0,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

MAKO = sns.color_palette("mako", as_cmap=True)
ROCKET = sns.color_palette("rocket", as_cmap=True)

C_BASE  = ROCKET(0.83)   # Warm sand-peach (Base Untrained)
C_TTRL  = ROCKET(0.46)   # Bold crimson (TTRL)
C_BAYES = MAKO(0.38)     # Deep ocean-indigo (Bayes-TTRL)
C_ABL   = ROCKET(0.66)   # Warm coral (Prop. 1 std-div ablation)
C_STAR  = MAKO(0.62)     # Bright teal star (BALD stop)

EDGE = "#1A1A1A"
GRID = "#E8E8E8"


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.75, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)


def load_summary(rel):
    return json.loads((ROOT / rel / "summary.json").read_text())


def epoch_entry(d, target_ep=None):
    hist = [e for e in d.get("epochs_history", []) if "maj@G" in e]
    if target_ep is None:
        return hist[-1]
    for e in hist:
        if e.get("epoch") == target_ep:
            return e
    raise ValueError(f"Epoch {target_ep} not found in {d.get('run_name')}")


def mean_wr(rel, max_ep=None):
    p = ROOT / rel / "train_steps.jsonl"
    lines = [json.loads(l) for l in p.read_text().strip().splitlines() if l.strip()]
    vals = [x.get("wrong_pos_adv_share", x.get("spurious_pos_adv_frac"))
            for x in lines
            if ("wrong_pos_adv_share" in x or "spurious_pos_adv_frac" in x)
            and (max_ep is None or x.get("epoch", 0) <= max_ep)]
    return 100.0 * float(np.mean(vals))


def load_all_rows():
    """Return matched-epoch Acc, Pass@32, and Brier loss for all 12 complete settings."""
    # Easy & Moderate (6 settings)
    amc15_b = [load_summary(f"exp2/q15b/amc23/bayes_ttrl/s{s}") for s in (42, 43, 44)]
    amc15_v = [load_summary(f"exp2/q15b/amc23/vanilla_ttrl/s{s}") for s in (42, 43, 44)]
    amc3_b, amc3_v = load_summary("exp2/q3b/amc23/bayes_ttrl/s42"), load_summary("exp2/q3b/amc23/vanilla_ttrl/s42")
    amc8_b, amc8_v = load_summary("exp2/q3_8b/amc23/bayes_ttrl/s42"), load_summary("exp2/q3_8b/amc23/vanilla_ttrl/s42")
    amc14_b, amc14_v = load_summary("exp2/q3_14b/amc23/bayes_ttrl/s42"), load_summary("exp2/q3_14b/amc23/vanilla_ttrl/s42")
    m5_b, m5_v = load_summary("exp2/q15b/math500/bayes_ttrl/s42"), load_summary("exp2/q15b/math500/vanilla_ttrl/s42")
    mn_b, mn_v = load_summary("exp2/q7b/minerva/bayes_ttrl/s42"), load_summary("exp2/q7b/minerva/vanilla_ttrl/s42")

    # Hard & Ambiguous (6 settings)
    ai15_b, ai15_v = load_summary("exp2/q15b/aime25/bayes_ttrl/s42"), load_summary("exp2/q15b/aime25/vanilla_ttrl/s42")
    ai3_b, ai3_v = load_summary("exp2/q3b/aime25/bayes_ttrl/s42"), load_summary("exp2/q3b/aime25/vanilla_ttrl/s42")
    ai8_b, ai8_v = load_summary("exp2/q3_8b/aime25/bayes_ttrl/s42"), load_summary("exp2/q3_8b/aime25/vanilla_ttrl/s42")
    ai14_b, ai14_v = load_summary("exp2/q3_14b/aime25/bayes_ttrl/s42"), load_summary("exp2/q3_14b/aime25/vanilla_ttrl/s42")
    gp_b, gp_v = load_summary("exp2/q3b/gpqa_diamond/bayes_ttrl/s42"), load_summary("exp2/q3b/gpqa_diamond/vanilla_ttrl/s42")
    gp_stop = gp_b["preq_stopped_metrics"]
    mp_b1, mp_v1 = load_summary("exp2/q3b/mmlu_pro_math/bayes_ttrl/s42"), load_summary("exp2/q3b/mmlu_pro_math/vanilla_ttrl/s42")
    mp_b2, mp_v2 = load_summary("exp2/q3b/mmlu_pro_math_e6/bayes_ttrl/s42"), load_summary("exp2/q3b/mmlu_pro_math_e6/vanilla_ttrl/s42")

    easy = [
        dict(
            label="AMC23\n(1.5B)",
            acc=(100*np.mean([epoch_entry(r, 0)["maj@G"] for r in amc15_v]),
                 100*np.mean([epoch_entry(r, 16)["maj@G"] for r in amc15_v]),
                 100*np.mean([epoch_entry(r, 16)["bayes_mbr@G"] for r in amc15_b])),
            p32=(100*np.mean([epoch_entry(r, 0)["pass@G"] for r in amc15_v]),
                 100*np.mean([epoch_entry(r, 16)["pass@G"] for r in amc15_v]),
                 100*np.mean([epoch_entry(r, 16)["pass@G"] for r in amc15_b])),
            brier=(np.mean([epoch_entry(r, 0)["brier"] for r in amc15_v]),
                   np.mean([epoch_entry(r, 16)["brier"] for r in amc15_v]),
                   np.mean([epoch_entry(r, 16)["brier"] for r in amc15_b])),
        ),
        dict(
            label="AMC23\n(3B)",
            acc=(100*epoch_entry(amc3_v, 0)["maj@G"],
                 100*epoch_entry(amc3_v, 12)["maj@G"],
                 100*epoch_entry(amc3_b, 12)["bayes_mbr@G"]),
            p32=(100*epoch_entry(amc3_v, 0)["pass@G"],
                 100*epoch_entry(amc3_v, 12)["pass@G"],
                 100*epoch_entry(amc3_b, 12)["pass@G"]),
            brier=(epoch_entry(amc3_v, 0)["brier"],
                   epoch_entry(amc3_v, 12)["brier"],
                   epoch_entry(amc3_b, 12)["brier"]),
        ),
        dict(
            label="AMC23\n(8B)",
            acc=(100*epoch_entry(amc8_v, 0)["maj@G"],
                 100*epoch_entry(amc8_v, 12)["maj@G"],
                 100*epoch_entry(amc8_b, 12)["bayes_mbr@G"]),
            p32=(100*epoch_entry(amc8_v, 0)["pass@G"],
                 100*epoch_entry(amc8_v, 12)["pass@G"],
                 100*epoch_entry(amc8_b, 12)["pass@G"]),
            brier=(epoch_entry(amc8_v, 0)["brier"],
                   epoch_entry(amc8_v, 12)["brier"],
                   epoch_entry(amc8_b, 12)["brier"]),
        ),
        dict(
            label="AMC23\n(14B)",
            acc=(50*(epoch_entry(amc14_v, 0)["maj@G"] + epoch_entry(amc14_b, 0)["maj@G"]),
                 100*epoch_entry(amc14_v, 8)["maj@G"],
                 100*epoch_entry(amc14_b, 8)["bayes_mbr@G"]),
            p32=(50*(epoch_entry(amc14_v, 0)["pass@G"] + epoch_entry(amc14_b, 0)["pass@G"]),
                 100*epoch_entry(amc14_v, 8)["pass@G"],
                 100*epoch_entry(amc14_b, 8)["pass@G"]),
            brier=(epoch_entry(amc14_v, 0)["brier"],
                   epoch_entry(amc14_v, 8)["brier"],
                   epoch_entry(amc14_b, 8)["brier"]),
        ),
        dict(
            label="MATH-500\n(1.5B)",
            acc=(50*(epoch_entry(m5_v, 0)["maj@G"] + epoch_entry(m5_b, 0)["maj@G"]),
                 100*epoch_entry(m5_v, 4)["maj@G"],
                 100*epoch_entry(m5_b, 4)["bayes_mbr@G"]),
            p32=(50*(epoch_entry(m5_v, 0)["pass@G"] + epoch_entry(m5_b, 0)["pass@G"]),
                 100*epoch_entry(m5_v, 4)["pass@G"],
                 100*epoch_entry(m5_b, 4)["pass@G"]),
            brier=(epoch_entry(m5_v, 0)["brier"],
                   epoch_entry(m5_v, 4)["brier"],
                   epoch_entry(m5_b, 4)["brier"]),
        ),
        dict(
            label="Minerva\n(7B)",
            acc=(50*(epoch_entry(mn_v, 0)["maj@G"] + epoch_entry(mn_b, 0)["maj@G"]),
                 100*epoch_entry(mn_v, 12)["maj@G"],
                 100*epoch_entry(mn_b, 12)["bayes_mbr@G"]),
            p32=(50*(epoch_entry(mn_v, 0)["pass@G"] + epoch_entry(mn_b, 0)["pass@G"]),
                 100*epoch_entry(mn_v, 12)["pass@G"],
                 100*epoch_entry(mn_b, 12)["pass@G"]),
            brier=(epoch_entry(mn_v, 0)["brier"],
                   epoch_entry(mn_v, 12)["brier"],
                   epoch_entry(mn_b, 12)["brier"]),
        ),
    ]

    hard = [
        dict(
            label="AIME25\n(1.5B)",
            acc=(50*(epoch_entry(ai15_v, 0)["maj@G"] + epoch_entry(ai15_b, 0)["maj@G"]),
                 100*epoch_entry(ai15_v, 30)["maj@G"],
                 100*epoch_entry(ai15_b, 30)["bayes_mbr@G"]),
            p32=(50*(epoch_entry(ai15_v, 0)["pass@G"] + epoch_entry(ai15_b, 0)["pass@G"]),
                 100*epoch_entry(ai15_v, 30)["pass@G"],
                 100*epoch_entry(ai15_b, 30)["pass@G"]),
            brier=(epoch_entry(ai15_v, 0)["brier"],
                   epoch_entry(ai15_v, 30)["brier"],
                   epoch_entry(ai15_b, 30)["brier"]),
        ),
        dict(
            label="AIME25\n(3B)",
            acc=(100*epoch_entry(ai3_v, 0)["maj@G"],
                 100*epoch_entry(ai3_v, 16)["maj@G"],
                 100*epoch_entry(ai3_b, 16)["bayes_mbr@G"]),
            p32=(100*epoch_entry(ai3_v, 0)["pass@G"],
                 100*epoch_entry(ai3_v, 16)["pass@G"],
                 100*epoch_entry(ai3_b, 16)["pass@G"]),
            brier=(epoch_entry(ai3_v, 0)["brier"],
                   epoch_entry(ai3_v, 16)["brier"],
                   epoch_entry(ai3_b, 16)["brier"]),
        ),
        dict(
            label="AIME25\n(8B)",
            acc=(50*(epoch_entry(ai8_v, 0)["maj@G"] + epoch_entry(ai8_b, 0)["maj@G"]),
                 100*epoch_entry(ai8_v, 16)["maj@G"],
                 100*epoch_entry(ai8_b, 16)["bayes_mbr@G"]),
            p32=(50*(epoch_entry(ai8_v, 0)["pass@G"] + epoch_entry(ai8_b, 0)["pass@G"]),
                 100*epoch_entry(ai8_v, 16)["pass@G"],
                 100*epoch_entry(ai8_b, 16)["pass@G"]),
            brier=(epoch_entry(ai8_v, 0)["brier"],
                   epoch_entry(ai8_v, 16)["brier"],
                   epoch_entry(ai8_b, 16)["brier"]),
        ),
        dict(
            label="AIME25\n(14B)",
            acc=(100*epoch_entry(ai14_v, 0)["maj@G"],
                 100*epoch_entry(ai14_v, 12)["maj@G"],
                 100*epoch_entry(ai14_b, 12)["bayes_mbr@G"]),
            p32=(100*epoch_entry(ai14_v, 0)["pass@G"],
                 100*epoch_entry(ai14_v, 12)["pass@G"],
                 100*epoch_entry(ai14_b, 12)["pass@G"]),
            brier=(epoch_entry(ai14_v, 0)["brier"],
                   epoch_entry(ai14_v, 12)["brier"],
                   epoch_entry(ai14_b, 12)["brier"]),
        ),
        dict(
            label="GPQA\n(3B)",
            acc=(50*(epoch_entry(gp_v, 0)["maj@G"] + epoch_entry(gp_b, 0)["maj@G"]),
                 100*epoch_entry(gp_v, 10)["maj@G"],
                 100*gp_stop["bayes_mbr@G"]),
            p32=(50*(epoch_entry(gp_v, 0)["pass@G"] + epoch_entry(gp_b, 0)["pass@G"]),
                 100*epoch_entry(gp_v, 10)["pass@G"],
                 100*gp_stop["pass@G"]),
            brier=(epoch_entry(gp_v, 0)["brier"],
                   epoch_entry(gp_v, 10)["brier"],
                   gp_stop["brier"]),
        ),
        dict(
            label="MMLU-P\n(3B)",
            acc=(100*np.mean([epoch_entry(r, 0)["maj@G"] for r in (mp_b1, mp_v1, mp_b2, mp_v2)]),
                 100*np.mean([epoch_entry(r, 2)["maj@G"] for r in (mp_v1, mp_v2)]),
                 100*np.mean([epoch_entry(r, 2)["bayes_mbr@G"] for r in (mp_b1, mp_b2)])),
            p32=(100*np.mean([epoch_entry(r, 0)["pass@G"] for r in (mp_b1, mp_v1, mp_b2, mp_v2)]),
                 100*np.mean([epoch_entry(r, 2)["pass@G"] for r in (mp_v1, mp_v2)]),
                 100*np.mean([epoch_entry(r, 2)["pass@G"] for r in (mp_b1, mp_b2)])),
            brier=(np.mean([epoch_entry(r, 0)["brier"] for r in (mp_v1, mp_v2)]),
                   np.mean([epoch_entry(r, 2)["brier"] for r in (mp_v1, mp_v2)]),
                   np.mean([epoch_entry(r, 2)["brier"] for r in (mp_b1, mp_b2)])),
        ),
    ]
    return easy, hard


def plot_main_acc_side_by_side(easy, hard):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 2.20), sharey=True, gridspec_kw={"wspace": 0.06})
    colors = [C_BASE, C_TTRL, C_BAYES]
    bar_w = 0.25
    offsets = np.array([-bar_w - 0.015, 0.0, bar_w + 0.015])

    for ax_idx, (ax, rows, title) in enumerate([
        (ax1, easy, "Easy and Moderate Benchmarks"),
        (ax2, hard, "Hard and Ambiguous Benchmarks"),
    ]):
        style_ax(ax)
        xs = np.arange(len(rows), dtype=float)
        for bi, row in enumerate(rows):
            for mi in range(3):
                x = xs[bi] + offsets[mi]
                c = colors[mi]
                ax.bar(x, row["p32"][mi], width=bar_w,
                       facecolor=(c[0], c[1], c[2], 0.25),
                       edgecolor=(0.15, 0.15, 0.15, 0.65),
                       linewidth=0.78, zorder=2)
                ax.bar(x, row["acc"][mi], width=bar_w,
                       facecolor=(c[0], c[1], c[2], 0.96),
                       edgecolor=EDGE, linewidth=0.88, zorder=3)
        ax.set_xticks(xs)
        ax.set_xticklabels([r["label"] for r in rows], fontsize=7.9)
        ax.set_xlim(-0.52, len(rows) - 0.48)
        ax.set_ylim(0, 102)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_title(title, pad=6)
        if ax_idx == 0:
            ax.set_ylabel("Score (%)")
        else:
            ax.tick_params(axis="y", left=False)
            ax.spines["left"].set_visible(False)

    legend_handles = [
        Patch(facecolor=C_BASE,  edgecolor=EDGE, linewidth=0.9, label="Base (Untrained)"),
        Patch(facecolor=C_TTRL,  edgecolor=EDGE, linewidth=0.9, label="TTRL"),
        Patch(facecolor=C_BAYES, edgecolor=EDGE, linewidth=0.9, label="Bayes-TTRL (Ours)"),
        Patch(facecolor=(0.33, 0.33, 0.33, 0.95), edgecolor=EDGE, linewidth=0.9, label="Solid: Accuracy"),
        Patch(facecolor=(0.33, 0.33, 0.33, 0.24), edgecolor=(0.15, 0.15, 0.15, 0.65), linewidth=0.82, label="Faded: Pass@32"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.07),
               ncol=5, columnspacing=1.1, handlelength=1.15, handletextpad=0.4, frameon=False)
    fig.subplots_adjust(top=0.82, bottom=0.18, left=0.065, right=0.995)
    p = OUT_DIR / "fig_main_acc_easy_hard.pdf"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved:", p)


def plot_main_brier_side_by_side(easy, hard):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 2.12), sharey=True, gridspec_kw={"wspace": 0.06})
    colors = [C_BASE, C_TTRL, C_BAYES]
    bar_w = 0.25
    offsets = np.array([-bar_w - 0.015, 0.0, bar_w + 0.015])

    for ax_idx, (ax, rows, title) in enumerate([
        (ax1, easy, "Easy and Moderate Benchmarks"),
        (ax2, hard, "Hard and Ambiguous Benchmarks"),
    ]):
        style_ax(ax)
        xs = np.arange(len(rows), dtype=float)
        for bi, row in enumerate(rows):
            for mi in range(3):
                x = xs[bi] + offsets[mi]
                c = colors[mi]
                ax.bar(x, row["brier"][mi], width=bar_w,
                       facecolor=(c[0], c[1], c[2], 0.96),
                       edgecolor=EDGE, linewidth=0.88, zorder=3)
        ax.set_xticks(xs)
        ax.set_xticklabels([r["label"] for r in rows], fontsize=7.9)
        ax.set_xlim(-0.52, len(rows) - 0.48)
        ax.set_ylim(0, 1.58)
        ax.set_yticks([0.0, 0.5, 1.0, 1.5])
        ax.set_title(title, pad=6)
        if ax_idx == 0:
            ax.set_ylabel("Brier loss (lower better)")
        else:
            ax.tick_params(axis="y", left=False)
            ax.spines["left"].set_visible(False)

    legend_handles = [
        Patch(facecolor=C_BASE,  edgecolor=EDGE, linewidth=0.9, label="Base (Untrained)"),
        Patch(facecolor=C_TTRL,  edgecolor=EDGE, linewidth=0.9, label="TTRL"),
        Patch(facecolor=C_BAYES, edgecolor=EDGE, linewidth=0.9, label="Bayes-TTRL (Ours)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.07),
               ncol=3, columnspacing=1.5, handlelength=1.2, handletextpad=0.45, frameon=False)
    fig.subplots_adjust(top=0.82, bottom=0.18, left=0.065, right=0.995)
    p = OUT_DIR / "fig_main_brier_loss.pdf"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved:", p)


def plot_app_mechanisms():
    from matplotlib.lines import Line2D

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.4, 2.55),
        gridspec_kw={"width_ratios": [1.62, 1.0], "wspace": 0.24}
    )
    style_ax(ax1)
    bench_labels = [
        "MATH\n(1.5B)", "AMC\n(1.5B)", "AMC\n(8B)", "AMC\n(14B)",
        "Min.\n(7B)", "AIME\n(8B)", "AIME\n(14B)", "MMLU\n(3B)", "GPQA\n(3B)"
    ]
    ttrl_wr = [
        mean_wr("exp2/q15b/math500/vanilla_ttrl/s42", max_ep=4),
        np.mean([mean_wr(f"exp2/q15b/amc23/vanilla_ttrl/s{s}") for s in (42, 43, 44)]),
        mean_wr("exp2/q3_8b/amc23/vanilla_ttrl/s42"),
        mean_wr("exp2/q3_14b/amc23/vanilla_ttrl/s42"),
        mean_wr("exp2/q7b/minerva/vanilla_ttrl/s42"),
        mean_wr("exp2/q3_8b/aime25/vanilla_ttrl/s42"),
        mean_wr("exp2/q3_14b/aime25/vanilla_ttrl/s42"),
        np.mean([mean_wr("exp2/q3b/mmlu_pro_math/vanilla_ttrl/s42"), mean_wr("exp2/q3b/mmlu_pro_math_e6/vanilla_ttrl/s42")]),
        mean_wr("exp2/q3b/gpqa_diamond/vanilla_ttrl/s42"),
    ]
    gpqa_b_steps = [
        json.loads(l)
        for l in (ROOT / "exp2/q3b/gpqa_diamond/bayes_ttrl/s42/train_steps.jsonl").read_text().strip().splitlines()[:21]
        if l.strip()
    ]
    gpqa_b_wr = 100.0 * float(np.mean([
        x.get("wrong_pos_adv_share", x.get("spurious_pos_adv_frac"))
        for x in gpqa_b_steps
        if ("wrong_pos_adv_share" in x or "spurious_pos_adv_frac" in x)
    ]))
    bayes_wr = [
        mean_wr("exp2/q15b/math500/bayes_ttrl/s42"),
        np.mean([mean_wr(f"exp2/q15b/amc23/bayes_ttrl/s{s}") for s in (42, 43, 44)]),
        mean_wr("exp2/q3_8b/amc23/bayes_ttrl/s42"),
        mean_wr("exp2/q3_14b/amc23/bayes_ttrl/s42"),
        mean_wr("exp2/q7b/minerva/bayes_ttrl/s42"),
        mean_wr("exp2/q3_8b/aime25/bayes_ttrl/s42"),
        mean_wr("exp2/q3_14b/aime25/bayes_ttrl/s42"),
        np.mean([mean_wr("exp2/q3b/mmlu_pro_math/bayes_ttrl/s42"), mean_wr("exp2/q3b/mmlu_pro_math_e6/bayes_ttrl/s42")]),
        gpqa_b_wr,
    ]
    a1_stddiv_wr = mean_wr("exp4/amc23/A1_stddiv/s42")

    xs = np.arange(len(bench_labels), dtype=float)
    w = 0.35
    ax1.bar(xs - w/2, ttrl_wr, width=w, color=C_TTRL, edgecolor=EDGE, linewidth=0.88, zorder=3)
    ax1.bar(xs + w/2, bayes_wr, width=w, color=C_BAYES, edgecolor=EDGE, linewidth=0.88, zorder=3)
    ax1.scatter([1 + w/2], [a1_stddiv_wr], marker="D", s=44,
                facecolor=C_ABL, edgecolor=EDGE, linewidth=0.88, zorder=5)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(bench_labels, fontsize=7.5)
    ax1.set_ylim(0, 102)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Wrong-answer reward share (%)")
    ax1.set_title("Wrong-Answer Positive Rewards", pad=8)

    style_ax(ax2)
    gpqa_v = load_summary("exp2/q3b/gpqa_diamond/vanilla_ttrl/s42")
    gpqa_b = load_summary("exp2/q3b/gpqa_diamond/bayes_ttrl/s42")
    ev_x = [e["epoch"] for e in gpqa_v["epochs_history"] if "pass@G" in e]
    ev_y = [100.0 * e["pass@G"] for e in gpqa_v["epochs_history"] if "pass@G" in e]
    eb_x = [e["epoch"] for e in gpqa_b["epochs_history"] if "pass@G" in e]
    eb_y = [100.0 * e["pass@G"] for e in gpqa_b["epochs_history"] if "pass@G" in e]
    stop_y = 100.0 * gpqa_b["preq_stopped_metrics"]["pass@G"]

    ax2.axvline(3.0, color="#4A5568", linestyle="--", linewidth=1.1, zorder=2)
    ax2.plot(ev_x, ev_y, color=C_TTRL, marker="o", markersize=4.5, linewidth=1.9,
             markeredgecolor=EDGE, markeredgewidth=0.7, zorder=4)
    active_x = [x for x in eb_x if x <= 2] + [3.0]
    active_y = [y for x, y in zip(eb_x, eb_y) if x <= 2] + [stop_y]
    ax2.plot(active_x, active_y, color=C_BAYES, marker="s", markersize=4.3, linewidth=2.1,
             markeredgecolor=EDGE, markeredgewidth=0.7, zorder=5)
    post_x = [3.0] + [x for x in eb_x if x >= 4]
    post_y = [stop_y] + [y for x, y in zip(eb_x, eb_y) if x >= 4]
    ax2.plot(post_x, post_y, color=C_BAYES, marker="s", markersize=3.8, linewidth=1.35,
             linestyle="--", alpha=0.48, markerfacecolor="white",
             markeredgecolor=C_BAYES, markeredgewidth=0.9, zorder=3)
    ax2.scatter([3.0], [stop_y], marker="D", s=60, facecolor=C_STAR, edgecolor=EDGE,
                linewidth=0.95, zorder=6)

    ax2.set_xlabel("Training epoch")
    ax2.set_ylabel("Pass@32 (%)")
    ax2.set_xlim(-0.35, 10.35)
    ax2.set_xticks([0, 2, 4, 6, 8, 10])
    ax2.set_ylim(0, 102)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_title("GPQA-Diamond Early Stopping (3B)", pad=8)

    legend_handles = [
        Patch(facecolor=C_TTRL, edgecolor=EDGE, linewidth=0.85, label="TTRL"),
        Patch(facecolor=C_BAYES, edgecolor=EDGE, linewidth=0.85, label="Bayes-TTRL (Ours)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=C_ABL,
               markeredgecolor=EDGE, markeredgewidth=0.85, markersize=6.0, label="Bayes + std-div"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=C_STAR,
               markeredgecolor=EDGE, markeredgewidth=0.85, markersize=6.2, label="BALD Stop (Ep. 3)"),
        Line2D([0], [0], color=C_BAYES, linestyle="--", alpha=0.55, linewidth=1.4,
               marker="s", markersize=4.0, markerfacecolor="white", markeredgecolor=C_BAYES,
               label="Unstopped Bayes"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.51, 1.03),
        ncol=5, frameon=False, fontsize=8.4, columnspacing=1.1, handlelength=1.4, handletextpad=0.45
    )
    fig.subplots_adjust(top=0.80, bottom=0.19, left=0.07, right=0.99)

    p = OUT_DIR / "fig_app_mechanisms.pdf"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved:", p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate publication figures for Bayes-TTRL.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    ROOT = args.results_dir
    OUT_DIR = args.out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    easy, hard = load_all_rows()
    for grp, rows in [("EASY", easy), ("HARD", hard)]:
        print(f"=== {grp} ===")
        for r in rows:
            print(r["label"].replace("\n", " "), "Acc:", [round(x, 1) for x in r["acc"]],
                  "P@32:", [round(x, 1) for x in r["p32"]], "Brier:", [round(x, 3) for x in r["brier"]])
    plot_main_acc_side_by_side(easy, hard)
    plot_main_brier_side_by_side(easy, hard)
    plot_app_mechanisms()
