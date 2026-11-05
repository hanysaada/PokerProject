"""Figures for Experiments 1 and 2."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pokerai.stats import bootstrap_mean_ci  # noqa: E402

COLORS = {"adaptive": "#1f3864", "generic": "#6b7280", "minimax": "#9ca3af", "reference": "#374151"}


def learning_curve(path, opponent, hands, chips_by_point, flat, cfg, title_note=""):
    """chips_by_point: list over test points of [runs, deals]; flat: {kind: [deals]}."""
    bs = cfg["bootstrap"]
    stats = [bootstrap_mean_ci(np.array(c), bs["resamples"], bs["confidence"], seed=i)
             for i, c in enumerate(chips_by_point)]
    mean = [s[0] for s in stats]
    lo = [s[1] for s in stats]
    hi = [s[2] for s in stats]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(hands, lo, hi, color=COLORS["adaptive"], alpha=0.15, lw=0)
    ax.plot(hands, mean, "o-", color=COLORS["adaptive"], lw=2, label="adaptive (frozen copy)")
    styles = {"reference": "--", "generic": ":", "minimax": "-."}
    names = {"reference": "perfect-opponent-model reference (P_true)", "generic": "generic Expectimax (P_default)",
             "minimax": "worst-case / minimax"}
    for kind in ("reference", "generic", "minimax"):
        if kind in flat:
            ax.axhline(np.mean(flat[kind]), ls=styles[kind], color=COLORS[kind], lw=1.3, label=names[kind])
    ax.set_xlabel("Number of opponent hands observed")
    ax.set_ylabel("Average chips won per hand\n(on the evaluation deals)")
    ax.set_title(f"Learning curve vs {opponent}{title_note}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def exp1_bars(path, table, opponents):
    """table[opponent][kind] = (mean, low, high)."""
    kinds = ["minimax", "generic", "adaptive", "reference"]
    x = np.arange(len(opponents))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for j, kind in enumerate(kinds):
        vals = [table[o][kind] for o in opponents]
        m = np.array([v[0] for v in vals])
        err = np.array([[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]])
        ax.bar(x + (j - 1.5) * 0.2, m, 0.2, yerr=err, capsize=3, color=COLORS[kind], label=kind)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, opponents)
    ax.set_ylabel("Average chips won per hand (95% CI)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
