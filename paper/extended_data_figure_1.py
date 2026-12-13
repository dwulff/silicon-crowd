"""Extended Data Figure 1. Sampling temperature.

Validity on PsychNorms of one prompt and of twenty prompts when answers are
sampled from the models at three temperatures, ten samples each. These are
collected samples, not draws from the stored distributions.
"""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from silicon_crowd.plotting import MID, MODEL_STYLES, grid, model_legend, save
from silicon_crowd.results import table


def main():
    t = table("temperature")
    t = t.groupby(["model", "T"], as_index=False)[["r_1prompt", "r_20prompt"]].mean()
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for m, ml, c in MODEL_STYLES:
        g = t[t.model == m].sort_values("T")
        ax.plot(g["T"], g.r_20prompt, "o-", color=c, lw=1.7, ms=4)
        ax.plot(g["T"], g.r_1prompt, "o--", color=c, lw=1.2, ms=4, mfc="white")
    ax.set_xticks([0.7, 1.0, 1.5])
    ax.set_xlim(0.6, 1.6)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.set_xlabel("sampling temperature")
    ax.set_ylabel("validity  (r)")
    grid(ax)
    h = [
        Line2D(
            [],
            [],
            color=MID,
            lw=1.7,
            marker="o",
            ms=4,
            label="20 prompts, 10 draws each",
        ),
        Line2D(
            [],
            [],
            color=MID,
            lw=1.2,
            ls="--",
            marker="o",
            ms=4,
            mfc="white",
            label="1 prompt, 10 draws",
        ),
    ]
    l1 = ax.legend(handles=h, frameon=False, loc="lower left", borderaxespad=0.3)
    ax.add_artist(l1)
    model_legend(
        ax,
        loc="upper center",
        ncol=2,
        handlelength=1.4,
        borderaxespad=0.2,
        columnspacing=1.2,
    )
    fig.tight_layout()
    save(fig, "extended_data_figure_1")


if __name__ == "__main__":
    main()
