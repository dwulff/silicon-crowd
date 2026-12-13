"""Figure 1b. Validity of one sampled response, of 120 sampled persona prompts,
and of the expectation read-outs of the same 120 prompts.

Panel a of Figure 1 is a hand-drawn diagram of one prompt and is not produced here.
"""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from silicon_crowd.plotting import INK, MID, MODEL_STYLES, SETS, by_set, grid, save, with_benchmark
from silicon_crowd.results import table


def fig1b(ax, noise, div=None):
    single = by_set(noise[(noise.readout == "draws") & (noise.n == 1)], [])
    full = by_set(noise[noise.readout == "all_prompts_one_draw"], [])
    best = by_set(div[div.K == 120], []) if div is not None else None
    y = 0
    ticks, labs = [], []
    for skey, slab in SETS:
        ax.text(
            -0.02,
            y + 0.55,
            slab,
            fontsize=7.5,
            fontweight="bold",
            color=INK,
            ha="left",
            va="bottom",
            transform=ax.get_yaxis_transform(),
        )
        for m, ml, c in MODEL_STYLES:
            a = float(single[(single.benchmark == skey) & (single.model == m)].r.iloc[0])
            b = float(full[(full.benchmark == skey) & (full.model == m)].r.iloc[0])
            e = (
                float(best[(best.benchmark == skey) & (best.model == m)].r.iloc[0])
                if best is not None
                else b
            )
            ax.plot([a, b], [y, y], color=c, lw=1.4, zorder=2)
            if best is not None:
                ax.plot([b, e], [y, y], color=c, lw=1.2, ls=(0, (1, 1.6)), zorder=2)
            ax.plot([a], [y], "o", color="white", mec=c, mew=1.4, ms=5.2, zorder=3)
            ax.plot([b], [y], "o", color=c, ms=5.2, zorder=3)
            if best is not None:
                ax.plot([e], [y], "D", color=c, mec="white", mew=0.6, ms=5.6, zorder=4)
            ticks.append(y)
            labs.append(ml)
            y -= 1
        y -= 1.1
    ax.set_yticks(ticks)
    ax.set_yticklabels(labs)
    ax.set_ylim(y + 0.6, 1.9)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 0.9)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("validity  (correlation with human data)")
    grid(ax, "x")
    h = [
        Line2D(
            [],
            [],
            marker="o",
            color="white",
            mec=MID,
            mew=1.4,
            ms=5.2,
            ls="",
            label="one prompt, one call",
        ),
        Line2D(
            [],
            [],
            marker="o",
            color=MID,
            ms=5.2,
            ls="",
            label="120 persona prompts, one call each",
        ),
        Line2D(
            [],
            [],
            marker="D",
            color=MID,
            mec="white",
            mew=0.6,
            ms=5.6,
            ls="",
            label="120 persona prompts, expectation each",
        ),
    ]
    ax.legend(
        handles=h,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.16),
        handletextpad=0.3,
        borderaxespad=0,
    )


def main():
    readouts = with_benchmark(table("readout_validity"))
    ensembles = with_benchmark(table("ensemble_validity"))
    fig, ax = plt.subplots(figsize=(3.7, 4.6))
    fig.subplots_adjust(left=0.28, right=0.98, top=0.98, bottom=0.22)
    fig1b(ax, readouts, ensembles)
    save(fig, "figure_1b")


if __name__ == "__main__":
    main()
