"""Figure 3. Averaging helps without demographic content.

a, validity of one persona prompt (sampled, and read as its expectation) and
of 120 persona, context and placebo prompts. b, variance of predictions across
prompts, relative to the variance across items, split into the unique
contributions of the profile, the context sentence and the format.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from silicon_crowd.plotting import ARM, ARMCOL, INK, MID, SETS, by_set, grid, save, with_benchmark
from silicon_crowd.results import table

APPROACHES = [  # label, colour, (source, arm, readout)
    ("single\nprompt", "#c9c9c9", ("noise", ARM, "draw1")),
    ("expect.", "#8a8a8a", ("noise", ARM, "average")),
    ("persona", "#1a1a1a", ("div", ARM, "K120")),
    ("context", "#c75b9b", ("div", "context", "K120")),
    ("placebo", "#eaa6cb", ("div", "placebo", "K120")),
]


def approach_table(noise, div) -> pd.DataFrame:
    """validity per (benchmark, model, approach), norms averaged over dimensions."""
    rows = []
    for k, (lab, col, (src, arm, what)) in enumerate(APPROACHES):
        if src == "noise":
            sel = (
                noise[(noise.readout == "draws") & (noise.n == 1)]
                if what == "draw1"
                else noise[noise.readout == "average"]
            )
            t = by_set(sel, [], arm)
        else:
            t = by_set(div[div.K == 120], [], arm)
        rows.append(t.assign(approach=k))
    return pd.concat(rows, ignore_index=True)


def bar_panel(ax, t: pd.DataFrame, ylabel=True):
    x = np.arange(len(APPROACHES))
    means = t.groupby("approach").r.mean().reindex(x)
    ax.bar(x, means, width=0.68, color=[c for _, c, _ in APPROACHES], zorder=2)
    rng = np.random.default_rng(0)
    for k in x:
        v = t[t.approach == k].r.to_numpy()
        ax.plot(
            k + rng.uniform(-0.16, 0.16, len(v)),
            v,
            "o",
            ms=2.6,
            color="white",
            mec=INK,
            mew=0.6,
            zorder=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _, _ in APPROACHES], fontsize=6.5, linespacing=1.15)
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.set_ylim(0, 0.9)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    if ylabel:
        ax.set_ylabel("validity  (r)")
    grid(ax, "y")


SEGMENTS = {  # segment -> colour and legend label
    "profile": (INK, "profile block (unique)"),
    "framing": ("#b08b2e", "context sentence (unique)"),
    "format": ("#8a8a8a", "format (unique)"),
    "other": ("#e6e6e6", "shared and residual variation"),
}


def variance_panel(ax, part: pd.DataFrame):
    """Stacked variance components for each prompt set and benchmark.

    Shares of the within-item variance are multiplied by that variance and
    divided by the between-item variance, with one denominator per model and
    set shared by the three prompt sets. 'Shared and residual variation' is
    the signed sum of shared additive variance, non-additive variance and
    re-send noise; a negative value is drawn to the left of zero, hatched.
    """
    v = part.copy()
    v["between_common"] = v.groupby(["model", "set"]).between_var.transform("mean")
    scale = v.within_var / v.between_common
    segments = pd.DataFrame(
        {
            "profile": v.profile_block_unique * scale,
            "framing": v.unique_framing.fillna(0) * scale,
            "format": v.unique_format.fillna(0) * scale,
            "other": (v.block_shared_additive + v.non_additive + v.noise) * scale,
        }
    ).assign(arm=v.arm.values, benchmark=v.benchmark.values)
    t = segments.groupby(["arm", "benchmark"]).mean()
    arms = list(ARMCOL)
    keys = [(arm, benchmark) for arm in arms for benchmark, _ in SETS]
    y = np.array([7.5, 6.75, 6, 4.5, 3.75, 3, 1.5, 0.75, 0])
    xmax = float(t.clip(lower=0).sum(axis=1).max())
    negative_min = float(t.clip(upper=0).sum(axis=1).min())
    for yi, key in zip(y, keys):
        left = 0
        for e, (color, _) in SEGMENTS.items():
            w = float(t.loc[key, e])
            if w < 0:
                ax.barh(yi, -w, left=w, height=0.62, color=color, edgecolor=INK,
                        linewidth=0.3, hatch="///", zorder=2)
                continue
            if w == 0:
                continue
            ax.barh(yi, w, left=left, height=0.62, color=color, edgecolor="white",
                    lw=0.5, zorder=2)
            left += w
        ax.text(left + 0.01 * xmax, yi, f"{float(t.loc[key].sum()):.2f}",
                va="center", fontsize=6.5, color=MID)
    ax.set_yticks(y)
    ax.set_yticklabels([dict(SETS)[benchmark] for _, benchmark in keys], fontsize=6.5)
    for j, arm in enumerate(arms):
        ax.text(0, y[j * 3] + 0.58, ARMCOL[arm][0], transform=ax.get_yaxis_transform(),
                fontsize=7, fontweight="bold", va="bottom")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(min(0, negative_min * 1.15), xmax * 1.08)
    ax.set_ylim(-0.6, y.max() + 1.2)
    ax.set_xlabel("prompt variance relative to item variance")
    grid(ax, "x")
    handles = [
        Line2D([], [], marker="s", ls="", ms=6, color=color, label=label)
        for color, label in SEGMENTS.values()
    ]
    ax.legend(handles=handles, frameon=False, loc="upper center",
              bbox_to_anchor=(0.46, -0.16), ncol=4, handletextpad=0.3,
              columnspacing=1.0, fontsize=6.3, borderaxespad=0)


def main():
    noise = with_benchmark(table("readout_validity"))
    div = with_benchmark(table("ensemble_validity"))
    partition = with_benchmark(table("variance_partition"))
    t = approach_table(noise, div)
    fig = plt.figure(figsize=(7.0, 5.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.65], hspace=0.28, wspace=0.25)
    bars = [fig.add_subplot(gs[0, j]) for j in range(3)]
    variance = fig.add_subplot(gs[1, :])
    for j, (skey, slab) in enumerate(SETS):
        bar_panel(bars[j], t[t.benchmark == skey], ylabel=j == 0)
        bars[j].set_title(slab, loc="left", color=INK, pad=5)
        if j > 0:
            bars[j].tick_params(axis="y", labelleft=False)
    variance_panel(variance, partition)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.94, bottom=0.14)
    pos = variance.get_position()
    variance.set_position([0.15, pos.y0, 0.83, pos.height])
    for ax, lab in ((bars[0], "a"), (variance, "b")):
        fig.text(0.015, ax.get_position().y1 + 0.012, lab,
                 fontsize=9, fontweight="bold", color=INK)
    save(fig, "figure_3")


if __name__ == "__main__":
    main()
