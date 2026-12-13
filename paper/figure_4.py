"""Figure 4. Predicting the gains, costs and limits of averaging.

a, single-prompt validity against prompt diversity, with contours of equal
ceiling under Eq. 2. b, error of Eq. 2 in describing (N = 120) or forecasting
(smaller N) validity at 120 prompts. c, prompts needed to reach 95% of the
highest ceiling among the three prompt sets.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from silicon_crowd.plotting import (
    ARMCOL,
    GRID,
    INK,
    MID,
    MODEL_STYLES,
    MUTE,
    SETMARK,
    SETS,
    grid,
    save,
    with_benchmark,
)
from silicon_crowd.results import table


def fig4a(ax, sb):
    """Single-prompt validity against prompt diversity, with contours of equal
    ceiling under Eq. 2. A line joins the three prompt sets of each model and
    benchmark."""
    t = (
        sb[sb.arm.isin(ARMCOL)]
        .groupby(["benchmark", "model", "arm"], as_index=False)[
            ["riv_prompt", "rii_prompt"]
        ]
        .mean()
    )
    t["div"] = 1 - t.rii_prompt
    XL, YL = (0.05, 0.75), (0.05, 1.0)
    xx, yy = np.meshgrid(np.linspace(XL[0], XL[1], 200), np.linspace(YL[0], YL[1], 200))
    levels = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    ax.contour(
        xx,
        yy,
        yy / np.sqrt(1 - xx),
        levels=levels,
        colors=[GRID],
        linewidths=0.8,
        zorder=1,
    )
    for L in levels:  # label each contour at the right edge
        ax.text(
            XL[1] + 0.008,
            L * np.sqrt(1 - XL[1]),
            f"{L:.1f}",
            fontsize=5.5,
            color=MUTE,
            ha="left",
            va="center",
            clip_on=False,
        )
    ax.text(
        XL[1] + 0.008,
        0.9 * np.sqrt(1 - XL[1]) + 0.06,
        "ceiling",
        fontsize=5.5,
        color=MUTE,
        ha="left",
        va="center",
        clip_on=False,
    )
    for (sg, m), g in t.groupby(["benchmark", "model"]):
        g = g.set_index("arm").loc[["context", "placebo", "persona"]]
        ax.plot(g["div"], g.riv_prompt, color=MUTE, lw=0.6, zorder=2)
        for arm, r in g.iterrows():
            ax.plot(
                [r["div"]],
                [r.riv_prompt],
                SETMARK[sg],
                ms=4,
                color=ARMCOL[arm][1],
                mec="white",
                mew=0.4,
                zorder=3,
            )
    ax.set_xlim(*XL)
    ax.set_ylim(*YL)
    ax.set_xticks([0.2, 0.4, 0.6])
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1])
    ax.set_xlabel("prompt diversity  ($1-\\bar{r}_{ii}$)")
    ax.set_ylabel("single-prompt validity  ($\\bar{r}_{iv}$)")
    grid(ax)
    h = [
        Line2D([], [], marker="o", ls="", ms=4, color=c, label=l)
        for l, c in ARMCOL.values()
    ]
    h += [
        Line2D([], [], marker=SETMARK[k], ls="", ms=4, color=MID, label=l)
        for k, l in SETS
    ]
    ax.legend(
        handles=h,
        frameon=False,
        loc="upper right",
        ncol=2,
        handletextpad=0.2,
        columnspacing=0.8,
        borderaxespad=0.3,
        fontsize=6.3,
    )


def fit_forecast_panel(ax, f):
    """120-prompt fit and descending pilot sizes on a continuous log axis."""
    f = f[f.arm.isin(ARMCOL)].copy()
    f["absolute_error"] = abs(f.pred120 - f.obs120)
    per_model = f.groupby(["benchmark", "arm", "model", "n_fit"], as_index=False).absolute_error.mean()
    t = per_model.groupby(["benchmark", "arm", "n_fit"], as_index=False).absolute_error.mean()
    for arm, (_, color) in ARMCOL.items():
        for benchmark, _ in SETS:
            g = t[t.arm.eq(arm) & t.benchmark.eq(benchmark)]
            fitted = g[g.n_fit.eq(120)]
            if len(fitted) != 1:
                raise ValueError("Expected one 120-prompt fit per arm and benchmark")
            ax.plot([120], fitted.absolute_error, ls="", color=color,
                        marker=SETMARK[benchmark], ms=3.6, mec="white", mew=0.35, zorder=3)
            predicted = g[g.n_fit.lt(120)].sort_values("n_fit", ascending=False)
            ax.plot(predicted.n_fit, predicted.absolute_error, "-", color=color,
                             lw=1.1, marker=SETMARK[benchmark], ms=3.6,
                             mec="white", mew=0.35, zorder=3)
    ymax = max(0.04, np.ceil(t.absolute_error.max() * 1.15 / 0.02) * 0.02)
    ax.set_ylim(0, ymax)
    grid(ax, "y")
    for value, line in zip(ax.get_yticks(), ax.get_ygridlines()):
        if np.isclose(value, 0.07):
            line.set_visible(False)
    ax.set_ylabel("mean absolute error in validity\nat 120 prompts")
    ax.set_xscale("log")
    ax.set_xlim(160, 1.7)
    ax.set_xticks([120, 40, 20, 10, 5, 2], ["120", "40", "20", "10", "5", "2"])
    ax.minorticks_off()
    ax.text(120, 0.13, "Fit", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=7, color=MID)
    ax.text(np.sqrt(40 * 2), 0.57, "Prediction", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=7, color=MID)
    ax.set_xlabel("prompts used to estimate parameters", fontsize=7)


def efficiency_panel(ax, d):
    """One point per model and benchmark; norms average attainable dimensions."""
    t = d.groupby(["arm", "benchmark", "model"], as_index=False).required_prompts.mean()
    offsets = dict(zip([model for model, _, _ in MODEL_STYLES], np.linspace(-0.09, 0.09, len(MODEL_STYLES))))
    for j, (arm, (_, color)) in enumerate(ARMCOL.items()):
        for benchmark, _ in SETS:
            g = t[t.arm.eq(arm) & t.benchmark.eq(benchmark)]
            ax.plot(j + g.model.map(offsets).to_numpy(), g.required_prompts, marker=SETMARK[benchmark],
                    ls="", ms=5, color=color, mec="white", mew=0.5, alpha=0.85, zorder=3)
    ax.set_ylim(0, max(45, np.ceil(t.required_prompts.max() * 1.13 / 10) * 10))
    ax.set_xlim(-0.4, 2.5)
    ax.set_xticks(range(len(ARMCOL)))
    ax.set_xticklabels([label for label, _ in ARMCOL.values()], fontsize=7)
    ax.set_ylabel("prompts to 95% of the best arm's ceiling\n(where target is attainable)")
    grid(ax, "y")
    handles = [Line2D([], [], marker=SETMARK[key], ls="", ms=5,
                      color=MID, label=label) for key, label in SETS]
    ax.legend(handles=handles, frameon=False, loc="upper right",
              fontsize=6.3, handletextpad=0.3, borderaxespad=0.3)


def main():
    sb = with_benchmark(table("composite_parameters"))
    forecasts = with_benchmark(table("forecasts"))
    counts = with_benchmark(table("prompt_counts"))
    fig = plt.figure(figsize=(7.2, 3.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.05, 1], wspace=0.57)
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[0, 2])
    fig4a(a, sb)
    a.get_legend().remove()
    fit_forecast_panel(b, forecasts)
    efficiency_panel(c, counts)
    c.get_legend().remove()
    c.set_ylabel("prompts to 95% of best arm ceiling\n(where attainable)")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.19)
    for ax, lab in ((a, "a"), (b, "b"), (c, "c")):
        fig.text(ax.get_position().x0 - 0.05, 0.94, lab,
                 fontsize=9, fontweight="bold", color=INK)
    handles = [Line2D([], [], marker="o", ls="", ms=4, color=color, label=label)
               for label, color in ARMCOL.values()]
    handles += [Line2D([], [], marker=SETMARK[k], ls="", ms=4, color=MID, label=label)
                for k, label in SETS]
    b.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.07 / b.get_ylim()[1]),
             ncol=2, frameon=False,
             fontsize=5.8, handletextpad=0.25, columnspacing=0.7,
             handlelength=0.8, borderaxespad=0.35)
    save(fig, "figure_4")


if __name__ == "__main__":
    main()
