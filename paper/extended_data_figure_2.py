"""Extended Data Figure 2. Figure 2 for each PsychNorms dimension."""

import matplotlib.pyplot as plt

from silicon_crowd.plotting import (
    ARM,
    DIMLAB,
    INK,
    NORM_DIMS,
    RATIOS,
    gain_panel,
    label_below,
    model_legend,
    noise_panel,
    save,
)
from silicon_crowd.results import table


def main():
    noise = table("readout_validity")
    div = table("ensemble_validity")
    fig = plt.figure(figsize=(7.2, 3.8))
    gs = fig.add_gridspec(2, 5, hspace=0.4, wspace=0.25)
    bots = []
    first = None
    for j, dim in enumerate(NORM_DIMS):
        top = gs[0, j].subgridspec(1, 3, width_ratios=RATIOS, wspace=0.10)
        axg = fig.add_subplot(top[0, 0], sharey=first)
        axl = fig.add_subplot(top[0, 1], sharey=axg)
        axa = fig.add_subplot(top[0, 2], sharey=axg)
        first = first or axg
        noise_panel(
            axg,
            axl,
            axa,
            noise[(noise["set"] == dim) & (noise.arm == ARM)],
            DIMLAB[dim],
            ylabel=j == 0,
            small=True,
            ref=div[(div["set"] == dim) & (div.arm == ARM) & (div.K == 120)],
        )
        axl.tick_params(axis="x", labelsize=6)
        if j > 0:
            axg.tick_params(axis="y", labelleft=False)
        axb = fig.add_subplot(gs[1, j])
        bots.append(axb)
        gain_panel(
            axb,
            div[(div["set"] == dim) & (div.arm == ARM)],
            None,
            ylabel=j == 0,
            ymax=0.4,
        )
        axb.tick_params(axis="x", labelsize=6)
        if j > 0:
            axb.tick_params(axis="y", labelleft=False)
        if j == 4:
            model_legend(axb, loc="upper left", handlelength=1.4, borderaxespad=0.2)
        if j == 0:
            rows = ((axg, "sampling noise"), (axb, "prompt variation"))
    fig.subplots_adjust(left=0.105, right=0.99, top=0.93, bottom=0.09)
    for a, lab in rows:
        b = a.get_position()
        fig.text(
            0.012,
            (b.y0 + b.y1) / 2,
            lab,
            rotation=90,
            va="center",
            ha="left",
            fontsize=8,
            fontweight="bold",
            color=INK,
        )
    label_below(fig, bots, "number of diverse prompts averaged")
    save(fig, "extended_data_figure_2")


if __name__ == "__main__":
    main()
