"""Figure 2. Reducing decoding noise (a) and prompt bias (b).

a, one persona prompt read as the mean of n sampled responses, by greedy
decoding, and as its expectation. b, gain from averaging the expectation
read-outs of increasing numbers of persona prompts.
"""

import matplotlib.pyplot as plt

from silicon_crowd.plotting import (
    INK,
    RATIOS,
    SETS,
    by_set,
    gain_panel,
    label_below,
    model_legend,
    noise_panel,
    save,
    with_benchmark,
)
from silicon_crowd.results import table


def main():
    noise = with_benchmark(table("readout_validity"))
    div = with_benchmark(table("ensemble_validity"))
    d = by_set(noise, ["readout", "n"])
    ref = by_set(div[div.K == 120], [])
    gains = by_set(div, ["K"])
    fig = plt.figure(figsize=(7.0, 4.5))
    gs = fig.add_gridspec(2, 3, hspace=0.34, wspace=0.25)
    top_axes, bottom_axes = [], []
    for j, (skey, slab) in enumerate(SETS):
        top = gs[0, j].subgridspec(1, 3, width_ratios=RATIOS, wspace=0.10)
        axg = fig.add_subplot(top[0, 0])
        axl = fig.add_subplot(top[0, 1], sharey=axg)
        axa = fig.add_subplot(top[0, 2], sharey=axg)
        noise_panel(axg, axl, axa, d[d.benchmark == skey], slab,
                    ylabel=j == 0, ref=ref[ref.benchmark == skey])
        axb = fig.add_subplot(gs[1, j])
        gain_panel(axb, gains[gains.benchmark == skey], ylabel=j == 0)
        if j > 0:
            axg.tick_params(axis="y", labelleft=False)
            axb.tick_params(axis="y", labelleft=False)
        top_axes.append((axg, axl, axa))
        bottom_axes.append(axb)
    model_legend(top_axes[1][1], loc="upper left", handlelength=1.4, borderaxespad=0.2)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.93, bottom=0.14)
    label_below(fig, bottom_axes,
                "number of diverse prompts averaged  (expectation read-out, no sampling noise)")
    for ax, lab in ((top_axes[0][0], "a"), (bottom_axes[0], "b")):
        fig.text(0.015, ax.get_position().y1 + 0.012, lab,
                 fontsize=9, fontweight="bold", color=INK)
    save(fig, "figure_2")


if __name__ == "__main__":
    main()
