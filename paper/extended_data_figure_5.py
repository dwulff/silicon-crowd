"""Extended Data Figure 5. Demographic correspondence on PsychNorms.

a, correlation across words between the model's subgroup difference and the
human subgroup difference, raw (filled) and corrected for the reliability of
the human difference (open), with the permutation null. b, gain in validity
from predicting a human subgroup's mean with personas of that subgroup rather
than of the other subgroup.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from silicon_crowd.plotting import GRID, INK, MID, MODEL_STYLES, MUTE, grid, model_legend, panel_label, save
from silicon_crowd.results import table

SPLITS = [
    ("gender (F - M)", "gender\n(F \u2212 M)"),
    ("age (old - young)", "age\n(old \u2212 young)"),
    ("education (high - low)", "education\n(high \u2212 low)"),
]
DIMS3 = [("valence", "valence"), ("arousal", "arousal"), ("humor", "humor")]


def main():
    sg = table("demographic_correspondence")
    mt = table("matched_personas")
    fig = plt.figure(figsize=(7.0, 4.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1], hspace=0.45, wspace=0.35)
    off = np.linspace(-0.27, 0.27, len(MODEL_STYLES))
    for j, (dim, dl) in enumerate(DIMS3):
        ax = fig.add_subplot(gs[0, j])
        d = sg[sg.dim == dim]
        for i, (sk, sl) in enumerate(SPLITS):
            g = d[d.split == sk]
            if g.empty:
                continue
            ns = float(g.null_sd.mean())
            ax.add_patch(
                plt.Rectangle(
                    (i - 0.42, -2 * ns), 0.84, 4 * ns, color=GRID, zorder=1, lw=0
                )
            )
            for k, (m, ml, c) in enumerate(MODEL_STYLES):
                r = g[g.model == m]
                if r.empty:
                    continue
                ax.plot(
                    [i + off[k]], [float(r.r.iloc[0])], "o", color=c, ms=4.6, zorder=3
                )
                rd = float(r.r_disattenuated.iloc[0])
                rel = float(r.human_diff_reliability.iloc[0])
                if np.isfinite(rd) and rel >= 0.1:
                    ax.plot(
                        [i + off[k], i + off[k]],
                        [float(r.r.iloc[0]), rd],
                        color=c,
                        lw=0.8,
                        zorder=2,
                    )
                    ax.plot(
                        [i + off[k]],
                        [rd],
                        "o",
                        color="white",
                        mec=c,
                        mew=1.2,
                        ms=4.6,
                        zorder=3,
                    )
        ax.axhline(0, color=MUTE, lw=0.7, zorder=1)
        ax.set_xticks(range(len(SPLITS)))
        ax.set_xticklabels([sl for _, sl in SPLITS], fontsize=6.5)
        ax.set_xlim(-0.6, len(SPLITS) - 0.4)
        ax.set_ylim(-0.25, 0.5)
        ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5])
        ax.set_title(dl, color=INK, pad=4)
        if j == 0:
            ax.set_ylabel("r: model vs human\nsubgroup difference")
        grid(ax, "y")
        if j == 2:
            h = [
                Line2D([], [], marker="o", ls="", color=MID, ms=4.6, label="raw"),
                Line2D(
                    [],
                    [],
                    marker="o",
                    ls="",
                    color="white",
                    mec=MID,
                    mew=1.2,
                    ms=4.6,
                    label="disattenuated",
                ),
                plt.Rectangle(
                    (0, 0), 1, 1, color=GRID, label="permutation null, \u00b12 SD"
                ),
            ]
            ax.legend(
                handles=h,
                frameon=False,
                fontsize=6.3,
                loc="upper right",
                handletextpad=0.4,
            )
    for j, (dim, dl) in enumerate(DIMS3):
        ax = fig.add_subplot(gs[1, j])
        d = mt[mt.dim == dim]
        targets = [
            t
            for _, t in [
                ("gender (F - M)", "female"),
                ("gender (F - M)", "male"),
                ("age (old - young)", "old"),
                ("age (old - young)", "young"),
                ("education (high - low)", "high edu"),
                ("education (high - low)", "low edu"),
            ]
            if t in set(d.target)
        ]
        for i, t in enumerate(targets):
            g = d[d.target == t]
            for k, (m, ml, c) in enumerate(MODEL_STYLES):
                r = g[g.model == m]
                if r.empty:
                    continue
                ax.plot(
                    [i + off[k], i + off[k]],
                    [float(r.delta_lo.iloc[0]), float(r.delta_hi.iloc[0])],
                    color=c,
                    lw=0.8,
                    zorder=2,
                )
                ax.plot(
                    [i + off[k]],
                    [float(r.delta.iloc[0])],
                    "o",
                    color=c,
                    ms=4.2,
                    zorder=3,
                )
        ax.axhline(0, color=MUTE, lw=0.7, zorder=1)
        ax.set_xticks(range(len(targets)))
        ax.set_xticklabels([t.replace(" edu", "\nedu.") for t in targets], fontsize=6.5)
        ax.set_xlim(-0.6, len(targets) - 0.4)
        limit = np.ceil(max(abs(mt.delta_lo.min()), abs(mt.delta_hi.max())) * 100) / 100
        limit = max(0.04, limit)
        ax.set_ylim(-limit, limit)
        ax.set_yticks(np.linspace(-limit, limit, 5))
        if j == 0:
            ax.set_ylabel(
                "gain from matched personas\n(\u0394r, matched \u2212 mismatched)"
            )
        ax.set_xlabel("human subgroup predicted")
        grid(ax, "y")
    axes = fig.axes
    panel_label(axes[0], "a", x=-0.3, y=1.02)
    panel_label(axes[3], "b", x=-0.3, y=1.02)
    model_legend(
        fig,
        loc="lower center",
        ncol=4,
        handlelength=1.4,
        fontsize=6.3,
        bbox_to_anchor=(0.54, 0.005),
    )
    fig.subplots_adjust(left=0.1, right=0.98, top=0.93, bottom=0.18)
    save(fig, "extended_data_figure_5")


if __name__ == "__main__":
    main()
