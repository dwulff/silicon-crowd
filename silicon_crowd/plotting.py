"""Shared figure style and the two panels that several figures reuse."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
from scipy.stats import norm

from silicon_crowd.data import FIGURES, benchmark_of

# ------------------------------------------------------------------- style
# viridis::mako(4, begin = .2, end = .8), dark -> light by model size
MODEL_STYLES = [
    ("deepseek", "DeepSeek-V3", "#382A54"),
    ("qwen", "Qwen3.5-122B", "#395D9C"),
    ("gemma", "Gemma-3-27B", "#3497A9"),
    ("phi", "Phi-4-mini", "#60CEAC"),
]
MCOL = {m: c for m, _, c in MODEL_STYLES}
NORM_DIMS = ["valence", "arousal", "concreteness", "humor", "aoa"]
DIMLAB = {
    "valence": "valence",
    "arousal": "arousal",
    "concreteness": "concreteness",
    "humor": "humor",
    "aoa": "age of acquisition",
}
SETS = [
    ("archive", "Replication archive"),
    ("socsci210", "SocSci210"),
    ("norms", "PsychNorms"),
]
ARM = "persona"
INK, MID, MUTE, GRID = "#1a1a1a", "#4d4d4d", "#8a8a8a", "#e6e6e6"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": MUTE,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    }
)

# prompt set -> label and colour; benchmark -> marker
ARMCOL = {
    "persona": ("persona", "#1a1a1a"),
    "context": ("context", "#c75b9b"),
    "placebo": ("placebo", "#eaa6cb"),
}
SETMARK = {"archive": "o", "socsci210": "s", "norms": "^"}


def with_benchmark(d: pd.DataFrame) -> pd.DataFrame:
    """Add the benchmark each row belongs to (the five dimensions form 'norms')."""
    return d.assign(benchmark=benchmark_of(d["set"]))


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote results/figures/{name}.pdf and .png")


def grid(ax, axis="both"):
    ax.grid(color=GRID, lw=0.5, axis=axis)
    ax.set_axisbelow(True)


def model_legend(ax_or_fig, **kw):
    h = [Line2D([], [], color=c, lw=1.8, label=l) for _, l, c in MODEL_STYLES]
    return ax_or_fig.legend(handles=h, frameon=False, **kw)


def label_below(fig, axes, text, pad=0.012, fontsize=7.5):
    """x-axis label a fixed distance under the lowest tick label of `axes`."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    y0 = min(
        a.get_tightbbox(r).transformed(fig.transFigure.inverted()).y0 for a in axes
    )
    xs = [a.get_position() for a in axes]
    xc = (min(b.x0 for b in xs) + max(b.x1 for b in xs)) / 2
    fig.text(xc, y0 - pad, text, ha="center", va="top", fontsize=fontsize, color=INK)


def panel_label(ax, s, x=-0.18, y=1.04):
    ax.text(
        x,
        y,
        s,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        color=INK,
        va="bottom",
        ha="left",
    )


def by_set(d: pd.DataFrame, keys: list[str], arm: str = ARM) -> pd.DataFrame:
    """Average the five norm dimensions into one 'norms' row per key."""
    d = d[d.arm == arm]
    return d.groupby(["benchmark", "model", *keys], as_index=False, dropna=False).r.mean()


# ------------------------------------------- read-outs of one prompt (Fig. 2a)
def noise_panel(
    axg,
    axl,
    axa,
    d: pd.DataFrame,
    title=None,
    ylabel=True,
    small=False,
    ref: pd.DataFrame | None = None,
):
    """Three-part axis: greedy | sampled draws 1..120 (log) | expectation."""
    ms = 3.6 if small else 4.4
    for m, ml, c in MODEL_STYLES:
        g = d[d.model == m]
        dr = g[g.readout == "draws"].sort_values("n")
        gr = g[g.readout == "greedy"].r
        av = g[g.readout == "average"].r
        if not (len(dr) and len(gr) and len(av)):
            continue
        gr, av = float(gr.iloc[0]), float(av.iloc[0])
        # reference: 120 prompts, each read as its expectation (Fig 1b diamonds)
        if ref is not None:
            rv = ref[ref.model == m].r
            if len(rv):
                for ax in (axg, axl, axa):
                    ax.axhline(
                        float(rv.iloc[0]),
                        color=c,
                        lw=0.9,
                        ls=(0, (4, 2.5)),
                        alpha=0.75,
                        zorder=1,
                    )
        n1, r1 = float(dr.n.iloc[0]), float(dr.r.iloc[0])
        nK, rK = float(dr.n.iloc[-1]), float(dr.r.iloc[-1])
        axl.plot(dr.n, dr.r, color=c, lw=1.7, zorder=3)
        axl.plot([n1, nK], [r1, rK], "o", color=c, ms=ms, zorder=4)
        axg.plot([0], [gr], "o", color=c, ms=ms, zorder=3)
        axa.plot([0], [av], "o", color=c, ms=ms, zorder=3)
        for (xa, ya, A), (xb, yb, B) in (
            ((0, gr, axg), (n1, r1, axl)),
            ((nK, rK, axl), (0, av, axa)),
        ):
            B.add_artist(
                ConnectionPatch(
                    xyA=(xa, ya),
                    coordsA="data",
                    axesA=A,
                    xyB=(xb, yb),
                    coordsB="data",
                    axesB=B,
                    color=c,
                    lw=0.8,
                    ls=(0, (1, 2)),
                    zorder=2,
                )
            )
    axl.set_xscale("log")
    axl.set_xlim(0.85, 140)
    axl.set_xticks([1, 3, 10, 30, 120])
    axl.set_xticklabels(["1", "3", "10", "30", "120"])
    axl.tick_params(axis="x", which="minor", bottom=False)
    axl.set_xlabel("N samples", fontsize=6.5 if small else 7.5, labelpad=2)
    fs = 5.6 if small else 6.5
    axg.set_xlim(-0.8, 0.8)
    axg.set_xticks([0])
    axg.set_xticklabels(["\ngreedy"] if small else ["greedy\n(T = 0)"], fontsize=fs)
    axa.set_xlim(-0.8, 0.8)
    axa.set_xticks([0])
    axa.set_xticklabels(
        ["\nexpect."] if small else ["expect.\n($n\\to\\infty$)"], fontsize=fs
    )
    for ax in (axl, axa):
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.spines["left"].set_visible(False)
    for ax in (axg, axl, axa):
        ax.set_ylim(0, 0.9)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        grid(ax, "y")
    if title:
        axg.set_title(title, color=INK, pad=5, loc="left", x=0.0)
    if ylabel:
        axg.set_ylabel("validity  (r)")


RATIOS = [0.9, 3.2, 0.9]


# --------------------------------------- gain from averaging prompts (Fig. 2b)
def gain_panel(ax, d: pd.DataFrame, title=None, ylabel=True, ymax=0.3):
    for m, ml, c in MODEL_STYLES:
        g = d[d.model == m].sort_values("K")
        base = float(g[g.K == 1].r.iloc[0])
        ax.plot(g.K, g.r - base, color=c, lw=1.7, zorder=3)
    ax.axhline(0, color=MUTE, lw=0.7, zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(0.85, 140)
    ax.set_xticks([1, 3, 10, 30, 120])
    ax.set_xticklabels(["1", "3", "10", "30", "120"])
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set_ylim(-0.02, ymax)
    ax.set_yticks(np.arange(0, ymax + 1e-9, 0.1))
    if title:
        ax.set_title(title, color=INK, pad=5)
    if ylabel:
        ax.set_ylabel("gain in validity  (Δr vs. one prompt)")
    grid(ax)


# ------------------------------- shape of prompt biases (Extended Data Figs 3-4)
def bias_grid(data: pd.DataFrame, kind: str, filename: str) -> None:
    """Models in rows, benchmarks in columns, one curve per prompt set."""
    fig, axes = plt.subplots(4, 3, figsize=(7, 7.2), sharex=True, sharey=True)
    for i, (model, label, _) in enumerate(MODEL_STYLES):
        for j, (benchmark, title) in enumerate(SETS):
            ax = axes[i, j]
            for arm, (_, color) in ARMCOL.items():
                d = data[
                    (data.model == model)
                    & (data.benchmark == benchmark)
                    & (data.arm == arm)
                ]
                if kind == "density":
                    ax.plot(d.x, d.density, color=color, lw=1.3)
                else:
                    ax.plot(d.normal, d.observed, color=color, lw=1.3)
            if kind == "density":
                x = np.linspace(-4, 4, 161)
                ax.plot(x, norm.pdf(x), color=MUTE, lw=0.9, ls="--")
                ax.set(
                    xlim=(-4, 4),
                    ylim=(0, 1.5),
                    yticks=[0, 0.5, 1, 1.5],
                )
            else:
                ax.plot([-3.3, 3.3], [-3.3, 3.3], color=MUTE, lw=0.9, ls="--")
                ax.set(xlim=(-3.3, 3.3), ylim=(-6, 6), yticks=[-6, -3, 0, 3, 6])
            grid(ax)
            if i == 0:
                ax.set_title(title, color=INK)
            if j == 0:
                ax.set_ylabel(
                    label
                    + "\n"
                    + ("density" if kind == "density" else "observed quantile")
                )
    for ax in axes[-1]:
        ax.set_xlabel(
            "prompt bias (within-item SD units)"
            if kind == "density"
            else "normal quantile"
        )
    handles = [Line2D([], [], color=c, lw=1.6, label=l) for l, c in ARMCOL.values()]
    handles.append(
        Line2D([], [], color=MUTE, lw=0.9, ls="--", label="standard normal")
    )
    fig.legend(
        handles=handles, frameon=False, fontsize=6.5, loc="lower center", ncol=4
    )
    fig.tight_layout(h_pad=0.8, w_pad=1, rect=[0, 0.03, 1, 1])
    save(fig, filename)
