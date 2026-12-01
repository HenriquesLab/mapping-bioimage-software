"""Figure 7: whole-article reproducibility signals by package (2025) and over time.

(a) Share of 2025 papers giving each signal, per package (pooled three-replicate
sample; data/processed/reproducibility/reproducibility_audit.csv). (b) The same
signals in 2015, 2020 and 2025, pooled over the six packages with each package
weighted equally, drawn only for years whose receipts exist.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import style as fs
import matplotlib.pyplot as plt  # noqa: E402

YEAR = 2025
TOOLS = ["imagej", "qupath", "cellprofiler", "napari", "cellpose", "stardist"]
SIGNALS = [
    ("version", "Version beside name"),
    ("function", "Named function or model"),
    ("parameters", "Analysis parameters"),
    ("threshold_inclusion", "Thresholds, inclusion rules"),
    ("preprocessing", "Pre-/post-processing"),
    ("dep_versions", "Other software versions"),
    ("environment", "Computing environment"),
    ("code", "Code shared"),
    ("raw_images", "Images deposited"),
    ("dl_model", "Model named (DL)"),
    ("dl_training", "Training described (DL)"),
    ("dl_weights", "Weights shared (DL)"),
]
GENERAL = [s for s, _ in SIGNALS if not s.startswith("dl_")]
YEAR_COLOR = {2015: "#C9D3DE", 2020: "#7E93AB", 2025: "#2F4A68"}


def load() -> pd.DataFrame:
    return pd.read_csv(fs.PROCESSED / "reproducibility" / "reproducibility_audit.csv")


def build_figure():
    fs.set_style()
    names = fs.load("tools.csv").set_index("tool_id")["name"].to_dict()
    p = load()
    fig = plt.figure(figsize=(7.2, 3.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.55)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    # a: heatmap, 2025
    cur = p[p.year == YEAR].pivot(index="signal", columns="tool_id", values="pct")
    m = cur.reindex(index=[s for s, _ in SIGNALS], columns=TOOLS)
    ax_a.imshow(m.values.astype(float), cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            if np.isnan(v):
                ax_a.text(j, i, "–", ha="center", va="center", fontsize=6.2, color=fs.MUTED)
            else:
                ax_a.text(j, i, f"{np.floor(v + 0.5):.0f}", ha="center", va="center", fontsize=6.2,
                          color="white" if v >= 55 else fs.INK)
    ax_a.set_yticks(range(len(SIGNALS)), [lab for _, lab in SIGNALS], fontsize=6.4)
    ax_a.set_xticks(range(len(TOOLS)), [fs.tool_label(names[t]) for t in TOOLS], fontsize=6.4,
                    rotation=40, ha="right")
    ax_a.tick_params(length=0)
    for s in ax_a.spines.values():
        s.set_visible(False)
    ax_a.set_title(f"Share of papers giving each detail ({YEAR}, %)", loc="left", fontsize=7.6)

    # b: years, for the packages with at least 100 papers in each year (ImageJ/Fiji, CellProfiler)
    years = sorted(int(y) for y in p.year.unique())
    n = p.groupby(["tool_id", "year"]).n.first().unstack()
    keep = [t for t in TOOLS if t in n.index and (n.loc[t].reindex(years) >= 100).all()]
    g = p[p.signal.isin(GENERAL) & p.tool_id.isin(keep)].groupby(["year", "signal"]).pct.mean().unstack(0)
    g = g.reindex([s for s in GENERAL])
    y = np.arange(len(g))
    h = 0.8 / len(years)
    for k, yr in enumerate(years):
        ax_b.barh(y - 0.4 + h * (k + 0.5), g[yr].values, height=h, color=YEAR_COLOR.get(yr, "#999999"),
                  label=str(yr))
    labels = dict(SIGNALS)
    ax_b.set_yticks(y, [labels[s] for s in g.index], fontsize=6.4)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, max(60, float(np.nanmax(g.values)) + 5))
    ax_b.set_xlabel("Papers (%), mean of " + " and ".join(fs.tool_label(names[t]) for t in keep), fontsize=6.8)
    ax_b.spines[["top", "right", "left"]].set_visible(False)
    ax_b.tick_params(axis="y", length=0)
    ax_b.grid(axis="x", color=fs.GRID, lw=0.6)
    ax_b.set_axisbelow(True)
    ax_b.legend(fontsize=6.2, frameon=False, loc="lower right")
    span = f"{years[0]}-{years[-1]}" if len(years) > 1 else str(years[0])
    ax_b.set_title(f"The same details over time ({span})", loc="left", fontsize=7.6)

    fs.panel_label(ax_a, "a", x=-0.62, y=1.06)
    fs.panel_label(ax_b, "b", x=-0.6, y=1.06)
    fig.subplots_adjust(left=0.19, right=0.98, bottom=0.2, top=0.9)
    return fig


def main(out_dir=None) -> None:
    fs.save(build_figure(), "Figure7__reproducibility", out_dir=out_dir)


if __name__ == "__main__":
    main()
