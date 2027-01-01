"""Matplotlib style of the docs figures.

save() writes <stem>.json and <stem>.png. With DOCS_FIGURES_DATA_ONLY set it writes the JSON only.
"""
import json
import os

LIGHT = {
    "surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6",
    "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    "sequential": "Blues",
}


def style(theme):
    import matplotlib

    return {
        "figure.facecolor": theme["surface"], "axes.facecolor": theme["surface"],
        "savefig.facecolor": theme["surface"],
        "text.color": theme["text"], "axes.labelcolor": theme["text"], "axes.titlecolor": theme["text"],
        "xtick.color": theme["muted"], "ytick.color": theme["muted"], "axes.edgecolor": theme["muted"],
        "axes.grid": True, "axes.axisbelow": True, "grid.color": theme["grid"], "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=theme["series"]),
        "font.family": "sans-serif", "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "lines.linewidth": 2, "lines.markersize": 6,
        "legend.frameon": False,
    }


def save(stem, draw, data, width=7.0, height=3.6, dpi=150):
    """Write <stem>.json, then <stem>.png on a white background. draw(fig, theme, data) builds the plot."""
    with open(f"{stem}.json", "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1, ensure_ascii=False)
        handle.write("\n")
    if os.environ.get("DOCS_FIGURES_DATA_ONLY"):
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context(style(LIGHT)):
        fig = plt.figure(figsize=(width, height), layout="constrained")
        draw(fig, LIGHT, data)
        fig.savefig(f"{stem}.png", dpi=dpi, metadata={"Software": None})
        plt.close(fig)
