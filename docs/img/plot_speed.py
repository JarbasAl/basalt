"""Speed figures from benchmarks/results/speed-rtx5090.json. Run from the repository root; needs matplotlib.

    python3 docs/img/plot_speed.py
"""
import json
from pathlib import Path

from plot_style import save

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "benchmarks/results/speed-rtx5090.json"
TITLES = {"write": "Write speed (tokens/s)", "read": "Read speed (tokens/s)"}


def figure_data(metric):
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    rows = [{"label": f"{r['model']}, {r['bits']} bit", "dolerite": r["dolerite"][metric], "llama_cpp": r["llama_cpp"][metric]}
            for r in result["rows"]]
    rows.sort(key=lambda r: r["dolerite"], reverse=True)
    return {"title": f"{TITLES[metric]}, {result['hardware']}", "rows": rows}


def draw(fig, theme, data):
    ax = fig.subplots()
    rows = data["rows"]
    y = range(len(rows))
    ax.hlines(y, [min(r["dolerite"], r["llama_cpp"]) for r in rows], [max(r["dolerite"], r["llama_cpp"]) for r in rows],
              color=theme["grid"], linewidth=2)
    ax.plot([r["dolerite"] for r in rows], y, "o", color=theme["series"][0], label="Dolerite")
    ax.plot([r["llama_cpp"] for r in rows], y, "D", color=theme["series"][1], label="llama.cpp")
    ax.set_yticks(y, [r["label"] for r in rows])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter("{x:,g}")
    ax.set_xlabel("tokens per second, log scale")
    fig.suptitle(data["title"], x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.legend(loc="outside upper right", bbox_to_anchor=(1, 0.975), ncols=2)


if __name__ == "__main__":
    for metric in TITLES:
        save(str(ROOT / f"docs/img/speed-{metric}"), draw, figure_data(metric), width=8.0, height=9.0)
