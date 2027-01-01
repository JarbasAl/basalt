"""Writes the speed table of docs/benchmarks.md and the figures' alt texts from the result file.

    python3 docs/img/speed_table.py          write
    python3 docs/img/speed_table.py --check  fail when a page or a figure's JSON differs from the result file
"""
import json
import re
import sys

from plot_speed import RESULT, ROOT, TITLES, figure_data

PAGES = ("README.md", "docs/index.md", "docs/benchmarks.md")
BEGIN, END = "<!-- speed-table:begin -->", "<!-- speed-table:end -->"


def faster(rows, metric):
    return sum(r["dolerite"][metric] > r["llama_cpp"][metric] for r in rows)


def table(result):
    rows = result["rows"]
    out = [f"Hardware: {result['hardware']}. Unit: {result['unit']}.", "",
           f"Method: {result['method']}", "", f"Builds: {result['builds']}.", "",
           f"Dolerite writes faster in {faster(rows, 'write')} of {len(rows)} rows and reads faster in "
           f"{faster(rows, 'read')} of {len(rows)} rows. llama.cpp is faster in the others.", "",
           "| Model | Bits | Dolerite file | Dolerite write | Dolerite read | llama.cpp file | llama.cpp write | llama.cpp read |",
           "| :--- | ---: | :--- | ---: | ---: | :--- | ---: | ---: |"]
    for r in rows:
        d, l = r["dolerite"], r["llama_cpp"]
        out.append(f"| {r['model']} | {r['bits']} | {d['file']} | {d['write']:,} | {d['read']:,} "
                   f"| {l['file']} | {l['write']:,} | {l['read']:,} |")
    return "\n".join(out)


def alt(result, metric):
    rows = result["rows"]
    n = faster(rows, metric)
    return (f"{metric.title()} speed on {result['hardware']}: Dolerite is faster than llama.cpp in {n} of {len(rows)} "
            f"cases, llama.cpp in {len(rows) - n}.")


def render(text, result):
    text = re.sub(f"{BEGIN}.*?{END}", lambda _: f"{BEGIN}\n{table(result)}\n{END}", text, flags=re.S)
    for metric in TITLES:
        text = re.sub(rf"!\[[^\]]*\](\((?:docs/)?img/speed-{metric}\.png\))",
                      lambda m: f"![{alt(result, metric)}]{m[1]}", text)
    return text


def stale():
    """The files that differ from the result file."""
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    bad = [p for p in PAGES if render((ROOT / p).read_text(encoding="utf-8"), result) != (ROOT / p).read_text(encoding="utf-8")]
    for metric in TITLES:
        path = ROOT / f"docs/img/speed-{metric}.json"
        if json.loads(path.read_text(encoding="utf-8")) != figure_data(metric):
            bad.append(str(path.relative_to(ROOT)))
    return bad


if __name__ == "__main__":
    if "--check" in sys.argv:
        bad = stale()
        if bad:
            sys.exit(f"differs from {RESULT.relative_to(ROOT)}: {', '.join(bad)}")
    else:
        result = json.loads(RESULT.read_text(encoding="utf-8"))
        for page in PAGES:
            path = ROOT / page
            path.write_text(render(path.read_text(encoding="utf-8"), result), encoding="utf-8")
