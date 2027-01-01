"""The fork's own pages agree with the tree, and the speed table and figures with the result file."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "docs/img"), str(ROOT / "tools")]

import check_docs  # noqa: E402
import speed_table  # noqa: E402

PAGES = ["README.md", "AGENTS.md"]
PAGES += [f"docs/{p}.md" for p in ("index", "quickstart", "fork", "benchmarks", "about", "install", "platforms", "building",
                                 "models/index")]
PAGES += [f"docs/models/{m}.md" for m in ("dory2", "ergo", "flint", "glm54", "ling-3-3-flash", "minimax-m3-1-flash", "nemotron-3",
                                         "step-3-7-flash", "step-5-preview", "xing41")]
PAGES += [f"docs/precision/{m}.md" for m in ("dory2", "flint", "nemotron-3")]


def test_pages():
    assert [f"{page}: {p}" for page in PAGES for p in check_docs.problems(ROOT / page)] == []


def test_speed_follows_the_result_file():
    assert speed_table.stale() == []
