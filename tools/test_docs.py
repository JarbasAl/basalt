"""The fork's own pages agree with the tree, and the speed table and figures with the result file."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "docs/img"), str(ROOT / "tools")]

import check_docs  # noqa: E402
import speed_table  # noqa: E402

PAGES = ["docs/install.md", "docs/platforms.md", "docs/models/index.md", "README.md", "AGENTS.md", "docs/index.md", "docs/quickstart.md", "docs/fork.md", "docs/benchmarks.md", "docs/about.md"]
PAGES += [f"docs/models/{m}.md" for m in ("dory2", "ergo", "flint", "glm54", "minimax-m3-1-flash", "nemotron-3",
                                         "step-3-7-flash", "step-5-preview", "xing41")]
PAGES += [f"docs/precision/{m}.md" for m in ("dory2", "flint", "nemotron-3")]


def test_pages():
    assert [f"{page}: {p}" for page in PAGES for p in check_docs.problems(ROOT / page)] == []


def test_speed_follows_the_result_file():
    assert speed_table.stale() == []
