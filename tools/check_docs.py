#!/usr/bin/env python3
"""Checks documentation pages against the tree.

    python3 tools/check_docs.py PAGE...

Relative links and anchors resolve, paths in backticks exist, JSON blocks parse, and the shell blocks name flags,
tools, presets and the clone address that this repository has. docs/index.md also reaches every page under docs/.
"""
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"^```(\w*)\n(.*?)^```", re.M | re.S)
LINK = re.compile(r"\]\(([^)\s]+)\)|(?:src|srcset)=\"([^\"]+)\"")
FLAG = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")


def anchors(path):
    seen, out = {}, set()
    for head in re.findall(r"^#{1,6} +(.+?)\s*$", FENCE.sub("", path.read_text(encoding="utf-8")), re.M):
        slug = re.sub(r"[^\w\- ]", "", re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", head).lower()).replace(" ", "-")
        n = seen.get(slug, 0)
        seen[slug] = n + 1
        out.add(f"{slug}-{n}" if n else slug)
    return out


def links(path):
    """(link, target file, anchor) of each relative link of a page."""
    text = re.sub(r"`[^`\n]*`", "", FENCE.sub("", path.read_text(encoding="utf-8")))
    for match in LINK.finditer(text):
        link = match[1] or match[2]
        if not re.match(r"[a-z]+:", link):
            name, _, anchor = link.partition("#")
            yield link, (path.parent / name).resolve() if name else path, anchor


def engine_flags():
    table = tomllib.loads((ROOT / "data/flags.toml").read_text(encoding="utf-8"))
    return {f"--{name}" for section in table.values() for name in section}


def shell_problems(block):
    names = dict(re.findall(r"^(\w+)=(\S+)$", block, re.M))
    for line in block.replace("\\\n", " ").splitlines():
        line = re.sub(r"\$(\w+)", lambda m: names.get(m[1], m[0]), line.split(" #")[0])
        words = line.split()
        if not words:
            continue
        if re.fullmatch(r"(\./|\.\\)?bin[/\\]basalt(-bench)?(\.exe)?", words[0]):
            yield from (f"unknown flag {f}" for f in FLAG.findall(line) if f not in engine_flags())
        elif words[0] in ("python", "python3") and words[1].startswith("tools/"):
            script = ROOT / words[1]
            if not script.is_file():
                yield f"no such tool {words[1]}"
                continue
            source = "".join(p.read_text(encoding="utf-8") for p in script.parent.glob("*.py"))
            yield from (f"unknown flag {f}" for f in FLAG.findall(re.sub(r"([\"']).*?\1", "", line)) if f'"{f}"' not in source)
        elif words[:2] == ["git", "clone"] and "https://github.com/TigreGotico/dolerite" not in words:
            yield f"clone of another repository: {line}"
        elif words[:3] == ["cmake", "--workflow", "--preset"]:
            presets = json.loads((ROOT / "CMakePresets.json").read_text(encoding="utf-8"))["workflowPresets"]
            if words[3] not in {p["name"] for p in presets}:
                yield f"no workflow preset {words[3]}"


def problems(page):
    text = page.read_text(encoding="utf-8")
    for link, target, anchor in links(page):
        if not target.exists():
            yield f"broken link {link}"
        elif anchor and target.suffix == ".md" and anchor not in anchors(target):
            yield f"no anchor {link}"
    for lang, block in FENCE.findall(text):
        if lang in ("sh", "bash", "powershell"):
            yield from shell_problems(block)
        elif lang == "json":
            try:
                json.loads(block)
            except ValueError as error:
                yield f"JSON block: {error}"
    for name in re.findall(r"`((?:tools|src|data|serve|benchmarks)/[\w./-]+)`", text):
        if not (ROOT / name).exists():
            yield f"no such path {name}"
    if page == ROOT / "docs/index.md":
        reached, queue = {page}, [page]
        while queue:
            for _, target, _ in links(queue.pop()):
                if target.suffix == ".md" and target.is_file() and target not in reached:
                    reached.add(target)
                    queue.append(target)
        for lost in sorted(set((ROOT / "docs").rglob("*.md")) - reached):
            yield f"not reachable: {lost.relative_to(ROOT)}"


def main(argv):
    found = [f"{name}: {p}" for name in argv for p in problems(ROOT / name)]
    print("\n".join(found) if found else f"{len(argv)} pages checked", file=sys.stderr if found else sys.stdout)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
