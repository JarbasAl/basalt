# AGENTS.md

Dolerite is TigreGotico's fork of Basalt, a local inference engine for NVIDIA Blackwell GPUs (sm_120, and sm_121 on
Arm64) on Linux and Windows. The program, its commands and the `.basalt` file keep Basalt's names.

## Map

| Path | Content |
| :--- | :--- |
| `src/`, `include/` | the C++ and CUDA engine. A model's own code is in `src/models/<model>` |
| `serve/` | the Python server (OpenAI and Anthropic APIs) and the web console |
| `tools/` | converters, the quality suite and the repository checks |
| `data/flags.toml` | each flag, declared once |
| `docs/` | documentation, [index](docs/index.md) |

## Commands

```sh
cmake --workflow --preset release
uv sync --locked --group test
uv run python -m pytest -q
python3 tools/flags/gen.py
python3 docs/img/speed_table.py
```

[Building](docs/building.md) gives the CPU tests and the builds of selected models.

## Rules

[CONTRIBUTING.md](CONTRIBUTING.md) is Basalt's rulebook: scope, layering, one fast path, what each change must include,
benchmark hygiene, commit messages and docs. It applies here, with the exceptions below.

- Open a pull request against `dev` of `TigreGotico/dolerite`, as a draft. Report a problem in this repository.
- Never push to `dev` or `main`, and open no pull request against `main`.
- Each pull request needs an independent review before it merges.
- Commit messages and pull request titles are conventional commits. Use `feat:` only for a change that a user sees.
  This replaces Basalt's `area: what it does` style.
- Pull requests are squashed. A merge of Basalt's `main` into `dev` uses a merge commit.
- Basalt's limits on open pull requests and on stale labels do not run here. Its release and community workflows do
  not run here either.
- `tools/check_device_code.py` sets the device code limits of this fork. Raise one only with the time of a clean build
  before and after.
- Keep the text of a page that comes from Basalt. Change it only where it is false for Dolerite, because each merge
  of Basalt conflicts with a rewrite.
- A table of measured numbers comes from a file in `benchmarks/results/`. A script writes it.
- Design the end state first. Read similar code, and reuse or share what another model has.
- Do not propose features or improvements before testing them and checking the architecture.
- Sanity-check each result before you report it, and report an odd number with its suspected cause.
- Check the code, the docs and the results before you state a fact about the engine.
- Before you open a pull request, search the open ones and the issues for the same work.
- Claim an ABBA or a KLD check only when its run evidence is available and names the candidate and the baseline.
- Do not amend or force-push. Add new commits.
- Do not publish (a release, a Hugging Face repository) without the owner's approval.
- Do not write a tool that nobody asked for.
