<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/dolerite-lockup-dark.svg"><img src="assets/dolerite-lockup-light.svg" alt="Dolerite" width="480"></picture></p>

# Dolerite
<!-- agent-hint
covers: what Dolerite is, how to build and run it, which models it runs
source: CMakePresets.json, data/flags.toml, cmake/models.cmake, benchmarks/results/speed-rtx5090.json
generated: the speed figure's alt text, by docs/img/speed_table.py
verify: python3 tools/check_docs.py README.md && python3 docs/img/speed_table.py --check
see: docs/index.md
-->

Dolerite is a local inference engine for large language models on NVIDIA Blackwell GPUs. It is for people who run big
models on their own computer. What does not fit on the card stays in system RAM. The server speaks the OpenAI and
Anthropic APIs and has a [web console](docs/console.md).

Dolerite is TigreGotico's fork of [Basalt](https://github.com/jesdga95/basalt) by Jesus Gulfo
([@jesdga95](https://github.com/jesdga95)) and the
[Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors). It runs [more models](docs/fork.md).
Basalt's authors do not support this fork. Report a problem in
[this repository's issues](https://github.com/TigreGotico/dolerite/issues).

The program, its commands, the `.basalt` file format and its extension keep Basalt's names.

![Write speed on NVIDIA RTX 5090 (32 GB), 96 GB RAM: Dolerite is faster than llama.cpp in 21 of 27 cases, llama.cpp in 6.](docs/img/speed-write.png)

[Benchmarks](docs/benchmarks.md) gives the method, the read speed and each number.

## Requirements

- An NVIDIA Blackwell GPU: compute capability 12.0 on Linux or Windows x64, or the integrated 12.1 GPU of an
  [Arm64 machine](docs/arm64.md). [Platforms](docs/platforms.md) gives the driver versions.
- The CUDA 13 toolkit, CMake 3.30 or newer, and GCC 13 or newer on Linux or MSVC 19.44 or newer on Windows.
- Disk space and memory for the model ([sizing](docs/metrics.md)).

## Install

Dolerite has no releases and no container images. Basalt's releases do not hold Dolerite's changes. Build from source:

```sh
git clone -b dev https://github.com/TigreGotico/dolerite
cd dolerite
cmake --workflow --preset release
```

## Quickstart

Download a pack. This needs [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

Save this as `basalt_config.json` in the repository folder:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

Start the server, then send a message from a second terminal:

```sh
bin/basalt serve --config basalt_config.json
```

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

The full [quickstart](docs/quickstart.md) covers the installation check, PowerShell, Docker and video.

## Models

| Model | Context | Drafter | Images | Pack |
|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [1214](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt), [1017](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) |
| [Qwen3.6-35B-A3B (deprecated, opt-in)](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) |
| [Hy4.1-flash](docs/models/hy41-flash.md) | 1M | DFly2.1 | yes | [NVFP4](https://huggingface.co/jesdga/Hy4.1-flash-Basalt), [standard Q6_K/Q5_K conversion](docs/models/hy41-flash.md#convert-from-bf16), or [community STQ](docs/models/hy41-flash.md#community-stq-packs) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs), [STQ](docs/models/hy4-flash.md#community-stq-packs)) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) ([STQ](docs/models/ernie55.md#community-stq-packs)) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) |
| [Flint 1.1](docs/models/flint.md) | 262K | none | no | [convert from the release's GGUF](docs/models/flint.md#pack) |
| [Step 3.7 Flash](docs/models/step-3-7-flash.md) | 262K | none | no | [convert from a GGUF](docs/models/step-3-7-flash.md#pack) |
| [Amazon Ergo](docs/models/ergo.md) | 1M | none | no | [convert from a GGUF](docs/models/ergo.md#pack) |
| [Step 5 Preview](docs/models/step-5-preview.md) | 262K | none | no | [convert from a GGUF](docs/models/step-5-preview.md#pack) |
| [MiniMax M3.1 Flash](docs/models/minimax-m3-1-flash.md) | 1M | none | no | [convert from a GGUF](docs/models/minimax-m3-1-flash.md#pack) |
| [Nemotron 3](docs/models/nemotron-3.md) | 262K | MTP, off by default | no | [convert from NVIDIA's checkpoint](docs/models/nemotron-3.md#pack) |
| [Xing4.1 Flash](docs/models/xing41.md) | 1M | none | no | [convert from a GGUF](docs/models/xing41.md#pack) |
| [GLM-5.4](docs/models/glm54.md) | 1M | none | no | [convert from a GGUF](docs/models/glm54.md#pack) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) |
| [Dory 2.0 4B](docs/models/dory2.md) | 262K | its own weights at 1 loop, off by default | no | [convert from NVIDIA's release](docs/models/dory2.md#pack) |

Each model reads documents (PDF, text). Its drafter is on by default unless the table says otherwise.
The [model guide](docs/models/index.md) gives the GPU layouts and the context limits.
Ready packs from this fork: [Mistral 5 Flash, 2-bit experts](https://huggingface.co/Jarbas/Mistral-5-Flash-IQ2_XXS-Basalt)
and [Flint 1.1, NVFP4](https://huggingface.co/Jarbas/Flint-v1.1-NVFP4-Basalt).

## Documentation

| Page | What you get there |
| :--- | :--- |
| [Documentation index](docs/index.md) | every page |
| [Quickstart](docs/quickstart.md) | build, check, first chat, Docker |
| [The fork](docs/fork.md) | what Dolerite adds and how it follows Basalt |
| [Benchmarks](docs/benchmarks.md) | speed against llama.cpp |
| [Configuration](docs/configuration/index.md) | each setting |
| [Building](docs/building.md) | tests and builds of selected models |
| [AGENTS.md](AGENTS.md) and [CONTRIBUTING.md](CONTRIBUTING.md) | rules to change the code |

## Credits

Dolerite is built on [Basalt](https://github.com/jesdga95/basalt). To support its author, use
[Basalt's sponsor page](https://github.com/sponsors/jesdga95).

- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started;
  [Infernix](https://github.com/Wallawalla47/Infernix) (Ian Ranson and contributors, Apache-2.0), whose kernels are
  adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT); and
  [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert kernels
  are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Salty:** the animated Salty in the chat is [Cobble](https://github.com/DumiFlex/pixel-mascots), drawn by
  [DumiFlex](https://github.com/DumiFlex) (MIT).
- **Models:** [model credits](docs/about.md#model-credits).

## Licence

MIT, see [LICENSE](LICENSE).
