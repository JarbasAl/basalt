# Build and run Dolerite
<!-- agent-hint
covers: how to build Dolerite, check it, load a model and send a first message
source: CMakePresets.json, Dockerfile, serve/doctor.py
generated: no
verify: python3 tools/check_docs.py docs/quickstart.md
see: fork.md
-->

This page takes one Blackwell GPU from a clone to a first chat, on the host or in Docker.

## Example

```sh
git clone -b dev https://github.com/TigreGotico/dolerite
cd dolerite
cmake --workflow --preset release       # default models: bin/basalt, bin/basalt-bench, bin/basalt-vision, and .venv
bin/basalt doctor
```

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903 or newer x64, with an NVIDIA Blackwell GPU (compute capability 12.0).
- Or a DGX Spark or another GB10 machine: Linux Arm64 with its integrated Blackwell GPU (12.1) ([Arm64](arm64.md)).
- Or an RTX Spark laptop: Windows on Arm with the N1X's integrated Blackwell GPU (12.1) and CUDA 13.4 or newer
  ([Arm64](arm64.md#windows-on-arm)).
- An R580 or newer NVIDIA driver on x64 and on Linux Arm64. Windows Arm64 needs R616 or newer.
- The CUDA 13 toolkit, which includes cuBLAS. CMake 3.30 or newer for presets, or 3.24 or newer for a
  [manual configuration](building.md). GCC 13 or newer on Linux, MSVC 19.44 or newer on Windows.
- The preset uses Ninja on Linux, and Visual Studio 2022 or newer with the C++ workload on Windows.
- Enough memory for the model: see [sizing](metrics.md) and [GPU placement](configuration/gpus.md) before you download
  a pack.

The main GPU must be a Blackwell GPU. A build with `-DPEER_ADA=ON` or `-DPEER_AMPERE=ON` lets
[an older card](configuration/gpus.md#an-older-peer-card) hold experts for selected models.

## Build from source

Use the commands of the example. The release preset creates `.venv` and fetches uv if the machine has none.
[Building](building.md#building-only-some-models) tells you how to select models, and how to build the deprecated
Qwen3.6-35B-A3B with `-DBASALT_MODELS=qwen35moe`.

Dolerite has no releases and no container images. Basalt's releases do not hold Dolerite's changes.

## Check the installation

Run `bin/basalt doctor`, in PowerShell `.\bin\basalt.exe doctor`. It checks the driver, the GPU, cuBLAS and the Python
packages, and it warns if FFmpeg is missing. For a missing library, see [platforms](platforms.md).

## Load Qwen4

This example uses one Blackwell card. Download the [Qwen4 NVFP4 pack](models/qwen4-35b-a3b.md) with
[uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

`uv tool run` runs the Hugging Face CLI in a separate Python environment. If CMake fetched uv during the build, replace
`uv` with the path that the configure output prints after `made by`. Quote the path if it contains spaces. In PowerShell,
use `& "<path-to-uv.exe>" tool run ...`.

Save this as `basalt_config.json` in the repository folder. A relative path starts at the folder of the configuration
file. For Docker, save it as `appdata/basalt/basalt_config.json` and set `model` to
`/models/Qwen4-35B-A3B-NVFP4.basalt`.

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

## Start the server

Check the [configuration](configuration/config-check.md), then start. In PowerShell, use `.\bin\basalt.exe` in both
commands.

```sh
bin/basalt config check basalt_config.json
bin/basalt serve --config basalt_config.json
```

## Docker

Install Docker and the NVIDIA container runtime on the host. Build the image from a clean checkout, before you add local
configuration or secrets. The image includes the Python environment, cuBLAS and the FFmpeg libraries.

```sh
git clone -b dev https://github.com/TigreGotico/dolerite
cd dolerite
docker build -t basalt .
mkdir -p appdata/basalt models
```

To build the Qwen4 and Flash-Next adapter only, add `--build-arg BASALT_MODELS=qwen4exp` before the final dot. Make sure
that UID 1000 can write to `appdata/basalt` (mounted at `/data`) and can read the pack under `models/`. See
[container permissions](platforms.md#container-image) and [hardened deployment](platforms.md#hardened-deployment).

```sh
docker run --rm -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models:ro" \
  --entrypoint basalt basalt config check /data/basalt_config.json

docker run --rm --runtime=nvidia \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -v "$PWD/appdata/basalt:/data" \
  -v "$PWD/models:/models:ro" \
  -p 127.0.0.1:8080:8080 \
  basalt
```

## Try a chat

The server answers <http://127.0.0.1:8080/health> while the weights load. Wait for `"loaded": true`. Then open the
[web console](console.md) at <http://127.0.0.1:8080>, or use a second terminal:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell:

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

![The web console while a reply streams](img/frontend.webp)

The server's API reference is at `/openapi.json`, as Swagger UI at `/docs` and as ReDoc at `/redoc` ([API](api.md)).
For other context sizes and more GPUs, see [configuration](configuration/index.md) and
[examples](configuration/examples.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B, Muse Glimmer 1.5 and the opt-in Qwen3.6-35B-A3B take video. Start with
`--vision` (`--vision dynamic` for Muse Glimmer) and install the FFmpeg libraries on a native installation. See
[video requests and limits](running.md#video).

## Smaller packs

An STQ-Trellis pack stores weights at lower bit rates and uses less memory. [Precision](precision/index.md) compares
pack sizes and quality against BF16, for example for [DeepSeek](precision/deepseek41.md#1214-stq-packs) and
[ERNIE 5.5](precision/ernie55.md).

---
[Home](index.md) · [The fork →](fork.md)
