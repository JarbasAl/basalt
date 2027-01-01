# What is Dolerite, and what is Basalt
<!-- agent-hint
covers: who builds Dolerite and Basalt, and the credits of the models
source: README.md, LICENSE, THIRD_PARTY_LICENSES
generated: no
verify: python3 tools/check_docs.py docs/about.md
see: index.md
-->

This page says what the engine is and who builds it. Dolerite is a fork of Basalt, and most of its code is Basalt.

Basalt is a local inference engine for large language models. Dolerite is TigreGotico's fork of Basalt that runs
[more models](fork.md). It runs mixture-of-experts and dense models on NVIDIA Blackwell GPUs (sm_120) on Linux and
Windows x64, and on the integrated Blackwell of the DGX Spark and the RTX Spark (Arm64, sm_121). What does not fit in
VRAM, the experts of a mixture-of-experts model, stays in system RAM. More GPUs can help as peers or as a layer split.
The server speaks the OpenAI and Anthropic APIs. It has a [web console](console.md) with live numbers, a request
monitor, a benchmark, and a chat with Salty, the assistant that reads the running server and these docs.

Each model is one `.basalt` file. [Models](models/index.md) lists them. To start, see the [quickstart](quickstart.md)
and [configuration](configuration/index.md).

## Who founded and builds Basalt

Basalt is a hobby project that Jesus Gulfo ([@jesdga95](https://github.com/jesdga95)) founded and builds with its
[contributors](https://github.com/jesdga95/basalt/graphs/contributors) and the community: people who send pull requests,
report issues, and share benchmark runs from their own cards ([community runs](community.md)). It started from the code
of [Strata](https://github.com/Niko1221/Strata), has since been almost entirely rewritten, and adapts work from other
open projects. `THIRD_PARTY_LICENSES` names them.

Basalt's code and releases are at [github.com/jesdga95/basalt](https://github.com/jesdga95/basalt), and its website is
[basaltllm.com](https://basaltllm.com). Basalt has a [Discord](https://discord.gg/HMakYWw9G6). It is Basalt's, and it
gives no support for Dolerite. Basalt's rules for contributions are in its
[CONTRIBUTING.md](https://github.com/jesdga95/basalt/blob/main/CONTRIBUTING.md). To support its author, use
[GitHub Sponsors](https://github.com/sponsors/jesdga95), [Ko-fi](https://ko-fi.com/jesdga) or
[PayPal](https://paypal.me/jesdga).

## Who builds Dolerite

TigreGotico maintains Dolerite at [github.com/TigreGotico/dolerite](https://github.com/TigreGotico/dolerite). Basalt's
authors do not support it. [The fork](fork.md#what-dolerite-adds) names the origin of each change.

Dolerite is free and open source, under the MIT licence.

## Model credits

Each model has the licence on its card.

- [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai),
  [Tencent](https://huggingface.co/tencent) (Hy4.1-flash and Hy4-flash), Thinking Machines Lab (Inkling 2 Mini),
  [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4),
  [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano and Flash) and [Meta](https://huggingface.co/meta-models)
  (Muse Glimmer 1.5).
- The models that only Dolerite has: [RecursiveSI](https://huggingface.co/RecursiveSI) (Flint 1.1),
  [NVIDIA](https://huggingface.co/nvidia) (Nemotron 3 and Dory 2.0), [StepFun](https://huggingface.co/stepfun-ai)
  (Step 3.7 Flash and Step 5 Preview), [inclusionAI](https://huggingface.co/inclusionAI) (Ling 3.3 Flash), [Amazon](https://huggingface.co/Amazon-FMR) (Ergo),
  [MiniMax](https://huggingface.co/MiniMaxAI) (MiniMax M3.1 Flash), [Z.ai](https://huggingface.co/zai-org) (GLM-5.4)
  and [XingChen-AGI](https://huggingface.co/XingChen-AGI) (Xing4.1 Flash).
- [Unsloth](https://huggingface.co/unsloth)'s GGUFs and [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints.
- [Xylolabs](https://huggingface.co/Xylolabs)' GGUF, the source of the 2-bit experts in the ready Mistral 5 Flash pack.
- [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0) and
  [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

---
[← Xing4.1 Flash](models/xing41.md) · [Home](index.md)
