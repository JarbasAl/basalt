# Ling 3.3 Flash
<!-- agent-hint
covers: how to pack and run Ling 3.3 Flash
source: src/models/glm5next
generated: no
verify: python3 tools/check_docs.py docs/models/ling-3-3-flash.md
see: glm-5-3-flash.md
-->

Ling 3.3 Flash, by [inclusionAI](https://huggingface.co/inclusionAI), is a text model with routed experts that Dolerite
runs from a pack made from a GGUF. This page gives the commands, the layers and the limits.

```sh
python3 tools/convert/convert.py --gguf Ling-3.3-flash-IQ3_M-00001-of-00006.gguf --out Ling-3.3-flash-IQ3_M.basalt
bin/basalt serve Ling-3.3-flash-IQ3_M.basalt --max-context 32768
```

Architecture id `glm5next`, file architecture `bailingmoe3`. It runs on the engine model of
[GLM-5.3-Flash](glm-5-3-flash.md). What it supports next to the others: [models](index.md).

## Layers

72 layers, hidden 4,096, 64 heads. Each layer is `x + attention(rms_norm(x))` then `x + ffn(rms_norm(x))`.

- 63 layers are KDA linear attention with full-rank gates and a convolution of 4 taps.
- 9 layers, every eighth, are sparse MLA with a pooled indexer. The heads have 128 dims that the key matrix takes and
  64 rotary dims (base 2e7). The indexer keys are rotary at the position of their pool. A sigmoid gate per head scales
  the output.
- The first 4 layers have a dense SwiGLU MLP (10,240 wide). The others have 512 experts and one shared expert.
- The router uses a sigmoid. The experts are 8 groups; a group scores the sum of its two best experts. The router
  keeps 4 groups and picks 8 experts in them, with normalized weights scaled by 2.5.
- Layers 64 to 71 have a SwiGLU limit of 10. The engine applies it to the gate before SiLU, and the release applies it
  after. At this limit the two results differ by less than 0.005 percent.

The caches are fp32. There are no hyper-connections and no next-n block.

## Pack

This fork publishes no pack. The first command above converts a GGUF, split or whole.

The converter keeps the file's tensors as they are. `tools/convert/bailingmoe3_tiny_gguf.py` writes a tiny random GGUF
of this architecture for a comparison with llama.cpp.

## Running

- The routed experts live in the expert tier: in RAM, with the copies the card has room for. The dense layers, the
  caches and the window scratch stay on the card.
- A prompt window leaves 512 MiB of device memory free beside its plan.

## Chat

The server renders the pack's chat template. Turns are `<role>ROLE</role>` text, closed by `<|role_end|>`. Thinking is
on by default; `enable_thinking` false turns it off, and there are no reasoning levels. Tools are called as
`<tool_call>NAME`, then `<arg_key>` and `<arg_value>` lines, then `</tool_call>`.

## Limits

- Text only.
- One conversation slot.
- One card. `--gpu-mode peer` accepts a second card, and Ling is not run on two cards.
- No drafter: `--spec 2` or more is turned off with a warning.
- With a 3-bit pack on an RTX 5090 with 96 GB of RAM, the engine writes 10 tokens per second and reads 190. Quality is
  not measured on the release weights: the engine is compared with a numpy forward of the authors' modeling file on a
  tiny random pack.

---
[← GLM-5.4](glm54.md) · [Home](../index.md) · [MiniMax M3.1 Flash →](minimax-m3-1-flash.md)
