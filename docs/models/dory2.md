# Dory 2.0 4B
<!-- agent-hint
covers: how to pack and run Dory 2.0 4B
source: src/models/dory2, data/flags.toml
generated: no
verify: python3 tools/check_docs.py docs/models/dory2.md
see: ../precision/dory2.md
-->

NVIDIA's Nemotron-Labs Dory 2.0 4B (OpenMDW-1.1): a small text model that runs its middle layers 1 to 4 times per token. More loops
take more time and give better answers. NVIDIA recommends 2 loops as a start. The other models: [models](index.md). Rounding and
accuracy: [precision](../precision/dory2.md). With another NVFP4 row kernel, the model's contributor measured that the
NVFP4 pack picks the same top token as NVIDIA's BF16 weights in 95% of the steps (mean KLD 0.019).

```sh
bin/basalt serve Dory-2.0-4B-NVFP4.basalt --loops 2 --max-context 32768
bin/basalt serve Dory-2.0-4B-NVFP4.basalt --loops 4 --loop-draft 7 --max-context 32768
bin/basalt serve Dory-2.0-4B-NVFP4.basalt --loops 2 --max-running 32 --max-context 4096
```

## Which file to choose

<!-- files:begin -->
**Short answer:** Take the one ready file and run it with 2 loops. Take 1 loop when speed matters more than score.

| File | Weights (bits per weight) | Size | Write, tokens/s | Read, tokens/s | Quality | Use it when |
| --- | --- | --- | --- | --- | --- | --- |
| [Dory-2.0-4B-NVFP4.basalt, 1 loop](https://huggingface.co/Dolerite-Models/Dory-2.0-4B-NVFP4-Basalt) | NVFP4 (4.5) / MXFP8 (8.25) / BF16 (16) | 3.5 GB | 446 | 10,129 | 71.4 | The only ready file. The release's own values, per matrix. `--loops` trades speed for quality. |
| The same file, 2 loops | NVFP4 (4.5) / MXFP8 (8.25) / BF16 (16) | 3.5 GB | 312 | 6,792 | 79.2 | Use it for most work. NVIDIA recommends it as a start. |
| The same file, 4 loops | NVFP4 (4.5) / MXFP8 (8.25) / BF16 (16) | 3.5 GB | 233 | 4,103 | 77.6 | The release's default count. The write speed is with loop drafting; without it, 194.5 tokens/s write and 4,101 read. Our test shows no gain over 2 loops. |

Measured by us on an RTX 5090 with 96 GB of RAM, in Dolerite (or in Basalt, which it is forked from) unless the cell names another engine. Write and read speeds are for one request. Quality is our test of 448 questions in ten sets, 0 to 100; one or two points are within its noise.
<!-- files:end -->

**In simple words.** There is one file, so you do not choose a size. You choose the loop count: each extra loop is like reading your own answer once more before you say it. It costs time. In our test 2 loops beat 1 loop, and 4 loops did not beat 2. There is no smaller file: the release already uses NVFP4 where it wants it, and the converter does not round again.

What the file types and bits mean: [choosing a file](../choosing-a-file.md).

## Pack

Ready pack: [Dory 2.0 4B, NVFP4](https://huggingface.co/Dolerite-Models/Dory-2.0-4B-NVFP4-Basalt). To build one, take NVIDIA's release,
[NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) or
[BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16):

```sh
python3 tools/convert/convert.py --checkpoint DIR --out Dory-2.0-4B-NVFP4.basalt
```

The NVFP4 release stores each matrix as NVFP4, MXFP8 or BF16. The converter keeps the release's values and does not round them again.

## Architecture

The `dory2` architecture (code in `src/models/dory2`) is dense and 3,072 wide. It has 14 input layers, 24 recurrent layers and 14
output layers. Each layer is a gated delta product (GDP), an attention or an MLP. The recurrent layers run once per loop, and each loop has
its own K/V cache and GDP state.

## Options

- `--loops N` sets the loop count, 1 to 4. The default is the release's count, 4. The count applies to the whole server.
- `--loop-draft N` lets the same weights draft up to N tokens (1 to 7) at 1 loop. The full model then checks them in one pass, so the
  text stays the same. It is off by default and needs 2 loops or more.
- `--gdp-state bf16` keeps the GDP state in bf16 between tokens. It is faster with many chats and changes the output
  ([cost](../precision/dory2.md#gdp-state-in-bf16)). The default is `fp32`.
- `--max-running N` runs up to 64 chats at once. Their rows share a pass. With more chats the total
  rises, but each chat gets slower.
- The K/V cache is fp16. The model takes no `--kv`.

The model runs on one card and reads text only. `<tool_call>` tools and thinking work as in the Qwen models.

## Memory

| Loops | Weights | K/V per context token | GDP state per chat |
| ---: | ---: | ---: | ---: |
| 2 | 3.23 GiB | 36 KiB | 31 MB |
| 4 | 3.23 GiB | 60 KiB | 51 MB |

With `--max-running`, each chat takes 1.9 MB (2 loops) or 3.1 MB (4 loops) more: with four or more chats, the engine logs a token's
change of the GDP state and writes the state every second token.

The engine allocates the K/V of the whole context at start, for each chat of `--max-running`. When the context does not fit, the engine does
not load the model and names the longest one that does. `basalt serve` stays up and answers requests with status 503.

## Server requests

A request uses the OpenAI or Anthropic form, as for the other models. `enable_thinking` in
`chat_template_kwargs` turns thinking off. `reasoning_effort` takes `none`, `low` and `medium`; higher values are the default.
`logit_bias` needs `--max-running 1`.

## Speed

The model's contributor measured these numbers, with a faster NVFP4 kernel for windows of 25 to 32 rows. This
build does not have that kernel, so it can be slower with 25 chats or more.

One 16 GB card at a 150 W limit, the NVFP4 pack, greedy, through `basalt serve`. Tokens per second while every chat writes,
100-token prompts:

| Chats | 2 loops | 2 loops, `--gdp-state bf16` | 4 loops | 4 loops, `--gdp-state bf16` |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 691 | 710 | 431 | 443 |
| 16 | 1,212 | 1,285 | 754 | 799 |
| 32 | 1,860 | 2,051 | 1,149 | 1,270 |
| 48 | 2,021 | 2,255 | 1,250 | 1,400 |
| 64 | 2,085 | 2,352 | 1,291 | 1,457 |

One chat, 256 tokens, median of 3 runs:

| Prompt | 2 loops | 2 loops, `--loop-draft 7` | 4 loops | 4 loops, `--loop-draft 7` |
| --- | ---: | ---: | ---: | ---: |
| short | 95.5 | 110.7 | 59.6 | 91.9 |
| 1,691 tokens | 93.7 | 107.1 | 58.4 | 82.5 |
| 8,994 tokens | 88.8 | 101.2 | 55.2 | 81.8 |

At 2 loops, the first token of an 8,994-token prompt comes after 3.0 s, and that of a 200,000-token prompt after 122 s. A prompt of
2,048 tokens or more takes turns with the chats that write.

## Not measured

Idle sleep, and the release's last-loop K/V mode, which the engine does not have.

---
[← Speed against llama.cpp](../benchmarks.md) · [Home](../index.md) · [Dory 2.0 precision →](../precision/dory2.md)
