# Qwen3.6-35B-A3B

**Qwen3.6-35B-A3B is deprecated.** Default builds include its successor [Qwen4-35B-A3B](qwen4-35b-a3b.md).
To run an existing Qwen3.6-35B-A3B pack, [build from source](../building.md#building-only-some-models) with `-DBASALT_MODELS=qwen35moe`.

A mixture-of-experts model built on the Qwen3.5/3.6 hybrid stack (`qwen35moe`). Runs on one Blackwell GPU with the same command as any model: `basalt serve PACK`. What it supports next to the others: [models](index.md). Rounding and quality: [precision](../precision/qwen36-35b-a3b.md).

## Which file to choose

<!-- files:begin -->
**Short answer:** Take the one file for old setups. For new work take [Qwen4-35B-A3B](qwen4-35b-a3b.md).

| File | Experts (bits per weight) | Other weights | Size | Use it when |
| --- | --- | --- | --- | --- |
| [Qwen3.6-35B-A3B-NVFP4.basalt](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | NVFP4 (4.5) | Q8_0 (8.5) / BF16 (16) | 22.6 GB | The only file. Use Qwen4-35B-A3B for new work. |
<!-- files:end -->

**In simple words.** There is one file, with 4-bit experts. No smaller or larger one is published, and the model is deprecated. Take the Qwen4 file for new work.

What the file types and bits mean: [choosing a file](../choosing-a-file.md).

## Pack

One `.basalt` file (21.1 GiB) converted from the official BF16 checkpoint ([Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), Apache-2.0), with routed experts rounded to 4-bit NVFP4 on the GPU and the MTP drafter included:

- Download: [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) (`hf download jesdga/Qwen3.6-35B-A3B-Basalt Qwen3.6-35B-A3B-NVFP4.basalt --local-dir models`).
- Build from a BF16 checkpoint: [model file](../model-file/qwen36-35b-a3b.md).

For a `qwen35moe` checkpoint without a next-token head, the converter accepts a missing or zero `mtp_num_hidden_layers` when there are no `mtp.*` weights. The resulting pack has no MTP drafter.

## Architecture

The `qwen35moe` architecture: 40 layers (30 gated delta-net, 10 gated attention), hidden size 2,048, 32 value heads, and 256 routed experts per layer (top-8 active) plus one shared expert. It shares the GDN, attention, tokenizer, chat dialect, and vision stack with `qwen35`, adding GPU-resident NVFP4 routed-expert FFN kernels for decode and prefill.

## Memory and cards

- **Single card only:** multi-GPU (`peer` and `split`) is refused. A pack that fits keeps all weights and routed experts on the card (this pack: 21.1 GiB).
- **Experts in RAM:** see [below](#experts-off-the-card).
- **Context:** `--max-context`, default 8,192, up to 262,144 (past it with `--rope-scaling yarn --rope-scale F`). Supports `--kv fp16` (default), `--kv int8`, `--kv nvfp4` and the experimental `--kv k8v5` (9.1 KiB per position over the 10 attention layers against int8's 10.3; one card, not with `--kv-resident`).
- **Slots:** one request runs at a time unless `--max-running N` asks for up to 64, each slot's cells and recurrent state from the
  KV pool while it holds a conversation ([running](../running.md#concurrent-requests)).

## Experts off the card

The `qwen35moe` family also runs a pack whose routed experts are not on the card. The start plans every expert on the card first. When that plan needs more card memory than is free (for the experts, the context, the slots or the workspace), the experts stay off the card and one conversation runs. The log gives the reason. The start is refused when one conversation of the whole `--max-context` does not fit that way either. `--expert-cache N` or `--resident-budget-gib N` forces the experts off the card.

- The experts are in card slots, in page-locked RAM and, when RAM is short, in the pack file. The CPU computes the experts that are not on the card and do not cross the bus.
- The dense weights, the MTP drafter and its experts stay on the card.
- One conversation runs at a time, and its K/V for the whole `--max-context` is allocated at start. `--max-running` is an upper limit.
- A `--kv-pool` floor of more than one conversation is refused.
- `--gpu-plan` gives no memory figures for such a start.
- Drafting works. With `--diag-tier-frozen`, a drafted run and a plain run give the same tokens.
- A prompt gives the same bits as on a start with all experts on the card. A decoded token agrees only closely: the CPU rounds its experts differently.
- A decode window runs from the host, not from a captured graph, so it is slower than with all experts on the card.


On by default with the pack's MTP drafter (`--spec` default 8; `--spec 0` turns it off). Draft steps run as CUDA graphs, and the draft head scores a reduced candidate vocabulary. Output is bitwise identical to plain decoding.

## Speed

`basalt-bench --seed 1 -r 2` on an RTX 5090 at 400 W, `--kv int8`, the pack's MTP drafter at its default:

| Test | tok/s | Draft acceptance | Tokens per draft |
| --- | ---: | ---: | ---: |
| Prompt read, 16K tokens | 25,517 | | |
| Decode, conversation | 544 | 68.3% | 2.14 |
| Decode, structured output | 1,005 | 98.3% | 6.41 |
| Decode, prose | 503 | 62.3% | 1.94 |
