# Xing4.1 Flash

The `mladsa` adapter runs models of the DeepSeek V3.2 form (GGUF architecture `deepseek32`). Xing4.1 Flash is one of
them: 45 layers, 128 heads of MLA attention, a lightning indexer that selects 2,048 cells, 3 dense layers, and 256
sigmoid-routed experts with 8 in use and one shared expert.

## Pack

Make a pack from a GGUF:

```sh
python3 tools/convert/convert.py --gguf Xing4.1-Flash-00001-of-00004.gguf --out Xing4.1-Flash.basalt
```

The converter keeps the type of each tensor. It leaves out the MTP layer.

| Part | Types that the engine reads |
| --- | --- |
| Experts | the grouped kernel types, for example IQ2_XXS, IQ2_XS, IQ3_XXS, Q4_K, Q8_0 |
| Other matrices | F32, BF16 and the packed types of the decode product, for example Q8_0 |
| Per-head matrices (`attn_k_b`, `attn_v_b`) | F32, BF16, Q8_0 |
| Norms, router | F32 |

## Run

```sh
python3 serve/openai_server.py --model Xing4.1-Flash.basalt --max-context 32768
```

The card holds the dense tensors and as many experts as fit. The CPU computes the other experts from RAM.

The caches of the full context are allocated at start: 52 KiB per token for Xing4.1 Flash. The default context is
32,768 tokens.

## Limits

- One card and one conversation.
- No drafter and no checkpoints.
- A prompt is read in windows of 8 tokens. There is no prompt path for long prompts.
- No repetition penalties.
- Layer 0 must have an indexer. A layer without one uses the selection of the last layer that has one.

## Parity

`tools/convert/mladsa_tiny_gguf.py` makes a small random model with all the features of the architecture. The
`mladsa_parity` test compares each kernel with a double-precision CPU reference.
