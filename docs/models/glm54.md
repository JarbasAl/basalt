# GLM-5.4

The `mladsa` adapter also runs GLM-5.4 (GGUF architecture `glm-loop`). This page first says what the model computes.
The source is `src/models/glm-dsa.cpp` of llama.cpp and the metadata of `Xylolabs/GLM-5.4-GGUF` (`IQ2_M`).

## Model

| Property | Value |
| --- | --- |
| Layers with weights | 78, width 6,144, 154,880 tokens |
| Attention | MLA, 64 heads, q_lora 2,048, KV latent 512, query and key 192 + 64 rotated, value 256 |
| Rope | frequency base 8,000,000, no scaling, rotation of consecutive dimensions |
| Indexer | 32 heads of 128, top 2,048, on 21 layers: 0, 1, 2 and then each fourth layer (6, 10, ... 74) |
| MLP | layers 0 to 2 dense (12,288); the others 256 experts top 8 of 2,048, sigmoid gate with bias, weights normalized and scaled by 2.5, one shared expert |
| Loop | layers 26 to 53 run two times, with a window of 128 |

A layer without an indexer uses the selection of the last layer that has one. The indexer rotates the first 64
dimensions of its query and key in consecutive pairs. The Xing4.1 Flash indexer rotates dimension `i` with `i + 32`.

## Loop

The pass visits 106 layers: layers 0 to 25, then layers 26 to 53 (cycle 1), then layers 26 to 53 again (cycle 2),
then layers 54 to 77. Cycle 2 uses the weights of cycle 1. The positions and the rope are the same in both cycles.

**Gate.** Before each cycle, the model keeps the input `x` of the cycle. It computes one number per token:
`b = sigmoid(w · rms_norm(x) + c)`. The RMS norm has no weight and an epsilon of the FP32 machine epsilon. Each cycle
has its own `w` and `c` (`loop_gate_0`, `loop_gate_1`). After the last layer of the cycle, the hidden state is
`x + b (y - x)`, where `y` is the output of that layer.

**Caches.** Each of the 78 layers has a cache of its KV latent and rotated key dimensions. Cycle 2 has 28 caches more.
Cycle 2 writes only those. The 21 indexer key caches are written by the first visit of a layer only.

**Selection.** Cycle 2 does not run the indexer. Each layer of cycle 2 uses the selection that the same layer used
in cycle 1. Layers 26 and 54 have an indexer, thus no layer takes a selection from the other side of a cycle.

**Attention in cycle 2.** The query of a token attends two sets of cells in one softmax:

1. the selected cells of the cache that cycle 1 wrote for this layer;
2. the last 128 cells of the cache of cycle 2 for this layer, up to and with the token's own position.

A position that is in both sets counts two times, with different keys and values. The value of a cell is its latent.
