# Choosing a file

<!-- agent-hint
covers: what quantization is, what each file format name means and how to pick a model file
source: tools/gguf_reader.py, tools/model_files_table.py, docs/models/files.json
generated: no
verify: python3 tools/model_files_table.py --check
see: models/index.md, precision/index.md
-->

Each model guide has a section "Which file to choose" with the files of that model. This page gives the words that those
sections use.

## What a smaller file costs

A model is a long list of numbers, called weights. A smaller file stores each number with fewer bits, so it keeps the
number less exactly. This is quantization.

A 4-bit code has 16 possible values, and each small block of numbers has its own scale for them. It is a little like a
photo saved with fewer colours: you rarely see the difference. A 2-bit file has about 4 values to choose from. The
picture is still clear, but small details go, and the model makes more mistakes in long or exact work.

A smaller file needs less disk, less RAM and less card memory. It is not always faster: the speed depends on the format
too. Each guide gives the speed that we measured.

## Format names

"Bits per weight" comes from the format: the bytes of one block times 8, divided by the numbers in the block. The bits
of a whole file differ, because a file stores some parts in other formats.

| Name | Bits per weight | What it is |
| :--- | ---: | :--- |
| BF16 | 16 | A 16-bit float: the form in which most models are released. |
| Q8_0 | 8.5 | 8-bit integers with one scale for 32 numbers. Very close to the original. |
| MXFP8 | 8.25 | 8-bit floats with a power-of-two scale for 32 numbers, which NVIDIA cards multiply directly. |
| Q6_K | 6.56 | llama.cpp's 6-bit format with scales for small groups. |
| Q5_K | 5.5 | The same family with 5 bits. |
| Q4_K | 4.5 | The same family with 4 bits. Q4_K_M and Q2_K_XL name mixes that give some parts more bits. |
| NVFP4 | 4.5 | NVIDIA's 4-bit float with a scale for 16 numbers. Blackwell cards multiply it directly. |
| IQ4_NL | 4.5 | 4-bit codes for values that are not evenly spaced. |
| IQ4_XS | 4.25 | IQ4_NL with smaller scales. |
| MXFP4 | 4.25 | A 4-bit float with a power-of-two scale for 32 numbers, an open industry format. |
| Q3_K | 3.44 | The 3-bit member of the llama.cpp K family. |
| IQ3_S, IQ3_XXS | 3.44, 3.06 | llama.cpp's 3-bit codebook formats: a group of numbers shares one code from a fixed list. |
| Q2_K, Q2_0 | 2.63, 2.25 | 2-bit formats with scales for small groups. |
| IQ2_S, IQ2_XS, IQ2_XXS | 2.56, 2.31, 2.06 | 2-bit codebook formats. |
| IQ1_M, IQ1_S | 1.75, 1.56 | Codebook formats below 2 bits. The roughest files. |
| UD (Unsloth) | mixed | Unsloth's GGUF mixes, which give the sensitive tensors more bits than the name says. |
| x.y bpw (Ora) | x.y | Ora Computing's GGUFs. The number is their average bits per weight. |
| QUASAR | 4.5 | NVFP4 weights of a model that was trained again to lose less from the rounding. |
| STQ | 1.5 to 4 | A trellis code of community packs that gives each expert its own number of bits. |

## Why a model can be larger than the card

A mixture-of-experts model has many small parts, called experts, and uses only a few of them for each word. The engine
keeps the busiest experts on the card and the others in system RAM, or reads them from the SSD. RAM and SSD are slower
than card memory, so the model writes more slowly. The file is the same, so this does not lower its quality by itself.

A dense model uses all its numbers for each word. Its file, and the memory for the conversation, must fit on the card or
on several cards.

## How to decide

1. Find the card memory. A dense model must fit there. A mixture-of-experts model needs room for its dense parts and its
   conversation memory.
2. Find the RAM. The experts that do not fit on the card should fit in RAM. If they do not, they come from the SSD, which
   is much slower.
3. Among the files that fit, take the one with the best quality.
4. Then compare speed, and test the file on your own task.

Our rule from what we measured: about 4 bits loses little. 3 bits is usually a good trade. At 2 bits and below, test your
own task before you trust the file. The rule has exceptions: one 2-bit Muse Glimmer GGUF scored above the 4-bit file in
llama.cpp, within a small test.

## The numbers in the tables

"Write" is the generation of a reply. "Read" is the processing of a prompt. "KLD" is the distance of a file's next-word
choices from a reference model: lower is closer. Compare KLD only between files of one model. "not measured" means that
nobody in this fork measured that value, and "not recorded" that this repository does not give it.

---
[← Benchmarks](benchmarks.md) · [Home](index.md) · [Models →](models/index.md)
