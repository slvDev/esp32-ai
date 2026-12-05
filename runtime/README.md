# Using the runtime in your own app

`llm.h` runs a model exported by `research/tinystories/export.py` on any chip with a C
compiler. On the ESP32-S3, `llm_s3.h` and `llm_s3_dot.S` add the chip's vector
instructions. This page covers what each piece does, what it costs and what it gains.

All numbers below were measured on an M5Stack CoreS3 (ESP32-S3, quad PSRAM) running
[Bard Lite](https://github.com/justinmclean/esp32-bard-lite)'s model: 96 wide, 6 layers,
4 heads, 2,048-token vocabulary, 256-token context. Times are model time per token,
averaged over all 256 positions, with no screen drawing.

| Build | ms/token |
|---|---|
| `llm.h` alone, as the apps shipped (over a 200-token scene) | 95 |
| `llm_s3.h` kernels, float attention cache, one core | 61.8 |
| + quantised attention cache (`LLM_KV_QUANT`) | 53.0 |
| + second core | 50.2 |
| + 176 KB of weights in internal RAM | 44.2 |

The four `llm_s3.h` builds chose the same tokens, greedily, over all 256 positions.

## The basic loop

```c
#include "llm.h"

Model model;
Scratch s;                       // fill in the buffers: see loadModel() in any of the apps
llm_load(model_bytes, &model);   // model_bytes: the exported model.bin, mapped from flash

llm_forward(&model, token, pos, &s);   // s.logits now holds the next-token scores
```

## On the ESP32-S3

```c
#include "llm_s3.h"     // before llm.h when LLM_KV_QUANT is defined
#include "llm.h"

llm_load(model_bytes, &model);
// ... allocate Scratch as usual ...
int n = llm_s3_init(&model, NULL, 1, 96 * 1024);
if (n < 0) { /* the hooks are untouched: the scalar code still runs, just slower */ }
```

`llm_s3_init(model, alloc, dual_core, sram_bytes)`:

- **`alloc`** returns 16-byte aligned memory for the repacked weights. `NULL` uses PSRAM.
- **`dual_core`** starts a worker task on core 0 that takes half the rows of every matvec
  of 128 rows or more, and half the attention heads with `LLM_KV_QUANT`.
- **`sram_bytes`** lets that many bytes of weights go in internal RAM, which is faster than
  PSRAM. Every weight is read once per token, so each byte moved saves the same: about
  1 ms per token for every 32 KB on Bard's model. Leave the app the internal RAM it needs
  for itself. Bard Lite ran normally with 176 KB moved and 41 KB left.

At start-up it repacks every weight into the kernels' layout and runs every row of every
tensor once through both the vector path and the scalar code, comparing them bit for
bit. If anything differs it returns `LLM_S3_SELFTEST_FAILED` and leaves the model alone.

The output is identical to `llm.h` built with `LLM_INT8_ACT`, which rounds each matvec's
input to 8 bits. That differs slightly from the default float path, but the effect is too
small to matter: held-out loss moved by under 0.001 nats on Bard Lite's and Recipe
Maker's models.

Any width works, and any 4-bit group size that is a multiple of 32. Widths of 96 and 128
have their own faster kernels, credited to
[msb-msb/esp32-ai](https://github.com/msb-msb/esp32-ai) (MIT).

## Quantised attention cache

Build with `-DLLM_KV_QUANT` (it must be defined for both headers) and bind the cache
after allocating the scratch buffers:

```c
llm_kv_quant_bind(&model, &s,
                  ps_malloc(llm_kv_main_bytes(&model)),    // values and scales
                  ps_malloc(llm_kv_key_bytes(&model)),     // keys; NULL: carve from main
                  malloc(llm_kv_hot_bytes(&model)));       // small temporaries; NULL: main
```

Keys are stored as 8-bit and values as 16-bit, instead of 32-bit floats. Attention reads
the whole cache for every token, so its cost grows with position: on Bard's model the
last quarter of the context takes 85 ms per token with the float cache and 68 ms with this
one. Held-out loss moved by at most 0.002 nats on the five app models. `s.kcache` and
`s.vcache` are unused with it, so don't allocate them. It needs a head size (width /
heads) of 32 or less. From [slvDev/esp32-ai#24](https://github.com/slvDev/esp32-ai/pull/24).

## Multi-query attention

Train with `--kv-heads 1` and every query head shares one key and one value head, so the
attention cache, which every token reads in full, is a quarter of the size with 4 heads.
`--kv-heads 2` shares each pair. `--target-core` keeps the parameter count the same, so
the weights saved in attention go to the feed-forward layers. The export marks the file
as version 2; runtimes from before this refuse it rather than misread it. An app needs
only this `llm.h`: buffers sized for a 4-head model are big enough.

Three Bard-shaped models, trained identically on Bard Lite's data, measured on the
board with two cores and the quantised cache, over all 256 positions:

| Key/value heads | Held-out loss, 4-bit, mean of 3 seeds | ms/token | + 176 KB internal RAM | Last quarter of the context |
|---|---|---|---|---|
| 4 (the default) | 4.018 | 51.5 | 45.0 | 61.7 |
| 2 | 4.028 | 48.5 | 42.0 | 59.3 |
| 1 | 4.011 | 43.4 | 36.8 | 48.0 |

The loss moved by up to 0.13 between seeds of the same setting, far more than between the
settings, so multi-query cost nothing measurable in quality. The later in the context,
the more time it saves.

## Prompts

```c
for (int i = 0; i < n_prompt; i++)
  llm_forward_prompt(&model, prompt[i], pos++, &s, i == n_prompt - 1);
```

Only the last prompt token's scores are ever read, so the others skip the output head.
The cache and the final scores are exactly what `llm_forward` gives. A 10-token prompt
with an 8,192-token vocabulary took 851 ms and now takes 565 ms.

## Sampling

```c
int next = llm_sample_top_k(s.logits, model.out_vocab, 40, 0.8f, esp_random() / 4294967296.0f);
```

Top-k with a temperature. It keeps the top k in a heap, so picking the top 40 of 2,048
takes 0.29 ms where scanning all 40 for every token took 3.6 ms. A temperature of 0
picks the most likely token.

## Choosing a vocabulary

The output head does `vocabulary x width` multiply-adds per token, and the rest of the
model does about one per core parameter. A big vocabulary can cost as much as everything
else:

| Model | Vocabulary | Head | Rest of the model |
|---|---|---|---|
| Bard Lite | 2,048 | 0.2M | 1.1M |
| Recipe Maker | 8,192 | 0.8M | 1.1M |

A smaller vocabulary spends fewer multiply-adds and less flash on the head, at the price
of more tokens for the same text.

## Training options that matter on the device

- **`ESP32AI_QAT_STEPS`** (default 300, 0 to turn off) trains the last steps on weights
  rounded to 4 bits, as the export rounds them. Fine-tuning Recipe Maker's model for 300
  steps without it, the exported model's held-out loss was 2.056; with it, 2.002, which
  beats any group size. `ESP32AI_QAT_GROUP` (default 128) must match the export's
  `--group`.
- **`--dropout`** and **`--distill-from`** (with `--distill-alpha` and `--distill-temp`)
  add dropout and knowledge distillation from a bigger teacher with the same tokenizer,
  after [matthewfcarlson/electronic-monk](https://github.com/matthewfcarlson/electronic-monk).
  Both are off by default.

## Choosing a 4-bit group size

Every group of weights shares one 16-bit scale. `export.py --group` sets the group for
every tensor (default 128) and `--table-group` overrides it for the per-layer embedding
table, the largest tensor. Added held-out loss from rounding, against the float model:

| Model | 128 | 32 | 32, table 128 |
|---|---|---|---|
| Bard Lite (trained with QAT at 128) | +0.003 | +0.012 | +0.010 |
| Recipe Maker (no QAT) | +0.110 | +0.086 | +0.087 |
| Sprite model (no QAT) | +0.035 | +0.016 | +0.016 |
| Card model (no QAT) | +0.028 | +0.016 | +0.012 |

For a model trained without QAT, `--group 32 --table-group 128` gets nearly all of the
gain: on Recipe Maker's model it adds 0.08 MB of flash where `--group 32` alone adds
0.38 MB. A model trained with QAT should export at the group it was trained at, which is
128.

## Checking on a computer first

`host_verify/ppl.c` runs the same C code over held-out tokens and reports the loss.
Build it with and without `-DLLM_INT8_ACT` and `-DLLM_KV_QUANT` to see what each costs
in quality before trying it on the board.
