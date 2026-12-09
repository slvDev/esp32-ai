# TinyMoE research

The export, reference model and fine-tune behind running
[TinyMoE-100m-2x8-retrained](https://huggingface.co/FlameF0X/TinyMoE-100m-2x8-retrained)
(MIT) on an M5Stack CoreS3, with most of its weights on the microSD card. The board app is
[`firmware/esp32_tinymoe`](../../firmware/esp32_tinymoe), the C runtime
[`runtime/moe.h`](../../runtime/moe.h), and the write-up
[Running a 100M-parameter model on a $50 microcontroller, off its SD card](https://dev.to/justinmclean/running-a-100m-parameter-model-on-a-50-microcontroller-off-its-sd-card-4pgh).

TinyMoE is a Mixtral-layout mixture of experts: 10 layers of 8 experts, 2 chosen per token.
About 100M parameters in all, about 34M used per token. On the board it runs at about
2 seconds a token.

## Files

| File | What it does |
|---|---|
| `mixtral.py` | Plain PyTorch forward pass, without `transformers`, and the rounding the board uses: 3-bit experts, 4-bit everything else, an int8 attention cache, and skipping a second expert with under 20% of the routing weight |
| `export.py` | Writes `core.bin` for flash, `sd/experts.bin` and `sd/embed.bin` for the card, and golden outputs for the host check |
| `finetune.py` | Fine-tunes through the board's rounding, with the full-precision model as teacher (about 80 minutes on an M3 MacBook) |

## Inputs

Put these in `artifacts/tinymoe/` (not committed):

- `hf/`: `config.json`, `tokenizer.json` and `model.safetensors` from the Hugging Face
  model above.
- `wiki.txt`: held-out text for measuring quality and choosing which experts to keep in
  flash. The numbers below use a 190 KB slice of the WikiText-2 test split, starting at
  "Robert Boulter".

## Commands

Run from the repository root.

```bash
python -I research/tinymoe/export.py artifacts/tinymoe              # the original weights
python -I research/tinymoe/finetune.py artifacts/tinymoe            # writes artifacts/tinymoe/hf_ft/
python -I research/tinymoe/export.py artifacts/tinymoe --hf hf_ft   # the fine-tuned weights
```

Check the C runtime against PyTorch on the host, in float and with the board's int8
activations:

```bash
cc -O2 -Wall -Iruntime runtime/host_verify/moe_verify.c -lm -o /tmp/moe_verify
/tmp/moe_verify artifacts/tinymoe
cc -O2 -Wall -Iruntime -DMOE_VERIFY_S3 runtime/host_verify/moe_verify.c -lm -o /tmp/moe_verify_s3
/tmp/moe_verify_s3 artifacts/tinymoe
```

Both print `PASSED`. With int8 activations, near-tied expert choices can flip, so that
check allows a few.

## Results

WikiText loss on `wiki.txt`:

| | Loss |
|---|---|
| Full precision | 4.730 |
| Board rounding and skipping | 4.784 |
| Board, after `finetune.py` | 4.755 |
