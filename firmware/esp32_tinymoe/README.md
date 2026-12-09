# TinyMoE on the M5Stack CoreS3

Runs [TinyMoE-100m-2x8-retrained](https://huggingface.co/FlameF0X/TinyMoE-100m-2x8-retrained),
a 100M-parameter mixture-of-experts language model, on an M5Stack CoreS3 (or CoreS3 SE),
with its experts on the microSD card. About 2 seconds a token. How it works, and what made
it faster, is in
[Running a 100M-parameter model on a $50 microcontroller, off its SD card](https://dev.to/justinmclean/running-a-100m-parameter-model-on-a-50-microcontroller-off-its-sd-card-4pgh).

| Where | What |
|---|---|
| Flash, `model` partition at `0x190000` (`core.bin`, 15 MB) | attention, routers, norms, output head, tokeniser, and the 12 most used experts |
| microSD, `/tinymoe/` | `experts.bin` (all 80 experts, 31 MB) and `embed.bin` (the input embedding, 8 MB) |
| PSRAM | a cache of about 18 experts, and the attention cache |

A reader task on the second core reads experts from the card while the first computes,
including a guess at the next layer's expert.

## Build and flash

First make the model files, as in [`research/tinymoe`](../../research/tinymoe). Then, from
this folder, with a FAT-formatted microSD card in the board:

```bash
pio run -t upload                  # the app
pio run -t upload_model            # core.bin into the model partition
python -I tools/sd_upload.py       # experts.bin and embed.bin onto the card, over USB
```

`sd_upload.py` skips a file the card already has with the same size and CRC, so the card
never needs to come out.

## Use

Tap the screen for the demo prompt, or open the serial port at 115200 and type a prompt.
After each answer the app prints a `STATS` line: seconds per token, how long the card was
busy, how many experts it read, and where the time went.

`pio run -e debug -t upload` builds the app with a boot-time check of the vector kernels
against plain C.

The card shares its SPI bus with the screen. The app mounts it with Arduino's SD library
first, then switches to ESP-IDF's driver at 20 MHz, which reads about 10% faster. Faster
clocks fail on this board.
