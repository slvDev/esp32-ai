"""Copy TinyMoE's experts and embedding onto the CoreS3's SD card over USB, so the card
never has to come out. The board must be running the esp32_tinymoe app.

    python -I tools/sd_upload.py [--port /dev/cu.usbmodem1101] [--force] [--src DIR]

The board writes them to the card folder its core.bin names (/tinymoe unless set).

Sends artifacts/tinymoe/sd/experts.bin and embed.bin 64 KB at a time, each acknowledged,
and checks a CRC-32 at the end. A file already on the card with the same size and CRC is
skipped unless --force.
"""
import argparse
import glob
import os
import sys
import time
import zlib

import serial

HERE = os.path.dirname(os.path.abspath(__file__))
SD = os.path.normpath(os.path.join(HERE, "..", "..", "..", "artifacts", "tinymoe", "sd"))
CHUNK = 65536


def line(port, timeout=20):
    end = time.time() + timeout
    buf = b""
    while time.time() < end:
        c = port.read(1)
        if not c:
            continue
        if c == b"\n":
            s = buf.decode("utf-8", "replace").strip()
            buf = b""
            if s.split(" ")[0] in ("go", "ok", "done", "bad", "err", "file", "end"):
                return s
            continue                  # the app's own messages
        buf += c
    sys.exit("no answer from the board: is esp32_tinymoe running?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=(glob.glob("/dev/cu.usbmodem*") or [None])[0])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--src", default=SD, help="folder holding experts.bin and embed.bin")
    a = ap.parse_args()
    if not a.port:
        sys.exit("no board found; pass --port")
    port = serial.Serial(a.port, 115200, timeout=0.5)
    time.sleep(0.5)
    port.reset_input_buffer()
    port.write(b"stat\n")
    have = {}
    while True:
        s = line(port)
        if s == "end":
            break
        if s.startswith("file "):
            _, name, size, *rest = s.split(" ")
            have[name] = (int(size), rest[1] if len(rest) > 1 else "-")
        elif s.startswith("err"):
            sys.exit("board: " + s)
    for name in ("embed.bin", "experts.bin"):
        data = open(os.path.join(a.src, name), "rb").read()
        crc = f"{zlib.crc32(data) & 0xFFFFFFFF:08x}"
        if not a.force and have.get(name) == (len(data), crc):
            print(f"{name}: already on the card")
            continue
        port.write(f"put {name} {len(data)} {crc}\n".encode())
        s = line(port)
        if s != "go":
            sys.exit(f"{name}: board said {s}")
        t0 = time.time()
        for off in range(0, len(data), CHUNK):
            port.write(data[off:off + CHUNK])
            s = line(port)
            if not s.startswith("ok "):
                sys.exit(f"{name}: board said {s}")
            done = int(s.split()[1])
            mb = done / 1e6
            print(f"\r{name}: {mb:.1f} of {len(data) / 1e6:.1f} MB, {mb / (time.time() - t0):.2f} MB/s", end="", flush=True)
        s = line(port, 60)
        print()
        if s != f"done {crc}":
            sys.exit(f"{name}: board said {s}, want done {crc}")
        print(f"{name}: saved and checked in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
