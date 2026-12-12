"""How high a frequency the CoreS3 SE's microphone hears.

    python -I research/birds/mic_test.py [--port /dev/cu.usbmodem1101] [--rate 32000]

Needs firmware/benchmarks/mic on the board. Plays a sine sweep from 100 Hz to 15 kHz through
the Mac's speaker while the board records, after a second of silence for the noise floor.
Prints the level the board heard in each frequency band, relative to the loudest band, and
how far each band sits above the noise floor. Birdsong mostly lies between 1 and 10 kHz.
Saves the recording as a WAV next to the output, for listening.
"""
import argparse
import subprocess
import time
import wave

import numpy as np
import serial

SILENCE, SWEEP, F0, F1 = 1.0, 6.0, 100.0, 15000.0


def sweep_wav(path, sr=48000):
    t = np.arange(int(SWEEP * sr)) / sr
    k = np.log(F1 / F0)
    x = 0.5 * np.sin(2 * np.pi * F0 * SWEEP / k * (np.exp(t * k / SWEEP) - 1))
    fade = np.minimum(1, np.minimum(t, SWEEP - t) / 0.05)
    x = np.concatenate([np.zeros(int(SILENCE * sr)), x * fade])
    with wave.open(path, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def record(port, rate, ms, over, gain, play=None):
    p = serial.Serial(port, 115200, timeout=0.2)
    time.sleep(0.5)
    p.read(1 << 16)
    p.write(f"rec {rate} {ms} {over} {gain}\n".encode())
    player = subprocess.Popen(["afplay", play]) if play else None
    buf, t0 = b"", time.time()
    while b"PCM " not in buf or not buf.split(b"PCM ", 1)[1].split(b"\n", 1)[0].isdigit() or b"\n" not in buf.split(b"PCM ", 1)[1]:
        buf += p.read(4096)
        if time.time() - t0 > ms / 1000 + 10:
            raise SystemExit(f"no reply from the board: {buf[-300:]!r}")
    head, rest = buf.split(b"PCM ", 1)[1].split(b"\n", 1)
    n = int(head)
    while len(rest) < n:
        rest += p.read(n - len(rest))
    if player:
        player.wait()
    return np.frombuffer(rest[:n], "<i2").astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/cu.usbmodem1101")
    ap.add_argument("--rate", type=int, default=32000)
    ap.add_argument("--over", type=int, default=1)
    ap.add_argument("--gain", type=int, default=4)
    ap.add_argument("--out", default="mic_test")
    a = ap.parse_args()
    sweep_wav(f"{a.out}_sweep.wav")
    x = record(a.port, a.rate, int((SILENCE + SWEEP + 0.8) * 1000), a.over, a.gain, play=f"{a.out}_sweep.wav")
    with wave.open(f"{a.out}_{a.rate}.wav", "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(a.rate)
        w.writeframes(x.astype("<i2").tobytes())
    x = x - x.mean()
    print(f"{len(x)} samples at {a.rate} Hz; peak {np.abs(x).max():.0f} of 32767")

    # Spectrum of the quiet start (noise floor) and of the rest (sweep), per band.
    nfft = 2048
    win = np.hanning(nfft)

    def psd(seg):
        frames = [seg[i:i + nfft] * win for i in range(0, len(seg) - nfft, nfft // 2)]
        return np.mean(np.abs(np.fft.rfft(frames, axis=1)) ** 2, 0)

    f = np.fft.rfftfreq(nfft, 1 / a.rate)
    quiet = psd(x[int(0.15 * a.rate):int(0.85 * a.rate)])
    loud = psd(x[int(SILENCE * a.rate):int((SILENCE + SWEEP) * a.rate)])
    # A log sweep spends equal time per octave, so its energy per Hz falls as 1/f: undo that.
    loud_flat = loud * np.maximum(f, 1)
    edges = [100, 250, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000,
             12000, 13000, 14000, 15000]
    rows = []
    for lo, hi in zip(edges, edges[1:]):
        m = (f >= lo) & (f < hi)
        if not m.any() or hi > a.rate / 2:
            continue
        rows.append((lo, hi, 10 * np.log10(loud_flat[m].mean()), 10 * np.log10(loud[m].mean() / quiet[m].mean())))
    top = max(r[2] for r in rows)
    print(f"{'band (Hz)':>14} {'response':>9} {'above noise':>12}")
    for lo, hi, resp, snr in rows:
        print(f"{lo:>6}-{hi:<7} {resp - top:>8.1f} dB {snr:>10.1f} dB")


if __name__ == "__main__":
    main()
