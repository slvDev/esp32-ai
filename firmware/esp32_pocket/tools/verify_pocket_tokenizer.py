"""Verify Pocket's packed device encoder against its training tokenizer."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from tokenizers import Tokenizer

TOOLS = Path(__file__).resolve().parent
SKETCH = TOOLS.parent
ROOT = SKETCH.parent.parent
CONFORMANCE_C = ROOT / "runtime" / "host_verify" / "tokenizer_conformance.c"
PROBES = [
    "", "NZ racing", "Randwick R4", "Sha Tin market mover",
    "Explain a WIN signal", "Soft 6, 1400m", "I'm checking today's odds",
    "barrier 12", "  leading spaces", "punctuation?!",
] + [chr(code) for code in range(0x20, 0x7F)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    sys.path.insert(0, str(TOOLS))
    import generate_tokenizer_header as packer

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        asset = tmp / "tokenizer.btk"
        packer.generate(args.tokenizer, tmp / "tokenizer_encoder.h", asset)
        binary = tmp / "tokenizer_conformance"
        subprocess.run(["cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
                        "-o", str(binary), str(CONFORMANCE_C)], check=True)
        result = subprocess.run([str(binary), str(asset), *PROBES], check=True,
                                capture_output=True, text=True)
        lines = result.stdout.splitlines()
        if len(lines) != len(PROBES):
            raise SystemExit(f"device returned {len(lines)} results for {len(PROBES)} probes")
        failures = []
        for text, line in zip(PROBES, lines):
            got = [] if not line else [int(value) for value in line.split()]
            want = tokenizer.encode(text, add_special_tokens=False).ids
            if got != want:
                failures.append((text, want, got))
        if failures:
            for failure in failures[:5]: print(failure)
            raise SystemExit(f"{len(failures)} tokenizer mismatches")
    print(f"Pocket tokenizer conformance: {len(PROBES)} probes, zero mismatches")


if __name__ == "__main__":
    main()
