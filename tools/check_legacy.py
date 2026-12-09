"""Read a written Q4_1 / Q5_1 container with the official package and measure it.

    moon run cmd/main --target wasm -- emit-gguf-legacy > out/legacy.txt
    python tools/check_legacy.py out/legacy.txt

Both legacy types are an affine map per block of 32 — `d * q + m`, q unsigned —
so the number of bytes is the only thing that differs: 20 for `Q4_1` with codes
0..15, 24 for `Q5_1` with codes 0..31 and four bytes of fifth bits.

Two things are asserted after the official reader has dequantized each tensor:

1. Every value is within half a step of the input, `(max - min) / (2 * qmax)`,
   taken from the block's own two scales.
2. Every value equals `d * clamp(round((x - m) / d), 0, qmax) + m`, the code the
   documented rule predicts — which is also the check that the nibbles and the
   fifth bits went to the right weights.
"""

import os
import sys
import tempfile

import gguf
import numpy as np


def read_tensors(hexline):
    raw = bytes.fromhex(hexline.strip())
    fd, path = tempfile.mkstemp(suffix=".gguf")
    with os.fdopen(fd, "wb") as fh:
        fh.write(raw)
    try:
        reader = gguf.GGUFReader(path)
        out = []
        for t in reader.tensors:
            data = np.asarray(t.data).reshape(-1)
            out.append((str(t.name), t.tensor_type, data.view(np.uint8).tobytes()))
        values = [
            np.asarray(gguf.quants.dequantize(np.asarray(t.data).reshape(-1), t.tensor_type), dtype=np.float64)
            for t in reader.tensors
        ]
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return raw, out, values


def round_half_away(v):
    return np.sign(v) * np.floor(np.abs(v) + 0.5)


def check_one(name, kind, block, qmax, size, ramp):
    d = float(np.frombuffer(block[0:2], dtype=np.float16)[0])
    m = float(np.frombuffer(block[2:4], dtype=np.float16)[0])
    blocks = len(block) // size
    if len(block) != blocks * size:
        raise SystemExit(f"{name}: {len(block)} bytes is not a whole number of {size}-byte blocks")
    print(f"  {name}: type {kind}, {blocks} blocks of {size} bytes, d = {d:.8g}, m = {m:.8g}")
    return d, m, blocks


def main(argv):
    if len(argv) != 2:
        raise SystemExit(__doc__)
    text = open(argv[1], "r", encoding="utf-8").read()
    if "hex=" not in text:
        raise SystemExit("no hex= line in the input")
    hexline = text.split("hex=", 1)[1].strip().split()[0]
    raw, tensors, values = read_tensors(hexline)
    if len(tensors) != 2:
        raise SystemExit(f"expected two tensors, found {len(tensors)}")

    ramp = np.array([(i - 32) / 16.0 for i in range(64)], dtype=np.float64)
    print(f"container {len(raw)} bytes")

    for (name, kind, block), got, qmax, size in (
        (tensors[0], values[0], 15, 20),
        (tensors[1], values[1], 31, 24),
    ):
        d, m, blocks = check_one(name, kind, block, qmax, size, ramp)
        if got.size != 64:
            raise SystemExit(f"{name}: expected 64 values, got {got.size}")
        # Each block states its own pair, so the prediction walks them in order.
        step = np.empty(64, dtype=np.float64)
        offset = np.empty(64, dtype=np.float64)
        for b in range(blocks):
            at = b * size
            step[b * 32 : (b + 1) * 32] = float(np.frombuffer(block[at : at + 2], dtype=np.float16)[0])
            offset[b * 32 : (b + 1) * 32] = float(np.frombuffer(block[at + 2 : at + 4], dtype=np.float16)[0])
        err = np.abs(got - ramp)
        bound = step.max() / 2.0
        print(f"    max error {err.max():.6g}, rms {np.sqrt((err ** 2).mean()):.6g}, bound {bound:.6g}")
        if err.max() > bound + 1e-9:
            raise SystemExit(f"{name}: max error exceeds half a step")
        if not np.all(np.isfinite(got)):
            raise SystemExit(f"{name}: non-finite value")
        code = np.clip(round_half_away((ramp - offset) / step), 0, qmax)
        expected = step * code + offset
        bad = np.nonzero(np.abs(got - expected) > 1e-12)[0]
        if bad.size:
            i = int(bad[0])
            raise SystemExit(
                f"{name}: {bad.size} values differ from the predicted codes; first at {i}: "
                f"official {got[i]!r}, predicted {expected[i]!r}"
            )
        print("    every value is the code the documented rule predicts")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))