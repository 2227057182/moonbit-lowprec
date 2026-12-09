"""Read a written Q2_K / Q3_K container with the official package and measure it.

    moon run cmd/main --target wasm -- emit-gguf-small > out/small.txt
    python tools/check_small.py out/small.txt

Both types are 256-weight super-blocks over two-bit codes. `Q2_K` (84 bytes)
carries sixteen one-byte scales — a four-bit sub-scale and a four-bit min per
group of sixteen — 64 code bytes, f16 `d` and f16 `dmin`. `Q3_K` (110 bytes)
carries 32 high bits, 64 code bytes, twelve bytes of sixteen six-bit sub-scales
and f16 `d`, and gets its sign from whether a high bit is set.

The ruler is the same as for the other writers: after the official reader has
dequantized each tensor,

1. every value is within half the step its own group states, and
2. every value equals the code the documented rule predicts, with `d`, `dmin`
   and the scales read back out of the payload — which is what catches a scale
   packed into the wrong nibble, since the arithmetic alone would look fine.
"""

import os
import sys
import tempfile

import gguf
import numpy as np

BLOCK = {10: 84, 11: 110}


def read_tensors(hexline):
    raw = bytes.fromhex(hexline.strip())
    fd, path = tempfile.mkstemp(suffix=".gguf")
    with os.fdopen(fd, "wb") as fh:
        fh.write(raw)
    try:
        reader = gguf.GGUFReader(path)
        out = []
        for t in reader.tensors:
            out.append((str(t.name), t.tensor_type, np.asarray(t.data).reshape(-1).view(np.uint8).tobytes()))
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


def half(b, at):
    return float(np.frombuffer(b[at : at + 2], dtype=np.float16)[0])


def q2k_layout(w):
    """Weight index -> (sub-scale index, code byte, bit pair)."""
    rem = w % 128
    return w // 16, (w // 128) * 32 + ((rem % 32) // 16) * 16 + rem % 16, rem // 32


def q3k_scale(block, i):
    low = block[96 + i] & 15 if i < 8 else block[96 + i - 8] >> 4
    high = (block[96 + 8 + (i % 4)] >> (2 * (i // 4))) & 3
    return (low | (high << 4)) - 32


def check_q2k(name, block, got, ramp):
    d, dmin = half(block, 80), half(block, 82)
    scales = block[0:16]
    print(f"  {name}: d = {d:.8g}, dmin = {dmin:.8g}")
    predicted = np.empty(256)
    steps = np.empty(256)
    for w in range(256):
        sub, byte, pair = q2k_layout(w)
        sc, mn = scales[sub] & 15, scales[sub] >> 4
        q = (block[16 + byte] >> (2 * pair)) & 3
        steps[w] = d * sc
        predicted[w] = d * sc * q - dmin * mn
    err = np.abs(got[:256] - ramp[:256])
    bound = steps.max() / 2.0
    print(f"    max error {err.max():.6g}, rms {np.sqrt((err ** 2).mean()):.6g}, bound {bound:.6g}")
    if err.max() > bound + 1e-9:
        raise SystemExit(f"{name}: max error exceeds half a step")
    bad = np.nonzero(np.abs(got[:256] - predicted) > 1e-12)[0]
    if bad.size:
        i = int(bad[0])
        raise SystemExit(f"{name}: {bad.size} values differ; first at {i}: official {got[i]!r}, predicted {predicted[i]!r}")
    print("    every value is the code the documented rule predicts")


def check_q3k(name, block, got, ramp):
    d = half(block, 108)
    scales = [q3k_scale(block, i) for i in range(16)]
    print(f"  {name}: d = {d:.8g}, scales {scales[0]}..{scales[-1]}")
    predicted = np.empty(256)
    steps = np.empty(256)
    for w in range(256):
        rem = w % 128
        sub = w // 16
        byte = (w // 128) * 32 + ((rem % 32) // 16) * 16 + rem % 16
        bit = w // 32
        hb = ((rem % 32) // 16) * 16 + rem % 16
        q2 = (block[32 + byte] >> (2 * (rem // 32))) & 3
        v = q2 if (block[hb] >> bit) & 1 else q2 - 4
        steps[w] = d * scales[sub]
        predicted[w] = d * scales[sub] * v
    err = np.abs(got[:256] - ramp[:256])
    bound = steps.max() / 2.0
    print(f"    max error {err.max():.6g}, rms {np.sqrt((err ** 2).mean()):.6g}, bound {bound:.6g}")
    if err.max() > bound + 1e-9:
        raise SystemExit(f"{name}: max error exceeds half a step")
    if min(scales) < 1 or max(scales) > 31:
        raise SystemExit(f"{name}: sub-scale outside 1..31")
    bad = np.nonzero(np.abs(got[:256] - predicted) > 1e-12)[0]
    if bad.size:
        i = int(bad[0])
        raise SystemExit(f"{name}: {bad.size} values differ; first at {i}: official {got[i]!r}, predicted {predicted[i]!r}")
    print("    every value is the code the documented rule predicts")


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
    print(f"container {len(raw)} bytes")

    # Two super-blocks per tensor: the second covers half the range of the first,
    # so a single shared scale cannot satisfy both.
    ramp = np.array([(i % 256 - 128) / 256.0 * (1.0 if i < 256 else 0.5) for i in range(512)])

    for (name, kind, block), got in ((tensors[0], values[0]), (tensors[1], values[1])):
        kind = int(kind)
        if kind not in BLOCK:
            raise SystemExit(f"{name}: unexpected type {kind}")
        size = BLOCK[kind]
        blocks = len(block) // size
        if len(block) != blocks * size or blocks != 2:
            raise SystemExit(f"{name}: {len(block)} bytes is not two {size}-byte blocks")
        if got.size != 512:
            raise SystemExit(f"{name}: expected 512 values, got {got.size}")
        for b in range(blocks):
            part = got[b * 256 : (b + 1) * 256]
            if kind == 10:
                check_q2k(f"{name}[{b}]", block[b * size : (b + 1) * size], part, ramp[b * 256 :])
            else:
                check_q3k(f"{name}[{b}]", block[b * size : (b + 1) * size], part, ramp[b * 256 :])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))