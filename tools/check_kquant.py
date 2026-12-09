"""Read a written Q4_K or Q5_K container with the official package and measure it.

    moon run cmd/main --target wasm -- emit-gguf-q4k > out/q4k.txt
    python tools/check_kquant.py out/q4k.txt

The container is built by this project; the reader is `gguf`, the Python package
maintained by the organisation that publishes llama.cpp. The checker unpacks the
twelve scale bytes from the container itself, with the rule `k4_scale_min` uses,
so the sub-scales and mins are not taken from this project's printer:

    sub-scale j < 4: low six bits of byte j;  min j < 4: low six bits of byte j + 4
    sub-scale j >= 4: low nibble of byte j + 4, top two bits from byte j - 4
    min j >= 4:      high nibble of byte j + 4, top two bits from byte j

Two things are asserted after the official reader has dequantized the block:

1. Every value is within half the block's largest step of the input ramp, the
   bound the encoder documents as `need / (2 * qmax)`.
2. Every value equals `d * sc * clamp(round((x + dmin * m) / (d * sc)), 0, qmax)
   - dmin * m`, the code the documented rule predicts. That is the packing
   check: a nibble in the wrong half of a byte, or a fifth bit from the wrong
   plane, produces a value that is not that multiple.
"""

import os
import sys
import tempfile

import gguf
import numpy as np


def unpack_scale_min(block):
    sc = np.zeros(8, dtype=np.int64)
    mn = np.zeros(8, dtype=np.int64)
    for j in range(8):
        if j < 4:
            sc[j] = block[4 + j] & 0x3F
            mn[j] = block[8 + j] & 0x3F
        else:
            k = j - 4
            sc[j] = (block[12 + k] & 0x0F) | ((block[4 + k] >> 6) << 4)
            mn[j] = (block[12 + k] >> 4) | ((block[8 + k] >> 6) << 4)
    return sc, mn


def round_half_away(v):
    return np.sign(v) * np.floor(np.abs(v) + 0.5)


def read_block(hexline, want, size):
    raw = bytes.fromhex(hexline.strip())
    fd, path = tempfile.mkstemp(suffix=".gguf")
    with os.fdopen(fd, "wb") as fh:
        fh.write(raw)
    try:
        reader = gguf.GGUFReader(path)
        tensors = list(reader.tensors)
        if len(tensors) != 1:
            raise SystemExit(f"expected one tensor, found {len(tensors)}")
        t = tensors[0]
        if t.tensor_type != want:
            raise SystemExit(f"tensor type is {t.tensor_type}, expected {want}")
        data = np.asarray(t.data).reshape(-1)
        block = data.view(np.uint8).tobytes()
        if len(block) != size:
            raise SystemExit(f"block is {len(block)} bytes, expected {size}")
        values = np.asarray(gguf.quants.dequantize(data, t.tensor_type))
        name = str(t.name)
    finally:
        # The reader memory-maps the file, so the unlink waits until it is gone;
        # on Windows that fails while the mapping is alive, which is harmless.
        try:
            os.unlink(path)
        except OSError:
            pass
    return raw, block, np.asarray(values, dtype=np.float64).reshape(-1), name


def main(argv):
    if len(argv) != 2:
        raise SystemExit(__doc__)
    text = open(argv[1], "r", encoding="utf-8").read()
    if "hex=" not in text:
        raise SystemExit("no hex= line in the input")
    # The emitter prints the block size, which is the one thing that tells the
    # two formats apart before the tensor is read.
    five = "block=176" in text
    want = gguf.GGMLQuantizationType.Q5_K if five else gguf.GGMLQuantizationType.Q4_K
    qmax = 31 if five else 15
    size = 176 if five else 144
    hexline = text.split("hex=", 1)[1].strip().split()[0]
    raw, block, values, name = read_block(hexline, want, size)
    if values.size != 256:
        raise SystemExit(f"expected 256 values, got {values.size}")

    d = float(np.frombuffer(block[0:2], dtype=np.float16)[0])
    dmin = float(np.frombuffer(block[2:4], dtype=np.float16)[0])
    sc, mn = unpack_scale_min(block)
    ramp = np.array([(i - 128) / 256.0 for i in range(256)], dtype=np.float64)

    # The bound the encoder states: half the largest step, in the terms the
    # block itself carries.
    step = d * sc[np.arange(256) // 32]
    offset = dmin * mn[np.arange(256) // 32]
    bound = step.max() / 2.0
    err = np.abs(values - ramp)

    print(f"container {len(raw)} bytes, tensor {name}, {values.size} values")
    print(f"  d = {d:.8g}, dmin = {dmin:.8g}")
    print(f"  sub-scales {sc.tolist()}")
    print(f"  mins       {mn.tolist()}")
    print(f"  max error {err.max():.6g}, rms {np.sqrt((err ** 2).mean()):.6g}, bound {bound:.6g}")
    if err.max() > bound:
        raise SystemExit("max error exceeds the stated bound")
    if not np.all(np.isfinite(values)):
        raise SystemExit("non-finite value in the dequantized block")

    code = np.clip(round_half_away((ramp + offset) / step), 0, qmax)
    expected = step * code - offset
    bad = np.nonzero(np.abs(values - expected) > 1e-12)[0]
    if bad.size:
        i = int(bad[0])
        raise SystemExit(
            f"{bad.size} values differ from the predicted codes; first at {i}: "
            f"official {values[i]!r}, predicted {expected[i]!r}"
        )
    print("  every value is the code the documented rule predicts")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))