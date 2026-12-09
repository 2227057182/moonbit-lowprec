"""Read a written Q6_K container with the official package and measure it.

    moon run cmd/main --target wasm -- emit-gguf-q6k > out/q6k.txt
    python tools/check_q6k.py out/q6k.txt

The container is built by this project; the reader is `gguf`, the Python
package maintained by the organisation that publishes llama.cpp. Two things
are asserted after the official reader has unpacked the block:

1. Every value is within `amax / 62` of the input ramp — the error bound the
   encoder documents.
2. Every value equals what the encoder's rule predicts,
   `step * clamp(round(x / step), -32, 31)` with `step = d * sub_scale`. That
   is the packing check: if a nibble went to the wrong half, or a high bit to
   the wrong two-bit field, the value the official reader returns would not be
   a multiple of that step.
"""

import os
import sys
import tempfile

import gguf
import numpy as np

AMAX = 0.5
BOUND = AMAX / 62.0


def read_block(hexline):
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
        if t.tensor_type != gguf.GGMLQuantizationType.Q6_K:
            raise SystemExit(f"tensor type is {t.tensor_type}, expected Q6_K")
        data = np.asarray(t.data).reshape(-1)
        block = data.view(np.uint8).tobytes()
        if len(block) != 210:
            raise SystemExit(f"block is {len(block)} bytes, expected 210")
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


def round_half_away(v):
    return np.sign(v) * np.floor(np.abs(v) + 0.5)


def main(argv):
    if len(argv) != 2:
        raise SystemExit(__doc__)
    text = open(argv[1], "r", encoding="utf-8").read()
    if "hex=" not in text:
        raise SystemExit("no hex= line in the input")
    hexline = text.split("hex=", 1)[1].strip().split()[0]
    raw, block, values, name = read_block(hexline)

    d = float(np.frombuffer(block[208:210], dtype=np.float16)[0])
    scales = np.frombuffer(block[192:208], dtype=np.int8).astype(np.int64)
    ramp = np.array([(i - 128) / 256.0 for i in range(256)], dtype=np.float64)

    err = np.abs(values - ramp)
    print(f"container {len(raw)} bytes, tensor {name}, {values.size} values")
    print(f"  d = {d:.8g}, sub-scales {scales.tolist()}")
    print(f"  max error {err.max():.6g}, rms {np.sqrt((err ** 2).mean()):.6g}, bound {BOUND:.6g}")
    if values.size != 256:
        raise SystemExit(f"expected 256 values, got {values.size}")
    if err.max() > BOUND:
        raise SystemExit("max error exceeds the stated bound")
    if not np.all(np.isfinite(values)):
        raise SystemExit("non-finite value in the dequantized block")

    step = d * scales[np.arange(256) // 16]
    code = np.clip(round_half_away(ramp / step), -32, 31)
    expected = code * step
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