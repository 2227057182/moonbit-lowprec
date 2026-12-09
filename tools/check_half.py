"""Read a written F16/BF16 container with the official package and compare bits.

    moon run cmd/main --target wasm -- emit-gguf-half > out/half.txt
    python tools/check_half.py out/half.txt

The container holds one `F16` tensor and one `BF16` tensor, 256 weights each,
built from the ramp `(i - 128) / 256 * 1.5`. Unlike the block formats, these two
payloads are this project's own number formats, one value per element, so the
check is bit-level rather than a tolerance:

1. The official reader must return, for each element, exactly the bit pattern
   the payload holds.
2. Those bits must equal what IEEE 754 binary16 and bfloat16 say the ramp value
   rounds to — half to even, computed here with numpy for binary16 and by hand
   for bfloat16, which numpy does not have.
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
    finally:
        # The reader memory-maps the file on Windows, so the unlink can wait.
        try:
            os.unlink(path)
        except OSError:
            pass
    return raw, out


def bf16_bits(values):
    """Round binary64 values to bfloat16, half to even, and return the 16-bit field."""
    f32 = np.asarray(values, dtype=np.float32)
    bits = f32.view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return rounded.astype(np.uint16)


def main(argv):
    if len(argv) != 2:
        raise SystemExit(__doc__)
    text = open(argv[1], "r", encoding="utf-8").read()
    if "hex=" not in text:
        raise SystemExit("no hex= line in the input")
    hexline = text.split("hex=", 1)[1].strip().split()[0]
    raw, tensors = read_tensors(hexline)
    if len(tensors) != 2:
        raise SystemExit(f"expected two tensors, found {len(tensors)}")

    ramp = np.array([((i - 128) / 256.0) * 1.5 for i in range(256)], dtype=np.float64)
    want_f16 = np.float16(ramp).view(np.uint16)
    want_bf16 = bf16_bits(ramp)

    print(f"container {len(raw)} bytes")
    for (name, kind, payload), want, label in (
        (tensors[0], want_f16, "f16"),
        (tensors[1], want_bf16, "bf16"),
    ):
        got = np.frombuffer(payload, dtype=np.uint16)
        print(f"  {name}: type {kind}, {got.size} values, {len(payload)} bytes")
        if got.size != 256:
            raise SystemExit(f"{label}: expected 256 values, got {got.size}")
        bad = np.nonzero(got != want)[0]
        if bad.size:
            i = int(bad[0])
            raise SystemExit(
                f"{label}: {bad.size} values differ from the rounded ramp; "
                f"first at {i}: payload 0x{got[i]:04x}, expected 0x{want[i]:04x}"
            )
        print(f"    every pattern is the rounded ramp value ({label})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))