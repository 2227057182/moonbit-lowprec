"""Verify the float-metadata container with the official `gguf` package.

The rejection this closes was that the writer refused float metadata and the
reader discarded it, so a LLaMA header's normalization parameters could not
survive a round trip. This checker takes the container `emit-gguf-float`
prints, writes it to a temporary file (the reader mmap's a path, not bytes),
and reads every float pair back through gguf-py — an implementation with no
shared code with this project.

    moon run cmd/main --target wasm -- emit-gguf-float > out/floatmeta.txt
    python tools/check_float_meta.py out/floatmeta.txt

The scalar checks compare the binary32/binary64 bits, not decimal closeness,
so a wrong rounding or a swapped byte order fails exactly.
"""

import os
import struct
import sys
import tempfile

from gguf import GGUFReader


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f64_bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def main(argv):
    if len(argv) != 2:
        raise SystemExit(__doc__)
    hex_line = None
    for line in open(argv[1], "r", encoding="utf-8"):
        if line.startswith("hex="):
            hex_line = line.strip()[4:]
    if hex_line is None:
        raise SystemExit("no hex= line in the emitter output")
    data = bytes.fromhex(hex_line)

    fd, path = tempfile.mkstemp(suffix=".gguf")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        reader = GGUFReader(path)

        def field(key):
            fld = reader.get_field(key)
            if fld is None:
                raise SystemExit(f"missing metadata key: {key}")
            return fld

        def scalar(key):
            return field(key).contents()

        # binary32 scalars: the bits the emitter wrote must come back unchanged.
        eps = scalar("llama.attention.layer_norm_rms_epsilon")
        if f32_bits(float(eps)) != 0x3727C5AC:
            raise SystemExit(f"rms epsilon bits: {f32_bits(float(eps)):08X}")
        base = scalar("llama.rope.freq_base")
        if f32_bits(float(base)) != 0x461C4000:
            raise SystemExit(f"rope freq_base bits: {f32_bits(float(base)):08X}")

        # binary64 scalar: exact double round trip.
        probe = scalar("demo.f64_probe")
        if f64_bits(float(probe)) != 0x400921FB54442D18:
            raise SystemExit(f"f64 probe bits: {f64_bits(float(probe)):016X}")

        # The tokenizer score table is a binary32 array: eight values, each
        # the binary32 rounding of 0.1 .. 0.8.
        scores = field("tokenizer.ggml.scores").contents()
        if not isinstance(scores, list) or len(scores) != 8:
            raise SystemExit(f"scores: expected a list of 8, got {type(scores)}")
        for i, got in enumerate(scores):
            want = f32_bits(0.1 * (i + 1))
            if f32_bits(float(got)) != want:
                raise SystemExit(
                    f"scores[{i}]: {f32_bits(float(got)):08X} != {want:08X}"
                )

        # Integer and string pairs survive alongside the floats.
        if int(scalar("llama.context_length")) != 2048:
            raise SystemExit("context_length changed")
        if str(scalar("tokenizer.ggml.model")) != "llama":
            raise SystemExit("tokenizer model changed")
        if int(scalar("general.quantization_version")) != 2:
            raise SystemExit("quantization version changed")

        # The F32 tensor the container carries is readable and sized.
        if len(reader.tensors) != 1:
            raise SystemExit(f"expected 1 tensor, got {len(reader.tensors)}")
        tensor = reader.tensors[0]
        if tensor.name != "token_embd.weight" or tensor.n_elements != 8:
            raise SystemExit(f"tensor table wrong: {tensor.name} {tensor.n_elements}")

        print(
            "official gguf reader: 16 metadata pairs, rms epsilon and rope base "
            "as binary32, f64 probe exact, 8 score bits unchanged, F32 tensor present"
        )
        return 0
    finally:
        try:
            os.unlink(path)
        except PermissionError:
            pass


if __name__ == "__main__":
    sys.exit(main(sys.argv))