"""Reads a container written by this project and checks it with the official
`gguf` package, the implementation maintained by the organisation that
publishes llama.cpp.

The container comes from `moon run cmd/main -- emit-gguf`, which prints a
metadata summary and then `hex=<...>`. Passing that output here means the
bytes are read by a reader this repository did not write, and that the
metadata a loader needs is present rather than only the tensor table.

    python3 tools/check_written.py written.txt
"""

import sys

import numpy as np

import gguf


def contents(field):
    value = field.contents()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def main():
    raw = open(sys.argv[1], encoding="utf-8").read().strip()
    # The inspector prints a summary first; the bytes follow the last `hex=`.
    if "hex=" in raw:
        raw = raw.split("hex=")[-1].strip()
    body = bytes.fromhex(raw)
    path = sys.argv[1].replace(".txt", ".gguf").replace(".hex", ".gguf")
    with open(path, "wb") as f:
        f.write(body)

    reader = gguf.GGUFReader(path)
    errors = 0

    fields = reader.fields
    arch = contents(fields["general.architecture"]) if "general.architecture" in fields else None
    qver = contents(fields["general.quantization_version"]) if "general.quantization_version" in fields else None
    print(f"{len(body)} bytes, magic {body[:4]!r}, {len(fields)} metadata keys")
    print(f"  general.architecture = {arch!r}")
    if "general.name" in fields:
        print(f"  general.name = {contents(fields['general.name'])!r}")
    print(f"  general.quantization_version = {qver!r}")
    if arch != "llama":
        errors += 1
    if qver is None or int(qver) != 2:
        errors += 1

    values = np.array([(i - 16) / 16.0 for i in range(32)], dtype=np.float64)
    for t in reader.tensors:
        q = np.asarray(
            gguf.quants.dequantize(np.frombuffer(t.data.tobytes(), dtype=np.uint8), t.tensor_type)
        )
        err = float(np.abs(q - values).max())
        print(f"  {t.name} type {int(t.tensor_type)} shape {[int(d) for d in t.shape]} maxerr {err}")
        if t.name == "block_q8_0" and not err <= 0.004:
            errors += 1
        if t.name == "block_q4_0" and not err <= 0.0625:
            errors += 1
    if len(reader.tensors) != 2:
        errors += 1
    print(
        "written container: rejected" if errors else
        "written container: architecture, quantization version and payload all read back by the official package, 0 errors"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())