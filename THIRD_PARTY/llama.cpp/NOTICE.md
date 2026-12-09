# Third-party notices

This project is Apache-2.0. It also contains portions derived from
**llama.cpp / ggml**, which is MIT licensed. Both licenses are compatible, and
the MIT notice above is retained here in full for the derived portions.

Upstream: <https://github.com/ggml-org/llama.cpp> (release tag `b4000` when the
K-quant readers were written), file `ggml/src/ggml-quants.c`.

## What was derived, and from where

| This repository | Upstream | Nature |
| --- | --- | --- |
| `gguf.mbt` — `k4_scale_min` | `get_scale_min_k4` (`ggml-quants.c:889`) | direct port of the twelve-byte scale/min unpacking, same bit tests in the same order |
| `gguf.mbt` — `dequantize_tensor`, kinds 12 and 13 | `dequantize_row_q4_K`, `dequantize_row_q5_K` | port: same field offsets, same `d * sc * q - dmin * m` per 32 weights |
| `gguf.mbt` — `dequantize_tensor`, kind 14 | `dequantize_row_q6_K` | port: 128 low nibbles, 64 high-bit pairs, 16 int8 sub-scales, `-32` bias |
| `gguf.mbt` — `dequantize_tensor`, kind 10 | `dequantize_row_q2_K` (`ggml-quants.c:970`) | port of the 84-byte block layout |
| `gguf.mbt` — `dequantize_tensor`, kind 11 | `dequantize_row_q3_K` (`ggml-quants.c:1315`) | port of the 110-byte block layout, including the inverted mask bit |
| `gguf_write.mbt` — `quantize_q8_0`, `quantize_q4_0` | `quantize_row_q8_0_ref`, `quantize_row_q4_0_ref` | same block layout and same round-half-away-from-zero rule |
| `gguf_write.mbt` — `quantize_k_minmax` (the `Q4_K` / `Q5_K` scale packing) | `get_scale_min_k4`, inverted | the twelve-byte scale/min layout is packed by the exact inverse of the unpacking above; the scale-selection rule is original to this project and is documented on the function |
| `tools/emit_gguf_test.py` — `k4_scale_min`, `q2_k`, `q3_k`, `q4_k`, `q5_k`, `q6_k` | the same functions | independent Python re-implementation of the same layouts, written to cross-check the MoonBit ones |
| `tools/make_gguf_fixtures.py` — the block writers | `quantize_row_*_ref` | layout only: the fixtures pack blocks by hand from the same field map |

## What was not taken

No C source is vendored and no upstream code is compiled or linked. Nothing
outside the table above is derived: the binary16, bfloat16, fixed-point, fp8,
conversion, quantization-report and CLI layers are original to this project and
carry only the Apache-2.0 terms in the root `LICENSE`.

## If you redistribute

Keep this directory, or reproduce the MIT text and the copyright line
`Copyright (c) 2023-2026 The ggml authors` wherever the derived files travel,
as the MIT condition requires for copies and substantial portions.