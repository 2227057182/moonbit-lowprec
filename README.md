# moonbit-lowprec

Low-precision numeric types for MoonBit. Version 0.22.0 ships **IEEE 754
binary16**, **bfloat16**, **fixed-point**, **affine quantization**, the two
**8-bit floats** with **product, sum and dot product**, a **GGUF container
reader** down to the K-quant
super-blocks and a **writer** that emits a complete version 3 file — metadata
included — whose output llama.cpp's own Python tooling opens, with the
**Q8_0, Q4_0, Q4_1, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K quantizers** that fill it, the **F16 and BF16 tensor types** — the one payload that is this library's own format — the **legacy `Q4_1` and `Q5_1` blocks**, and the **`Q2_K` and `Q3_K` writers** that close the loop. It includes
correctly rounded **addition, subtraction,
multiplication and division** on both 16-bit float types — computed on the
significand with no floating-point instruction — **direct conversions** between
the formats, signal-to-noise reporting, published reference vectors and a
command-line inspector, everything checked against independent references.

## Why this exists

MoonBit already has floating point, but it has no *low-precision* numeric
layer. A scan of the 3975 module descriptions published on mooncakes.io
(2026-11-26) returns **zero** matches for `fixed point`, `int16`, `f16`,
`fp16` and `bfloat16`. The nearest neighbours cover different ground:

| Module | What it covers | What it does not |
|---|---|---|
| `Luna-Flow/floating` | arbitrary-precision binary/decimal and interval arithmetic | 16-bit formats, fixed-point, quantization |
| `moonbit-community/softfloat` | IEEE-754 software float emulation | binary16/bfloat16 as types |
| `soehi/gguf` | reads GGUF containers, dequantizes ggml blocks | the numeric types those blocks represent |
| `matrixlt/moon-onnx` | ONNX graph execution; per-tensor int8/uint8 quantization operators | binary16/bfloat16, fixed-point, per-channel parameters, requantization, any exposed type |

`matrixlt/moon-onnx` is the one place int8 already appears: its
`ml_kernels/quant` package implements `QuantizeLinear`-style per-tensor
quantization with round-half-to-even. That is an operator inside a graph
runner, not a numeric type, and it has no float16, bfloat16, per-channel
scale, requantization path or error reporting. Those are the parts this
project supplies.

The 8-bit formats are missing in the same way: neither `E4M3` nor `E5M2`
appears in those descriptions, and no listed module stores an 8-bit float as
a type a caller can hold. They matter because fp8 is what ONNX and the newer
inference stacks compress weights and activations to, and because E4M3 has a
corner that hand-written decoders get wrong: the largest finite value 448
shares an all-ones exponent with the NaN pattern, so the usual
"exponent all ones means special" rule is false for it.

The gap is not cosmetic. binary16 has a 5-bit exponent (range 6.1e-5 to
65504) and an 11-bit significand; bfloat16 keeps binary32's 8-bit exponent
but only 8 significant bits; fixed-point has no exponent at all and no NaN,
only a fixed scale and a hard edge at each end. None of these is
interchangeable with binary32 — and a type that can be stored but not added
is not yet a numeric layer, which is why the arithmetic is the largest part
of this release.

## What is implemented

### 16-bit arithmetic

`F16::add`, `F16::sub`, `F16::mul`, `F16::div` and the same four on `BF16`.

The two formats differ only in field widths, so one integer core serves both.
Each operand is decoded into a sign, an integer significand and a binary
exponent — `value = m * 2^e` — the significands are combined exactly in 64 bits, and the result is rounded **once** when it is encoded back into
the format. Consequences worth stating:

- the rounding sees every discarded bit, so there is no intermediate rounding
  to be fooled by, and the answer is the correctly rounded one
- ties go to even, the subnormal range is entered gradually, overflow goes
  to infinity rather than wrapping, and the sign of a zero result is
  preserved for `(-0) + (-0)`
- NaN and infinity propagate as IEEE 754 requires, including `infinity - infinity` and `infinity * 0` producing NaN
- no binary64 instruction is used anywhere, so the same bits come out on
  every backend and the code would still work on a target without a float
  unit

bfloat16 spans exponents that 64 bits cannot align: its smallest subnormal is
2^-133 while its largest value is near 2^128. When the exponent gap exceeds
fifty bits the smaller operand is below half an ulp of the larger, so the sum
rounds back to the larger operand; binary16 never reaches that gap (its whole
range fits in about forty bits), so the branch exists for one format only and
is covered by the sweep.

### `F16` — IEEE 754 binary16

- `F16::from_bits` / `bits`, field access, classification predicates
- `to_float`, `from_float` — round-to-nearest ties-to-even, overflow to
  infinity, gradual underflow to subnormal then zero
- `to_double`, `from_double`
- `add`, `sub`, `mul`, `div`
- constants: `min_subnormal`, `min_normal`, `max_value`, `infinity`, `nan`,
  `epsilon`, `precision`

### `BF16` — bfloat16

- same surface, plus `from_float_truncate` for the hardware conversion that
  drops the low 16 bits
- widening is a shift and loses nothing; finite inputs cannot overflow by
  magnitude because the exponent range matches binary32

### `Fixed` — signed fixed-point

A value is `raw * 2^-frac` in a `width`-bit field, stored in an `Int`.

- five rounding modes: `TowardZero`, `TowardNegative`, `TowardPositive`,
  `NearestEven`, `NearestAway`
- two overflow modes: `Saturate`, `Wrap`
- `add`, `sub`, `neg`, `abs`, `mul`, `div`, `rescale`, `mul_raw`
- rounding is defined on the magnitude with the sign restored, so negative
  inputs follow the named direction instead of inheriting truncation toward
  zero

### Quantization

- `QuantParams` — affine `x = (q - zero_point) * scale`, with `int8` and
  `uint8` constructors
- `quantize`, `dequantize`, `quantize_channel`, `dequantize_channel`
- `RequantScale::from_scales` derives `scale_in / scale_out` as an integer
  multiplier normalized into `[2^30, 2^31)` plus a right shift
- `requantize` moves between domains with no float in the middle: the
  product is formed in 64 bits, rounded once, clamped once
- `dot_i8` accumulates in 64 bits
- `ggml_q4_0_dequantize` reads a real GGML Q4_0 block: 32 weights from 16
  packed bytes and a binary16 scale — the point where `F16` meets a
  container format
- `quantization_report` measures a configuration on a given signal:
  `max_abs_error`, `mean_abs_error` and `snr_db` =
  `10 * log10(signal energy / error energy)`, reported as positive infinity
  when nothing is lost

### `FP8` — 8-bit float formats

- `E4M3` — the OCP / ONNX `float8_e4m3fn`: one sign bit, four exponent bits
  with a bias of 7, three significand bits. It has no infinity: the largest
  finite value is 448 at `0x7E`, the smallest positive value is 2^-9, and
  only `0x7F` and `0xFF` are NaN. `0x7E` being finite is why the NaN test
  cannot be "exponent all ones".
- `E5M2` — the OCP / ONNX `float8_e5m2`: five exponent bits with a bias of
  15, two significand bits, infinities at `0x7C` / `0xFC`, NaN at the other
  six patterns, largest finite 57344.
- `from_bits`, `bits`, `sign_bit`, `exponent_field`, `mantissa_field`, and
  `is_nan` / `is_infinite` / `is_zero` / `is_subnormal` / `is_normal` /
  `is_finite` / `is_negative`.
- `to_float` never rounds: every 8-bit value is exactly representable in
  binary32. `from_float` rounds to nearest, ties to even, with gradual
  underflow. E4M3 saturates at 448 by default (the ONNX `Cast` behaviour);
  `from_float_overflow_nan` turns anything past 480 into NaN instead. E5M2
  overflows to infinity, and both formats flush below half the smallest
  subnormal.
- `mul`, `add`, `sub`, `div` and `neg` on both formats. The significands are
  combined in 64-bit integers and the result is rounded once, the same way the
  16-bit types are computed; no float instruction is involved, so the three
  backends produce the same bits. `E4M3` decodes with its own routine because
  the shared decoder reads an all-ones exponent as infinity, while here that
  exponent carries 256 through 448; overflow saturates at 448, and `0x7F`
  stays the only NaN.
- `div` is long division on the significands: a 24-bit head for the quotient,
  with the remainder carried as a sticky bit in the lowest position so the
  single rounding cannot miss a midpoint. `E5M2` goes through the same shared
  core as `F16` and `BF16`, infinities included. `E4M3` has no infinity to
  return, so a nonzero dividend over zero saturates at 448 — the answer the
  format already gives to `448 * 2` — and `0 / 0` is NaN.
- `e4m3_dot` and `e5m2_dot` take two vectors and return a binary32 sum of
  exact products, rounding the running sum at binary64 — the shape a quantized
  matrix row takes, and the same bits on every backend because no format
  rounding happens between the products.

### `GGUF` — container reading and writing

`parse_gguf` reads a GGUF v3 header: the metadata pairs are kept as typed
values — strings, integers, booleans, binary32 and binary64 scalars, float
arrays materialised element by element, and other arrays recorded by element
type and length — with `general.alignment` also deciding where the payload
starts, and the tensor table keeps each name, dimensions, ggml type and
payload offset.
`parse_gguf_header` reads only the fixed 24-byte
prefix — magic, version, tensor count, metadata count — so a caller can
identify and size a file without holding it: useful when the payload is
hundreds of megabytes. `dequantize_tensor` turns a tensor into binary64 values:
`F32` is widened directly, while `Q4_0`, `Q5_0`, `Q8_0`, `Q2_K`, `Q3_K`,
`Q4_K`, `Q6_K` and `Q5_K` go block by block: 32 weights per block with one
f16 scale and 16, 22 or 34 bytes of codes, or 256 weights per K-quant
super-block — 84 bytes for `Q2_K`, 110 for `Q3_K`, 144 for `Q4_K`, 176 for
`Q5_K`, 210 for `Q6_K`. That is every K-quant type llama.cpp defines.

The K-quant layouts are the ones that speak for the format's difficulty.
`Q2_K` spends sixteen bytes on a four-bit scale and a four-bit min per
sixteen weights, then stores two bits per weight. `Q3_K` widens that to three
bits: the third lives in a shared mask, and a set bit means the weight keeps
its offset while a clear one subtracts four. `Q4_K` applies
`d * sc * q - dmin * m` per 32 weights, `Q5_K` adds a fifth bit per weight
taken from 32 shared bytes whose eight bits serve the four groups, and `Q6_K`
stores 6-bit signed weights biased by 32 and multiplies them by int8
sub-scales. Two of the scale packings are the ones llama.cpp writes into
twelve bytes — `get_scale_min_k4` (`ggml-quants.c:889`) for `Q4_K` and
`Q5_K`, and a sixteen-field six-bit layout for `Q3_K` — and both are checked
against tables written out by hand, so a transposed byte shows up as a wrong
scale rather than as a plausible number.

The layout itself is not unique to this project: `soehi/gguf` 0.1.3 decodes
`Q4_K` and `Q6_K`, to Float, inside its container reader. It has no `Q2_K`,
`Q3_K` or `Q5_K`, and the difference argued here is the output and the
surrounding layer as much as the block map: binary64 values that feed the
same report pipeline as the fixed-point and float formats.

The block readers are checked against two implementations written independently
of this one: `tools/emit_gguf_test.py`, built from the layouts alone, and the
maintained `gguf` Python package from the organisation that publishes
llama.cpp, which dequantizes the same blocks with a maximum difference of zero
on all 256 values of each of the five K-quant blocks. A one-off probe compared
all 256 values of `Q2_K` and `Q3_K` against the package before they were
reduced to the literals the tests keep. The fixture is a 1554-byte container
holding all nine types.

The payload never leaves the caller's byte array. That is deliberate: the
targets this project builds for have no file access, so a caller that does
read a file passes the bytes in and gets values back.

Full chain on a container carried as text:

```
$ moon run cmd/main --target wasm -- gguf <hex>
gguf v3  alignment 32  tensors 2
  token_embd.weight  kind 2  n 64  bytes 36
    re-quantized int8: step 0.031496062992125984  snr 62.606858853953355 dB  max 0.003937007874015741
  output_norm.weight  kind 0  n 8  bytes 32
    re-quantized int8: step 0.01968503937007874  snr 47.07591579591082 dB  max 0.007874015748031482
```

Those figures are the point: a tensor that arrived as Q4_0 still holds
62.6 dB after another int8 quantization, because the coarser format already
discarded the fine detail.

The same reader has now been run on a released model, not only on a
hand-built sample. `stories260K.gguf` (1,185,376 bytes, sha256
`270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`) has
version 3, alignment 32, 19 metadata entries, 48 tensors and a payload that
starts at offset 14176 — the values this reader produces, the values
llama.cpp's own reader produces, and the values an independent Python
reader written for the test produces. Its first 24 bytes are in the test
suite, so the identification path is checked against a file this repository
did not create.

`build_gguf_with_metadata` runs the other way. It takes an array of
`GgufTensorOut` —name, dimensions, ggml type, payload — and an array of
`GgufKv`, and produces a GGUF v3 container: the 24-byte prefix with the pair
count, the pairs themselves, one entry per tensor, then each payload at an
offset aligned to the container's alignment. A `general.alignment` pair
overrides the argument, because that is the value a reader will use. The
fixture's nine payloads survive a write-and-read cycle byte for byte, in a
container this project formed rather than one it received.

`standard_metadata(architecture, name)` returns the three pairs a loader looks
for: `general.architecture`, `general.name` and `general.quantization_version`
= 2, the value llama.cpp writes for the block formats. A container without
them parses here but is not interchangeable: a loader asks for the
architecture before it reads a single block. `build_gguf` still writes the
tensor table alone, for callers that want nothing else.

The metadata writer also carries the floating-point pairs a LLaMA header
needs. `F32` and `F64` scalars encode as GGUF types 6 and 12, and `F32Arr` /
`F64Arr` write a type-9 array with its element type and count — the shape of
`llama.attention.layer_norm_rms_epsilon`, `llama.rope.freq_base` and the
`tokenizer.ggml.scores` table. The reader decodes the same pairs back to
`Double` and the arrays back to `Array[Double]`, so a normalization parameter
survives a write-and-read cycle instead of being dropped as `Other`.
`emit-gguf-float` writes a 832-byte container with sixteen metadata pairs
including those, and `tools/check_float_meta.py` reads it with the official
`gguf` package and compares the binary32/binary64 bits, not decimal closeness.

The sample container is 338 bytes and is checked in as `container.gguf`:
version 3, two tensors, three pairs, table to 249 bytes, payload at 256, the
Q8_0 block at 256 and the Q4_0 block at 320.

Two quantizers fill those payloads. `quantize_q8_0` takes 32 values, stores
`amax / 127` as a binary16 scale and one signed byte per weight rounded half
away from zero — the rule llama.cpp applies, not the ties-to-even rule used in
the requantization path — and `quantize_q4_0` stores `amax / 8` with codes in
-8..7 biased by eight, the low nibble carrying weights 0..15 and the high
nibble 16..31.

The output is checked where it is hardest to fake: by handing the bytes to
`gguf`, the Python reader maintained by the organisation that publishes
llama.cpp. `tools/check_written.py` does exactly that and prints

```
338 bytes, magic b'GGUF', 6 metadata keys
  general.architecture = 'llama'
  general.name = 'lowprec-emit'
  general.quantization_version = 2
  block_q8_0 type 8 shape [32] maxerr 0.00390625
  block_q4_0 type 2 shape [32] maxerr 0.0625
written container: architecture, quantization version and payload all read back by the official package, 0 errors
```

The three keys are the container's own; the package adds three of its own
counters. Both quantizer errors are exactly half a step, which is the best a
round-to-nearest quantizer can promise, and they come out of the other
implementation's arithmetic on bytes this one wrote.

### Writing a K-quant block

`quantize_q6_k` fills the 210-byte super-block the reader already parses:
128 bytes of low nibbles, 64 bytes of high bits, 16 signed sub-scales and one
binary16 scale. The super-block scale is `max / 3937`, so the largest weight
lands on code 31 and the 6-bit field keeps its headroom; each group of sixteen
weights then takes a sub-scale rounded to at most 127, and a weight is stored as
the rounded quotient plus 32, clamped to 0..63.

That rule is not llama.cpp's. Its quantizer searches several scales per group
and keeps the least-squares winner; this one rounds a single scale and says so,
which is why the error is stated as a bound instead of a comparison: for a
block whose largest weight is `max`, every weight comes back within `max / 62`.

The check runs the same way as for the other quantizers — the other
implementation does the reading:

```
$ moon run cmd/main --target wasm -- emit-gguf-q6k
gguf v3 kv=3 tensors=1 bytes=434 block=210
  d=0x0829 scales=127 111 95 79 64 48 32 16 15 31 47 63 78 94 110 126
$ python tools/check_q6k.py out/q6k.txt
container 434 bytes, tensor block_q6_k, 256 values
  d = 0.00012695789, sub-scales [127, 111, 95, 79, 64, 48, 32, 16, 15, 31, 47, 63, 78, 94, 110, 126]
  max error 0.00764573, rms 0.00289242, bound 0.00806452
  every value is the code the documented rule predicts
```

The second assertion is the one that catches packing: the official reader's
value must equal `step * clamp(round(x / step), -32, 31)` with
`step = d * sub_scale`. A nibble in the wrong half, or a high bit in the wrong
two-bit field, produces a value that is not that multiple — which is how the
first version failed, having OR-ed a 6-bit code into a nibble without masking
it. The container is checked in as `container_q6k.gguf`.

### Writing the two formats with a min

`Q4_K` and `Q5_K` are the same block twice: two binary16 scales, twelve packed
bytes holding eight 6-bit sub-scales and eight 6-bit mins, then 128 nibble
bytes, plus 32 more bytes for the fifth bit when the codes are 5-bit. A weight
comes back as `d * sc * q - dmin * m`, so each group of 32 is described by a
floor and a step rather than a single scale — which also means the min is not
free: it can only push the floor up, never down.

The rule here follows from that. `lower` is the furthest any group reaches
below zero and `m` the share of it that group needs; `need` is the largest
distance any group has to cover above its own floor, namely `gmax + dmin * m`.
Then `dmin = lower / 63`, `d = need / (63 * qmax)`, sub-scale `63` for the group
that set `need` and a proportional one for the rest. A group of zero range keeps
63, the finest step, which is what makes a constant block come back as itself.

The consequence is visible, and worth stating rather than hiding: on the ramp
below, groups 4 to 7 are entirely positive, so their floor is zero and their
codes must reach the value from there. `Q4_K` spends 15 codes on that and gets
0.016; `Q5_K` spends 31 and gets 0.0079. Real weights straddle zero, which is
the case the min was designed for.

```
$ moon run cmd/main --target wasm -- emit-gguf-q4k
gguf v3 kv=3 tensors=1 bytes=368 block=144
  d=0x1056 dmin=0x2010
  scales/mins=15/63 15/47 16/32 16/16 15/0 31/0 47/0 63/0 
$ python tools/check_kquant.py out/q4k.txt
container 368 bytes, tensor block_q4_k, 256 values
  d = 0.00052928925, dmin = 0.0079345703
  sub-scales [15, 15, 16, 16, 15, 31, 47, 63]
  mins       [63, 47, 32, 16, 0, 0, 0, 0]
  max error 0.0160151, rms 0.00498905, bound 0.0166726
  every value is the code the documented rule predicts
```

`check_kquant.py` unpacks the twelve scale bytes from the container with the
reader's own rule instead of trusting the printer, and then asserts the same two
things as the `Q6_K` check: the error bound, and every value equal to the code
the rule predicts. The same script runs on `out/q5k.txt` (400 bytes, error
0.00790071 against 0.00806594). Both containers are checked in as
`container_q4k.gguf` and `container_q5k.gguf`.

Correcting the first version of this writer is what turned the rule around. It
sized each group by its range, which is right for data that straddles zero and
wrong for a group that sits entirely above it: the floor is zero there, so a
range-sized step cannot reach the top, and the top of every positive group
clipped to code 15 — a 0.377 error on the ramp. The unit test caught it; the
bound on the official reader's values now fails loudly if it comes back.

### The two smallest formats

`Q2_K` and `Q3_K` are the last two readers without a writer here, and they are
the coarse end of the scale: 84 and 110 bytes per 256 weights, two and three bits
per weight. `Q2_K` states a four-bit sub-scale and a four-bit min for each group
of sixteen, then `d` and `dmin`; `Q3_K` states sixteen six-bit sub-scales, `d`,
and takes its sign from a high bit per weight, so its value spans -4..3 and it
needs no min.

```
container 668 bytes
  small_q2_k[0]: d = 0.011024475, dmin = 0.033325195
    max error 0.0586014, rms 0.0177655, bound 0.0826836
    every value is the code the documented rule predicts
  small_q2_k[1]: d = 0.0055122375, dmin = 0.016662598
    max error 0.0293007, rms 0.00888275, bound 0.0413418
    every value is the code the documented rule predicts
  small_q3_k[0]: d = 0.0053329468, scales 23..31
    max error 0.0584641, rms 0.0248217, bound 0.0826607
    every value is the code the documented rule predicts
  small_q3_k[1]: d = 0.0026664734, scales 23..31
    max error 0.029232, rms 0.0124109, bound 0.0413303
```

The error is larger than any other format here, and the ratio says why: eight
levels across a range of one is a step of an eighth. The bound is the block's own
half step rather than a promise about the format, and the two types spend it
about equally: `Q2_K` 0.0586 of 0.0827, `Q3_K` 0.0585 of 0.0827.

`Q2_K` has one structural limit worth naming, the same one `Q4_K` has: its min
can only subtract, so a group that never goes negative keeps a floor at zero and
has to climb with three codes, while a group straddling zero gets its floor moved
to its own minimum. The ramp here has both, which is why the positive half sets
the block's step. `Q3_K` avoids the asymmetry but pays for it in bytes: 110
against 84 for one more bit.

### The legacy blocks with a min

`Q4_1` and `Q5_1` are the last two formats llama.cpp defines at 32 weights per
block, and the only ones that store an affine map outright: two f16 values, `d`
and `m`, and a weight comes back as `d * q + m` with q unsigned. Twenty bytes for
`Q4_1` with codes 0..15, twenty-four for `Q5_1` with codes 0..31 and four bytes
of fifth bits.

That makes them the easiest writers here to state: `d = (max - min) / qmax` and
`m = min`, so the block minimum lands on code 0, the maximum on `qmax`, and the
error is at most half a step, `(max - min) / (2 * qmax)`. The other formats need
a scale rule chosen on purpose; this one is what the pair of fields is for.

```
container 368 bytes
  legacy_q4_1: type 3, 2 blocks of 20 bytes, d = 0.12915039, m = -2
    max error 0.0625, rms 0.0366418, bound 0.0645752
    every value is the code the documented rule predicts
  legacy_q5_1: type 7, 2 blocks of 24 bytes, d = 0.0625, m = -2
    max error 0, rms 0, bound 0.03125
    every value is the code the documented rule predicts
```

The second tensor comes back with no error at all, which is not luck: the ramp
steps by 1/16 and `Q5_1` has 31 codes per block, so `d` is exactly 1/16 and every
value sits on a code. It is a useful reminder that a quantizer with enough codes
and a friendly input can be lossless — the bound is what holds when it is not.

`Q8_1` is deliberately left out: its block carries `d` and a sum of products for
the dot-product kernels, not weights a loader would dequantize, so a file does
not contain it.

### Two tensor types that are the library itself

`F16` and `BF16` payloads in a GGUF container are two bytes per weight, no
blocks, no scales — the number format this module implements, stored as-is.
`payload_f16` and `payload_bf16` write them with the same rounding as
`F16::from_double` and `BF16::from_double`, and `dequantize_tensor` reads them
back through `F16::from_bits` and `BF16::from_bits`.

That makes a different check possible than the block formats allow: bit equality
rather than a tolerance. `emit-gguf-half` writes both tensors over the ramp
`(i - 128) / 256 * 1.5`, and `tools/check_half.py` compares every pattern the
official reader returns with what IEEE 754 binary16 and bfloat16 say the value
rounds to — numpy for the first, a hand-written half-to-even shift for the
second.

```
container 1280 bytes
  f16_tensor: type 1, 256 values, 512 bytes
    every pattern is the rounded ramp value (f16)
  bf16_tensor: type 30, 256 values, 512 bytes
    every pattern is the rounded ramp value (bf16)
```

The third test in `gguf_half_wbtest.mbt` is about offsets rather than values: a
container holds a 512-byte `F16` tensor followed by a `Q8_0` block, so a
`byte_size` that reported the wrong size for type 1 would misplace everything
after it. The container is checked in as `container_half.gguf`.

### Conversions between the formats

The formats convert directly, with integer arithmetic on the patterns rather
than widening to binary32 and narrowing again: `F16::from_bf16`,
`BF16::from_f16`, `F16::from_e4m3`, `F16::from_e5m2`, `E5M2::from_e4m3` and
`E4M3::from_e5m2`.

Two are exact and worth stating. bfloat16 to binary16 never rounds: seven
significand bits fit in ten, so only the exponent range matters — values past
65504 become infinity and everything under half of 2^-24 becomes zero. e5m2
to e4m3 is exact for normals because the significand grows from three bits to
four, and saturates at 448 because the range shrinks.

The other direction of each pair rounds once: binary16 to bfloat16 drops
three significand bits with ties to even, e4m3 to e5m2 drops one. All six
are checked by exhaustion against the binary64 path: every bfloat16 and
binary16 pattern (65282 and 63490 finite values), and all 256 patterns in
each direction for the fp8 pair.

## Correctness evidence

`moon test` runs one hundred and nineteen tests on `wasm`, `wasm-gc` and `js`, all passing.

Exhaustive checks, not samples:

1. **binary16 round-trip** over all 65536 patterns — 63490 non-NaN checked.
2. **bfloat16 round-trip** over all 65536 patterns — 65282 non-NaN checked.
3. **binary16 arithmetic sweep**: all 65536 patterns against twelve probes,
   add, multiply, divide and subtract — 3,145,728 results compared against a
   higher-precision path.
4. **bfloat16 arithmetic sweep**: the same 65536 patterns against the same
   probes and the same four operations — another 3,145,728 results.
5. **Reference table**: 171 operand pairs × four operations × two formats,
   generated from exact rational arithmetic and one rounding. The binary16
   half of it also agrees with numpy's float16 on all 684 results.
6. **Fixed-point multiplication**: all 65536 operand pairs from the signed
   8-bit range × five rounding modes = 327680 results against an
   independent `Double` reference.
7. **Widening multiply**: the same 65536 pairs must produce the raw product
   exactly.
8. **Saturation and wrap** over every one of the 65536 raw values in a
   16-bit field.
9. **Requantization**: all 256 int8 codes against a `Double` computation,
   with the exact-match count asserted.
10. **Rounding bound**: 990 signal points across -0.99..0.99 must stay
    within half a step of the nearest representable value, and truncation
    must show a strictly larger maximum error than nearest-even on the same
    points.
11. **FP8 table**: all 256 patterns of each format compared value by value
    against a table decoded with exact rational arithmetic by an independent
    implementation, then every finite pattern narrowed back to its own bits;
    the positive half of each format must also be strictly increasing with
    the pattern, and the NaN counts (2 for E4M3, 6 for E5M2) are asserted.
12. **Container write-back**: the nine payloads of the fixture are copied into
    a fresh container built here and read back — names, types, sizes and bytes
    unchanged. The two quantizers are measured against half a step on 32
    values, and the bytes they produce are read by the official Python
    package with maximum errors of exactly 0.00390625 and 0.0625.
13. **Metadata round trip**: the three pairs of `standard_metadata` — a string
    architecture, a string name, an unsigned version — plus signed, unsigned,
    boolean and 64-bit values all read back unchanged, and a
    `general.alignment` pair written as metadata moves the payload start to
    the next multiple of 64 in the reader as well. Binary32/binary64 scalars
    and float arrays round-trip bit for bit in the white-box tests, and the
    832-byte `emit-gguf-float` container is read by the official `gguf` package
    with the RMSNorm epsilon, rope base, F64 probe and eight score bits
    unchanged.
14. **Complete container**: the 338-byte sample is pinned — version, both
    counts, a table of 249 bytes, payload at 256 — so a change in key order or
    length encoding fails here before it reaches another tool.
15. **FP8 arithmetic**: every one of the 65536 operand pairs of each format
    against product, sum, difference and quotient — 524288 results — compared
    with an exact-rational reference by `tools/fp8_sweep.py`, which reads the
    whole table from `fp8-sweep`. The tests keep a weighted checksum of each of
    the eight tables, computed by the reference rather than by this code, so the
    exhaustive comparison runs on three backends in a second without embedding
    the answers. The division table is the one that would expose a
    double rounding: 488 of the `E4M3` quotients and 400 of the `E5M2` ones land
    exactly on a midpoint, where a reference that rounded twice would disagree.
16. **Q6_K write-back**: a 256-weight ramp quantized here, wrapped in a
    container, and read by the official package: every value equals the code
    the encoder's rule predicts, and the maximum error is 0.00764573 against
    the `max / 62` bound of 0.00806452. Two blocks an order of magnitude apart
    keep separate scales — 0.00012695789 against 0.0012695789 — so a shared
    scale cannot hide in a uniform test.
17. **Q4_K and Q5_K write-back**: the same ramp through both formats, read by
    the official package, values 0.0160151 and 0.00790071 off the input against
    bounds of 0.0166726 and 0.00806594, and every value again the code the rule
    predicts. The checker unpacks the twelve scale bytes itself, so the packed
    six-bit fields are verified against a second implementation of the layout.
18. **Half-precision tensors**: an `F16` and a `BF16` tensor over the same ramp,
    read by the official package and compared bit for bit with the rounding
    rules — 512 patterns each, no tolerance involved, plus a `Q8_0` block behind
    them to prove the payload offsets are right.
19. **Legacy blocks**: `Q4_1` and `Q5_1` in one container over a ramp that
    `Q5_1` resolves exactly — 0 of error against a 0.03125 bound — and `Q4_1`
    within 0.0625 of 0.0645752. The checker rebuilds `d` and `m` per block from
    the payload, so the affine map is verified block by block rather than from
    the emitter's printout.
20. **Smallest blocks**: `Q2_K` and `Q3_K` over two super-blocks each, the second
    covering half the range of the first so the two cannot share a scale: both
    within their half step and every one of the 512 values the code the
    documented rule predicts.

Targeted tests cover hand-checked rounding directions, division, per-channel
parameters, integer dot products, clamp edges, SNR agreement with an
independent `Double` computation, all sixteen Q4_0 codes, IEEE special values
(NaN, infinity, overflow, signed zero), the header of a released model, and
truncated containers that must be refused. For the 8-bit formats they pin the
448 boundary at 480, the infinity that E4M3 cannot store, the tie at
1.5 × 2^-9 where ties-to-even picks the even pattern, the pattern `0x79` that
means 288 rather than NaN, the saturation of 448 × 2 to 448, and for division
the tie at 3 × 2^-9 / 2 that must round to the even subnormal, the saturation
of 1 / 0 at 448 with its sign, and the doubled sign that 1 / -448 keeps while
underflowing to zero.

The FP8 sweep found one defect the tables had not: the first version decoded
`E4M3` with the shared routine, which reads an all-ones exponent as infinity,
so 256 through 448 — a quarter of the format — came back as NaN from product
and as zero from sum. The rational reference caught it on the first run.

Two independent routes produce the arithmetic answers: the integer core and
the `Double`-mediated path. They agree everywhere in the sweeps above, and
during development the disagreement they exposed was a real defect —
`(-0) + (-0)` losing its sign. The bfloat16 wide-gap branch was likewise found
by the sweep, not by inspection: an aligned shift of 126 bits silently
produced zero.

## Platform notes

`Int` in this dialect is a signed 32-bit word. That constrains two things
and they are stated rather than hidden:

- fixed-point multiplication supports fields up to 16 bits, where the
  product stays below 2^30; wider accumulation goes through `mul_raw` or
  `dot_i8`
- the requantization product reaches about 2^38, so `requantize` forms it
  in `Int64` before rounding

The arithmetic core works in 64 bits and needs no wider type; the bfloat16
exponent gap is handled by the half-ulp rule described above rather than by
extended precision.

`moon check` reports no errors and no warnings on compiler 0.1.20261023. On
0.1.20261104 the same sources build cleanly but the newer compiler marks
`Double::from_int` and `Int64::from_int` as deprecated, which is a naming
notice rather than a correctness issue.

## Usage

```moonbit
let a = F16::from_float(1.5)
assert_eq(a.to_float(), 1.5)
assert_eq(a.add(a).bits(), 0x4100)        // 3.0

let b = BF16::from_float(1.0)
assert_eq(b.div(b).bits(), 0x3F80)        // 1.0

let x = Fixed::from_raw(3, 1, 16) // 1.5
assert_eq(x.mul(x, 0, NearestEven, Saturate).raw(), 2)

let p = QuantParams::int8(0.05, 0)
assert_eq(dequantize(quantize(1.25, p, NearestEven), p), 1.25)
```

## Inspector

`cmd/main` is a small executable that takes bit patterns and printed values
on the command line:

```
$ moon run cmd/main --target wasm -- f16 0x0002
bits=2 sign=0 exp=0 mant=2 class=subnormal value=1.1920929e-7

$ moon run cmd/main --target wasm -- bf16 0x3F80
bits=16256 sign=0 exp=127 mant=0 class=normal value=1

$ moon run cmd/main --target wasm -- fixed 3 1 16
raw=3 frac=1 width=16 valid=true value=1.5

$ moon run cmd/main --target wasm -- requant 25 0.05 0 0.01 128
multiplier=1342177280 shift=28 code=253 value=1.25

$ moon run cmd/main --target wasm -- arith f16 0x3C00 0x4200
f16 0x3c00 and 0x4200  (1, 3)
  sum        0x4400  4
  difference 0xc000  -2
  product    0x4200  3
  quotient   0x3555  0.33325195

$ moon run cmd/main --target wasm -- fp8 e4m3 0x7e
bits=126 sign=0 exp=15 mant=6 class=normal value=448

$ moon run cmd/main --target wasm -- arith e4m3 0x7e 0x40
e4m3 0x7e and 0x40  (448, 2)
  sum        0x7e  448
  difference 0x7e  448
  product    0x7e  448
```

The `arith` block is the shortest check of the 16-bit arithmetic: 1 and 3 give
4, -2, 3 and the correctly rounded 1/3, and every value can be confirmed by
hand. `fp8 e4m3 0x7e` shows the odd corner of E4M3: an exponent of all ones
with a significand other than seven is a finite 448, not a NaN. `fp8-sweep
e4m3 mul` prints all 65536 products as a 256×256 table of hex pairs, which is
what `tools/fp8_sweep.py` reads when the reference is asked to confirm every
one of them; `fp8-sweep e4m3 div` prints the quotients the same way.

`requant` prints the integer multiplier and shift it derived, so the
quantization arithmetic is inspectable rather than opaque. `q4_0` takes a
sixteen-bit scale and sixteen packed bytes, `gguf` takes a whole container
as hex, `emit-gguf` writes a 338-byte container with its metadata and prints
the hex so a reader elsewhere can open it, `emit-gguf-q6k`, `emit-gguf-q4k`
and `emit-gguf-q5k` do the same for a 434-, 368- and 400-byte container holding
one K-quant block, `emit-gguf-half` for a 1280-byte one holding an `F16` and a
`BF16` tensor, `emit-gguf-legacy` for a 368-byte one holding a `Q4_1` and a
`Q5_1` tensor, `emit-gguf-small` for a 668-byte one holding a `Q2_K` and a
`Q3_K` tensor, `emit-gguf-float` for an 832-byte one whose metadata carries
F32/F64 scalars and an F32 score array, `verify` re-checks the published
vectors, `selftest` runs seven built-in checks.

```
$ moon run cmd/main --target wasm -- emit-gguf
gguf v3 kv=3 tensors=2 bytes=338 alignment=32
  general.architecture=llama
  general.name=lowprec-emit
  general.quantization_version=2
hex=4747554603...
```

`report` runs the same sine signal through the four rounding modes, which
is the shortest way to see what rounding costs:

```
$ moon run cmd/main --target wasm -- report
signal: 256 sine samples, amplitude 0.98 (inside int8 at this scale)
int8, scale 0.0078125; the clamp is therefore not the limiting error
nearest-even     snr=49.64783777764896 dB  max=0.00387994390673585  mean=0.0019332765206122346
toward-zero      snr=44.28974511105994 dB  max=0.007689669576354974  mean=0.003555764862619121
toward-negative  snr=43.721530746038056 dB  max=0.007782736282212155  mean=0.003875732421875004
toward-positive  snr=43.67102652611996 dB  max=0.00781249999999988  mean=0.003906249999999996
```

Nearest-even holds the maximum error at half a step and gains about five
and a half decibels over the truncating modes, which is the expected
result: truncation loses up to a full step instead of half.

## Published vectors

`vectors.mbt` exports the check table itself, so another implementation can
compare against this one without importing it:

```moonbit
f16_vectors  : Array[(Int, Double)] // 24 binary16 patterns
bf16_vectors : Array[(Int, Double)] // 14 bfloat16 patterns
quant_vectors: Array[(Int, Double)] // 11 int8 codes at scale 0.0078125
fixed_vectors: Array[(Int, Double)] // 11 raw values at frac 3
```

`fp_vectors.mbt` goes further: 171 operand pairs per format with the expected
result of each of the four operations, so the table checks arithmetic and not
only widening. `verify_vectors()` returns `(checked, failed)`,
`moon run cmd/main -- verify` prints `vectors 60/60 reproduce`, and a test
fails if any row stops reproducing.

`fp8_vectors.mbt` publishes the other direction: all 256 patterns of `E4M3`
and all 256 of `E5M2`, each with its exact value and a marker for NaN or
infinity. A caller porting either format to another language can compare
against those rows without running this code.

## Licensing

The code in this repository is Apache-2.0. Parts of it are ports of
llama.cpp's `ggml-quants.c` — `k4_scale_min` from `get_scale_min_k4`, and the
`Q2_K` through `Q6_K` block decoders — and llama.cpp is MIT licensed. Those
portions are used under the MIT terms, whose text and copyright line
(`Copyright (c) 2023-2026 The ggml authors`) are kept verbatim in
`THIRD_PARTY/llama.cpp/LICENSE`, together with `NOTICE.md` mapping each derived
function to its upstream counterpart. No C source is vendored or linked; the
rest of the project, including the 16-bit float arithmetic, fixed-point, fp8,
conversions and quantizers' surrounding layer, is original and Apache-2.0 only.

## Roadmap

- 0.11: `E4M3` and `E5M2`, each checked pattern by pattern against a rational
  table and round-tripped
- 0.12: `Q4_K`, `Q6_K` and `Q5_K` super-blocks, the formats behind the
  Q4_K_M, Q5_K_M and Q6_K files llama.cpp ships, cross-checked against the
  `gguf` package
- 0.13: direct conversions between the formats, exact where the target holds
  more significand bits, and checked by exhaustion
- 0.14: `Q2_K` and `Q3_K`, so every K-quant type llama.cpp defines reads here
- 0.15: `build_gguf`, `quantize_q8_0` and `quantize_q4_0`, so the bytes a
  reader consumes can also be produced and handed back to llama.cpp's tooling
- 0.16: metadata on both sides — `GgufKv` in the writer, typed pairs in the
  reader, and `standard_metadata` for the architecture and quantization
  version a loader requires
- 0.17: fp8 arithmetic — product, sum and difference on the integer core, a
  separate `E4M3` decoder for the exponent field that carries 256 to 448, and
  `e4m3_dot` / `e5m2_dot`, every operand pair compared against a rational
  reference
- 0.18: `quantize_q6_k`, the first K-quant writer — a 210-byte super-block
  with per-group sub-scales, its error bounded at `max / 62` and its bytes read
  back by the official package
- 0.19: `quantize_q4_k` and `quantize_q5_k`, the formats whose blocks carry a
  min as well as a scale
- 0.20: the `F16` and `BF16` tensor types on both sides, so a container can hold
  this library's own numbers — compared bit for bit, not within a bound
- 0.21: the legacy `Q4_1` and `Q5_1` blocks, the two formats that store an
  affine map instead of an offset
- 0.22: `quantize_q2_k` and `quantize_q3_k`, the two coarsest types, so every
  format a container carries now reads and writes
- 0.23: `E4M3::div` and `E5M2::div`, so the 8-bit formats carry all four
  operations — the quotient by long division with a sticky bit, saturation
  where E4M3 has no infinity to return
- 0.24: float metadata on both sides — F32/F64 scalars and F32/F64 arrays
  in `put_kv` and `read_value`, so the normalization parameters a LLaMA
  header carries survive a container round trip
- later: a quantization search that matches llama.cpp's least-squares choice
  rather than rounding a single scale, so `Q4_K` compresses like llama.cpp's

## License

Apache-2.0.
