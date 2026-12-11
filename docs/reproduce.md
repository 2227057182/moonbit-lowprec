# Reproduce the results

Requires `moon` (tested with 0.1.20261023 and 0.1.20261104) and a checkout of
this repository. Python 3 with `numpy` is needed only to regenerate the
reference tables, not to run the tests.

```sh
moon check
moon test --target wasm
moon test --target wasm-gc
moon test --target js
```

Expected: `moon check` finishes with no errors; on 0.1.20261023 no warnings,
on 0.1.20261104 the only output is the deprecation notice for
`Double::from_int` / `Int64::from_int`. Each test run prints
`Total tests: 128, passed: 128, failed: 0`. The command-line inspector
reproduces the numbers quoted in the proposal:

```sh
moon run cmd/main --target wasm -- f16 0x0002
moon run cmd/main --target wasm -- bf16 0x3F80
moon run cmd/main --target wasm -- fixed 3 1 16
moon run cmd/main --target wasm -- quant 1.25 0.05 0
moon run cmd/main --target wasm -- requant 25 0.05 0 0.01 128
moon run cmd/main --target wasm -- report
moon run cmd/main --target wasm -- verify
moon run cmd/main --target wasm -- selftest
moon run cmd/main --target wasm -- convert bf16 f16 0x3F80
moon run cmd/main --target wasm -- convert e5m2 e4m3 0x7C
moon run cmd/main --target wasm -- emit-gguf > written.txt
python tools/check_written.py written.txt
```

The last two commands close the writing path from the other side: `emit-gguf`
quantizes 32 values into a Q8_0 block and a Q4_0 block, writes the three
metadata pairs a loader needs, builds a 338-byte container around them and
prints its hex; `check_written.py` hands those bytes to the official `gguf`
Python package, which must report `general.architecture = 'llama'`,
`general.quantization_version = 2`, list both tensors, dequantize them with
errors of exactly 0.00390625 and 0.0625 — half a step each — and exit zero.

The same bytes are checked in as `container.gguf`, so the sample can be opened
without running anything.

The float-metadata path is checked the same way:

```sh
moon run cmd/main --target wasm -- emit-gguf-float > out/floatmeta.txt
python tools/check_float_meta.py out/floatmeta.txt
```

`emit-gguf-float` writes an 832-byte container with sixteen metadata pairs —
the RMSNorm epsilon and rope base as binary32, a binary64 probe, an
eight-element binary32 tokenizer score array and one F32 tensor. The checker
hands the bytes to the official `gguf` package and compares the raw bits:
epsilon `0x3727C5AC`, freq base `0x461C4000`, the F64 probe exact, all eight
score patterns unchanged. This is the check that closes the gap where float
metadata was dropped on read and refused on write.

The container command needs the file bytes on the command line, because
the targets this project builds for have no file access:

```sh
python tools/make_gguf.py            # writes tiny.gguf, prints its hex
moon run cmd/main --target wasm -- gguf <that hex>
```

## The Q6_K container

The K-quant writer is checked the same way, by giving its bytes to the other
implementation:

```sh
moon run cmd/main --target wasm -- emit-gguf-q6k > out/q6k.txt
python tools/check_q6k.py out/q6k.txt
```

The emitter builds a 434-byte container holding one `Q6_K` tensor over the
linear ramp `-0.5 + i/256`, and prints the super-block scale, the sixteen
sub-scales and the hex. The checker opens that container with the official
`gguf` package and asserts two things: the maximum error is at most `max / 62`
(the bound the encoder states), and every value the package returns equals
`step * clamp(round(x / step), -32, 31)` with `step = d * sub_scale` — the code
the documented rule predicts. The second assertion is the packing check; a
nibble in the wrong half of a byte, or a high bit in the wrong two-bit field,
produces a value that is not that multiple.

Expected output:

```
container 434 bytes, tensor block_q6_k, 256 values
  d = 0.00012695789, sub-scales [127, 111, 95, 79, 64, 48, 32, 16, 15, 31, 47, 63, 78, 94, 110, 126]
  max error 0.00764573, rms 0.00289242, bound 0.00806452
  every value is the code the documented rule predicts
```

The same bytes are checked in as `container_q6k.gguf`.

## The two formats with a min

`Q4_K` and `Q5_K` are checked by the same script, which tells them apart by the
block size the emitter prints:

```sh
moon run cmd/main --target wasm -- emit-gguf-q4k > out/q4k.txt
moon run cmd/main --target wasm -- emit-gguf-q5k > out/q5k.txt
python tools/check_kquant.py out/q4k.txt
python tools/check_kquant.py out/q5k.txt
```

`check_kquant.py` unpacks the twelve scale bytes from the container with the
reader's rule rather than reading them out of the emitter's output, so the
packed six-bit fields are compared with a second implementation. It then asks
the official package for the values and asserts the bound (half the largest
step) and the predicted code per weight.

Expected output:

```
container 368 bytes, tensor block_q4_k, 256 values
  d = 0.00052928925, dmin = 0.0079345703
  sub-scales [15, 15, 16, 16, 15, 31, 47, 63]
  mins       [63, 47, 32, 16, 0, 0, 0, 0]
  max error 0.0160151, rms 0.00498905, bound 0.0166726
  every value is the code the documented rule predicts
```

and for `Q5_K`, 400 bytes, `max error 0.00790071, bound 0.00806594`. The
containers are checked in as `container_q4k.gguf` and `container_q5k.gguf`.

`python tools/make_gguf.py` is deterministic: it writes 324 bytes, and the
same hex string is the one embedded in `gguf_wbtest.mbt`, so the fixture
used by the tests can be regenerated and compared byte for byte.

The arithmetic reference table and the GGUF fixtures are regenerated the same
way, and the generator refuses to guess:

```sh
python3 tools/gen_fp_vectors.py > fp_vectors.mbt
python3 tools/gen_fp8_vectors.py > fp8_vectors.mbt
python3 tools/make_gguf_fixtures.py path/to/stories260K.gguf   # prints hex
python3 tools/emit_gguf_test.py path/to/stories260K.gguf       # rewrites the test
```

`gen_fp_vectors.py` prints the table on stdout and writes the numpy cross-check
to stderr: `numpy float16: 684 agreement, 0 disagreement`. The model used for
the real-file check is `stories260K.gguf`, 1,185,376 bytes, sha256
`270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`, available
from `ggml-org/models` on Hugging Face. It is not vendored here; only its
first 24 bytes are, because that is what the identification path reads.

`f16 0x0002` prints `value=1.1920929e-7` (2 × 2^-24), `requant` prints
`multiplier=1342177280 shift=28 code=253 value=1.25`, `report` prints
49.64783777764896 dB for nearest-even against 43.7 to 44.3 dB for the three
truncating modes, `verify` prints `vectors 60/60 reproduce`, and `selftest`
prints `selftest 7/7 passed`.

## The fp8 sweep

The 8-bit arithmetic is the first part of this library that cannot be checked
against a precomputed table of answers: the tables would hold 524288 entries.
Instead the implementation prints its results and a reference recomputes them.

```sh
moon run cmd/main --target wasm -- fp8-sweep e4m3 mul > out/e4m3-mul.txt
python tools/fp8_sweep.py out/e4m3-mul.txt e4m3 mul
moon run cmd/main --target wasm -- fp8-sweep e4m3 div > out/e4m3-div.txt
python tools/fp8_sweep.py out/e4m3-div.txt e4m3 div
```

The input is 256 lines of 256 hex pairs: line `a`, column `b`, the pattern
returned for operands `a` and `b`. The reference in `tools/fp8_sweep.py`
decodes each pattern to a `Fraction`, does the operation exactly, and rounds
once to the format — nearest, ties to even, saturating at 448 for `E4M3` and
overflowing to infinity for `E5M2`. It is not derived from the implementation
and shares no table with it.

All eight combinations — both formats, product, sum, difference and quotient — must print
`65536 pairs, 0 mismatches`:

| format | operation | digest |
| --- | --- | --- |
| e4m3 | mul | 113759391 |
| e4m3 | add | 328918802 |
| e4m3 | sub | 201048794 |
| e5m2 | mul | 212533234 |
| e5m2 | add | 761353029 |
| e5m2 | sub | 272141441 |
| e4m3 | div | 183780147 |
| e5m2 | div | 651950086 |

`python tools/fp8_sweep.py --digest e4m3 mul` prints the checksum of the
reference table alone, and the numbers above are those values: they were
computed without reading this implementation's output. The tests assert the
same eight checksums, so the exhaustive comparison is part of `moon test` on
every backend, at the cost of a few seconds rather than a megabyte of
literals.

## What each exhaustive test covers

- `exhaustive roundtrip over all 65536 patterns` — all binary16 patterns
  except NaN widen to binary32 and narrow back unchanged (63490 checked).
- `exhaustive roundtrip over all 65536 bfloat16 patterns` — 65282 checked.
- `f16 add over all patterns against the probes` — 65536 patterns × 12
  probes, 786432 results against the double path.
- `f16 multiply over all patterns against the probes` — another 786432.
- `f16 divide and subtract over all patterns against the probes` — 1572864.
- `bf16 add and multiply over all patterns against the probes` — 1572864.
- `bf16 divide and subtract over all patterns against the probes` — 1572864.
- `binary16 arithmetic reproduces the exact reference table` — 171 pairs ×
  four operations, values from rational arithmetic, 684 bit-exact results;
  the same for bfloat16. `the reference table covers the boundaries` asserts
  the table really reaches subnormals and infinities.
- `exhaustive 8-bit multiplication across five rounding modes` — 65536
  operand pairs × 5 modes compared with an independent `Double` reference.
- `exhaustive widening multiply is exact` — the same pairs, raw product
  returned bit for bit.
- `exhaustive saturate and wrap on every 16-bit raw value` — all 65536 raw
  values, adding one, both overflow modes.
- `integral requantization matches the double reference` — all 256 int8
  codes.
- `nearest even never exceeds half a step` — 990 signal points across
  -0.99..0.99, bound is half the scale; `toward zero is worse than nearest
  even` requires a strictly larger maximum error on the same points.
- `snr matches a double reference` — the reported decibels equal
  `10 * log10(signal / noise)` computed directly in `Double`.
- `published vectors reproduce` — all 60 published rows re-checked against
  the live implementation, and `vector table covers the extremes of every
  type` pins both ends of each type so a trimmed table cannot pass silently.
- `parse the tiny gguf header` — every header field of the 324-byte
  container: version, alignment, both tensor names, dimensions, ggml types,
  offsets and computed byte sizes.
- `dequantize a q4_0 tensor and an f32 tensor` — 64 weights block by block,
  both nibble orders, plus the eight F32 values.
- `the fixed header of a released model is read correctly` — the first 24
  bytes of `stories260K.gguf` resolve to version 3, 48 tensors and 19
  metadata entries, the same values llama.cpp reports.
- `a short buffer is enough to identify a file` — and the same bytes with a
  broken magic are refused.
- `a fixture container parses and dequantizes` — a 1554-byte container with
  one block each of Q4_0, Q5_0, Q8_0, Q4_K, Q6_K, Q5_K, Q2_K and Q3_K plus an
  F32 vector; offsets, payload position and fifty-one sampled weights end to
  end.
- `k4 scale and min unpacking covers both bit paths` — the twelve packed
  bytes of a K-quant super-block against an eight-row table written by hand.
- `k4 scale and min reach the six bit maximum` — 63 in the low six bits and
  the nibble-only path for the second four.
- `K-quant payload sizes follow the 256-weight super-block` — 144, 210 and
  176 bytes per block, and their double-block multiples.
- `the q2_k and q3_k payload sizes follow the super-block` — 84 and 110, the
  two sizes that were left out until every K-quant type read here.
- `the twelve q3_k scale bytes unpack to sixteen signed fields` — all sixteen
  values against the fixture's packed table, which is where a byte-order error
  shows up first.
- `a container written here reads back with the same payloads` — all nine
  blocks of the fixture copied into a container built by `build_gguf`, then
  read back: names, kinds, sizes and every payload byte unchanged.
- `q8_0 quantization keeps every weight within half a step` — 32 values,
  34 bytes, 0.004 on the dequantized result.
- `q4_0 quantization keeps every weight within half a step` — the same span,
  18 bytes, scale 0x3000 in the first two bytes and 0.0625 on the result.
- `the metadata a model container needs survives a write and a read` — the
  three pairs of `standard_metadata`, read back by key, with the table length
  computed by hand as 207 bytes and the payload at 224.
- `an alignment written as metadata decides where the payload starts` — a
  `general.alignment` pair of 64 must move `data_start` in the reader too.
- `integer and boolean metadata round-trip through the writer` — signed 8-bit,
  unsigned 16-bit, boolean and 64-bit values.
- `f32 and f64 metadata scalars survive write and read bit for bit` — the
  RMSNorm epsilon and rope base as binary32, the F64 probe as an exact double,
  and the F32 tensor payload dequantized exactly.
- `float arrays materialise with their element width` — an eight-element
  binary32 score table and a binary64 array, with the patterns checked.
- `float metadata accounts for header size and keeps payload aligned` — the
  writer's size table and the reader's walk agree, so `data_start` does not
  drift, and the first tensor offset stays zero.
- `special float values survive as their bit patterns` — infinity and
  negative zero keep their bits through the metadata path.
- `the container the inspector prints is a complete version 3 file` — 338
  bytes, three pairs, payload at 256, pinned so a key-order change fails here.
- `a non-gguf byte array is rejected` — 24 bytes of junk must not parse.
- `a truncated payload is rejected` — the same header with the last eight
  payload bytes removed: the header alone still parses, so only the extent
  check can catch it.
- `every e4m3 pattern agrees with the rational table` — all 256 patterns,
  value by value against `fp8_vectors.mbt`.
- `every e5m2 pattern agrees with the rational table` — the same for the
  other format, including its infinities.
- `narrowing reproduces every finite pattern` — both formats, signed zero and
  subnormals included.
- `positive values increase with the pattern` — strict monotonicity on the
  positive half of each format.
- `e4m3 saturates or reports overflow, and has no infinity` and
  `e5m2 keeps ieee infinities` — the 480 rounding boundary, an infinity input
  that E4M3 cannot store, and the infinities E5M2 can.
- `e4m3 subnormal rounding and the tie at 1.5 ulp` — the subnormal floor and
  a tie that ties-to-even must break toward the even pattern.
- `nan patterns are exactly the ones the formats define` — 2 and 6.
- `published constants match their patterns` — 448, 57344, 2^-9, 2^-6, 2^-16,
  2^-14.
- `every bfloat16 pattern reaches binary16 as the double path does` — all
  65536 patterns, NaN compared by class; the counts are pinned at 28674
  overflowing to infinity and 26112 flushing to zero.
- `every binary16 pattern reaches bfloat16 as the double path does` — all
  65536 patterns against the binary64 round, ties to even.
- `bfloat16 to binary16 keeps the order of the finite patterns` — 0..0x7F7F
  must not go backwards, and the test counts any step that does.
- `every e4m3 pattern widens exactly` and `every e5m2 pattern widens exactly`
  — 256 patterns each into binary16.
- `e4m3 reaches e5m2 as the float path does` — 256 patterns, one significand
  bit dropped.
- `e5m2 reaches e4m3 as the float path does, saturating above 448` — 256
  patterns, with 60 of them saturated.
- `e4m3 product rounds once at the top of the range` — 448 × 2 saturating,
  1.5 × 1.5 landing on 2.25, and 256 × 1 staying in the extended exponent.
- `e4m3 subnormal products round to even` — the tie at 2^-10 between zero and
  2^-9.
- `e4m3 sums keep the sign of zero` — `(-0) + (-0)`, `x + (-x)`, and `0x79`
  summing as 288 rather than as a NaN.
- `e5m2 follows IEEE 754 where e4m3 cannot` — overflow to infinity,
  `infinity * 0`, `infinity - infinity`.
- `fp8 dot products widen to binary32` — 5 and 10 from the arithmetic, NaN
  propagation, and a shorter second vector.
- `every e4m3 operand pair matches the rational reference` and
  `every e5m2 operand pair matches the rational reference` — the eight
  checksums above, 524288 results in total.
- `e4m3 quotients are exact where the pair allows it` and the two rounding
  tests after it — hand-checked quotients, the midpoint at 3 × 2^-9 / 2 that
  ties to even, saturation of 1 / 0 at 448, and the sign underflow to zero
  keeps.
- `every fp8 quotient matches the rational reference` — the two division
  checksums, all 65536 quotients per format.
- `a written q6k block keeps every weight inside half its group step` — the
  ramp quantized, wrapped in a container, parsed and dequantized; every value
  is a whole number of steps in -32..31 and no further from the input than
  half the largest step.
- `a q6k block of zeros is two hundred and ten zero bytes` — no scale, no
  stray code.
- `each q6k super-block carries its own scale` — 512 values in two blocks an
  order of magnitude apart, with the two f16 scales 10x apart and both blocks
  inside the bound.
- `a written q4_1 block is an affine map with code zero at the minimum` — the
  payload decoded back into `d` and `m`, every value a whole code on the map.
- `a written q5_1 block is the same map with twice the codes` — the same ramp
  within a 1/31 step, which also exercises codes at 16 and above, so the fifth
  bits are read from the right positions.
- `a legacy block of one value writes no scale` — a constant block leaves the
  payload zeroed rather than inventing a step.
- `legacy and block tensors keep their offsets in one container` — a `Q4_1`, a
  `Q4_0` and a `Q5_1` in one file, which only works if 20 and 24 are the sizes
  the reader assumes.
- `a written q2k block puts each group's floor on its minimum` — the payload
  decoded back into `d`, `dmin` and the sixteen scale bytes, every weight a code
  on its own group map, and the group holding the block minimum on code zero.
- `a written q3k block reaches both ends of its three-bit range` — the same ramp
  against sixteen six-bit sub-scales, asserting that codes from both halves of
  -4..3 occur, which is what the high bits decide.
- `a q2_k and a q3_k block of zeros is all zero bytes` — no scale, no bias, no
  high bits invented for a block that carries nothing.
- `a constant block keeps its value in five or eight codes` — one repeated value,
  positive and negative, so a writer that collapses to a zero block is caught.
- `the two smallest k-quants sit next to the old blocks in one container` — a
  `Q2_K`, a `Q3_K` and a `Q4_0` in one file, to check the three strides and the
  alignment between them.
- `the two half types share the container with the block formats` — a 512-byte
  `F16` tensor followed by a `Q8_0` block, so a wrong payload size for type 1
  would misplace the block.
- `a written q4k block lands on the codes its rule predicts` and the same for
  `q5k` — the packers re-derive every code from the unpacked sub-scale and min,
  then compare the reader's value with `step * q - offset` to a millionth.
- `a k-quant block of zeros is all zero bytes` — no stray scale or min.
- `a k-quant block of one repeated value keeps it` — the zero-range fallback:
  sub-scale 63 and every code at `qmax`, so the reader returns 0.75 rather than
  a zero block.
- `each k-quant super-block carries its own two scales` — the same 10x check on
  the scale field of `Q4_K`.

## The two unpacked tensor types

```sh
moon run cmd/main --target wasm -- emit-gguf-half > out/half.txt
python tools/check_half.py out/half.txt
```

The container holds one `F16` tensor and one `BF16` tensor over the ramp
`(i - 128) / 256 * 1.5`. Both payloads are this module's own format, two bytes
per weight, so the check is bit equality: every pattern the official reader
returns must be the one IEEE 754 binary16 (numpy) or bfloat16 (a half-to-even
shift on the binary32 bits) assigns to that value.

Expected output:

```
container 1280 bytes
  f16_tensor: type 1, 256 values, 512 bytes
    every pattern is the rounded ramp value (f16)
  bf16_tensor: type 30, 256 values, 512 bytes
    every pattern is the rounded ramp value (bf16)
```

The container is checked in as `container_half.gguf`.
## The legacy blocks

```sh
moon run cmd/main --target wasm -- emit-gguf-legacy > out/legacy.txt
python tools/check_legacy.py out/legacy.txt
```

One container, two tensors: `Q4_1` (20 bytes per 32 weights) and `Q5_1` (24,
the extra four holding the fifth bits) over the ramp `(i - 32) / 16`. The checker
rebuilds `d` and `m` from each block of the payload before predicting a code, so
a block with the wrong stride fails at the first value rather than drifting.

Expected output:

```
container 368 bytes
  legacy_q4_1: type 3, 2 blocks of 20 bytes, d = 0.12915039, m = -2
    max error 0.0625, rms 0.0366418, bound 0.0645752
    every value is the code the documented rule predicts
  legacy_q5_1: type 7, 2 blocks of 24 bytes, d = 0.0625, m = -2
    max error 0, rms 0, bound 0.03125
    every value is the code the documented rule predicts
```

`Q5_1` is exact here because the ramp steps by 1/16 and the block has 31 codes:
`d` lands on exactly 1/16. The container is checked in as
`container_legacy.gguf`.
## The two coarsest blocks

```sh
moon run cmd/main --target wasm -- emit-gguf-small > out/small.txt
python tools/check_small.py out/small.txt
```

One container, two tensors of 512 weights: `Q2_K` (168 bytes, two 84-byte
super-blocks) and `Q3_K` (220 bytes, two of 110). The second super-block covers
half the range of the first, so a scale shared between them cannot pass.

Expected output:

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

The error here is the format, not the writer: four or eight levels across a
range of one cannot do better than an eighth of it per step. The container is
checked in as `container_small.gguf`.
## Where the reference values come from

The float conversions are checked by their own round-trip and monotonicity
properties over the full pattern space, which is stronger than comparing a
handful of values against a published table.

The arithmetic reference table is built from `fractions.Fraction`: each
operand is decoded to an exact rational, the operation is carried out exactly,
and the result is rounded once by the rules of IEEE 754-2019 — no floating
point anywhere on the reference side, so a double-rounding habit cannot be
inherited. As a third opinion the same binary16 pairs are also evaluated with
numpy's `float16`, which agreed on all 684 results.

Fixed-point and quantization results are compared against an independently
written `Double` path, so a mistake would have to be made twice in exactly the
same way to pass.

The fp8 table is produced by `tools/gen_fp8_vectors.py` from `Fraction`
arithmetic written straight from the two format definitions — no float
anywhere — so every row is exact and the MoonBit side is compared against
values it had no part in producing.

The fp8 arithmetic has no such table, because it would need 524288 rows. The
reference lives in `tools/fp8_sweep.py` instead and runs on demand: it decodes
both operands to `Fraction`, does the operation exactly, rounds once, and
compares the result with the table the implementation printed. The eight
checksums in `fp8_arith_wbtest.mbt` and `fp8_div_wbtest.mbt` are the reference's
own sums, not the implementation's, which is what lets `moon test` pin the
sweep on three backends without carrying the answers.

The GGUF fixtures come from `tools/make_gguf_fixtures.py`, which is a separate
implementation of the container format from the one under test. The block
layouts are checked a second way: `tools/emit_gguf_test.py` reads the fixture
and dequantizes it with an implementation written from the layouts alone,
then writes the expected values into the test as literals, so the two sides
share no code. The real file's header values were cross-checked with
llama.cpp's reader.

A third opinion covers the K-quant blocks. Installing the `gguf` package
(`python -m pip install gguf`) and dequantizing the same block bytes through
`gguf.quants.dequantize` gives values that match the fixture literals
exactly, with a maximum difference of 0.0 on all 256 values of each of the
five blocks — `Q2_K` and `Q3_K` were compared value by value with a one-off
probe before being reduced to the literals in the suite. That package is
maintained by the organisation that publishes llama.cpp, so the layout is
not being judged by this repository alone — `soehi/gguf` 0.1.3, an
independent MoonBit module, reads the same `Q4_K` and `Q6_K` blocks too, though
not `Q2_K`, `Q3_K` or `Q5_K`.

## Known platform constraints

`Int` is a signed 32-bit word here. Fixed-point multiplication therefore
supports fields up to 16 bits (product below 2^30), and requantization
forms its ~2^38 product in `Int64`. Both limits are in the README and in
the changelog.

