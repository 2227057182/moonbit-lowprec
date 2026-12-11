# Changelog

## 0.24.0 — 2026-12-11

Float metadata on both sides. The writer refused F32/F64 metadata and the
reader reported it as `Other`, so a LLaMA header's normalization parameters
could not survive a container round trip; this release closes that.

- `GgufValue` gains `F32(Double)`, `F64(Double)`, `F32Arr(Array[Double])`
  and `F64Arr(Array[Double])`. `put_kv` encodes GGUF types 6 and 12 as
  little-endian binary32/binary64 and type 9 arrays with their element type
  and count; `read_value` decodes the same pairs back to `Double` and
  materialises float arrays. Other array element types stay `Arr(elem, count)`
  and are skipped, as before.
- `GgufFile::float` and `GgufFile::float_array` look the pairs up by key,
  accepting either width. `payload_f32` fills an F32 tensor payload with the
  same binary32 rounding.
- `emit-gguf-float` writes an 832-byte container with sixteen metadata pairs:
  `llama.attention.layer_norm_rms_epsilon` and `llama.rope.freq_base` as
  binary32, a binary64 probe, and `tokenizer.ggml.scores` as an eight-element
  binary32 array, plus one F32 tensor. `tools/check_float_meta.py` reads it
  with the official `gguf` package and compares the bits — epsilon
  `0x3727C5AC`, freq base `0x461C4000`, the F64 probe exact, all eight score
  patterns unchanged.
- Four new white-box tests pin bit-for-bit scalar and array round trips,
  header-size accounting with payload alignment, and signed-zero/infinity
  special values. 128 tests pass on `wasm`, `wasm-gc` and `js`; all eight
  external checkers still pass.
## 0.23.0 — 2026-12-09

The fourth operation on the 8-bit formats. `E4M3` and `E5M2` could be added,
subtracted and multiplied; a quotient was the one answer the library could not
give, and it is the operation that is not a handful of integer steps.

- `E4M3::div` divides the significands by long division: a 24-bit head for the
  quotient, the remainder carried as a sticky bit in the lowest position, one
  rounding at the end. The sticky bit is what a midpoint needs — without it an
  exact tie plus a nonzero remainder would round to even on a value that is not
  a tie.
- `E5M2::div` goes through the shared core that `F16` and `BF16` use, so the
  infinity cases are the ones IEEE 754 defines: `x / 0` is infinity, `0 / 0`
  and `inf / inf` are NaN, `x / inf` is a signed zero.
- `E4M3` has no infinity to return, so `x / 0` there saturates at 448 with the
  quotient's sign — the answer the format already gives to `448 * 2` — and
  `0 / 0` is the canonical `0x7F`. A NaN operand is canonicalised rather than
  copied, so `0xFF / 1` is `0x7F`.
- `fp8-sweep <format> div` prints all 65536 quotients per format as the same
  256×256 hex table, and `tools/fp8_sweep.py` gained a `div` reference: it
  decodes both operands to `Fraction`, divides exactly, and rounds once. Both
  tables agree with it with 0 mismatches.
- The quotients are the case where a scalar test cannot carry the weight: 488
  `E4M3` pairs and 400 `E5M2` pairs divide to a value exactly halfway between
  two patterns, which is where a second rounding shows up. The tests pin the
  tie at `3 * 2^-9 / 2` to the even subnormal, `1 / 0` to 448 with its sign,
  and `1 / -448` to `-0`.
- 124 tests pass on `wasm`, `wasm-gc` and `js`; five are new.
## 0.22.0 — 2026-12-09

The two coarsest block types. `Q2_K` and `Q3_K` were the last formats this
project could read and not write; with them every format a container carries
reads and writes here.

- `quantize_q2_k(values)` writes 84 bytes per 256 weights: a four-bit sub-scale
  and a four-bit min for each group of sixteen, 64 bytes of two-bit codes, then
  f16 `d` and f16 `dmin`. The rule places each group's floor on its own minimum
  through `dmin * m` and covers what is left with three codes, so the widest
  group fixes `d` and the others take the proportional sub-scale.
- `quantize_q3_k(values)` writes 110 bytes: 32 high-bit bytes, 64 code bytes,
  twelve bytes carrying sixteen six-bit sub-scales and f16 `d`. A weight spans
  -4..3 and the high bit says which half, so no min is needed; each group asks
  for a step that fills both directions and the largest fixes `d`.
- `emit-gguf-small` writes both into one 668-byte container over a ramp whose
  second super-block covers half the range of the first, so a shared scale
  cannot pass. `tools/check_small.py` reads it with the `gguf` package and
  rebuilds `d`, `dmin` and every sub-scale from the payload before predicting a
  code: `Q2_K` comes back within 0.0586 of a 0.0827 bound and `Q3_K` within
  0.0585 of the same, with all 1024 values equal to the predicted code.
- Two defects the tests caught: the zero block was not all zero bytes (the
  `Q3_K` scale bias of 32 sets bits even for a zero scale, and the high bits were
  being set for a group with no step), and the first `Q2_K` rule used the group
  width where it needed the distance above the floor, which made a positive
  group collapse onto its top code.
- 119 tests pass on `wasm`, `wasm-gc` and `js`; five are new.
## 0.21.0 — 2026-12-09

The two legacy block types. `Q4_1` and `Q5_1` store an affine map outright — two
f16 values, `d` and `m`, and `d * q + m` with q unsigned — so they were the last
formats a GGUF file carries that this project could read but not write.

- `quantize_q4_1(values)` and `quantize_q5_1(values)`, 20 and 24 bytes per 32
  weights. The rule is the affine one the fields exist for: `d = (max - min) /
  qmax`, `m = min`, so the block minimum sits on code 0 and the error is at most
  half a step.
- Reading them back was the same rule inverted, and the block sizes are the
  part that is easy to get wrong: `Q4_1` is 20 bytes, not the 18 of `Q4_0`,
  because the second f16 is a value rather than a bit pattern to subtract. The
  first version used 18 and 22, which the test found by writing past the end of
  the payload array.
- `emit-gguf-legacy` writes both tensors into one 368-byte container;
  `tools/check_legacy.py` rebuilds `d` and `m` per block from the payload and
  asserts the bound and the predicted code per weight. `Q4_1` comes back within
  0.0625 of a 0.0645752 bound; `Q5_1` at 0, because a ramp that steps by 1/16 is
  exactly representable in 31 codes.
- `Q8_1` is not implemented on purpose: its block holds `d` and a sum of
  products for the dot-product kernels, and a loader never dequantizes it, so a
  container does not contain one.
- 114 tests pass on `wasm`, `wasm-gc` and `js`; four are new.
## 0.20.0 — 2026-12-09

The two tensor types whose payload is this library's own number format. A GGUF
container can now hold binary16 and bfloat16 weights, written here and read back
bit for bit.

- `payload_f16(values)` and `payload_bf16(values)` — two bytes per weight,
  little-endian, rounded by `F16::from_double` and `BF16::from_double`. No
  blocks, no scales: type 1 and type 30 are the formats themselves.
- `dequantize_tensor` gains both branches, and `GgufTensor::byte_size` returns
  `n * 2` for them — without that the payload offsets of every later tensor
  would be wrong, which is what the third test pins.
- `emit-gguf-half` writes both tensors over the ramp `(i - 128) / 256 * 1.5` into
  one 1280-byte container; `tools/check_half.py` compares all 512 patterns with
  the rounding rules instead of a tolerance, numpy for binary16 and a
  half-to-even shift for bfloat16. Container checked in as `container_half.gguf`.
- This is the first check in the project with no error budget at all: the other
  formats are quantized, so their claim is a bound; these two are exact
  conversions, so the claim is equality of bits.
- 110 tests pass on `wasm`, `wasm-gc` and `js`; three are new.
## 0.19.0 — 2026-12-09

The other four K-quant super-blocks can now be written. `quantize_q4_k` and
`quantize_q5_k` produce the formats whose blocks carry a min alongside a scale,
so the write side covers every K-quant type the reader accepts.

- `quantize_q4_k(values)` — 144 bytes per 256 weights: two f16 scales, twelve
  packed bytes with eight 6-bit sub-scales and eight 6-bit mins, 128 nibble
  bytes. `quantize_q5_k` is the same block plus 32 bytes of fifth bits, at 176.
- The twelve scale bytes are the inverse of `k4_scale_min`: sub-scales 0..3 in
  the low six bits of bytes 0..3, mins 0..3 in bytes 4..7, and for 4..7 the low
  nibbles of bytes 8..11 with the top two bits folded back into bytes 0..3 and
  4..7. The writer is checked against a second implementation of that layout in
  `tools/check_kquant.py`, which unpacks the bytes itself.
- A weight comes back as `d * sc * q - dmin * m`, so a group is a floor plus a
  step, and the min can only raise the floor. The rule: `dmin = lower / 63` for
  the deepest excursion below zero, `m` that group's share of it, `need` the
  largest `gmax + dmin * m`, `d = need / (63 * qmax)`, sub-scale 63 for the
  group that set `need` and proportional elsewhere. The error is at most half a
  step.
- The first version sized each group by its range, which is right for data
  around zero and wrong for a group entirely above it: the floor there is zero,
  so a range-sized step cannot reach the top, and every positive group clipped
  to code 15 — 0.377 of error on the ramp. The unit test caught it.
- `emit-gguf-q4k` and `emit-gguf-q5k` print the container, both scales and the
  eight unpacked pairs; `tools/check_kquant.py` reads either one with the
  official package and asserts the bound and the predicted code per value. On
  the ramp: `Q4_K` 0.0160151 against 0.0166726, `Q5_K` 0.00790071 against
  0.00806594. Containers checked in as `container_q4k.gguf` (368 bytes) and
  `container_q5k.gguf` (400 bytes).
- 107 tests pass on `wasm`, `wasm-gc` and `js`; five are new.

## 0.18.0 — 2026-12-09

The first K-quant writer. The reader could take apart all five llama.cpp
super-blocks; now one of them can be built: `quantize_q6_k` turns 256 values
into a 210-byte `Q6_K` block.

- `quantize_q6_k(values)` — 128 bytes of low nibbles, 64 bytes of high bits,
  16 signed sub-scales and one f16 scale. The super-block scale is
  `max / 3937`, so the largest weight sits on code 31; each group of sixteen
  takes a sub-scale rounded to at most 127, and every weight is stored as the
  rounded quotient plus 32, clamped to 0..63.
- The rule is not llama.cpp's least-squares search. It rounds one scale per
  group, which makes the bytes predictable by hand and the error a stated
  bound: for a block whose largest weight is `max`, every weight returns within
  `max / 62`. The documentation says which of the two it is.
- `moon run cmd/main -- emit-gguf-q6k` writes a 434-byte container with one
  `Q6_K` tensor over a linear ramp from -0.5 to 0.49609375, prints the block
  scale and the sixteen sub-scales, and the hex. The bytes are checked in as
  `container_q6k.gguf`.
- `tools/check_q6k.py` reads that container with the official `gguf` package
  and asserts two things: the maximum error is 0.00764573 against the 0.00806452
  bound, and every value equals `step * clamp(round(x / step), -32, 31)` — the
  code the encoder's rule predicts. The second assertion is what catches
  packing: a nibble in the wrong half yields a value that is not that multiple.
- The first version failed exactly there: it OR-ed a 6-bit code into a nibble
  without masking, so bits 4 and 5 overwrote the neighbouring half. Maximum
  error 0.054 against a bound of 0.008, which is what sent the search to the
  packing rather than to the scale.
- 102 tests pass on `wasm`, `wasm-gc` and `js`; three are new.

## 0.17.0 — 2026-12-09

Arithmetic on the 8-bit floats. `E4M3` and `E5M2` could be stored, classified
and converted; now they multiply, add and subtract, and a dot product over
either format accumulates to binary32.

- `E4M3::mul` / `add` / `sub` / `neg` and the same four on `E5M2`. Both use
  the integer core: decode into `m * 2^e`, combine exactly in 64 bits, round
  once. No float instruction, so all three backends return the same bits.
- `E4M3` gets its own decoder, `e4m3_parts`. The shared one reads an all-ones
  exponent as infinity or NaN, which is right for binary16, bfloat16 and
  `E5M2` but wrong here: `E4M3` spends that exponent on 256 through 448 and
  reserves only mantissa 7 for NaN. The rational sweep below caught the
  consequence — a quarter of the format returning NaN from products — on its
  first run.
- Overflow saturates at 448 rather than becoming infinity, which `E4M3`
  cannot store; the value that would round to the NaN pattern, 480, saturates
  too, so `0x7F` is still the only NaN. `E5M2` keeps IEEE behaviour: overflow
  gives infinity, `infinity * 0` and `infinity - infinity` give NaN.
- `e4m3_dot` and `e5m2_dot` sum exact products in binary64 and return
  binary32. That is not what hardware does — tensor cores accumulate at 24
  bits — and the documentation says so; this layer's accumulator is wider, and
  the vectors record what it returns.
- `moon run cmd/main -- fp8-sweep <e4m3|e5m2> <mul|add|sub>` prints all 65536
  results as a 256×256 table of hex pairs. `tools/fp8_sweep.py` rebuilds the
  same table from exact rational arithmetic and compares every entry: 393216
  results, 0 mismatches. The tests keep a weighted checksum of each table,
  taken from the reference rather than from this code, so the sweep is pinned
  on three backends without embedding the answers.
- `arith e4m3|e5m2 <a> <b>` prints sum, difference and product for one pair.
- 99 tests pass on `wasm`, `wasm-gc` and `js`; seven are new.

## 0.16.0 — 2026-12-09

Metadata on both sides of the container. A file written here now carries the
pairs a loader reads before it looks at a block, and the reader keeps them
instead of skipping them.

- `GgufKv` and `GgufValue` describe a metadata pair: unsigned and signed
  8/16/32/64-bit integers, booleans, strings, and arrays recorded by element
  type and length.
- `build_gguf_with_metadata(tensors, kvs, alignment)` writes the pairs into
  the header, counts them, and places the tensor table after them. A
  `general.alignment` pair overrides the alignment argument, since that is the
  value a reader will use.
- `standard_metadata(architecture, name)` returns `general.architecture`,
  `general.name` and `general.quantization_version` = 2 — the three a model
  container needs to be interchangeable. `moon run cmd/main -- emit-gguf`
  writes them, so the inspector's output is a complete version 3 file of 338
  bytes: table to 249, payload at 256, Q8_0 at 256, Q4_0 at 320.
- `parse_gguf` now returns `kvs` as typed values, and `GgufFile::string` /
  `GgufFile::u32` look one up by key. `general.alignment` still decides the
  payload start.
- Float metadata is not written; when read it comes back as `Other` with its
  type id, which keeps the walk correct without inventing a number through a
  type this layer does not have.
- `container.gguf` is the sample the inspector prints, checked in beside the
  1554-byte fixture.
- `tools/check_written.py` now asserts the metadata as well as the payload:
  the official `gguf` reader reports `general.architecture = 'llama'`,
  `general.quantization_version = 2`, and both blocks within half a step.
- 92 tests pass on `wasm`, `wasm-gc` and `js`; four are new.

## 0.15.1 — 2026-12-08

Licensing fix. The K-quant readers carry code ported from llama.cpp's
`ggml-quants.c`, which is MIT licensed, and the repository held only the
Apache-2.0 text.

- `THIRD_PARTY/llama.cpp/LICENSE` holds the upstream MIT text verbatim, with
  the copyright line `Copyright (c) 2023-2026 The ggml authors`.
- `THIRD_PARTY/llama.cpp/NOTICE.md` maps every derived function to its
  upstream counterpart and states what was not taken (no C source vendored or
  linked).
- `gguf.mbt`, `gguf_write.mbt`, `tools/emit_gguf_test.py` and
  `tools/make_gguf_fixtures.py` now say in their headers which parts are ports
  and point at the notice.
- `README.md` gains a Licensing section. The project stays Apache-2.0; the
  MIT terms apply to the derived portions, which is what the MIT condition
  asks for.
- No behaviour change: 88 tests still pass on `wasm`, `wasm-gc` and `js`.

## 0.15.0 — 2026-11-27

The writing path: containers can now be produced, not only read, and filled
with two quantizers.

- `GgufTensorOut` and `build_gguf(tensors, alignment)` emit a GGUF v3
  container: the 24-byte prefix, one tensor entry each, and every payload at
  an offset aligned to the container's alignment. No metadata is written,
  so `kv_count` is zero and `data_start` follows the table.
- The nine payloads of the 1554-byte fixture go through `build_gguf` and
  `parse_gguf` unchanged — names, kinds, sizes and bytes — which is the
  round trip a writer has to survive.
- `quantize_q8_0` packs 32 values into 34 bytes: `amax / 127` as a binary16
  scale, then one signed byte per weight rounded half away from zero and
  clamped to -127..127, with negative codes stored as their two's complement.
- `quantize_q4_0` packs the same span into 18 bytes: `amax / 8` as the scale,
  codes in -8..7 biased by eight, low nibble for weights 0..15 and high
  nibble for 16..31.
- `hex4` prints a single pattern; `bytes_hex` prints a whole array, so
  `moon run cmd/main -- emit-gguf` can put a container on one line.
- `tools/check_written.py` hands that hex to the official `gguf` package:
  210 bytes, two tensors, maximum errors of exactly 0.00390625 for Q8_0 and
  0.0625 for Q4_0 — half a step each, computed by another implementation
  on bytes written here.
- 88 tests pass on `wasm`, `wasm-gc` and `js`; three are new.
- Not written, and stated as such: metadata pairs, and the K-quant
  super-block layouts, which the reader takes apart but the writer does not
  yet assemble.

## 0.14.0 — 2026-11-27

`Q2_K` and `Q3_K`, the two super-blocks that complete the llama.cpp K-quant
family.

- `dequantize_tensor` handles kind 10 (`Q2_K`, 84 bytes) and kind 11
  (`Q3_K`, 110 bytes). With `Q4_K`, `Q5_K` and `Q6_K` from 0.12.0, every
  K-quant type llama.cpp defines now reads here.
- `Q2_K`: sixteen scale bytes, each a four-bit scale in the low nibble and a
  four-bit min in the high nibble, then 64 bytes of four 2-bit weights each,
  then f16 `d` and f16 `dmin`. Sixteen weights share a byte, and the value is
  `d * sc * q - dmin * m`.
- `Q3_K`: 32 high-bit bytes, 64 bytes of 2-bit weights, twelve bytes holding
  sixteen 6-bit scales and f16 `d`. The third bit inverts the offset: set keeps
  the 0..3 code, clear subtracts four. That inversion is why llama.cpp flips
  the mask bit rather than just shifting it.
- `k3_scale` unpacks the scales: below eight, the low nibble of byte `i` holds
  the low four bits; from eight, the high nibble of byte `i - 8`. The two high
  bits sit in bytes eight to eleven, one two-bit field per byte and per group
  of four scales.
- The fixture grew to 1554 bytes and nine tensors, still built by
  `tools/make_gguf_fixtures.py` and still read back by the two independent
  implementations.
- All 256 values of each new block match the official `gguf` package with zero
  difference, checked by a one-off probe that asserted every value before the
  sampling literals in the suite stayed.
- Two tests are permanent: the payload sizes and the sixteen decoded scales,
  so a byte-order regression fails on the scale table even if the sampled
  weights stay in range.
- `moon test`: 85 tests, 85 passing on wasm, wasm-gc and js.

## 0.13.0 — 2026-11-27

Direct conversions between the formats, in integer arithmetic.

- `convert.mbt` adds `F16::from_bf16`, `BF16::from_f16`, `F16::from_e4m3`,
  `F16::from_e5m2`, `E5M2::from_e4m3` and `E4M3::from_e5m2`. None of them
  goes through binary32: the sign moves as a bit, the exponent is added to or
  rebased from a bias, and the significand is shifted once, with ties to even
  when bits are dropped.
- bfloat16 to binary16 is the one direction that never rounds, because seven
  significand bits fit in ten. Only the exponent range changes: values above
  65504 become infinity (28674 patterns), and everything below half of 2^-24
  becomes zero (26112 patterns, the 254 subnormals among them).
- e5m2 to e4m3 is exact for normals for the same reason in reverse, saturates
  at 448 (60 patterns: both infinities, the two 448s and 56 larger values) and
  sends the three subnormals to zero.
- The exhaustive check found a real defect in this release. `round_shift_even`
  took a shift of 64 or more straight to a right shift, but MoonBit's `Int64`
  shifts wrap modulo the word width, so `1 << 71` became `1 << 7` and a
  bfloat16 value near 1.6e-27 came out as the smallest binary16 subnormal
  instead of zero. Shifts of 64 or more now return zero with the reason written
  down, and the exhaustive bfloat16 to binary16 test covers the case.
- Seven new tests, 83 in all: every bfloat16 pattern (65536, NaN compared by
  class only) and every binary16 pattern against the binary64 path, the
  positive bfloat16 half checked for monotonicity with zero backward steps,
  all 256 patterns of e4m3 and e5m2 into binary16, the 256 e4m3 to e5m2
  patterns, and the 256 e5m2 to e4m3 patterns with the saturation count fixed
  at 60.
- The CLI gained `convert <from> <to> <bits>`, covering the six integer
  conversions plus binary16 into either fp8 format.

## 0.12.0 — 2026-11-27

The three K-quant super-blocks, the formats behind the Q4_K_M, Q5_K_M and
Q6_K files llama.cpp ships.

- `dequantize_tensor` handles `Q4_K` (kind 12), `Q5_K` (kind 13) and `Q6_K`
  (kind 14). A K-quant block covers 256 weights rather than 32, so
  `byte_size` grows a super-block branch: 144 bytes for `Q4_K`, 176 for
  `Q5_K`, 210 for `Q6_K`.
- `Q4_K`: f16 `d`, f16 `dmin`, twelve packed bytes, then 128 bytes of 4-bit
  weights. The twelve bytes hold eight six-bit sub-scales and eight six-bit
  mins; the second four of each take their high two bits from bytes that
  already carry the first four. Each 32 weights become
  `d * sc * q - dmin * m`, with the sub-block index advancing every 64 weights.
  The unpacking follows llama.cpp's `get_scale_min_k4` bit for bit.
- `Q5_K`: the same twelve packed bytes and the same per-32 formula, with a
  fifth bit per weight stored in 32 shared bytes. Group `g` reads bit `2g` of
  the shared byte for the low nibbles and bit `2g+1` for the high nibbles,
  which is why the llama.cpp kernel shifts a mask rather than advancing the
  pointer.
- `Q6_K`: 128 low nibbles, 64 bytes of high bits, sixteen int8 sub-scales and
  an f16 scale. Weights are 6-bit signed-biased-by-32, sub-scales are signed,
  and the four weight lanes of each 32-value group take scales at `is + 0/2/4/6`.
- The fixture container grew to 1264 bytes with one block of each of the seven
  supported types, so the whole chain is exercised through the same reader a
  caller uses.
- Two independent implementations agree with this one. `tools/emit_gguf_test.py`
  is written from the block layouts alone, and the maintained `gguf` Python
  package (from the organisation that publishes llama.cpp) dequantizes the
  same blocks to the same 256 values with a maximum difference of zero.
- `gguf_kquant_wbtest.mbt`: the twelve-byte scale unpacking against a hand
  written table, both bit paths, the six-bit maximum, and the super-block
  payload sizes.

## 0.11.0 — 2026-11-27

The 8-bit float formats used for fp8 inference.

- `E4M3` (`float8_e4m3fn`): one sign, four exponent bits with a bias of 7,
  three significand bits, no infinity. `0x7E` is 448 and `0x7F` is NaN, so
  the NaN test is `(bits & 0x7F) == 0x7F` and not "exponent all ones"; the
  rules are stated in the source so the corner is not discovered by surprise.
- `E5M2` (`float8_e5m2`): five exponent bits, two significand bits,
  infinities at `0x7C`/`0xFC`, and six NaN patterns.
- Both widen exactly to binary32, narrow with round-to-nearest ties-to-even
  and gradual underflow, and carry the classification predicates. `E4M3`
  saturates at 448 as ONNX `Cast` does, with `from_float_overflow_nan` for
  callers that want overflow to become NaN; anything past the 480 midpoint
  takes one of those two paths. `E5M2` overflows to infinity.
- `fp8_vectors.mbt`: 256 rows per format, decoded with exact rational
  arithmetic by `tools/gen_fp8_vectors.py`. The tests compare every pattern,
  round-trip every finite one, check that the positive half increases
  strictly with the pattern, and count the NaNs (2 and 6).
- CLI: `fp8 <e4m3|e5m2> <bits>`.

## 0.10.0 — 2026-11-27

Two more GGML block formats, so a container's common tensor types can all be
read.

- `dequantize_tensor` now handles `Q5_0` (kind 6) and `Q8_0` (kind 8) next to
  `F32` and `Q4_0`. Q5_0 blocks are 22 bytes: one f16 scale, four bytes of
  fifth bits, sixteen packed nibbles, weight j taking bit j and weight j+16
  taking bit j+16. Q8_0 blocks are 34 bytes: one f16 scale and thirty-two
  signed bytes. `byte_size` follows the same three layouts.
- The fixture container grew from 384 to 576 bytes and now holds one block of
  each of Q4_0, Q5_0 and Q8_0 plus the F32 vector. The block readers are
  checked against a second implementation of the layouts written for
  `tools/emit_gguf_test.py`, which reads the fixture and emits the expected
  values as literals: every weight is a multiple of the 0.5 scale, so the
  comparison is exact and the assertion carries no tolerance.
- Docs and roadmap follow; the submission text still fits its byte limit.

## 0.9.0 — 2026-11-27

Arithmetic on the 16-bit float types, and the reader checked against a
released model.

- `F16::add / sub / mul / div` and `BF16::add / sub / mul / div`. One integer
  core serves both formats: the operands are decoded to `m * 2^e`, combined
  exactly in 64 bits, and rounded once when encoded. Round to nearest ties to
  even, gradual underflow, overflow to infinity, NaN and infinity
  propagation, and `(-0) + (-0)` keeping the sign. No binary64 instruction is
  used, so the results do not depend on backend float support.
- The bfloat16 exponent gap (2^-133 to 2^128) is wider than 64 bits can
  align. Beyond a fifty-bit gap the smaller operand is below half an ulp and
  the sum returns the larger operand unchanged; the sweep found this case by
  producing a zero from a shift of 126 bits, and a zero operand added to
  `1.0` then failed.
- `fp_vectors.mbt`: 171 operand pairs per format, generated by
  `tools/gen_fp_vectors.py` from exact rational arithmetic with a single
  rounding. Covers overflow edges, the subnormal floor, non-terminating
  quotients and a quotient landing exactly on a tie.
- `parse_gguf_header` reads only the fixed 24-byte prefix, so a file can be
  identified and sized without holding its payload.
- Tests against a released model: the first bytes of `stories260K.gguf`
  (sha256 `270cba1b…`, 48 tensors, 19 metadata entries) are in the suite, and
  the reader agrees with llama.cpp's reader and with an independent Python
  reader written for the test. A 384-byte container with a Q4_0 block and an
  F32 vector is parsed and dequantized end to end.
- Sixty-four tests, passing on `wasm`, `wasm-gc` and `js`.
- `tools/make_gguf_fixtures.py` and `tools/emit_gguf_test.py` rebuild the
  fixtures and the test from the files, so the embedded hex cannot drift.

## 0.8.1 — 2026-11-26

- `parse_gguf` checks every tensor extent against the buffer. A header that
  advertises payload which is not there now returns `None` instead of
  letting a later read run past the end.
- Test for a container truncated by eight payload bytes: the header still
  parses, so only the extent check catches it. Forty-three tests.
- `tools/make_gguf.py` regenerates the 324-byte fixture and prints the same
  hex the tests embed, byte for byte.

## 0.8.0 — 2026-11-26

GGUF container reading, so the types meet real data.

- `parse_gguf` reads a GGUF v3 header: version, alignment, and the tensor
  table with names, dimensions, ggml type and payload offset. Metadata is
  skipped except `general.alignment`; arrays recurse.
- `dequantize_tensor` turns `F32` and `Q4_0` tensors into binary64 values.
  Q4_0 goes block by block: 32 weights from 16 packed bytes, weight `j` in
  the low nibble and weight `j+16` in the high nibble.
- `bytes_from_hex` lets a container travel as text, because the buildable
  targets have no file access.
- `cmd/main gguf <hex>` runs the whole chain and prints per-tensor size plus
  the SNR of a further int8 quantization.
- Three tests against a 324-byte container built by an independent script:
  header fields, both tensor payloads, and rejection of a non-GGUF buffer.
  Forty-two tests total, passing on the three backends.

## 0.7.0 — 2026-11-26

Published reference vectors.

- `vectors.mbt` exports `f16_vectors`, `bf16_vectors`, `quant_vectors` and
  `fixed_vectors`: pattern plus the exact binary64 value it must produce,
  sixty rows in total.
- `verify_vectors()` returns `(checked, failed)`; `cmd/main verify` prints
  `vectors 60/60 reproduce`.
- Two tests: the table must reproduce in full, and it must still contain the
  extremes of each type.
- An adjacent module was re-checked at source level:
  `matrixlt/moon-onnx` does implement per-tensor int8/uint8 quantization, so
  the gap is narrower than a description scan suggests. The gap claims in
  `docs/coverage.md` and the README now say what is actually absent
  (binary16/bfloat16 types, fixed-point, per-channel scale, integer
  requantization, error reporting) instead of "no int8 anywhere".

## 0.6.0 — 2026-11-26

Quantization error reporting.

- `quantization_report(values, params, mode)` returns `QuantReport` with
  `max_abs_error`, `mean_abs_error`, `snr_db` and `count`.
- `snr_db` is `10 * log10(signal energy / error energy)`; exact reproduction
  reports positive infinity instead of a sentinel.
- `cmd/main report` runs a 256-sample sine through all four rounding modes
  so the cost of truncation is visible as a number (about 5.5 dB here).
- Six new tests, thirty-seven total, still passing on the three backends.

## 0.5.0 — 2026-11-26

A command-line inspector for the types above.

- `cmd/main` executable with `f16`, `bf16`, `fixed`, `quant`, `requant`,
  `q4_0` and `selftest` subcommands, built on `@env.args()` only.
- `requant` prints the derived multiplier and shift next to the resulting
  code, so the integer path can be inspected instead of assumed.
- `Rounding` and `Overflow` constructors are now `pub(all)`: callers
  outside the package could previously only reach them through
  `Rounding::from_int` / `Overflow::from_int`, which made the API awkward to
  use from another package.
- No change to the library logic; all thirty-one tests still pass on the
  three backends.

## 0.4.0 — 2026-11-26

Affine quantization on top of the fixed-point core.

- `QuantParams` with `int8`/`uint8` ranges, `quantize`, `dequantize`.
- `RequantScale::from_scales` normalizes `scale_in / scale_out` into a
  31-bit multiplier plus a shift.
- `requantize` runs entirely on integers: 64-bit product, one rounding, one
  clamp.
- Per-channel parameters, 64-bit integer dot product.
- `ggml_q4_0_dequantize` reads a real GGML Q4_0 block, wiring `F16` into a
  container format.
- `Fixed` multiplication restricted to fields up to 16 bits, and the
  requantization product widened to 64 bits, because `Int` is a 32-bit word
  in this dialect. Both limits are documented rather than hidden.
- Thirty-one tests passing on wasm, wasm-gc and js.
## 0.3.0 — 2026-11-26

Fixed-point arithmetic.

- `Fixed` type: `raw * 2^-frac` in a `width`-bit field, stored in `Int`.
- Five rounding modes (`TowardZero`, `TowardNegative`, `TowardPositive`,
  `NearestEven`, `NearestAway`) defined on the magnitude with the sign
  restored, so negatives follow the named direction.
- Two overflow modes (`Saturate`, `Wrap`), applied only when a result is
  settled into the field.
- `add`, `sub`, `neg`, `abs`, `mul`, `div`, `rescale`, plus `mul_raw` for
  exact multi-term accumulation.
- Exhaustive tests: 327680 multiplication results against an independent
  `Double` reference, exact widening multiply over all 8-bit pairs, and
  saturation/wrap over every 16-bit raw value.
- `Rounding::from_int` and `Overflow::from_int` for command-line parsing.
- Twenty-three tests passing on wasm, wasm-gc and js.

## 0.2.0 — 2026-11-26

bfloat16 joins binary16.

- `BF16` type, raw pattern storage, same surface as `F16`.
- Widening to binary32 is a shift and exact for every pattern.
- Narrowing with round-to-nearest ties-to-even, plus `from_float_truncate`
  for the drop-the-tail hardware conversion. NaN payloads that would
  truncate into infinity are re-quieted.
- Exhaustive round-trip over all 65536 patterns (65282 non-NaN) and
  monotonicity over the positive finite range.
- `F16` constants moved to `F16::name` form so both types present the same
  API shape.
- Fourteen tests passing on wasm, wasm-gc and js.

## 0.1.0 — 2026-11-26

First cut: IEEE 754 binary16.

- `F16` type stored as a raw 16-bit pattern.
- Exact widening to binary32 for every pattern including subnormals;
  narrowing with round-to-nearest, ties-to-even, overflow to infinity and
  gradual underflow.
- Eight tests, two of them exhaustive over all 65536 patterns.
