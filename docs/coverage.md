# Coverage check: what the ecosystem already has

Snapshot taken 2026-11-26 from `https://mooncakes.io/api/v0/modules`, which
returns the full module index in one response (3975 modules). Counts are
substring matches over `name + description + keywords`, then verified by
reading the matching descriptions, because plain substring matching
produces false positives.

## Low-precision numeric layer

| Query | Matches | Meaning |
|---|---|---|
| `fixed point` | 0 | no fixed-point arithmetic |
| `int8` | 0 | no integer quantization type in any description |
| `int16` | 0 | no 16-bit integer type |
| `f16` / `fp16` / `half float` | 0 | no binary16 |
| `bfloat16` | 0 | no bfloat16 |
| `float16` | 0 | no float16 |
| `correctly rounded` | 0 | no rounding-correctness suite |

Noise worth naming: `quantiz` has 6 matches, all image colour quantization
(`pixelate`) or GGUF container reading (`soehi/gguf`, "read-only GGUF
container parsing and ggml block dequantization"). `saturat` has 3 matches,
all equality saturation in e-graph libraries — a different meaning of the
word.

## Adjacent modules and why they are not the same thing

- **`Luna-Flow/floating` 0.12.0-pre** — "Arbitrary-precision binary, decimal,
  and interval arithmetic ... with checked operations". Different numeric
  domain: arbitrary precision and intervals, not 16-bit storage formats.
- **`moonbit-community/softfloat` 0.1.0** — "Software floating-point
  arithmetic with explicit rounding and exception state". Emulates IEEE
  float semantics without providing binary16 or bfloat16 types.
- **`soehi/gguf` 0.1.3** — reads GGUF headers and dequantizes ggml blocks
  into float. It consumes low-precision data; it does not expose the types.
  This is the strongest evidence that demand exists while the type layer
  does not.
- **`matrixlt/moon-onnx` 0.2.0** — pure-MoonBit ONNX inference engine.
  Re-checked at source level rather than from the description: the repository
  is `matrixlt/moon-onnx`, and `packages/ml_kernels/quant/quant.mbt` implements
  `quantize_u8_per_tensor`, `quantize_i8_per_tensor`, `dequantize_u8_per_tensor`,
  `dequantize_i8_per_tensor` and `round_half_to_even`, following the
  `QuantizeLinear` / `QLinearMatMul` specification.
  `packages/onnx/ops/quant.mbt` wraps them as graph operators.

  What that means for the gap claim, stated plainly: **per-tensor int8/uint8
  affine quantization is not a gap by itself.** Those operators exist and are
  written correctly (round half to even, clamped to the integer range).

  What is still absent, checked by code search over that repository:
  `bfloat16`, `float16`, `per_channel`, `requant` all return 0 matches. So
  there is no 16-bit float type, no per-channel scale, no integer-only
  requantization path, no fixed-point type, no GGML block format (Q4_0, Q5_0,
  Q8_0), and no error reporting. The operator lives inside a graph runner and
  is not an importable type layer.

  This project's contribution should therefore be argued on those axes, not
  on "no int8 support in the ecosystem".

## 16-bit arithmetic

`moonbit-community/softfloat` does implement software floating-point
arithmetic with explicit rounding, but over its own emulated types rather than
as binary16 or bfloat16 values a caller can store and combine. `matrixlt/moon-onnx`
has no `float16` or `bfloat16` anywhere, so it has no arithmetic on them
either. Nothing in the index exposes "a binary16 value you can add, subtract,
multiply and divide with a correctly rounded result" — and a type that can be
stored but not operated on is a conversion table, not a numeric layer. That is
the axis this release fills, which is also why the work is done on the
significand instead of by widening to binary64.

## 8-bit float formats

The same scan returns no `float8`, `e4m3` or `e5m2` match. `matrixlt/moon-onnx`
casts tensors through ONNX's `float8` types but does not expose an 8-bit float
as a store-and-inspect type, and `soehi/gguf`'s block readers decode 4- and
5-bit integers rather than 8-bit floats. What was missing in 0.11 was the
exact decode, the classification predicates, and the rounding behaviour on the
way back — including E4M3's unusual corner where the largest finite value and
the NaN share an all-ones exponent.

The arithmetic on these formats is a separate question, and the answer is not
"missing because nobody thought of it". `xfp8` stores 8-bit floats and converts
them; a search of the index for a product, a sum or a quotient over `e4m3` or
`e5m2` returns nothing, in the same way that binary16 had a conversion path but
no arithmetic. The reason is worth stating plainly, because it decides how much
value a dot product here can carry: fp8 is a storage format in inference, and
the multiply itself is not where the difficulty is — the difficulty is the
single rounding, the saturation boundary at 448, and the accumulator. Writing
it on the integer core is what makes it checkable against rational arithmetic,
and it is what allows the claim that the three backends return the same bits
rather than three answers that agree to within a step. Division is the case
that makes the point sharpest: a quotient is not a whole number of
significand steps, so it needs a remainder carried into the rounding, and the
quotient of two 8-bit values can land exactly on a midpoint — 488 of the
`E4M3` pairs and 400 of the `E5M2` pairs do.

## GGUF block coverage in the ecosystem

`soehi/gguf` 0.1.3 is more than a header reader. Its `src/tensor/dequant.mbt`
dispatches on ggml type ids 0, 1, 2, 6, 8, 12 and 14 — F32, F16, Q4_0, Q5_0,
Q8_0, Q4_K and Q6_K — and its `scale_min_k4` unpacks the same twelve bytes this
project does. Stated plainly: **Q4_K and Q6_K dequantization is not a gap**,
because a MoonBit caller can already get those weights as `Float`.

What that module does not provide, checked file by file: no `Q5_K` (id 13),
no `Q2_K` (10) or `Q3_K` (11), no binary16 or bfloat16 arithmetic, no fp8, no
fixed-point format with a selectable rounding mode, and no error report. Its
output is `Float` tied to the `Bytes` of a GGUF payload. The layer this project
argues for — a value you can store, convert with a stated rounding, and feed
into the same report as every other format — sits outside it. That is the axis,
not the block map.

As of 0.14.0 the five K-quant types are complete here — 10, 11, 12, 13 and 14 —
while the module above stops at 12 and 14. The two new ones are the smallest
prize in this release and the honest framing is that completeness is the claim,
not novelty: `Q2_K` and `Q3_K` were the only K-quant formats a caller could not
read in MoonBit at all.

## Writing GGUF containers in the ecosystem

The same file-by-file check turns up nothing on the writing side. `soehi/gguf`
exposes dequantization functions — payload bytes in, values out — and no
function that produces bytes: no header assembly, no metadata, no tensor
entry, no quantizer. `xfp8` and `msl-gguf` likewise stop at values.
Serializing a container in MoonBit was, as far as this scan reaches, not done.

That absence is worth one sentence of caution, because "nobody does it" is
the kind of claim this project has been told not to lean on. The claim here
is narrower and checkable: the bytes `build_gguf_with_metadata` writes are
opened by `gguf`, the Python package maintained by the organisation that
publishes llama.cpp, which reports `general.architecture`, the quantization
version and both tensors, and dequantizes them with maximum errors of exactly
half a quantization step. A writer another implementation accepts, with the
metadata another implementation requires, is not a self-argument.

The metadata is the part that decides interchange rather than readability: a
loader asks for `general.architecture` and `general.quantization_version`
before it touches a block, so a container with a correct tensor table and no
pairs parses here and is still refused there. Both are written now.

What is still not written, stated rather than implied: `Q8_1`. It is left out
on purpose rather than pending: its block holds `d` and a sum of products for
the dot-product kernels, and a loader never dequantizes it, so a container does
not contain one to write. Float metadata — binary32 and binary64 scalars and
their arrays — is written and read since 0.24; the official package reads the
emitted container's bits unchanged, which is the check that matters for the
normalization parameters a LLaMA header carries.

`Q4_1` and `Q5_1` went in for the opposite reason. They are the only formats
whose block stores the affine map outright — two f16 values, `d` and `m`, and a
weight comes back as `d * q + m` with q unsigned — so there is no scale rule to
choose: `d = (max - min) / qmax` and `m = min` put the block minimum on code 0
and the error at `(max - min) / (2 * qmax)`. The one thing to get wrong is the
block size, and it was got wrong: 18 and 22 bytes were used at first, copied
from the block types without a min, and the test found it by writing past the
end of the payload. Twenty and twenty-four, the second pair of bytes being a
value rather than a bit pattern to subtract.

Because the rule is fixed, the two also make a good demonstration of when a
quantizer is lossless. Over a ramp that steps by 1/16, `Q5_1` has 31 codes per
block and `d` lands on exactly 1/16, so the official package returns the input
with zero error — not a property of the format but of the input meeting enough
codes. `Q4_1` on the same data spends 0.0625 against a 0.0645752 bound. The
checker prints both and, more usefully, checks that each value is the code the
rule predicts, rebuilt from `d` and `m` read out of the payload block by block.

The two payloads that are not blocks at all — type 1 `F16` and type 30 `BF16` —
went in last, and they are the ones this project is best placed to write. Every
other format delegates its definition to another implementation; these two are
IEEE 754 binary16 and the truncated binary32 the bf16 papers describe, which is
what this module already implements and tests over the full pattern space. So the
claim changes shape: not "within a bound another tool accepts", but "the bits
another tool reads are the bits the rounding rule specifies".

`Q2_K` and `Q3_K` were the last two types that read and did not write; that is
closed in 0.22, with the caveat those two carry: at two and three bits per
weight no writer can do better than a sixth of the block range for `Q2_K` and a
fourteenth for `Q3_K`, and that is the format speaking, not the rule chosen.
`Q2_K` also inherits the directional limit `Q4_K` has — its min can only
subtract, so a group that never goes negative keeps a floor at zero and has to
climb with three codes while a group straddling zero gets its floor moved to its
own minimum. llama.cpp has the same asymmetry for the same reason; it hides it in
a scale search rather than removing it.

`Q4_K` and `Q5_K` are worth one note because their blocks carry a min as well
as a scale. A weight comes back as `d * sc * q - dmin * m`, which makes each
group of 32 a floor plus a step — and makes the min directional: it can raise a
group's floor toward zero, never push it below. Data centred on zero is the case
that fits; a group entirely above zero has a floor of zero and must reach its
top with the codes alone. The ramp used in the tests has four such groups, which
is why `Q4_K` spends 0.016 there and `Q5_K` only 0.0079. Both numbers are the
bound the format implies, not a defect.

The first version of that writer sized each group by its range instead of its
distance above the floor. On data straddling zero the two are the same, so the
ramp's negative half looked right; on the positive half every group clipped to
code 15 and the error reached 0.377. Two things caught it — a unit test that
re-derives each code from the unpacked sub-scale and min, and a checker that
fails if the official package's value is not the predicted multiple. A bound
alone would have passed, because 0.377 still looks like a plausible weight.

The `Q6_K` writer deserves the same note on scope, because it is the one place
where this project produces a block whose bytes cannot be compared with
llama.cpp's. llama.cpp quantizes each group by searching several scales and
keeping the least-squares winner; the writer here rounds a single scale per
group. Matching would mean reproducing that search in the same float arithmetic,
and a writer that is bit-identical but unreadable would serve nobody. What is
claimed is narrower: the block is a legal `Q6_K` block, the official package
reads it, every weight comes back within `max / 62`, and every returned value
equals the one the documented rule predicts. Whether the search is worth porting
is a question about compression ratio, not about the format.

The `Q6_K` layout is also where the packing rule bites: a 6-bit code is split
across a nibble and a two-bit field, so an exchange rate between them is easy
to get wrong in a way that still produces plausible numbers. The first version
here did exactly that — OR-ed a 6-bit code into a nibble without masking, so
bits 4 and 5 overwrote the other half — and the error went from 0.008 to 0.054
without any value becoming absurd. That is the reason the checker compares
against predicted codes instead of only against a bound.

## Conversions between the low-precision formats

The 3975-module scan found no module that converts between binary16 and
bfloat16 in MoonBit at all, let alone between the two 8-bit float formats;
the patterns such a module would need (xfp8, msl-gguf, and the K-quant reader
above) stop at producing a `Float` and never take a low-precision pattern as
input again. So the six directions here are new surface, not a rebuild.

The claim they carry is narrower and checkable: one rounding, on the
significand, with no binary32 step in between. Two of the six do not round at
all, and the changelog says which and why rather than calling all conversions
"exact".

## Fields where the ecosystem is already dense (do not rebuild)

Recorded so the choice above is a deliberate comparison, not an accident:

| Area | Existing modules |
|---|---|
| Unicode normalization / collation | `Atman-Angle/moonbit-unicode`, `CaptainK-65/moon-collate`, `chawyehsu/stringprep` |
| Linear programming | `Freon793/moonopt` (sparse revised simplex + presolve) |
| Graph algorithms | `moonbitstack/moongraph` plus at least seven pathfinding modules |
| Exact decimal / money | `moonbit-community/decimal`, `haol-05/moonmoney` |
| Robust geometric predicates | `t-ujiie-g/robust`, `ZYK-ai-nb/moon-geo` |
| Mutation testing | `f4ah6o/turtles`, `Magic486/moon_mutest` |
| Cross-target behaviour parity | `ZhangBowen2006/moonbit-target-parity`, `ZBZ-ai-nb/cakecheck` |
| License / supply-chain audit | `clbbbb/moonbit-license-audit`, `Delthin/moon_license_scan` |

## Method limits

The index has no server-side search; every `?q=`, `?search=`, `?page=`
parameter is ignored and the full list is returned. Filtering is therefore
local and substring based. A module whose description omits the relevant
term will not appear above, so the counts are a lower bound on density, and
the zero rows were confirmed by reading the descriptions of the closest
matches rather than trusted blindly.
