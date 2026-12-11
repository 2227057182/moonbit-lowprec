/// Writing GGUF containers, and the quantizers that make a payload worth
/// writing: `Q8_0`, `Q4_0`, `Q6_K`, `Q4_K` and `Q5_K`. Together with the reader
/// they close the loop — bytes a caller builds here parse back with the same
/// tensor table, and a file written here is readable by llama.cpp's tools.
///
/// The quantizers follow the block layouts and the round-half-away-from-zero
/// rule of llama.cpp's `ggml-quants.c`, which is MIT licensed; the notice is in
/// `THIRD_PARTY/llama.cpp/`. The K-quant quantizers use their own scale rule
/// rather than llama.cpp's least-squares search, which is documented on each.

/// One tensor to write: its name, shape, ggml type and payload bytes. The
/// payload must already match the type, since the writer does not quantize
/// on its own; `quantize_q8_0` and `quantize_q4_0` produce the two block
/// formats.
pub(all) struct GgufTensorOut {
  name : String
  dims : Array[Int]
  kind : Int
  payload : Array[Byte]
}

/// A metadata value. GGUF stores these as typed scalars; this covers the
/// integer, boolean, string and floating-point kinds a model header carries.
/// Floating-point metadata is what keeps a LLaMA model's normalization
/// parameters — `layer_norm_rms_epsilon`, `rope.freq_base` and the tokenizer
/// score table — inside the container instead of dropping them on write.
pub(all) enum GgufValue {
  U8(Int)
  I8(Int)
  U16(Int)
  I16(Int)
  U32(Int)
  I32(Int)
  U64(Int64)
  I64(Int64)
  Bool(Bool)
  Str(String)
  /// A binary32 metadata scalar (GGUF type 6).
  F32(Double)
  /// A binary64 metadata scalar (GGUF type 12).
  F64(Double)
  /// A binary32 array (GGUF type 9 whose element type is 6), e.g. the
  /// tokenizer's `scores` table.
  F32Arr(Array[Double])
  /// A binary64 array (GGUF type 9 whose element type is 12).
  F64Arr(Array[Double])
  /// An array of another element type, kept as element type and length. The
  /// elements are not materialised, which is enough to walk a tokenizer table.
  Arr(Int, Int)
  /// A type this layer does not interpret, kept as its GGUF type id.
  Other(Int)
}

/// One metadata pair: a key and its typed value.
pub(all) struct GgufKv {
  key : String
  value : GgufValue
}

/// The three pairs a model container needs to be accepted by llama.cpp's
/// loader: the architecture, a name, and the quantization version, which is
/// 2 for the block formats written here. Writing these is the difference
/// between a container this project can read and one other tooling accepts.
pub fn standard_metadata(architecture : String, name : String) -> Array[GgufKv] {
  [
    { key: "general.architecture", value: Str(architecture) },
    { key: "general.name", value: Str(name) },
    { key: "general.quantization_version", value: U32(2) },
  ]
}

fn gguf_type_id(v : GgufValue) -> Int {
  match v {
    U8(_) => 0
    I8(_) => 1
    U16(_) => 2
    I16(_) => 3
    U32(_) => 4
    I32(_) => 5
    Bool(_) => 7
    Str(_) => 8
    F32(_) => 6
    F64(_) => 12
    F32Arr(_) | F64Arr(_) => 9
    Arr(_, _) => 9
    U64(_) => 10
    I64(_) => 11
    Other(t) => t
  }
}

fn gguf_value_size(v : GgufValue) -> Int {
  match v {
    U8(_) | I8(_) | Bool(_) => 1
    U16(_) | I16(_) => 2
    U32(_) | I32(_) | F32(_) => 4
    U64(_) | I64(_) | F64(_) => 8
    Str(s) => 8 + s.length()
    F32Arr(xs) => 12 + 4 * xs.length()
    F64Arr(xs) => 12 + 8 * xs.length()
    Arr(_, _) => 0
    Other(_) => 0
  }
}

fn put_i64(out : Array[Byte], at : Int, v : Int64) -> Unit {
  for i = 0; i < 8; i = i + 1 {
    out[at + i] = Int::to_byte((v >> (8 * i)).to_int() & 255)
  }
}

fn put_ascii(out : Array[Byte], at : Int, s : String) -> Unit {
  for i = 0; i < s.length(); i = i + 1 {
    out[at + i] = Int::to_byte(s[i].to_int() & 255)
  }
}

fn put_kv(out : Array[Byte], at : Int, kv : GgufKv) -> Int {
  let mut o = at
  put_u64(out, o, kv.key.length())
  put_ascii(out, o + 8, kv.key)
  o = o + 8 + kv.key.length()
  put_u32(out, o, gguf_type_id(kv.value))
  o = o + 4
  match kv.value {
    U8(v) | I8(v) => {
      out[o] = Int::to_byte(v & 255)
      o + 1
    }
    U16(v) | I16(v) => {
      put_u16(out, o, v)
      o + 2
    }
    U32(v) | I32(v) => {
      put_u32(out, o, v)
      o + 4
    }
    U64(v) | I64(v) => {
      put_i64(out, o, v)
      o + 8
    }
    Bool(b) => {
      out[o] = if b { Int::to_byte(1) } else { Int::to_byte(0) }
      o + 1
    }
    Str(s) => {
      put_u64(out, o, s.length())
      put_ascii(out, o + 8, s)
      o + 8 + s.length()
    }
    F32(v) => {
      put_u32(out, o, Float::from_double(v).reinterpret_as_int())
      o + 4
    }
    F64(v) => {
      put_i64(out, o, v.reinterpret_as_int64())
      o + 8
    }
    F32Arr(xs) => {
      put_u32(out, o, 6)
      put_u64(out, o + 4, xs.length())
      let mut p = o + 12
      for x in xs {
        put_u32(out, p, Float::from_double(x).reinterpret_as_int())
        p = p + 4
      }
      p
    }
    F64Arr(xs) => {
      put_u32(out, o, 12)
      put_u64(out, o + 4, xs.length())
      let mut p = o + 12
      for x in xs {
        put_i64(out, p, x.reinterpret_as_int64())
        p = p + 8
      }
      p
    }
    Arr(_, _) | Other(_) => abort("this value cannot be written")
  }
}

fn put_u16(out : Array[Byte], at : Int, v : Int) -> Unit {
  out[at] = Int::to_byte(v & 255)
  out[at + 1] = Int::to_byte((v >> 8) & 255)
}

fn align_up(x : Int, a : Int) -> Int {
  let rem = x % a
  if rem == 0 {
    x
  } else {
    x + (a - rem)
  }
}

fn put_u32(out : Array[Byte], at : Int, v : Int) -> Unit {
  out[at] = Int::to_byte(v & 255)
  out[at + 1] = Int::to_byte((v >> 8) & 255)
  out[at + 2] = Int::to_byte((v >> 16) & 255)
  out[at + 3] = Int::to_byte((v >> 24) & 255)
}

fn put_u64(out : Array[Byte], at : Int, v : Int) -> Unit {
  put_u32(out, at, v)
  put_u32(out, at + 4, 0)
}

fn put_bytes(out : Array[Byte], at : Int, src : Array[Byte]) -> Unit {
  for i = 0; i < src.length(); i = i + 1 {
    out[at + i] = src[i]
  }
}

/// Builds a version-3 container with the given metadata. Tensors are placed in
/// the order given, each payload starting at the next multiple of `alignment`,
/// and their offsets are recorded relative to the payload section, as the
/// format specifies. A `general.alignment` pair in `kvs` overrides the
/// argument, because that is the value a reader will use.
///
/// Keys and values are written byte for byte from the string, so both are
/// expected to be ASCII, which the format's own key names are.
pub fn build_gguf_with_metadata(
  tensors : Array[GgufTensorOut],
  kvs : Array[GgufKv],
  alignment : Int,
) -> Array[Byte] {
  let mut align = alignment
  if align <= 0 {
    align = 32
  }
  for kv in kvs {
    if kv.key == "general.alignment" {
      match kv.value {
        U32(v) => if v > 0 { align = v } else { () }
        _ => ()
      }
    }
  }
  let mut header = 24
  for kv in kvs {
    header = header + 8 + kv.key.length() + 4 + gguf_value_size(kv.value)
  }
  for t in tensors {
    header = header + 8 + t.name.length() + 4 + 8 * t.dims.length() + 4 + 8
  }
  let data_start = align_up(header, align)
  let offsets : Array[Int] = Array::make(tensors.length(), 0)
  let mut total = data_start
  for i = 0; i < tensors.length(); i = i + 1 {
    total = align_up(total, align)
    offsets[i] = total - data_start
    total = total + tensors[i].payload.length()
  }
  let out : Array[Byte] = Array::make(total, Int::to_byte(0))
  out[0] = Int::to_byte(71)
  out[1] = Int::to_byte(71)
  out[2] = Int::to_byte(85)
  out[3] = Int::to_byte(70)
  put_u32(out, 4, 3)
  put_u64(out, 8, tensors.length())
  put_u64(out, 16, kvs.length())
  let mut o = 24
  for kv in kvs {
    o = put_kv(out, o, kv)
  }
  for i = 0; i < tensors.length(); i = i + 1 {
    let t = tensors[i]
    put_u64(out, o, t.name.length())
    for c = 0; c < t.name.length(); c = c + 1 {
      out[o + 8 + c] = Int::to_byte(t.name[c].to_int())
    }
    o = o + 8 + t.name.length()
    put_u32(out, o, t.dims.length())
    o = o + 4
    for d = 0; d < t.dims.length(); d = d + 1 {
      put_u64(out, o, t.dims[d])
      o = o + 8
    }
    put_u32(out, o, t.kind)
    o = o + 4
    put_u64(out, o, offsets[i])
    o = o + 8
  }
  for i = 0; i < tensors.length(); i = i + 1 {
    put_bytes(out, data_start + offsets[i], tensors[i].payload)
  }
  out
}

/// Builds a container with no metadata. `build_gguf_with_metadata` and
/// `standard_metadata` are what a model file needs; this stays for callers
/// that want the tensor table alone, and for the fixture round trip.
pub fn build_gguf(tensors : Array[GgufTensorOut], alignment : Int) -> Array[Byte] {
  build_gguf_with_metadata(tensors, [], alignment)
}

fn round_half_away(x : Double) -> Int {
  if x >= 0.0 {
    (x + 0.5).to_int()
  } else {
    -((-x + 0.5).to_int())
  }
}

fn clamp_int(x : Int, lo : Int, hi : Int) -> Int {
  if x < lo {
    lo
  } else if x > hi {
    hi
  } else {
    x
  }
}

fn code_byte(q : Int) -> Int {
  if q < 0 {
    q + 256
  } else {
    q
  }
}

/// Quantizes doubles into 256-weight `Q6_K` super-blocks: 128 bytes of low
/// nibbles, 64 bytes of high bits, 16 signed sub-scales and one f16 scale —
/// 210 bytes per block, the layout `dequantize_tensor` reads for type 14.
///
/// The super-block scale is `max / 3937`, so the largest weight lands on code
/// 31 and every other weight has room; each group of sixteen then takes a
/// sub-scale rounded to at most 127. A weight is stored as the rounded
/// quotient plus 32, clamped to 0..63, which keeps the error per weight inside
/// half a step of its own group — for a block whose largest weight is `max`,
/// that is at most `max / 62`.
///
/// This is not llama.cpp's quantizer: that one searches several scales per
/// group and keeps the least-squares winner. The simple rule here is chosen so
/// the bytes can be predicted by hand, and the error bound is stated rather
/// than implied.
pub fn quantize_q6_k(values : Array[Double]) -> Array[Byte] {
  let blocks = values.length() / 256
  let out : Array[Byte] = Array::make(blocks * 210, Int::to_byte(0))
  for b = 0; b < blocks; b = b + 1 {
    let vbase = b * 256
    let o = b * 210
    let mut amax = 0.0
    for j = 0; j < 256; j = j + 1 {
      let v = values[vbase + j]
      let a = if v < 0.0 { -v } else { v }
      if a > amax {
        amax = a
      }
    }
    if amax > 0.0 {
      let scale = F16::from_float(Float::from_double(amax / 3937.0))
      let d = scale.to_double()
      out[o + 208] = Int::to_byte(scale.bits() & 255)
      out[o + 209] = Int::to_byte((scale.bits() >> 8) & 255)
      for g = 0; g < 16; g = g + 1 {
        let mut gmax = 0.0
        for i = 0; i < 16; i = i + 1 {
          let v = values[vbase + g * 16 + i]
          let a = if v < 0.0 { -v } else { v }
          if a > gmax {
            gmax = a
          }
        }
        let sub = if d == 0.0 {
          1
        } else {
          clamp_int(round_half_away(127.0 * gmax / amax), 1, 127)
        }
        out[o + 192 + g] = Int::to_byte(sub & 255)
        let step = d * Double::from_int(sub)
        for i = 0; i < 16; i = i + 1 {
          let w = values[vbase + g * 16 + i]
          let q = if step == 0.0 {
            0
          } else {
            clamp_int(round_half_away(w / step), -32, 31)
          }
          let code = q + 32
          let idx = g * 16 + i
          let seg = idx / 128
          let part = (idx % 128) / 32
          let l = idx % 32
          let qb = if part == 0 || part == 2 {
            seg * 64 + l
          } else {
            seg * 64 + l + 32
          }
          let cur = byte_at(out, o + qb)
          // The low parts keep four bits in the low nibble, the high parts the
          // remaining two; masking is what stops one from overwriting the other.
          let packed = if part == 0 || part == 1 {
            cur | (code & 15)
          } else {
            cur | ((code << 4) & 255)
          }
          out[o + qb] = Int::to_byte(packed & 255)
          let hb = 128 + seg * 32 + l
          let hcur = byte_at(out, o + hb)
          out[o + hb] = Int::to_byte(hcur | ((code >> 4) << (2 * part)))
        }
      }
    }
  }
  out
}

/// Quantizes doubles into 256-weight `Q4_K` or `Q5_K` super-blocks. Both share
/// the layout the reader calls type 12 and 13: one f16 scale `d`, one f16
/// `dmin`, twelve packed bytes holding eight 6-bit sub-scales and eight 6-bit
/// mins, then the codes. A weight comes back as `d * sc * q - dmin * m`, so
/// each group of thirty-two is described by a range rather than an offset.
///
/// The rule, stated so it can be re-derived: `lower` is the furthest any group
/// reaches below zero and `need` the largest distance any group has to cover
/// above its own zero point (`gmax + base`, where `base` is the group's min
/// offset). The two shared scales are `need / (qmax * 63)` and `lower / 63`, so
/// the widest group gets sub-scale 63 and lands on its full code range; every
/// other group takes the proportional sub-scale. A group of zero range keeps 63
/// because that is the finest step, which is what makes a constant block come
/// back as itself instead of as zeros. The error per weight is then at most half
/// a step, and a step is at most `need / qmax`, both of which the block states.
///
/// The twelve scale bytes are the inverse of the reader's `k4_scale_min`:
/// sub-scales 0..3 in the low six bits of bytes 0..3, mins 0..3 in the low six
/// bits of bytes 4..7, and for 4..7 the low nibbles of bytes 8..11 with their
/// top two bits folded back into bytes 0..3 and 4..7.
fn quantize_k_minmax(
  values : Array[Double],
  block_bytes : Int,
  qmax : Int,
  five_bit : Bool,
) -> Array[Byte] {
  let blocks = values.length() / 256
  let out : Array[Byte] = Array::make(blocks * block_bytes, Int::to_byte(0))
  for b = 0; b < blocks; b = b + 1 {
    let vbase = b * 256
    let o = b * block_bytes
    let gmax : Array[Double] = Array::make(8, 0.0)
    let gmin : Array[Double] = Array::make(8, 0.0)
    let mut lower = 0.0
    let mut amax = 0.0
    for g = 0; g < 8; g = g + 1 {
      let mut hi = values[vbase + g * 32]
      let mut lo = values[vbase + g * 32]
      for i = 0; i < 32; i = i + 1 {
        let v = values[vbase + g * 32 + i]
        if v > hi {
          hi = v
        }
        if v < lo {
          lo = v
        }
        let a = if v < 0.0 { -v } else { v }
        if a > amax {
          amax = a
        }
      }
      gmax[g] = hi
      gmin[g] = lo
      if -lo > lower {
        lower = -lo
      }
    }
    // The min offset brings each group's floor up to its own zero, and the code
    // range then has to reach from that floor to the group's top. A group with
    // no range at all has no floor either, so its magnitude sets the step.
    let reach = if amax > 0.0 { amax } else { 0.0 }
    if reach > 0.0 {
      let mscale = F16::from_float(Float::from_double(lower / 63.0))
      let dmin = mscale.to_double()
      let mns : Array[Int] = Array::make(8, 0)
      let need : Array[Double] = Array::make(8, 0.0)
      let mut max_need = amax
      for g = 0; g < 8; g = g + 1 {
        let mn = if lower > 0.0 {
          clamp_int(round_half_away(63.0 * (-gmin[g]) / lower), 0, 63)
        } else {
          0
        }
        mns[g] = mn
        let base = dmin * Double::from_int(mn)
        let top = if gmax[g] + base > 0.0 { gmax[g] + base } else { 0.0 }
        need[g] = top
        if top > max_need {
          max_need = top
        }
      }
      let dscale = F16::from_float(Float::from_double(max_need / Double::from_int(qmax * 63)))
      let d = dscale.to_double()
      out[o] = Int::to_byte(dscale.bits() & 255)
      out[o + 1] = Int::to_byte((dscale.bits() >> 8) & 255)
      out[o + 2] = Int::to_byte(mscale.bits() & 255)
      out[o + 3] = Int::to_byte((mscale.bits() >> 8) & 255)
      let scs : Array[Int] = Array::make(8, 0)
      for g = 0; g < 8; g = g + 1 {
        let sc = if need[g] <= 0.0 {
          63
        } else {
          clamp_int(round_half_away(63.0 * need[g] / max_need), 1, 63)
        }
        scs[g] = sc
      }
      for j = 0; j < 4; j = j + 1 {
        out[o + 4 + j] = Int::to_byte(scs[j] & 63)
        out[o + 8 + j] = Int::to_byte(mns[j] & 63)
      }
      for j = 4; j < 8; j = j + 1 {
        let k = j - 4
        out[o + 12 + k] = Int::to_byte((scs[j] & 15) | ((mns[j] & 15) << 4))
        out[o + 4 + k] = Int::to_byte(byte_at(out, o + 4 + k) | (((scs[j] >> 4) & 3) << 6))
        out[o + 8 + k] = Int::to_byte(byte_at(out, o + 8 + k) | (((mns[j] >> 4) & 3) << 6))
      }
      let qlbase = if five_bit { o + 48 } else { o + 16 }
      for s = 0; s < 8; s = s + 1 {
        let chunk = s / 2
        let low = s % 2 == 0
        let step = d * Double::from_int(scs[s])
        let offset = dmin * Double::from_int(mns[s])
        for l = 0; l < 32; l = l + 1 {
          let w = values[vbase + s * 32 + l]
          let q = if step == 0.0 {
            0
          } else {
            clamp_int(round_half_away((w + offset) / step), 0, qmax)
          }
          let at = qlbase + chunk * 32 + l
          let nib = q & 15
          // Same mask discipline as the Q6_K writer: OR only the bits this
          // half owns, so the other weight in the byte survives.
          let cur = byte_at(out, at)
          out[at] = Int::to_byte(if low { cur | nib } else { cur | (nib << 4) })
          if five_bit && q >= 16 {
            let hb = o + 16 + l
            out[hb] = Int::to_byte(byte_at(out, hb) | (1 << s))
          }
        }
      }
    }
  }
  out
}

/// Quantizes doubles into 256-weight `Q4_K` super-blocks, 144 bytes each: one
/// f16 scale, one f16 min scale, twelve packed scale/min bytes and 128 bytes of
/// nibbles, low weight first in each byte. Codes are 0..15.
pub fn quantize_q4_k(values : Array[Double]) -> Array[Byte] {
  quantize_k_minmax(values, 144, 15, false)
}

/// Quantizes doubles into 256-weight `Q5_K` super-blocks, 176 bytes each: the
/// same two scales as `Q4_K`, 32 bytes holding the fifth bit of every weight,
/// then the same 128 nibble bytes with codes 0..31.
pub fn quantize_q5_k(values : Array[Double]) -> Array[Byte] {
  quantize_k_minmax(values, 176, 31, true)
}

/// Encodes doubles as a `F16` payload: two bytes per weight, little-endian, the
/// value rounded to binary16 by this module's own conversion. This is the one
/// tensor type whose payload is the project's own format rather than a block a
/// second implementation defines, so the interesting check is that the official
/// reader returns the same values the conversion rule predicts.
pub fn payload_f16(values : Array[Double]) -> Array[Byte] {
  let out : Array[Byte] = Array::make(values.length() * 2, Int::to_byte(0))
  for i = 0; i < values.length(); i = i + 1 {
    let bits = F16::from_double(values[i]).bits()
    out[i * 2] = Int::to_byte(bits & 255)
    out[i * 2 + 1] = Int::to_byte((bits >> 8) & 255)
  }
  out
}

/// Encodes doubles as a `BF16` payload: two bytes per weight, the top half of the
/// binary32 with this module's rounding, not the truncation some tools use.
pub fn payload_bf16(values : Array[Double]) -> Array[Byte] {
  let out : Array[Byte] = Array::make(values.length() * 2, Int::to_byte(0))
  for i = 0; i < values.length(); i = i + 1 {
    let bits = BF16::from_double(values[i]).bits()
    out[i * 2] = Int::to_byte(bits & 255)
    out[i * 2 + 1] = Int::to_byte((bits >> 8) & 255)
  }
  out
}

/// Encodes doubles as an `F32` payload: four bytes per weight, the binary32
/// rounding the metadata scalars use as well.
pub fn payload_f32(values : Array[Double]) -> Array[Byte] {
  let out : Array[Byte] = Array::make(values.length() * 4, Int::to_byte(0))
  for i = 0; i < values.length(); i = i + 1 {
    let bits = Float::from_double(values[i]).reinterpret_as_int()
    out[i * 4] = Int::to_byte(bits & 255)
    out[i * 4 + 1] = Int::to_byte((bits >> 8) & 255)
    out[i * 4 + 2] = Int::to_byte((bits >> 16) & 255)
    out[i * 4 + 3] = Int::to_byte((bits >> 24) & 255)
  }
  out
}

/// Quantizes doubles into thirty-two-weight `Q8_0` blocks: one f16 scale per
/// block at `max / 127`, then 32 signed bytes, each the rounded quotient.
pub fn quantize_q8_0(values : Array[Double]) -> Array[Byte] {
  let blocks = values.length() / 32
  let out : Array[Byte] = Array::make(blocks * 34, Int::to_byte(0))
  for b = 0; b < blocks; b = b + 1 {
    let mut amax = 0.0
    for j = 0; j < 32; j = j + 1 {
      let v = values[b * 32 + j]
      let a = if v < 0.0 { -v } else { v }
      if a > amax {
        amax = a
      }
    }
    let scale = F16::from_float(Float::from_double(amax / 127.0))
    let d = scale.to_double()
    let o = b * 34
    out[o] = Int::to_byte(scale.bits() & 255)
    out[o + 1] = Int::to_byte((scale.bits() >> 8) & 255)
    for j = 0; j < 32; j = j + 1 {
      let q = if d == 0.0 {
        0
      } else {
        clamp_int(round_half_away(values[b * 32 + j] / d), -127, 127)
      }
      out[o + 2 + j] = Int::to_byte(code_byte(q) & 255)
    }
  }
  out
}

/// Quantizes doubles into thirty-two-weight `Q4_0` blocks: one f16 scale per
/// block at `max / 8`, then sixteen bytes. Weight j is the low nibble and
/// weight j + 16 the high one, both offset by eight so the range is -8..7.
pub fn quantize_q4_0(values : Array[Double]) -> Array[Byte] {
  let blocks = values.length() / 32
  let out : Array[Byte] = Array::make(blocks * 18, Int::to_byte(0))
  for b = 0; b < blocks; b = b + 1 {
    let mut amax = 0.0
    for j = 0; j < 32; j = j + 1 {
      let v = values[b * 32 + j]
      let a = if v < 0.0 { -v } else { v }
      if a > amax {
        amax = a
      }
    }
    let scale = F16::from_float(Float::from_double(amax / 8.0))
    let d = scale.to_double()
    let o = b * 18
    out[o] = Int::to_byte(scale.bits() & 255)
    out[o + 1] = Int::to_byte((scale.bits() >> 8) & 255)
    for j = 0; j < 16; j = j + 1 {
      let q1 = if d == 0.0 {
        8
      } else {
        round_half_away(values[b * 32 + j] / d) + 8
      }
      let q2 = if d == 0.0 {
        8
      } else {
        round_half_away(values[b * 32 + 16 + j] / d) + 8
      }
      let lo = clamp_int(q1, 0, 15)
      let hi = clamp_int(q2, 0, 15)
      out[o + 2 + j] = Int::to_byte(lo | (hi << 4))
    }
  }
  out
}

/// Quantizes doubles into thirty-two-weight blocks of the two legacy types that
/// carry a min as well as a scale: `Q4_1` (20 bytes) and `Q5_1` (24). Their
/// weights are unsigned and the block adds `m` instead of subtracting a fixed
/// offset, so the pair `(d, m)` is a plain affine map over each block of 32.
///
/// The rule is the affine one, which is also what the format was designed for:
/// `d = (max - min) / qmax` and `m = min`, so the smallest weight sits on code 0
/// and the largest on `qmax`, and every other weight is the rounded quotient in
/// between. The error per weight is then at most half a step, `(max - min) /
/// (2 * qmax)`, which the block's two scales state.
fn quantize_qx_1(values : Array[Double], block_bytes : Int, qmax : Int, five_bit : Bool) -> Array[Byte] {
  let blocks = values.length() / 32
  let out : Array[Byte] = Array::make(blocks * block_bytes, Int::to_byte(0))
  for b = 0; b < blocks; b = b + 1 {
    let mut hi = values[b * 32]
    let mut lo = values[b * 32]
    for j = 0; j < 32; j = j + 1 {
      let v = values[b * 32 + j]
      if v > hi {
        hi = v
      }
      if v < lo {
        lo = v
      }
    }
    let o = b * block_bytes
    if hi > lo {
      let scale = F16::from_float(Float::from_double((hi - lo) / Double::from_int(qmax)))
      let offset = F16::from_float(Float::from_double(lo))
      let d = scale.to_double()
      let m = offset.to_double()
      out[o] = Int::to_byte(scale.bits() & 255)
      out[o + 1] = Int::to_byte((scale.bits() >> 8) & 255)
      out[o + 2] = Int::to_byte(offset.bits() & 255)
      out[o + 3] = Int::to_byte((offset.bits() >> 8) & 255)
      let qs : Array[Int] = Array::make(32, 0)
      for j = 0; j < 32; j = j + 1 {
        qs[j] = if d == 0.0 {
          0
        } else {
          clamp_int(round_half_away((values[b * 32 + j] - m) / d), 0, qmax)
        }
      }
      let nib = if five_bit { o + 8 } else { o + 4 }
      for j = 0; j < 16; j = j + 1 {
        out[nib + j] = Int::to_byte((qs[j] & 15) | ((qs[j + 16] & 15) << 4))
      }
      if five_bit {
        for j = 0; j < 16; j = j + 1 {
          // The fifth bits go the way the reader takes them back: weight j from
          // bit j of the four qh bytes, weight j + 16 from bit j + 16.
          if qs[j] >= 16 {
            out[o + 4 + j / 8] = Int::to_byte(byte_at(out, o + 4 + j / 8) | (1 << (j % 8)))
          }
          if qs[j + 16] >= 16 {
            out[o + 4 + (j + 16) / 8] = Int::to_byte(byte_at(out, o + 4 + (j + 16) / 8) | (1 << ((j + 16) % 8)))
          }
        }
      }
    }
  }
  out
}

/// Quantizes doubles into thirty-two-weight `Q4_1` blocks: `d`, `m`, and sixteen
/// nibble bytes with codes 0..15.
pub fn quantize_q4_1(values : Array[Double]) -> Array[Byte] {
  quantize_qx_1(values, 20, 15, false)
}

/// Quantizes doubles into thirty-two-weight `Q5_1` blocks: `d`, `m`, four bytes
/// of fifth bits and the same sixteen nibble bytes, with codes 0..31.
pub fn quantize_q5_1(values : Array[Double]) -> Array[Byte] {
  quantize_qx_1(values, 24, 31, true)
}

/// Places one two-bit code where the K-quant readers look for it: the code for
/// weight `w` of a 256-weight block sits in byte `seg * 32 + half * 16 + l` of
/// the 64 code bytes, at bit pair `j`. Both `Q2_K` and `Q3_K` use this layout.
fn put_k2_code(out : Array[Byte], qs_base : Int, w : Int, code : Int) -> Unit {
  let rem = w % 128
  let at = qs_base + (w / 128) * 32 + ((rem % 32) / 16) * 16 + (rem % 16)
  out[at] = Int::to_byte(byte_at(out, at) | (code << (2 * (rem / 32))))
}

/// Quantizes doubles into 256-weight `Q2_K` super-blocks, 84 bytes each: sixteen
/// bytes holding a four-bit sub-scale and a four-bit min for each group of
/// sixteen, 64 bytes of two-bit codes, then f16 `d` and f16 `dmin`. A weight
/// comes back as `d * sc * q - dmin * m`, so each group of sixteen is a floor
/// plus three steps.
///
/// The rule: the deepest negative reach of any group fixes `dmin` at
/// `lower / 15`, and each group's min takes the proportional four-bit `m`,
/// which places that group's floor on zero. `need` is what the codes then still
/// have to reach above the floor — the group's width when it straddles zero,
/// its largest value when it never goes negative, since a floor at zero would
/// only be raised by a min the group does not have. The widest such reach fixes
/// `d` at `need / 45`; every other group takes the proportional sub-scale, and a
/// group that reaches nowhere takes sub-scale zero and stays on its floor.
///
/// The error per weight is at most half a step, and a step is at most
/// `need / 3`, both stated by the block itself.
pub fn quantize_q2_k(values : Array[Double]) -> Array[Byte] {
  let blocks = values.length() / 256
  let out : Array[Byte] = Array::make(blocks * 84, Int::to_byte(0))
  for b = 0; b < blocks; b = b + 1 {
    let vbase = b * 256
    let o = b * 84
    let smin : Array[Double] = Array::make(16, 0.0)
    let smax : Array[Double] = Array::make(16, 0.0)
    let mut lower = 0.0
    for s = 0; s < 16; s = s + 1 {
      let mut hi = values[vbase + s * 16]
      let mut lo = values[vbase + s * 16]
      for i = 0; i < 16; i = i + 1 {
        let v = values[vbase + s * 16 + i]
        if v > hi {
          hi = v
        }
        if v < lo {
          lo = v
        }
      }
      smin[s] = lo
      smax[s] = hi
      if -lo > lower {
        lower = -lo
      }
    }
    let mscale = F16::from_float(Float::from_double(lower / 15.0))
    let dmin = mscale.to_double()
    let mns : Array[Int] = Array::make(16, 0)
    let need : Array[Double] = Array::make(16, 0.0)
    let mut max_need = 0.0
    for s = 0; s < 16; s = s + 1 {
      mns[s] = if lower > 0.0 {
        clamp_int(round_half_away(15.0 * (-smin[s]) / lower), 0, 15)
      } else {
        0
      }
      // The min puts this group's floor at its own minimum, so what the codes
      // still have to reach is the distance from that floor to the top — which
      // is the group's width when the floor is below zero and its largest value
      // when the group never goes negative.
      let top = smax[s] + dmin * Double::from_int(mns[s])
      let reach = if top > 0.0 { top } else { 0.0 }
      need[s] = reach
      if reach > max_need {
        max_need = reach
      }
    }
    let dscale = if max_need > 0.0 {
      F16::from_float(Float::from_double(max_need / 45.0))
    } else {
      F16::from_float(0.0)
    }
    let d = dscale.to_double()
    out[o + 80] = Int::to_byte(dscale.bits() & 255)
    out[o + 81] = Int::to_byte((dscale.bits() >> 8) & 255)
    out[o + 82] = Int::to_byte(mscale.bits() & 255)
    out[o + 83] = Int::to_byte((mscale.bits() >> 8) & 255)
    for s = 0; s < 16; s = s + 1 {
      let sc = if need[s] > 0.0 {
        clamp_int(round_half_away(15.0 * need[s] / max_need), 1, 15)
      } else {
        0
      }
      out[o + s] = Int::to_byte(sc | (mns[s] << 4))
      let step = d * Double::from_int(sc)
      let offset = dmin * Double::from_int(mns[s])
      for i = 0; i < 16; i = i + 1 {
        let w = values[vbase + s * 16 + i]
        let q = if step == 0.0 {
          0
        } else {
          clamp_int(round_half_away((w + offset) / step), 0, 3)
        }
        put_k2_code(out, o + 16, s * 16 + i, q)
      }
    }
  }
  out
}
/// Quantizes doubles into 256-weight `Q3_K` super-blocks, 110 bytes each: 32
/// bytes of high bits, 64 bytes of two-bit codes, twelve bytes carrying sixteen
/// six-bit sub-scales and f16 `d`. A weight is three bits and the high byte
/// chooses the sign half: a set bit leaves the two-bit code as the value 0..3, a
/// clear bit subtracts four, so the value spans -4..3 and the block needs no
/// min.
///
/// The rule: each group of sixteen asks for a step that fills its codes on both
/// sides — `max / 3` for the positive reach, `-min / 4` for the negative one —
/// and the largest such step fixes `d` at `step / 31`. Every other group takes
/// the proportional six-bit sub-scale, stored biased by 32 so its -32..31 range
/// can hold it, and each weight is the rounded quotient clamped to -4..3.
///
/// The error per weight is at most half its group's step, and no group's step
/// exceeds `max(max / 3, -min / 4)`.
pub fn quantize_q3_k(values : Array[Double]) -> Array[Byte] {
  let blocks = values.length() / 256
  let out : Array[Byte] = Array::make(blocks * 110, Int::to_byte(0))
  for b = 0; b < blocks; b = b + 1 {
    let vbase = b * 256
    let o = b * 110
    let need : Array[Double] = Array::make(16, 0.0)
    let mut max_need = 0.0
    for s = 0; s < 16; s = s + 1 {
      let mut hi = values[vbase + s * 16]
      let mut lo = values[vbase + s * 16]
      for i = 0; i < 16; i = i + 1 {
        let v = values[vbase + s * 16 + i]
        if v > hi {
          hi = v
        }
        if v < lo {
          lo = v
        }
      }
      let up = if hi > 0.0 { hi / 3.0 } else { 0.0 }
      let down = if lo < 0.0 { -lo / 4.0 } else { 0.0 }
      let step = if up > down { up } else { down }
      need[s] = step
      if step > max_need {
        max_need = step
      }
    }
    let dscale = if max_need > 0.0 {
      F16::from_float(Float::from_double(max_need / 31.0))
    } else {
      F16::from_float(0.0)
    }
    let d = dscale.to_double()
    out[o + 108] = Int::to_byte(dscale.bits() & 255)
    out[o + 109] = Int::to_byte((dscale.bits() >> 8) & 255)
    let scs : Array[Int] = Array::make(16, 0)
    for s = 0; s < 16; s = s + 1 {
      scs[s] = if need[s] > 0.0 {
        clamp_int(round_half_away(31.0 * need[s] / max_need), 1, 31)
      } else {
        0
      }
    }
    // The twelve scale bytes are the inverse of the reader's `k3_scale`: the low
    // nibble of scale i for i below eight, the high nibble of byte i - 8 above,
    // and the top two bits of all sixteen folded into the last four bytes, one
    // pair per byte and per group of four scales.
    // A block with no scale keeps its scale bytes zero too, so a block of zeros
    // is all zero bytes. A zero sub-scale in a live block is stored as the bias
    // itself, which the reader subtracts back to zero.
    if max_need > 0.0 {
      for i = 0; i < 8; i = i + 1 {
        out[o + 96 + i] =
          Int::to_byte(((scs[i] + 32) & 15) | (((scs[i + 8] + 32) & 15) << 4))
      }
      for j = 0; j < 4; j = j + 1 {
        let mut packed = 0
        for k = 0; k < 4; k = k + 1 {
          packed = packed | ((((scs[j + k * 4] + 32) >> 4) & 3) << (2 * k))
        }
        out[o + 104 + j] = Int::to_byte(packed)
      }
    }
    for s = 0; s < 16; s = s + 1 {
      let step = d * Double::from_int(scs[s])
      for i = 0; i < 16; i = i + 1 {
        let w = values[vbase + s * 16 + i]
        let code = if step == 0.0 {
          0
        } else {
          clamp_int(round_half_away(w / step), -4, 3)
        }
        let w2 = s * 16 + i
        // A group with no step has nothing to say: every code would return zero
        // anyway, and leaving the high bit clear keeps a zero block zero bytes.
        if step != 0.0 {
          if code >= 0 {
            // A set high bit is what tells the reader not to subtract four.
            let hb = o + ((w2 % 128) % 32) / 16 * 16 + (w2 % 16)
            out[hb] = Int::to_byte(byte_at(out, hb) | (1 << (w2 / 32)))
            put_k2_code(out, o + 32, w2, code)
          } else {
            put_k2_code(out, o + 32, w2, code + 4)
          }
        }
      }
    }
  }
  out
}