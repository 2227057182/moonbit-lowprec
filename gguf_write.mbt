/// Writing GGUF containers, and the two quantizers that make a payload worth
/// writing: `Q8_0` and `Q4_0`. Together with the reader they close the loop —
/// bytes a caller builds here parse back with the same tensor table, and a
/// file written here is readable by llama.cpp's own tools.
///
/// The two quantizers follow the block layouts and the round-half-away-from-zero
/// rule of llama.cpp's `ggml-quants.c`, which is MIT licensed; the notice is in
/// `THIRD_PARTY/llama.cpp/`.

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
/// integer, boolean and string kinds a model header carries. Floating-point
/// metadata is not written; when one is read it comes back as `Other` with
/// its type id, so the walk stays correct without inventing a number.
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
  /// An array, kept as element type and length. The elements are not
  /// materialised, which is enough to walk a tokenizer table.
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
    U32(_) | I32(_) => 4
    U64(_) | I64(_) => 8
    Str(s) => 8 + s.length()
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
