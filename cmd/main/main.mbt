fn usage() -> Unit {
  println("moonbit-lowprec inspector")
  println("")
  println("  f16 <bits>              decode a binary16 pattern (decimal or 0x hex)")
  println("  bf16 <bits>             decode a bfloat16 pattern")
  println("  fixed <raw> <frac> <width>  show a fixed-point value")
  println("  quant <value> <scale> <zp>   quantize then dequantize with int8")
  println("  requant <q> <in_scale> <in_zp> <out_scale> <out_zp>")
  println("  q4_0 <scale_bits> <byte>...  dequantize a GGML Q4_0 block")
  println("  arith <f16|bf16> <a_bits> <b_bits>   the four operations on a pair")
  println("  fp8 <e4m3|e5m2> <bits>  decode an 8-bit float pattern")
  println("  convert <from> <to> <bits>  convert between f16, bf16, e4m3 and e5m2")
  println("  fp8-sweep <e4m3|e5m2> <mul|add|sub|div>  every one of the 65536 operand pairs")
  println("  emit-gguf                write a container with metadata and print its hex")
  println("  emit-gguf-q6k            the same with a Q6_K tensor, 210 bytes of codes")
  println("  emit-gguf-q4k            the same with a Q4_K tensor, 144 bytes")
  println("  emit-gguf-q5k            the same with a Q5_K tensor, 176 bytes")
  println("  emit-gguf-half           one container holding an F16 and a BF16 tensor")
  println("  emit-gguf-legacy         one container holding a Q4_1 and a Q5_1 tensor")
  println("  emit-gguf-small          one container holding a Q2_K and a Q3_K tensor")
  println("  emit-gguf-float         metadata with F32/F64 scalars and a float array")
  println("  gguf <hex>              parse a GGUF container and report per tensor")
  println("  report                  compare four rounding modes on a sine signal")
  println("  verify                  check the published reference vectors")
  println("  selftest                run the built-in checks")
}

fn digit_value(code : Int) -> Int {
  if code >= 48 && code <= 57 {
    code - 48
  } else if code >= 97 && code <= 102 {
    code - 87
  } else if code >= 65 && code <= 70 {
    code - 55
  } else {
    abort("not a hexadecimal digit")
  }
}

/// Accepts plain decimal and `0x` prefixed hex.
fn parse_bits(s : String) -> Int {
  let mut i = 0
  let mut base = 10
  if s.length() >= 2 && s[0].to_int() == 48 && (s[1].to_int() == 120 || s[1].to_int() == 88) {
    base = 16
    i = 2
  }
  let mut v = 0
  while i < s.length() {
    let d = digit_value(s[i].to_int())
    v = v * base + d
    i = i + 1
  }
  v
}

fn parse_int(s : String) -> Int {
  let mut i = 0
  let mut negative = false
  if s.length() > 0 && s[0].to_int() == 45 {
    negative = true
    i = 1
  }
  let mut v = 0
  while i < s.length() {
    let code = s[i].to_int()
    if code < 48 || code > 57 {
      abort("not a decimal digit")
    }
    v = v * 10 + (code - 48)
    i = i + 1
  }
  if negative {
    -v
  } else {
    v
  }
}

fn parse_double(s : String) -> Double {
  let mut i = 0
  let mut negative = false
  if s.length() > 0 && s[0].to_int() == 45 {
    negative = true
    i = 1
  }
  let mut digits = 0
  let mut frac_digits = 0
  let mut seen_dot = false
  while i < s.length() {
    let code = s[i].to_int()
    if code == 46 {
      seen_dot = true
    } else if code >= 48 && code <= 57 {
      digits = digits * 10 + (code - 48)
      if seen_dot {
        frac_digits = frac_digits + 1
      }
    } else {
      abort("not a decimal number")
    }
    i = i + 1
  }
  let mut denom = 1
  for k = 0; k < frac_digits; k = k + 1 {
    denom = denom * 10
  }
  let value = Double::from_int(digits) / Double::from_int(denom)
  if negative {
    -value
  } else {
    value
  }
}

fn class_of_f16(v : @lib.F16) -> String {
  if v.is_nan() {
    "nan"
  } else if v.is_infinite() {
    "infinity"
  } else if v.is_zero() {
    "zero"
  } else if v.is_subnormal() {
    "subnormal"
  } else {
    "normal"
  }
}

fn class_of_bf16(v : @lib.BF16) -> String {
  if v.is_nan() {
    "nan"
  } else if v.is_infinite() {
    "infinity"
  } else if v.is_zero() {
    "zero"
  } else if v.is_subnormal() {
    "subnormal"
  } else {
    "normal"
  }
}

fn show_f16(bits : Int) -> Unit {
  let v = @lib.F16::from_bits(bits)
  println(
    "bits=" + v.bits().to_string() +
    " sign=" + v.sign_bit().to_string() +
    " exp=" + v.exponent_field().to_string() +
    " mant=" + v.mantissa_field().to_string() +
    " class=" + class_of_f16(v) +
    " value=" + v.to_float().to_string()
  )
}

fn show_bf16(bits : Int) -> Unit {
  let v = @lib.BF16::from_bits(bits)
  println(
    "bits=" + v.bits().to_string() +
    " sign=" + v.sign_bit().to_string() +
    " exp=" + v.exponent_field().to_string() +
    " mant=" + v.mantissa_field().to_string() +
    " class=" + class_of_bf16(v) +
    " value=" + v.to_float().to_string()
  )
}

fn show_fixed(raw : Int, frac : Int, width : Int) -> Unit {
  let v = @lib.Fixed::from_raw(raw, frac, width)
  println(
    "raw=" + v.raw().to_string() +
    " frac=" + v.frac().to_string() +
    " width=" + v.width().to_string() +
    " valid=" + v.is_valid().to_string() +
    " value=" + v.to_double().to_string()
  )
}

fn show_quant(x : Double, scale : Double, zp : Int) -> Unit {
  let p = @lib.QuantParams::int8(scale, zp)
  let q = @lib.quantize(x, p, @lib.NearestEven)
  let back = @lib.dequantize(q, p)
  println("code=" + q.to_string() + " value=" + back.to_string())
}

fn show_requant(q : Int, in_scale : Double, in_zp : Int, out_scale : Double, out_zp : Int) -> Unit {
  let in_p = @lib.QuantParams::int8(in_scale, in_zp)
  let out_p = @lib.QuantParams::uint8(out_scale, out_zp)
  let rs = @lib.RequantScale::from_scales(in_scale, out_scale)
  let code = @lib.requantize(q, in_p, out_p, rs, @lib.NearestEven)
  println(
    "multiplier=" + rs.multiplier().to_string() +
    " shift=" + rs.shift().to_string() +
    " code=" + code.to_string() +
    " value=" + @lib.dequantize(code, out_p).to_string()
  )
}

fn show_q4_0(scale_bits : Int, bytes : Array[Int]) -> Unit {
  let scale = @lib.F16::from_bits(scale_bits)
  let values = @lib.ggml_q4_0_dequantize(scale, bytes)
  let mut text = ""
  for i = 0; i < values.length(); i = i + 1 {
    if i > 0 {
      text = text + " "
    }
    text = text + values[i].to_string()
  }
  println(text)
}

fn kv_summary(v : @lib.GgufValue) -> String {
  match v {
    @lib.U8(x) | @lib.I8(x) | @lib.U16(x) | @lib.I16(x) | @lib.U32(x) | @lib.I32(x) =>
      x.to_string()
    @lib.U64(x) | @lib.I64(x) => x.to_string()
    @lib.Bool(b) => if b { "true" } else { "false" }
    @lib.Str(s) => "\"" + s + "\""
    @lib.F32(x) | @lib.F64(x) => x.to_string()
    @lib.F32Arr(xs) | @lib.F64Arr(xs) => {
      let mut head = ""
      let n = if xs.length() < 4 { xs.length() } else { 4 }
      for i = 0; i < n; i = i + 1 {
        if i > 0 {
          head = head + ", "
        }
        head = head + xs[i].to_string()
      }
      let tail = if xs.length() > 4 { ", ..." } else { "" }
      "float[" + xs.length().to_string() + "] " + head + tail
    }
    @lib.Arr(elem, count) => "array type=" + elem.to_string() + " n=" + count.to_string()
    @lib.Other(t) => "unsupported type " + t.to_string()
  }
}

fn show_gguf(hex : String) -> Unit {
  let bytes = @lib.bytes_from_hex(hex)
  match @lib.parse_gguf(bytes) {
    Some(f) => {
      println(
        "gguf v" + f.version.to_string() +
        "  alignment " + f.alignment.to_string() +
        "  tensors " + f.tensors.length().to_string(),
      )
      for kv in f.kvs {
        println("  " + kv.key + " = " + kv_summary(kv.value))
      }
      for i = 0; i < f.tensors.length(); i = i + 1 {
        let t = f.tensors[i]
        let size = t.byte_size()
        if size == 0 {
          println("  " + t.name + "  kind " + t.kind.to_string() + "  unsupported")
        } else {
          let values = @lib.dequantize_tensor(bytes, f, t)
          let mut max_abs = 0.0
          for k = 0; k < values.length(); k = k + 1 {
            let v = values[k]
            let a = if v < 0.0 { -v } else { v }
            if a > max_abs {
              max_abs = a
            }
          }
          println(
            "  " + t.name + "  kind " + t.kind.to_string() +
            "  n " + values.length().to_string() +
            "  bytes " + size.to_string(),
          )
          if max_abs == 0.0 {
            println("    all zero weights, nothing to quantize")
          } else {
            let scale = max_abs / 127.0
            let p = @lib.QuantParams::int8(scale, 0)
            let r = @lib.quantization_report(values, p, @lib.NearestEven)
            println(
              "    re-quantized int8: step " + scale.to_string() +
              "  snr " + r.snr_db.to_string() + " dB" +
              "  max " + r.max_abs_error.to_string(),
            )
          }
        }
      }
    }
    None => println("not a gguf v3 container")
  }
}

fn demo_report() -> Unit {
  // A sine sweep with amplitude 1: the usual shape of a normalized weight
  // or activation, quantized at int8 with a step of 1/128.
  let n = 256
  let values = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    values[i] = 0.98 * @math.sin(
      2.0 * 3.141592653589793 * Double::from_int(i) / Double::from_int(n),
    )
  }
  let p = @lib.QuantParams::int8(0.0078125, 0)
  println("signal: 256 sine samples, amplitude 0.98 (inside int8 at this scale)")
  println("int8, scale 0.0078125; the clamp is therefore not the limiting error")
  let modes : Array[@lib.Rounding] = [
    @lib.NearestEven,
    @lib.TowardZero,
    @lib.TowardNegative,
    @lib.TowardPositive,
  ]
  let names = ["nearest-even    ", "toward-zero     ", "toward-negative ", "toward-positive "]
  for i = 0; i < modes.length(); i = i + 1 {
    let r = @lib.quantization_report(values, p, modes[i])
    println(
      names[i] +
      " snr=" + r.snr_db.to_string() +
      " dB  max=" + r.max_abs_error.to_string() +
      "  mean=" + r.mean_abs_error.to_string(),
    )
  }
}

fn run_verify() -> Unit {
  let (checked, failed) = @lib.verify_vectors()
  println(
    "vectors " + (checked - failed).to_string() + "/" + checked.to_string() +
    " reproduce" + (if failed == 0 { "" } else { ", " + failed.to_string() + " differ" }),
  )
}

fn selftest() -> Unit {
  let mut passed = 0
  let mut failed = 0
  let cases = [
    @lib.F16::from_float(1.0).bits() == 0x3C00,
    @lib.F16::from_bits(0x3C00).to_float() == 1.0,
    @lib.BF16::from_float(1.0).bits() == 0x3F80,
    @lib.F16::from_float(0.1).bits() != 0,
    @lib.Fixed::from_raw(3, 1, 16).mul(@lib.Fixed::from_raw(3, 1, 16), 0, @lib.NearestEven, @lib.Saturate).raw() == 2,
    @lib.dequantize(@lib.quantize(1.25, @lib.QuantParams::int8(0.05, 0), @lib.NearestEven), @lib.QuantParams::int8(0.05, 0)) == 1.25,
    @lib.ggml_q4_0_dequantize(@lib.F16::from_bits(0x3800), Array::make(16, 0))[0] == -4.0,
  ]
  for i = 0; i < cases.length(); i = i + 1 {
    if cases[i] {
      passed = passed + 1
    } else {
      failed = failed + 1
    }
  }
  println("selftest " + passed.to_string() + "/" + (passed + failed).to_string() + " passed")
}

fn show_fp8(kind : String, bits : Int) -> Unit {
  let pattern = "bits=" + (bits & 0xFF).to_string()
  if kind == "e5m2" {
    let v = @lib.E5M2::from_bits(bits)
    let cls = if v.is_nan() {
      "nan"
    } else if v.is_infinite() {
      "infinite"
    } else if v.is_zero() {
      "zero"
    } else if v.is_subnormal() {
      "subnormal"
    } else {
      "normal"
    }
    println(pattern + " sign=" + v.sign_bit().to_string() + " exp=" + v.exponent_field().to_string() + " mant=" + v.mantissa_field().to_string() + " class=" + cls + " value=" + v.to_float().to_string())
  } else {
    let v = @lib.E4M3::from_bits(bits)
    let cls = if v.is_nan() {
      "nan"
    } else if v.is_zero() {
      "zero"
    } else if v.is_subnormal() {
      "subnormal"
    } else {
      "normal"
    }
    println(pattern + " sign=" + v.sign_bit().to_string() + " exp=" + v.exponent_field().to_string() + " mant=" + v.mantissa_field().to_string() + " class=" + cls + " value=" + v.to_float().to_string())
  }
}

fn hex_digit(d : Int) -> String {
  let code = if d < 10 { 48 + d } else { 87 + d }
  code.unsafe_to_char().to_string()
}

fn hex4(bits : Int) -> String {
  let mut out = "0x"
  let mut i = 3
  while i >= 0 {
    out = out + hex_digit((bits >> (i * 4)) & 15)
    i = i - 1
  }
  out
}

fn hex2(bits : Int) -> String {
  "0x" + hex_digit((bits >> 4) & 15) + hex_digit(bits & 15)
}

/// The same three operations on a pair of 8-bit patterns. There is no
/// quotient: division is not implemented for the 8-bit formats.
fn show_fp8_arith(kind : String, a : Int, b : Int) -> Unit {
  let is_e4 = kind == "e4m3"
  let fa = if is_e4 {
    @lib.E4M3::from_bits(a).to_float()
  } else {
    @lib.E5M2::from_bits(a).to_float()
  }
  let fb = if is_e4 {
    @lib.E4M3::from_bits(b).to_float()
  } else {
    @lib.E5M2::from_bits(b).to_float()
  }
  let (sum, difference, product) = if is_e4 {
    let x = @lib.E4M3::from_bits(a)
    let y = @lib.E4M3::from_bits(b)
    (x.add(y).bits(), x.sub(y).bits(), x.mul(y).bits())
  } else {
    let x = @lib.E5M2::from_bits(a)
    let y = @lib.E5M2::from_bits(b)
    (x.add(y).bits(), x.sub(y).bits(), x.mul(y).bits())
  }
  let vs = if is_e4 {
    @lib.E4M3::from_bits(sum).to_float()
  } else {
    @lib.E5M2::from_bits(sum).to_float()
  }
  let vd = if is_e4 {
    @lib.E4M3::from_bits(difference).to_float()
  } else {
    @lib.E5M2::from_bits(difference).to_float()
  }
  let vm = if is_e4 {
    @lib.E4M3::from_bits(product).to_float()
  } else {
    @lib.E5M2::from_bits(product).to_float()
  }
  println(kind + " " + hex2(a) + " and " + hex2(b) + "  (" + fa.to_string() + ", " + fb.to_string() + ")")
  println("  sum        " + hex2(sum) + "  " + vs.to_string())
  println("  difference " + hex2(difference) + "  " + vd.to_string())
  println("  product    " + hex2(product) + "  " + vm.to_string())
}

/// Shows the four operations on one operand pair. The point is that the
/// printed bits can be checked against a known result by hand: `arith f16
/// 0x3C00 0x4200` is 1 and 3.
fn show_arith(kind : String, a : Int, b : Int) -> Unit {
  if kind == "e4m3" || kind == "e5m2" {
    show_fp8_arith(kind, a, b)
    return
  }
  let is_bf = kind == "bf16"
  let fa = if is_bf {
    @lib.BF16::from_bits(a).to_float()
  } else {
    @lib.F16::from_bits(a).to_float()
  }
  let fb = if is_bf {
    @lib.BF16::from_bits(b).to_float()
  } else {
    @lib.F16::from_bits(b).to_float()
  }
  let sum = if is_bf {
    @lib.BF16::from_bits(a).add(@lib.BF16::from_bits(b)).bits()
  } else {
    @lib.F16::from_bits(a).add(@lib.F16::from_bits(b)).bits()
  }
  let difference = if is_bf {
    @lib.BF16::from_bits(a).sub(@lib.BF16::from_bits(b)).bits()
  } else {
    @lib.F16::from_bits(a).sub(@lib.F16::from_bits(b)).bits()
  }
  let product = if is_bf {
    @lib.BF16::from_bits(a).mul(@lib.BF16::from_bits(b)).bits()
  } else {
    @lib.F16::from_bits(a).mul(@lib.F16::from_bits(b)).bits()
  }
  let quotient = if is_bf {
    @lib.BF16::from_bits(a).div(@lib.BF16::from_bits(b)).bits()
  } else {
    @lib.F16::from_bits(a).div(@lib.F16::from_bits(b)).bits()
  }
  let vs = if is_bf {
    @lib.BF16::from_bits(sum).to_float()
  } else {
    @lib.F16::from_bits(sum).to_float()
  }
  let vd = if is_bf {
    @lib.BF16::from_bits(difference).to_float()
  } else {
    @lib.F16::from_bits(difference).to_float()
  }
  let vm = if is_bf {
    @lib.BF16::from_bits(product).to_float()
  } else {
    @lib.F16::from_bits(product).to_float()
  }
  let vq = if is_bf {
    @lib.BF16::from_bits(quotient).to_float()
  } else {
    @lib.F16::from_bits(quotient).to_float()
  }
  println(kind + " " + hex4(a) + " and " + hex4(b) + "  (" + fa.to_string() + ", " + fb.to_string() + ")")
  println("  sum        " + hex4(sum) + "  " + vs.to_string())
  println("  difference " + hex4(difference) + "  " + vd.to_string())
  println("  product    " + hex4(product) + "  " + vm.to_string())
  println("  quotient   " + hex4(quotient) + "  " + vq.to_string())
}

fn show_convert(from : String, to : String, bits : Int) -> Unit {
  let (out_bits, value) = match (from, to) {
    ("bf16", "f16") => {
      let r = @lib.F16::from_bf16(@lib.BF16::from_bits(bits))
      (r.bits(), r.to_float().to_string())
    }
    ("f16", "bf16") => {
      let r = @lib.BF16::from_f16(@lib.F16::from_bits(bits))
      (r.bits(), r.to_float().to_string())
    }
    ("e4m3", "f16") => {
      let r = @lib.F16::from_e4m3(@lib.E4M3::from_bits(bits))
      (r.bits(), r.to_float().to_string())
    }
    ("e5m2", "f16") => {
      let r = @lib.F16::from_e5m2(@lib.E5M2::from_bits(bits))
      (r.bits(), r.to_float().to_string())
    }
    ("e4m3", "e5m2") => {
      let r = @lib.E5M2::from_e4m3(@lib.E4M3::from_bits(bits))
      (r.bits(), r.to_float().to_string())
    }
    ("e5m2", "e4m3") => {
      let r = @lib.E4M3::from_e5m2(@lib.E5M2::from_bits(bits))
      (r.bits(), r.to_float().to_string())
    }
    ("f16", "e4m3") => {
      let r = @lib.E4M3::from_float(@lib.F16::from_bits(bits).to_float())
      (r.bits(), r.to_float().to_string())
    }
    ("f16", "e5m2") => {
      let r = @lib.E5M2::from_float(@lib.F16::from_bits(bits).to_float())
      (r.bits(), r.to_float().to_string())
    }
    _ => {
      println("unsupported conversion " + from + " -> " + to)
      return
    }
  }
  println(from + " " + hex4(bits) + " -> " + to + " " + hex4(out_bits) + "  value=" + value)
}

fn bytes_hex(b : Array[Byte]) -> String {
  let mut out = ""
  for i = 0; i < b.length(); i = i + 1 {
    let v = b[i].to_int()
    out = out + hex_digit((v >> 4) & 15) + hex_digit(v & 15)
  }
  out
}

/// Writes a `Q6_K` tensor into a complete container. The input is a linear
/// ramp from -0.5 to 0.49609375 in steps of 1/256, written as exact binary
/// fractions so a reference in another language builds the identical input.
fn show_emit_gguf_q6k() -> Unit {
  let values = Array::make(256, 0.0)
  for i = 0; i < 256; i = i + 1 {
    values[i] = Double::from_int(i - 128) / 256.0
  }
  let payload = @lib.quantize_q6_k(values)
  let tensors : Array[@lib.GgufTensorOut] = [
    { name: "block_q6_k", dims: [256], kind: 14, payload },
  ]
  let kvs = @lib.standard_metadata("llama", "lowprec-q6k")
  let bytes = @lib.build_gguf_with_metadata(tensors, kvs, 32)
  println("gguf v3 kv=3 tensors=1 bytes=" + bytes.length().to_string() + " block=210")
  let mut scales = ""
  for g = 0; g < 16; g = g + 1 {
    let v = payload[192 + g].to_int()
    scales = scales + (if v < 128 { v } else { v - 256 }).to_string() + " "
  }
  println("  d=" + hex4(payload[208].to_int() | (payload[209].to_int() << 8)) + " scales=" + scales)
  println("hex=" + bytes_hex(bytes))
}

/// Writes a `Q4_K` or `Q5_K` tensor into a complete container, from the same
/// exact ramp the `Q6_K` case uses. The eight sub-scales and eight mins are
/// printed as the reader unpacks them, so the twelve packed bytes can be
/// checked against a hand-written table rather than trusted.
fn show_emit_gguf_k(kind : String) -> Unit {
  let five = kind == "q5k"
  let values = Array::make(256, 0.0)
  for i = 0; i < 256; i = i + 1 {
    values[i] = Double::from_int(i - 128) / 256.0
  }
  let payload = if five {
    @lib.quantize_q5_k(values)
  } else {
    @lib.quantize_q4_k(values)
  }
  let gkind = if five { 13 } else { 12 }
  let tensors : Array[@lib.GgufTensorOut] = [
    {
      name: if five { "block_q5_k" } else { "block_q4_k" },
      dims: [256],
      kind: gkind,
      payload,
    },
  ]
  let kvs = @lib.standard_metadata("llama", if five { "lowprec-q5k" } else { "lowprec-q4k" })
  let bytes = @lib.build_gguf_with_metadata(tensors, kvs, 32)
  println(
    "gguf v3 kv=3 tensors=1 bytes=" + bytes.length().to_string() + " block=" + payload.length().to_string(),
  )
  println(
    "  d=" + hex4(payload[0].to_int() | (payload[1].to_int() << 8)) + " dmin=" + hex4(payload[2].to_int() | (payload[3].to_int() << 8)),
  )
  let mut line = ""
  for j = 0; j < 8; j = j + 1 {
    let (sc, mn) = if j < 4 {
      (payload[4 + j].to_int() & 63, payload[8 + j].to_int() & 63)
    } else {
      let k = j - 4
      (
        (payload[12 + k].to_int() & 15) | ((payload[4 + k].to_int() >> 6) << 4),
        (payload[12 + k].to_int() >> 4) | ((payload[8 + k].to_int() >> 6) << 4),
      )
    }
    line = line + sc.to_string() + "/" + mn.to_string() + " "
  }
  println("  scales/mins=" + line)
  println("hex=" + bytes_hex(bytes))
}

/// Writes the two unpacked tensor types, `F16` and `BF16`, into one container:
/// 256 weights each, from a ramp the checker rebuilds exactly. Their payload is
/// this module's own number format, so the official reader returning the same
/// values is a check of the conversion as much as of the container.
fn show_emit_gguf_float16() -> Unit {
  let values = Array::make(256, 0.0)
  for i = 0; i < 256; i = i + 1 {
    values[i] = (Double::from_int(i - 128) / 256.0) * 1.5
  }
  let tensors : Array[@lib.GgufTensorOut] = [
    { name: "f16_tensor", dims: [256], kind: 1, payload: @lib.payload_f16(values) },
    { name: "bf16_tensor", dims: [256], kind: 30, payload: @lib.payload_bf16(values) },
  ]
  let kvs = @lib.standard_metadata("llama", "lowprec-half")
  let bytes = @lib.build_gguf_with_metadata(tensors, kvs, 32)
  println(
    "gguf v3 kv=3 tensors=2 bytes=" + bytes.length().to_string() + " payload=512+512",
  )
  println("  tensor 0: f16_tensor  type 1  bytes=" + tensors[0].payload.length().to_string())
  println("  tensor 1: bf16_tensor type 30 bytes=" + tensors[1].payload.length().to_string())
  println("hex=" + bytes_hex(bytes))
}

/// Writes the two legacy block types that carry a min: `Q4_1` and `Q5_1`, one
/// tensor each over the same ramp, so the checker can compare the affine map of
/// both against the official reader.
fn show_emit_gguf_legacy() -> Unit {
  let values = Array::make(64, 0.0)
  for i = 0; i < 64; i = i + 1 {
    values[i] = Double::from_int(i - 32) / 16.0
  }
  let tensors : Array[@lib.GgufTensorOut] = [
    { name: "legacy_q4_1", dims: [64], kind: 3, payload: @lib.quantize_q4_1(values) },
    { name: "legacy_q5_1", dims: [64], kind: 7, payload: @lib.quantize_q5_1(values) },
  ]
  let kvs = @lib.standard_metadata("llama", "lowprec-legacy")
  let bytes = @lib.build_gguf_with_metadata(tensors, kvs, 32)
  println(
    "gguf v3 kv=3 tensors=2 bytes=" + bytes.length().to_string() + " payload=40+48",
  )
  println("  tensor 0: legacy_q4_1 type 3  bytes=" + tensors[0].payload.length().to_string())
  println("  tensor 1: legacy_q5_1 type 7  bytes=" + tensors[1].payload.length().to_string())
  println("hex=" + bytes_hex(bytes))
}

/// Writes the two smallest K-quant types, `Q2_K` and `Q3_K`, into one container:
/// 512 weights each, two super-blocks, the second covering half the range of the
/// first so the two blocks cannot share a scale and still pass.
fn show_emit_gguf_small() -> Unit {
  let values = Array::make(512, 0.0)
  for i = 0; i < 512; i = i + 1 {
    let factor = if i < 256 { 1.0 } else { 0.5 }
    values[i] = (Double::from_int(i % 256 - 128) / 256.0) * factor
  }
  let tensors : Array[@lib.GgufTensorOut] = [
    { name: "small_q2_k", dims: [512], kind: 10, payload: @lib.quantize_q2_k(values) },
    { name: "small_q3_k", dims: [512], kind: 11, payload: @lib.quantize_q3_k(values) },
  ]
  let kvs = @lib.standard_metadata("llama", "lowprec-small")
  let bytes = @lib.build_gguf_with_metadata(tensors, kvs, 32)
  println(
    "gguf v3 kv=3 tensors=2 bytes=" + bytes.length().to_string() + " payload=168+220",
  )
  println("  tensor 0: small_q2_k type 10 bytes=" + tensors[0].payload.length().to_string())
  println("  tensor 1: small_q3_k type 11 bytes=" + tensors[1].payload.length().to_string())
  println("hex=" + bytes_hex(bytes))
}

fn show_emit_gguf() -> Unit {  let values = Array::make(32, 0.0)
  for i = 0; i < 32; i = i + 1 {
    values[i] = Double::from_int(i - 16) / 16.0
  }
  let tensors : Array[@lib.GgufTensorOut] = [
    { name: "block_q8_0", dims: [32], kind: 8, payload: @lib.quantize_q8_0(values) },
    { name: "block_q4_0", dims: [32], kind: 2, payload: @lib.quantize_q4_0(values) },
  ]
  // The three pairs llama.cpp's loader reads before the tensor table.
  let kvs = @lib.standard_metadata("llama", "lowprec-emit")
  let bytes = @lib.build_gguf_with_metadata(tensors, kvs, 32)
  println(
    "gguf v3 kv=3 tensors=2 bytes=" + bytes.length().to_string() + " alignment=32",
  )
  println("  general.architecture=llama")
  println("  general.name=lowprec-emit")
  println("  general.quantization_version=2")
  println("hex=" + bytes_hex(bytes))
}

/// Writes a container whose metadata carries the float values a LLaMA header
/// needs: the RMSNorm epsilon and rope base as binary32 scalars, a binary64
/// probe, and a tokenizer score table as a binary32 array. The single F32
/// tensor keeps the payload section valid.
fn show_emit_gguf_float() -> Unit {
  let scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
  let weights = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
  let kvs = @lib.standard_metadata("llama", "float-meta")
  kvs.push({ key: "llama.context_length", value: @lib.U32(2048) })
  kvs.push({ key: "llama.embedding_length", value: @lib.U32(256) })
  kvs.push({ key: "llama.block_count", value: @lib.U32(2) })
  kvs.push({ key: "llama.attention.head_count", value: @lib.U32(4) })
  kvs.push({ key: "llama.attention.head_count_kv", value: @lib.U32(4) })
  kvs.push({ key: "llama.attention.layer_norm_rms_epsilon", value: @lib.F32(0.00001) })
  kvs.push({ key: "llama.rope.freq_base", value: @lib.F32(10000.0) })
  kvs.push({ key: "llama.rope.dimension_count", value: @lib.U32(64) })
  kvs.push({ key: "tokenizer.ggml.model", value: @lib.Str("llama") })
  kvs.push({ key: "tokenizer.ggml.bos_token_id", value: @lib.U32(1) })
  kvs.push({ key: "tokenizer.ggml.eos_token_id", value: @lib.U32(2) })
  kvs.push({ key: "tokenizer.ggml.scores", value: @lib.F32Arr(scores) })
  kvs.push({ key: "demo.f64_probe", value: @lib.F64(3.141592653589793) })
  let tensors : Array[@lib.GgufTensorOut] = [
    { name: "token_embd.weight", dims: [8], kind: 0, payload: @lib.payload_f32(weights) },
  ]
  let bytes = @lib.build_gguf_with_metadata(tensors, kvs, 32)
  println(
    "gguf v3 kv=" + kvs.length().to_string() + " tensors=1 bytes=" +
    bytes.length().to_string() + " alignment=32",
  )
  println("  llama.attention.layer_norm_rms_epsilon=0.00001 (f32)")
  println("  llama.rope.freq_base=10000.0 (f32)")
  println("  tokenizer.ggml.scores=f32[8] 0.1..0.8")
  println("  demo.f64_probe=3.141592653589793 (f64)")
  println("hex=" + bytes_hex(bytes))
}
/// Prints every result of one FP8 operation as 256 lines of 256 hex digits:
/// line `a`, column `b`, the pattern returned for operands `a` and `b`. The
/// table is dense on purpose, so an external reference can compare all 65536
/// pairs without reading a bit pattern back out of the text.
fn show_fp8_sweep(kind : String, op : String) -> Unit {
  let is_e4 = kind == "e4m3"
  for a = 0; a < 256; a = a + 1 {
    let mut line = ""
    for b = 0; b < 256; b = b + 1 {
      let r = if is_e4 {
        let x = @lib.E4M3::from_bits(a)
        let y = @lib.E4M3::from_bits(b)
        match op {
          "mul" => x.mul(y).bits()
          "add" => x.add(y).bits()
          "sub" => x.sub(y).bits()
          "div" => x.div(y).bits()
          _ => 0
        }
      } else {
        let x = @lib.E5M2::from_bits(a)
        let y = @lib.E5M2::from_bits(b)
        match op {
          "mul" => x.mul(y).bits()
          "add" => x.add(y).bits()
          "sub" => x.sub(y).bits()
          "div" => x.div(y).bits()
          _ => 0
        }
      }
      line = line + hex_digit((r >> 4) & 15) + hex_digit(r & 15)
    }
    println(line)
  }
}

fn main {
  let args = @env.args()
  if args.length() < 2 {
    usage()
    return
  }
  let cmd = args[1]
  if cmd == "f16" && args.length() >= 3 {
    show_f16(parse_bits(args[2]))
  } else if cmd == "bf16" && args.length() >= 3 {
    show_bf16(parse_bits(args[2]))
  } else if cmd == "fixed" && args.length() >= 5 {
    show_fixed(parse_int(args[2]), parse_int(args[3]), parse_int(args[4]))
  } else if cmd == "quant" && args.length() >= 5 {
    show_quant(parse_double(args[2]), parse_double(args[3]), parse_int(args[4]))
  } else if cmd == "requant" && args.length() >= 7 {
    show_requant(
      parse_int(args[2]),
      parse_double(args[3]),
      parse_int(args[4]),
      parse_double(args[5]),
      parse_int(args[6]),
    )
  } else if cmd == "fp8" && args.length() >= 4 {
    show_fp8(args[2], parse_bits(args[3]))
  } else if cmd == "arith" && args.length() >= 5 {
    show_arith(args[2], parse_bits(args[3]), parse_bits(args[4]))
  } else if cmd == "q4_0" && args.length() >= 18 {
    let scale = parse_bits(args[2])
    let bytes = Array::make(16, 0)
    for i = 0; i < 16; i = i + 1 {
      bytes[i] = parse_bits(args[3 + i])
    }
    show_q4_0(scale, bytes)
  } else if cmd == "convert" && args.length() >= 5 {
    show_convert(args[2], args[3], parse_bits(args[4]))
  } else if cmd == "emit-gguf" {
    show_emit_gguf()
  } else if cmd == "emit-gguf-q6k" {
    show_emit_gguf_q6k()
  } else if cmd == "emit-gguf-q4k" {
    show_emit_gguf_k("q4k")
  } else if cmd == "emit-gguf-q5k" {
    show_emit_gguf_k("q5k")
  } else if cmd == "emit-gguf-half" {
    show_emit_gguf_float16()
  } else if cmd == "emit-gguf-small" {
    show_emit_gguf_small()
  } else if cmd == "emit-gguf-legacy" {
    show_emit_gguf_legacy()
  } else if cmd == "emit-gguf-float" {
    show_emit_gguf_float()
  } else if cmd == "gguf" && args.length() >= 3 {
    show_gguf(args[2])
  } else if cmd == "fp8-sweep" && args.length() >= 4 {
    show_fp8_sweep(args[2], args[3])
  } else if cmd == "report" {
    demo_report()
  } else if cmd == "verify" {
    run_verify()
  } else if cmd == "selftest" {
    selftest()
  } else {
    usage()
  }
}
