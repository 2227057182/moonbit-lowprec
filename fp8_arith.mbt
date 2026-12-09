/// Arithmetic on the two 8-bit float formats.
///
/// The same principle as `fp_arith.mbt` applies: decode both operands into
/// `m * 2^e`, combine the significands exactly in 64 bits, round once. No
/// float instruction is used, so a target without an FPU computes the same
/// bits, and there is no intermediate rounding that could change a tie.
///
/// `E5M2` is ordinary IEEE 754 with two significand bits, so the shared core
/// serves it unchanged. `E4M3` is not: it has no infinity, the exponent field
/// 15 stays usable up to 448, and only `0x7F` is NaN. Overflow therefore
/// saturates to `0x7E` rather than becoming infinity, which is the `fn`
/// behaviour the ONNX cast uses and the one `from_float` already had.

/// Canonical `E4M3` NaN, the pattern `is_nan` recognises.
fn e4m3_nan() -> E4M3 {
  E4M3::from_bits(0x7F)
}

/// Encodes the positive magnitude `m * 2^e` into the seven low bits.
///
/// `m` is nonzero. Values below 2^-9 round into the subnormal range, and
/// anything that would need exponent field 15 with mantissa 7 — the NaN
/// pattern — saturates to 448 instead, matching `e4m3_encode`.
fn e4m3_field(m : Int64, e : Int) -> Int {
  let bitlen = bit_length64(m)
  let value_exp = bitlen - 1 + e
  if value_exp < -6 {
    // Subnormal: units of 2^-9.
    let shift = -9 - e
    let k = shr_round64(m, shift)
    if k >= Int64::from_int(8) {
      // Rounded up into the smallest normal, 2^-6.
      0x08
    } else {
      k.to_int()
    }
  } else {
    // Four significand bits, so all but two are dropped.
    let shift = bitlen - 4
    let mut mm = shr_round64(m, shift)
    let mut ee = e + shift
    if mm >= Int64::from_int(16) {
      // The rounding carried out of the significand.
      mm = mm >> 1
      ee = ee + 1
    }
    let exp = ee + 7 + 3
    if exp >= 16 {
      return 0x7E
    }
    let field = (exp << 3) | (mm.to_int() - 8)
    if field >= 0x7F {
      // 448 is the largest finite value; the next step would be NaN.
      0x7E
    } else {
      field
    }
  }
}

/// Decodes an `E4M3` pattern into `sign, m, e`.
///
/// The shared `fp_parts` cannot be used here: it treats an all-ones exponent
/// as infinity or NaN, while `E4M3` spends that exponent on the values 256 to
/// 448 and reserves only mantissa 7 for NaN.
fn e4m3_parts(bits : Int) -> FpParts {
  let sign = (bits >> 7) & 1
  let e = (bits >> 3) & 0xF
  let m = bits & 0x7
  if e == 15 {
    if m == 7 {
      { sign, m: Int64::from_int(0), e: 0, kind: 2 }
    } else {
      { sign, m: Int64::from_int(8 + m), e: 5, kind: 0 }
    }
  } else if e == 0 {
    if m == 0 {
      { sign, m: Int64::from_int(0), e: -9, kind: 3 }
    } else {
      { sign, m: Int64::from_int(m), e: -9, kind: 0 }
    }
  } else {
    { sign, m: Int64::from_int(8 + m), e: e - 10, kind: 0 }
  }
}

/// `E4M3` product. Signed zero is the xor of the signs, as in IEEE 754, and a
/// magnitude above 448 saturates there instead of overflowing to infinity.
pub fn E4M3::mul(self : E4M3, other : E4M3) -> E4M3 {
  let pa = e4m3_parts(self.bits)
  let pb = e4m3_parts(other.bits)
  if pa.kind == 2 || pb.kind == 2 {
    return e4m3_nan()
  }
  let sign = pa.sign ^ pb.sign
  let m = pa.m * pb.m
  if m == Int64::from_int(0) {
    return E4M3::from_bits(sign << 7)
  }
  E4M3::from_bits((sign << 7) | e4m3_field(m, pa.e + pb.e))
}

/// `E4M3` sum. The smaller operand is aligned onto the larger exponent, so the
/// integer addition is exact and only the encode rounds.
pub fn E4M3::add(self : E4M3, other : E4M3) -> E4M3 {
  let pa = e4m3_parts(self.bits)
  let pb = e4m3_parts(other.bits)
  if pa.kind == 2 || pb.kind == 2 {
    return e4m3_nan()
  }
  let e = if pa.e < pb.e { pa.e } else { pb.e }
  let mut va = pa.m << (pa.e - e)
  if pa.sign == 1 {
    va = -va
  }
  let mut vb = pb.m << (pb.e - e)
  if pb.sign == 1 {
    vb = -vb
  }
  let sum = va + vb
  if sum == Int64::from_int(0) {
    // (-0) + (-0) keeps the sign; every other zero result is +0.
    if va == Int64::from_int(0) && vb == Int64::from_int(0) && pa.sign == pb.sign {
      return E4M3::from_bits(pa.sign << 7)
    }
    return E4M3::from_bits(0)
  }
  let negative = sum < Int64::from_int(0)
  let magnitude = if negative { -sum } else { sum }
  let sign = if negative { 1 } else { 0 }
  E4M3::from_bits((sign << 7) | e4m3_field(magnitude, e))
}

/// Flips the sign bit. `0x7F` and `0xFF` both stay NaN.
pub fn E4M3::neg(self : E4M3) -> E4M3 {
  E4M3::from_bits(self.bits ^ 0x80)
}

pub fn E4M3::sub(self : E4M3, other : E4M3) -> E4M3 {
  self.add(other.neg())
}

/// `E5M2` product: plain IEEE 754, so the shared core is used as is. Overflow
/// gives infinity and `infinity * 0` gives NaN.
pub fn E5M2::mul(self : E5M2, other : E5M2) -> E5M2 {
  E5M2::from_bits(fp_mul_bits(self.bits, other.bits, 2, 5, 15))
}

pub fn E5M2::add(self : E5M2, other : E5M2) -> E5M2 {
  E5M2::from_bits(fp_add_bits(self.bits, other.bits, 2, 5, 15))
}

pub fn E5M2::neg(self : E5M2) -> E5M2 {
  E5M2::from_bits(self.bits ^ 0x80)
}

pub fn E5M2::sub(self : E5M2, other : E5M2) -> E5M2 {
  E5M2::from_bits(fp_sub_bits(self.bits, other.bits, 2, 5, 15))
}

/// Dot product of two `E4M3` vectors, the shape a quantized matrix row takes.
///
/// Each product is exact in binary64, which holds every `E4M3` value and every
/// product of two of them; the running sum is rounded at binary64 as well and
/// the result is rounded once to binary32 at the end. Hardware accumulates
/// such rows in binary32, where each addition rounds to 24 bits — this
/// accumulates at 53, so it is not the same operation, and the reference
/// vectors record what this one returns. A NaN anywhere propagates, including
/// `NaN * 0`.
pub fn e4m3_dot(a : Array[E4M3], b : Array[E4M3]) -> Float {
  let n = if a.length() < b.length() { a.length() } else { b.length() }
  let mut acc = 0.0
  for i = 0; i < n; i = i + 1 {
    acc = acc + a[i].to_float().to_double() * b[i].to_float().to_double()
  }
  Float::from_double(acc)
}

/// The same for `E5M2`, whose range reaches 57344 and 2^-16.
pub fn e5m2_dot(a : Array[E5M2], b : Array[E5M2]) -> Float {
  let n = if a.length() < b.length() { a.length() } else { b.length() }
  let mut acc = 0.0
  for i = 0; i < n; i = i + 1 {
    acc = acc + a[i].to_float().to_double() * b[i].to_float().to_double()
  }
  Float::from_double(acc)
}
/// `E4M3` quotient, by long division on the significands: a 24-bit head, a
/// sticky bit carried in the lowest position, then a single encode.
///
/// `E4M3` has no infinity, so the case IEEE 754 would answer with one is
/// answered the way this format already answers overflow: a nonzero dividend
/// over zero saturates to 448 with the quotient's sign, and `0 / 0` is NaN.
pub fn E4M3::div(self : E4M3, other : E4M3) -> E4M3 {
  let pa = e4m3_parts(self.bits)
  let pb = e4m3_parts(other.bits)
  if pa.kind == 2 || pb.kind == 2 {
    return e4m3_nan()
  }
  let sign = pa.sign ^ pb.sign
  if pb.kind == 3 {
    if pa.kind == 3 {
      return e4m3_nan()
    }
    return E4M3::from_bits((sign << 7) | 0x7E)
  }
  if pa.kind == 3 {
    return E4M3::from_bits(sign << 7)
  }
  let num = pa.m << 24
  let den = pb.m
  let q = num / den
  let r = num % den
  let sticky = if r != Int64::from_int(0) { Int64::from_int(1) } else { Int64::from_int(0) }
  let qq = (q << 1) | sticky
  E4M3::from_bits((sign << 7) | e4m3_field(qq, pa.e - pb.e - 25))
}

/// `E5M2` quotient: ordinary IEEE 754, so the shared core serves it — a nonzero
/// dividend over zero is infinity, `0 / 0` is NaN, and `infinity / infinity` is
/// NaN.
pub fn E5M2::div(self : E5M2, other : E5M2) -> E5M2 {
  E5M2::from_bits(fp_div_bits(self.bits, other.bits, 2, 5, 15))
}