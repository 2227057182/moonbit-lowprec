/// FP8 arithmetic. The handful of cases below are chosen so the printed bits
/// can be checked by hand; the six sweeps at the end cover every operand pair
/// and are compared against `tools/fp8_sweep.py`, which does the same work in
/// exact rational arithmetic.

test "e4m3 product rounds once at the top of the range" {
  // 448 * 2 is 896, past the largest finite value: the format saturates.
  assert_eq(E4M3::from_bits(0x7E).mul(E4M3::from_bits(0x40)).bits(), 0x7E)
  // 1.5 * 1.5 = 2.25 exactly, and 2.25 is 1.125 * 2^1.
  assert_eq(E4M3::from_bits(0x3C).mul(E4M3::from_bits(0x3C)).bits(), 0x41)
  // 256 * 1.0 stays in the extended exponent field rather than becoming NaN.
  assert_eq(E4M3::from_bits(0x78).mul(E4M3::from_bits(0x38)).bits(), 0x78)
  // The product of the signs is the sign of a zero result.
  assert_eq(E4M3::from_bits(0x80).mul(E4M3::from_bits(0x38)).bits(), 0x80)
}

test "e4m3 subnormal products round to even" {
  // 2^-9 * 0.5 = 2^-10 sits exactly between 0 and the smallest subnormal.
  assert_eq(E4M3::from_bits(0x01).mul(E4M3::from_bits(0x30)).bits(), 0x00)
  assert_eq(E4M3::from_bits(0x01).mul(E4M3::from_bits(0x50)).bits(), 0x08)
  // 3 * 2^-9 is exact in the subnormal range.
  assert_eq(E4M3::from_bits(0x03).mul(E4M3::from_bits(0x38)).bits(), 0x03)
}

test "e4m3 sums keep the sign of zero" {
  assert_eq(E4M3::from_bits(0x80).add(E4M3::from_bits(0x80)).bits(), 0x80)
  assert_eq(E4M3::from_bits(0x00).add(E4M3::from_bits(0x80)).bits(), 0x00)
  // x + (-x) is +0 under round to nearest.
  assert_eq(E4M3::from_bits(0x38).add(E4M3::from_bits(0xB8)).bits(), 0x00)
  assert_eq(E4M3::from_bits(0x38).add(E4M3::from_bits(0x30)).bits(), 0x3C)
  // 256 + 256 is 512, which saturates.
  assert_eq(E4M3::from_bits(0x78).add(E4M3::from_bits(0x78)).bits(), 0x7E)
  // The pattern 0x79 is 288, a value, not a quiet NaN.
  assert_eq(E4M3::from_bits(0x79).add(E4M3::from_bits(0x00)).bits(), 0x79)
}

test "e5m2 follows IEEE 754 where e4m3 cannot" {
  // 57344 * 2 = 114688 overflows to infinity.
  assert_eq(E5M2::from_bits(0x7B).mul(E5M2::from_bits(0x40)).bits(), 0x7C)
  // Infinity times zero is NaN, and infinity minus infinity is NaN.
  assert_eq(E5M2::from_bits(0x7C).mul(E5M2::from_bits(0x00)).bits(), 0x7E)
  assert_eq(E5M2::from_bits(0x7C).add(E5M2::from_bits(0xFC)).bits(), 0x7E)
  assert_eq(E5M2::from_bits(0x3C).mul(E5M2::from_bits(0x40)).bits(), 0x40)
  assert_eq(E5M2::from_bits(0xFB).mul(E5M2::from_bits(0x00)).bits(), 0x80)
  assert_eq(E5M2::from_bits(0x3C).sub(E5M2::from_bits(0x3C)).bits(), 0x00)
}

test "fp8 dot products widen to binary32" {
  let a = [E4M3::from_bits(0x38), E4M3::from_bits(0x3C)]
  let b = [E4M3::from_bits(0x40), E4M3::from_bits(0x40)]
  // 1 * 2 + 1.5 * 2 = 5
  assert_eq(e4m3_dot(a, b).to_double(), 5.0)
  let c = [E5M2::from_bits(0x3C), E5M2::from_bits(0x40)]
  let d = [E5M2::from_bits(0x40), E5M2::from_bits(0x44)]
  // 1 * 2 + 2 * 4 = 10
  assert_eq(e5m2_dot(c, d).to_double(), 10.0)
  assert_true(e4m3_dot([E4M3::from_bits(0x7F)], [E4M3::from_bits(0x38)]).is_nan())
  // Unequal lengths stop at the shorter one rather than trapping.
  assert_eq(e4m3_dot(a, [E4M3::from_bits(0x40)]).to_double(), 2.0)
}

/// `acc = (acc * 31 + bits) mod 1000000007` over all 65536 results, in
/// `a`-major order. The expected values come from the Python reference, not
/// from this implementation, so a regression anywhere in the table fails.
fn digest_e4m3_mul() -> Int64 {
  sweep_digest(fn(a, b) { E4M3::from_bits(a).mul(E4M3::from_bits(b)).bits() })
}

fn digest_e4m3_add() -> Int64 {
  sweep_digest(fn(a, b) { E4M3::from_bits(a).add(E4M3::from_bits(b)).bits() })
}

fn digest_e4m3_sub() -> Int64 {
  sweep_digest(fn(a, b) { E4M3::from_bits(a).sub(E4M3::from_bits(b)).bits() })
}

fn digest_e5m2_mul() -> Int64 {
  sweep_digest(fn(a, b) { E5M2::from_bits(a).mul(E5M2::from_bits(b)).bits() })
}

fn digest_e5m2_add() -> Int64 {
  sweep_digest(fn(a, b) { E5M2::from_bits(a).add(E5M2::from_bits(b)).bits() })
}

fn digest_e5m2_sub() -> Int64 {
  sweep_digest(fn(a, b) { E5M2::from_bits(a).sub(E5M2::from_bits(b)).bits() })
}

fn sweep_digest(op : (Int, Int) -> Int) -> Int64 {
  let modulus = Int64::from_int(1000000007)
  let mut acc = Int64::from_int(0)
  for a = 0; a < 256; a = a + 1 {
    for b = 0; b < 256; b = b + 1 {
      acc = (acc * Int64::from_int(31) + Int64::from_int(op(a, b))) % modulus
    }
  }
  acc
}

test "every e4m3 operand pair matches the rational reference" {
  assert_eq(digest_e4m3_mul(), Int64::from_int(113759391))
  assert_eq(digest_e4m3_add(), Int64::from_int(328918802))
  assert_eq(digest_e4m3_sub(), Int64::from_int(201048794))
}

test "every e5m2 operand pair matches the rational reference" {
  assert_eq(digest_e5m2_mul(), Int64::from_int(212533234))
  assert_eq(digest_e5m2_add(), Int64::from_int(761353029))
  assert_eq(digest_e5m2_sub(), Int64::from_int(272141441))
}