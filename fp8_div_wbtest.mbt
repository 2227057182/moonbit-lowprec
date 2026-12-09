/// FP8 division. The cases below are chosen so the bits can be checked by
/// hand; the two digests at the end pin all 65536 quotients per format against
/// `tools/fp8_sweep.py`, which divides exact rationals and rounds once.

test "e4m3 quotients are exact where the pair allows it" {
  // 4 / 2 = 2, 1 / 2 = 0.5, 3 / 2 = 1.5, 448 / 2 = 224.
  assert_eq(E4M3::from_bits(0x48).div(E4M3::from_bits(0x40)).bits(), 0x40)
  assert_eq(E4M3::from_bits(0x38).div(E4M3::from_bits(0x40)).bits(), 0x30)
  assert_eq(E4M3::from_bits(0x44).div(E4M3::from_bits(0x40)).bits(), 0x3C)
  assert_eq(E4M3::from_bits(0x7E).div(E4M3::from_bits(0x40)).bits(), 0x76)
  // 3.5 / 448 is 4 * 2^-9, a subnormal, and exact.
  assert_eq(E4M3::from_bits(0x46).div(E4M3::from_bits(0x7E)).bits(), 0x04)
}

test "e4m3 quotients round once and break ties to even" {
  // 1 / 2.5 = 0.4 and 13/32 is the nearer neighbour; 3 / 2.5 = 1.2 likewise.
  assert_eq(E4M3::from_bits(0x38).div(E4M3::from_bits(0x42)).bits(), 0x2D)
  assert_eq(E4M3::from_bits(0x44).div(E4M3::from_bits(0x42)).bits(), 0x3A)
  // 3 * 2^-9 / 2 is exactly halfway between the first two subnormals: the even
  // one wins, and the same holds at the bottom between zero and 2^-9.
  assert_eq(E4M3::from_bits(0x03).div(E4M3::from_bits(0x40)).bits(), 0x02)
  assert_eq(E4M3::from_bits(0x01).div(E4M3::from_bits(0x40)).bits(), 0x00)
}

test "e4m3 division by zero saturates, as overflow already does" {
  // There is no infinity in this format, so 1 / 0 is the largest finite value.
  assert_eq(E4M3::from_bits(0x38).div(E4M3::from_bits(0x00)).bits(), 0x7E)
  assert_eq(E4M3::from_bits(0xB8).div(E4M3::from_bits(0x00)).bits(), 0xFE)
  // 448 / 0.5 = 896 also saturates, and 0 / 0 is the format's NaN.
  assert_eq(E4M3::from_bits(0x7E).div(E4M3::from_bits(0x30)).bits(), 0x7E)
  assert_eq(E4M3::from_bits(0x00).div(E4M3::from_bits(0x00)).bits(), 0x7F)
  // A NaN operand stays NaN, canonicalised instead of copied.
  assert_eq(E4M3::from_bits(0x7F).div(E4M3::from_bits(0x38)).bits(), 0x7F)
  assert_eq(E4M3::from_bits(0xFF).div(E4M3::from_bits(0x38)).bits(), 0x7F)
  // Underflow keeps the quotient's sign.
  assert_eq(E4M3::from_bits(0x01).div(E4M3::from_bits(0x7E)).bits(), 0x00)
  assert_eq(E4M3::from_bits(0x81).div(E4M3::from_bits(0x7E)).bits(), 0x80)
}

test "e5m2 division follows ieee 754" {
  // 2 / 1 = 2, 1 / 2 = 0.5, 32768 / 2 = 16384.
  assert_eq(E5M2::from_bits(0x40).div(E5M2::from_bits(0x3C)).bits(), 0x40)
  assert_eq(E5M2::from_bits(0x3C).div(E5M2::from_bits(0x40)).bits(), 0x38)
  assert_eq(E5M2::from_bits(0x78).div(E5M2::from_bits(0x40)).bits(), 0x74)
  // Infinity: it is reachable here, so 1 / 0 and x / 2^{small} overflow to it.
  assert_eq(E5M2::from_bits(0x3C).div(E5M2::from_bits(0x00)).bits(), 0x7C)
  assert_eq(E5M2::from_bits(0xBC).div(E5M2::from_bits(0x00)).bits(), 0xFC)
  assert_eq(E5M2::from_bits(0x7C).div(E5M2::from_bits(0x40)).bits(), 0x7C)
  // Infinity over infinity and zero over zero are NaN; x / infinity is zero.
  assert_eq(E5M2::from_bits(0x7C).div(E5M2::from_bits(0x7C)).bits(), 0x7E)
  assert_eq(E5M2::from_bits(0x00).div(E5M2::from_bits(0x00)).bits(), 0x7E)
  assert_eq(E5M2::from_bits(0x40).div(E5M2::from_bits(0xFC)).bits(), 0x80)
}

fn digest_e4m3_div() -> Int64 {
  sweep_digest(fn(a, b) { E4M3::from_bits(a).div(E4M3::from_bits(b)).bits() })
}

fn digest_e5m2_div() -> Int64 {
  sweep_digest(fn(a, b) { E5M2::from_bits(a).div(E5M2::from_bits(b)).bits() })
}

test "every fp8 quotient matches the rational reference" {
  assert_eq(digest_e4m3_div(), Int64::from_int(183780147))
  assert_eq(digest_e5m2_div(), Int64::from_int(651950086))
}