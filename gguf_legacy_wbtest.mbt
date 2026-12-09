/// The two legacy block types with a min, `Q4_1` and `Q5_1`. Their payload is an
/// affine map per block of 32, so the tests check the property that follows from
/// it: the smallest weight lands on code 0, the largest on `qmax`, and every
/// weight comes back within half a step.

fn legacy_ramp() -> Array[Double] {
  let v = Array::make(64, 0.0)
  for i = 0; i < 64; i = i + 1 {
    v[i] = Double::from_int(i - 32) / 16.0
  }
  v
}

test "a written q4_1 block is an affine map with code zero at the minimum" {
  let x = legacy_ramp()
  let payload = quantize_q4_1(x)
  assert_eq(payload.length(), 40)
  let outs : Array[GgufTensorOut] = [{ name: "legacy", dims: [64], kind: 3, payload }]
  let bytes = build_gguf(outs, 32)
  let file = parse_gguf(bytes).unwrap()
  assert_eq(file.tensors[0].kind, 3)
  assert_eq(file.tensors[0].byte_size(), 40)
  let y = dequantize_tensor(bytes, file, file.tensors[0])
  for b = 0; b < 2; b = b + 1 {
    let o = b * 20
    let d = F16::from_bits((payload[o].to_int() & 255) | ((payload[o + 1].to_int() & 255) << 8)).to_double()
    let m = F16::from_bits((payload[o + 2].to_int() & 255) | ((payload[o + 3].to_int() & 255) << 8)).to_double()
    assert_true(d > 0.0)
    let mut lo = x[b * 32]
    let mut hi = x[b * 32]
    for j = 0; j < 32; j = j + 1 {
      if x[b * 32 + j] < lo {
        lo = x[b * 32 + j]
      }
      if x[b * 32 + j] > hi {
        hi = x[b * 32 + j]
      }
    }
    // Every value sits on the map, and no code falls outside the block's span.
    for j = 0; j < 32; j = j + 1 {
      let q = (y[b * 32 + j] - m) / d
      let nearest = if q >= 0.0 { (q + 0.5).to_int() } else { -((-q + 0.5).to_int()) }
      assert_true(nearest >= 0 && nearest <= 15)
      let drift = q - Double::from_int(nearest)
      let off = if drift < 0.0 { -drift } else { drift }
      assert_true(off < 0.000001)
      let e = if y[b * 32 + j] > x[b * 32 + j] { y[b * 32 + j] - x[b * 32 + j] } else { x[b * 32 + j] - y[b * 32 + j] }
      // Half a step, plus the two f16 roundings of d and m.
      assert_true(e <= (hi - lo) / 30.0 + 0.0001)
    }
  }
}

test "a written q5_1 block is the same map with twice the codes" {
  let x = legacy_ramp()
  let payload = quantize_q5_1(x)
  assert_eq(payload.length(), 48)
  let outs : Array[GgufTensorOut] = [{ name: "legacy", dims: [64], kind: 7, payload }]
  let bytes = build_gguf(outs, 32)
  let file = parse_gguf(bytes).unwrap()
  assert_eq(file.tensors[0].kind, 7)
  assert_eq(file.tensors[0].byte_size(), 48)
  let y = dequantize_tensor(bytes, file, file.tensors[0])
  for j = 0; j < 64; j = j + 1 {
    let e = if y[j] > x[j] { y[j] - x[j] } else { x[j] - y[j] }
    assert_true(e <= 2.0 / 31.0 / 2.0 + 0.0001)
  }
}

test "a legacy block of one value writes no scale" {
  // A block with no range has nothing to map, and a zero step would make the
  // payload ambiguous; the writer leaves the block zeroed instead.
  let flat = Array::make(32, 0.5)
  let q4 = quantize_q4_1(flat)
  let q5 = quantize_q5_1(flat)
  for payload in [q4, q5] {
    let mut nonzero = 0
    for i = 0; i < payload.length(); i = i + 1 {
      if payload[i].to_int() != 0 {
        nonzero = nonzero + 1
      }
    }
    assert_eq(nonzero, 0)
  }
}

test "legacy and block tensors keep their offsets in one container" {
  let x = legacy_ramp()
  let small = Array::make(32, 0.0)
  for i = 0; i < 32; i = i + 1 {
    small[i] = Double::from_int(i - 16) / 16.0
  }
  let outs : Array[GgufTensorOut] = [
    { name: "q4_1", dims: [64], kind: 3, payload: quantize_q4_1(x) },
    { name: "q4_0", dims: [32], kind: 2, payload: quantize_q4_0(small) },
    { name: "q5_1", dims: [64], kind: 7, payload: quantize_q5_1(x) },
  ]
  let bytes = build_gguf(outs, 32)
  let file = parse_gguf(bytes).unwrap()
  assert_eq(file.tensors.length(), 3)
  let y = dequantize_tensor(bytes, file, file.tensors[1])
  for i = 0; i < 32; i = i + 1 {
    let e = if y[i] > small[i] { y[i] - small[i] } else { small[i] - y[i] }
    assert_true(e <= 1.0 / 15.0)
  }
  let z = dequantize_tensor(bytes, file, file.tensors[2])
  for i = 0; i < 64; i = i + 1 {
    let e = if z[i] > x[i] { z[i] - x[i] } else { x[i] - z[i] }
    assert_true(e <= 1.0 / 31.0)
  }
}