/// The `Q4_K` and `Q5_K` writers, checked the same way as `Q6_K`: the block
/// goes through the container, comes back through the reader that parses other
/// people's files, and has to land on codes the documented rule predicts.

fn k_ramp(blocks : Int) -> Array[Double] {
  let v = Array::make(blocks * 256, 0.0)
  for i = 0; i < blocks * 256; i = i + 1 {
    v[i] = Double::from_int(i % 256 - 128) / 256.0
  }
  v
}

fn k_worst_error(x : Array[Double], y : Array[Double]) -> Double {
  let mut worst = 0.0
  for i = 0; i < x.length(); i = i + 1 {
    let e = if y[i] > x[i] { y[i] - x[i] } else { x[i] - y[i] }
    if e > worst {
      worst = e
    }
  }
  worst
}

/// Reads the twelve packed scale bytes back with the reader's own rule.
fn k_packed_scale(p : Array[Byte], j : Int) -> (Int, Int) {
  if j < 4 {
    (p[4 + j].to_int() & 63, p[8 + j].to_int() & 63)
  } else {
    let k = j - 4
    let sc = (p[12 + k].to_int() & 15) | ((p[4 + k].to_int() >> 6) << 4)
    let mn = (p[12 + k].to_int() >> 4) | ((p[8 + k].to_int() >> 6) << 4)
    (sc, mn)
  }
}

test "a written q4k block lands on the codes its rule predicts" {
  let x = k_ramp(1)
  let payload = quantize_q4_k(x)
  assert_eq(payload.length(), 144)
  let outs : Array[GgufTensorOut] = [{ name: "block_q4_k", dims: [256], kind: 12, payload }]
  let bytes = build_gguf(outs, 32)
  let file = parse_gguf(bytes).unwrap()
  assert_eq(file.tensors[0].kind, 12)
  let y = dequantize_tensor(bytes, file, file.tensors[0])
  assert_eq(y.length(), 256)
  let d = F16::from_bits((payload[0].to_int() & 255) | ((payload[1].to_int() & 255) << 8)).to_double()
  let dmin = F16::from_bits((payload[2].to_int() & 255) | ((payload[3].to_int() & 255) << 8)).to_double()
  assert_true(d > 0.0)
  for s = 0; s < 8; s = s + 1 {
    let (sc, mn) = k_packed_scale(payload, s)
    assert_true(sc >= 1 && sc <= 63)
    assert_true(mn >= 0 && mn <= 63)
    let step = d * Double::from_int(sc)
    let offset = dmin * Double::from_int(mn)
    for l = 0; l < 32; l = l + 1 {
      let w = x[s * 32 + l]
      let ratio = (w + offset) / step
      let want = if ratio >= 0.0 { (ratio + 0.5).to_int() } else { -((-ratio + 0.5).to_int()) }
      let q = if want < 0 {
        0
      } else if want > 15 {
        15
      } else {
        want
      }
      let expect = step * Double::from_int(q) - offset
      let e = y[s * 32 + l] - expect
      let ae = if e < 0.0 { -e } else { e }
      assert_true(ae < 0.000001)
    }
  }
  // The ramp spans 0.5 across a block: half a step is 0.5 / 15.
  assert_true(k_worst_error(x, y) <= 0.5 / 15.0)
}

test "a written q5k block lands on the codes its rule predicts" {
  let x = k_ramp(1)
  let payload = quantize_q5_k(x)
  assert_eq(payload.length(), 176)
  let outs : Array[GgufTensorOut] = [{ name: "block_q5_k", dims: [256], kind: 13, payload }]
  let bytes = build_gguf(outs, 32)
  let file = parse_gguf(bytes).unwrap()
  assert_eq(file.tensors[0].kind, 13)
  let y = dequantize_tensor(bytes, file, file.tensors[0])
  assert_eq(y.length(), 256)
  let d = F16::from_bits((payload[0].to_int() & 255) | ((payload[1].to_int() & 255) << 8)).to_double()
  let dmin = F16::from_bits((payload[2].to_int() & 255) | ((payload[3].to_int() & 255) << 8)).to_double()
  for s = 0; s < 8; s = s + 1 {
    let (sc, mn) = k_packed_scale(payload, s)
    let step = d * Double::from_int(sc)
    let offset = dmin * Double::from_int(mn)
    for l = 0; l < 32; l = l + 1 {
      let w = x[s * 32 + l]
      let ratio = (w + offset) / step
      let want = if ratio >= 0.0 { (ratio + 0.5).to_int() } else { -((-ratio + 0.5).to_int()) }
      let q = if want < 0 {
        0
      } else if want > 31 {
        31
      } else {
        want
      }
      let expect = step * Double::from_int(q) - offset
      let e = y[s * 32 + l] - expect
      let ae = if e < 0.0 { -e } else { e }
      assert_true(ae < 0.000001)
    }
  }
  // Thirty-one codes halve the step: 0.5 / 31 per weight at worst.
  assert_true(k_worst_error(x, y) <= 0.5 / 31.0)
}

test "a k-quant block of zeros is all zero bytes" {
  let zeros = Array::make(256, 0.0)
  let q4 = quantize_q4_k(zeros)
  let q5 = quantize_q5_k(zeros)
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

test "a k-quant block of one repeated value keeps it" {
  // No range at all: the scale rule falls back to the magnitude and every code
  // is qmax, so the reader has to return the value rather than a zero block.
  // The step is 0.75 / 15, and the f16 scale costs another part in a thousand.
  let x = Array::make(256, 0.75)
  let q4 = quantize_q4_k(x)
  let q5 = quantize_q5_k(x)
  let outs : Array[GgufTensorOut] = [
    { name: "flat4", dims: [256], kind: 12, payload: q4 },
    { name: "flat5", dims: [256], kind: 13, payload: q5 },
  ]
  let bytes = build_gguf(outs, 32)
  let file = parse_gguf(bytes).unwrap()
  assert_true(k_worst_error(x, dequantize_tensor(bytes, file, file.tensors[0])) <= 0.75 / 15.0)
  assert_true(k_worst_error(x, dequantize_tensor(bytes, file, file.tensors[1])) <= 0.75 / 31.0)
}

test "each k-quant super-block carries its own two scales" {
  let x = Array::make(512, 0.0)
  for i = 0; i < 256; i = i + 1 {
    x[i] = Double::from_int(i - 128) / 2560.0
    x[256 + i] = Double::from_int(i - 128) / 256.0
  }
  let payload = quantize_q4_k(x)
  assert_eq(payload.length(), 288)
  let d0 = F16::from_bits((payload[0].to_int() & 255) | ((payload[1].to_int() & 255) << 8)).to_double()
  let d1 = F16::from_bits((payload[144].to_int() & 255) | ((payload[145].to_int() & 255) << 8)).to_double()
  assert_true(d1 > d0 * 9.0)
  assert_true(d1 < d0 * 11.0)
  let outs : Array[GgufTensorOut] = [{ name: "two", dims: [512], kind: 12, payload }]
  let bytes = build_gguf(outs, 32)
  let file = parse_gguf(bytes).unwrap()
  let y = dequantize_tensor(bytes, file, file.tensors[0])
  assert_true(k_worst_error(x, y) <= 0.5 / 15.0)
}