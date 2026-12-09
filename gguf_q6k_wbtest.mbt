/// The Q6_K writer, checked through the reader that already parses other
/// people's files: a block written here must come back as codes that are
/// multiples of its own group step, and no further from the input than half
/// that step.

fn q6k_ramp() -> Array[Double] {
  let v = Array::make(256, 0.0)
  for i = 0; i < 256; i = i + 1 {
    v[i] = Double::from_int(i - 128) / 256.0
  }
  v
}

test "a written q6k block keeps every weight inside half its group step" {
  let x = q6k_ramp()
  let payload = quantize_q6_k(x)
  assert_eq(payload.length(), 210)
  let outs : Array[GgufTensorOut] = [{ name: "block_q6_k", dims: [256], kind: 14, payload }]
  let bytes = build_gguf(outs, 32)
  let file = parse_gguf(bytes).unwrap()
  let t = file.tensors[0]
  assert_eq(t.kind, 14)
  assert_eq(t.byte_size(), 210)
  let y = dequantize_tensor(bytes, file, t)
  assert_eq(y.length(), 256)
  let d = F16::from_bits((payload[208].to_int() & 255) | ((payload[209].to_int() & 255) << 8)).to_double()
  assert_true(d > 0.0)
  let mut worst = 0.0
  for i = 0; i < 256; i = i + 1 {
    let g = i / 16
    let raw = payload[192 + g].to_int()
    let sc = if raw > 127 { raw - 256 } else { raw }
    assert_true(sc > 0)
    let step = d * Double::from_int(sc)
    let ratio = y[i] / step
    // The reader must hand back a whole number of steps, inside 6 bits.
    let nearest = if ratio >= 0.0 { (ratio + 0.5).to_int() } else { -((-ratio + 0.5).to_int()) }
    assert_true(nearest >= -32 && nearest <= 31)
    let drift = ratio - Double::from_int(nearest)
    let off = if drift < 0.0 { -drift } else { drift }
    assert_true(off < 0.000001)
    let e = if y[i] > x[i] { y[i] - x[i] } else { x[i] - y[i] }
    if e > worst {
      worst = e
    }
  }
  // The largest weight is 0.5 and sits on code 31, so half a step is 0.5 / 62.
  assert_true(worst <= 0.5 / 62.0)
}

test "a q6k block of zeros is two hundred and ten zero bytes" {
  let zeros = Array::make(256, 0.0)
  let payload = quantize_q6_k(zeros)
  assert_eq(payload.length(), 210)
  let mut nonzero = 0
  for i = 0; i < 210; i = i + 1 {
    if payload[i].to_int() != 0 {
      nonzero = nonzero + 1
    }
  }
  assert_eq(nonzero, 0)
}

test "each q6k super-block carries its own scale" {
  // Two blocks an order of magnitude apart: a shared scale would clip one of
  // them to zero and blow the other up.
  let x = Array::make(512, 0.0)
  for i = 0; i < 256; i = i + 1 {
    x[i] = Double::from_int(i - 128) / 2560.0
    x[256 + i] = Double::from_int(i - 128) / 256.0
  }
  let payload = quantize_q6_k(x)
  assert_eq(payload.length(), 420)
  let d0 = F16::from_bits((payload[208].to_int() & 255) | ((payload[209].to_int() & 255) << 8)).to_double()
  let d1 = F16::from_bits((payload[418].to_int() & 255) | ((payload[419].to_int() & 255) << 8)).to_double()
  assert_true(d1 > d0 * 9.0)
  assert_true(d1 < d0 * 11.0)
  let outs : Array[GgufTensorOut] = [{ name: "two", dims: [512], kind: 14, payload }]
  let bytes = build_gguf(outs, 32)
  let file = parse_gguf(bytes).unwrap()
  let y = dequantize_tensor(bytes, file, file.tensors[0])
  let mut worst = 0.0
  for i = 0; i < 512; i = i + 1 {
    let e = if y[i] > x[i] { y[i] - x[i] } else { x[i] - y[i] }
    if e > worst {
      worst = e
    }
  }
  // The bound is set by the larger block.
  assert_true(worst <= 0.5 / 62.0)
}