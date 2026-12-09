/// The `Q2_K` and `Q3_K` writers. Same method as the other block tests: the
/// payload goes into a container, comes back through `dequantize_tensor`, and
/// every value has to be the one the block's own scales predict — which is what
/// catches a scale byte packed into the wrong nibble, since the arithmetic would
/// still look plausible.

fn q23_ramp(blocks : Int) -> Array[Double] {
  let v = Array::make(blocks * 256, 0.0)
  for i = 0; i < blocks * 256; i = i + 1 {
    v[i] = Double::from_int(i % 256 - 128) / 256.0
  }
  v
}

fn q23_abs(x : Double) -> Double {
  if x < 0.0 {
    -x
  } else {
    x
  }
}

fn q23_worst(x : Array[Double], y : Array[Double]) -> Double {
  let mut worst = 0.0
  for i = 0; i < x.length(); i = i + 1 {
    let e = q23_abs(y[i] - x[i])
    if e > worst {
      worst = e
    }
  }
  worst
}

fn q23_code_of(w : Double, step : Double, offset : Double, lo : Int, hi : Int) -> Int {
  if step == 0.0 {
    0
  } else {
    let ratio = (w + offset) / step
    let want = if ratio >= 0.0 { (ratio + 0.5).to_int() } else { -((-ratio + 0.5).to_int()) }
    if want < lo {
      lo
    } else if want > hi {
      hi
    } else {
      want
    }
  }
}

test "a written q2k block puts each group's floor on its minimum" {
  let x = q23_ramp(1)
  let payload = quantize_q2_k(x)
  assert_eq(payload.length(), 84)
  let outs : Array[GgufTensorOut] = [{ name: "block_q2_k", dims: [256], kind: 10, payload }]
  let bytes = build_gguf(outs, 32)
  let file = parse_gguf(bytes).unwrap()
  assert_eq(file.tensors[0].kind, 10)
  let y = dequantize_tensor(bytes, file, file.tensors[0])
  assert_eq(y.length(), 256)
  let d = F16::from_bits((payload[80].to_int() & 255) | ((payload[81].to_int() & 255) << 8)).to_double()
  let dmin = F16::from_bits((payload[82].to_int() & 255) | ((payload[83].to_int() & 255) << 8)).to_double()
  assert_true(d > 0.0 && dmin > 0.0)
  for s = 0; s < 16; s = s + 1 {
    let sc = payload[s].to_int() & 15
    let mn = payload[s].to_int() >> 4
    assert_true(sc >= 1 && sc <= 15)
    assert_true(mn >= 0 && mn <= 15)
    let step = d * Double::from_int(sc)
    let offset = dmin * Double::from_int(mn)
    for i = 0; i < 16; i = i + 1 {
      let q = q23_code_of(x[s * 16 + i], step, offset, 0, 3)
      let expect = step * Double::from_int(q) - offset
      assert_true(q23_abs(y[s * 16 + i] - expect) < 0.000001)
    }
    // The group whose minimum is the block's minimum has to sit on code zero,
    // and the deepest one is the first group of this ramp.
    if s == 0 {
      assert_true(q23_abs(y[0] - (-offset)) < 0.000001)
      assert_eq(mn, 15)
    }
  }
  // The top group of this ramp never goes negative, so its floor stays at zero
  // and the block has to climb 0.5 in three steps. Half a step is 0.5 / 6.
  assert_true(q23_worst(x, y) <= 0.5 / 6.0)
}

test "a written q3k block reaches both ends of its three-bit range" {
  let x = q23_ramp(1)
  let payload = quantize_q3_k(x)
  assert_eq(payload.length(), 110)
  let outs : Array[GgufTensorOut] = [{ name: "block_q3_k", dims: [256], kind: 11, payload }]
  let bytes = build_gguf(outs, 32)
  let file = parse_gguf(bytes).unwrap()
  assert_eq(file.tensors[0].kind, 11)
  let y = dequantize_tensor(bytes, file, file.tensors[0])
  assert_eq(y.length(), 256)
  let d = F16::from_bits((payload[108].to_int() & 255) | ((payload[109].to_int() & 255) << 8)).to_double()
  assert_true(d > 0.0)
  let mut saw_negative_code = false
  let mut saw_positive_code = false
  for s = 0; s < 16; s = s + 1 {
    let sc = k3_scale(payload, 96, s)
    assert_true(sc >= 1 && sc <= 31)
    let step = d * Double::from_int(sc)
    for i = 0; i < 16; i = i + 1 {
      let q = q23_code_of(x[s * 16 + i], step, 0.0, -4, 3)
      let expect = step * Double::from_int(q)
      assert_true(q23_abs(y[s * 16 + i] - expect) < 0.000001)
      if q < 0 {
        saw_negative_code = true
      }
      if q > 0 {
        saw_positive_code = true
      }
    }
  }
  // Both halves of the range have to be exercised, or the high bits would pass
  // while never being set.
  assert_true(saw_negative_code && saw_positive_code)
  // Eight codes span the 0.99 range, so a step is about 0.5 / 3 and half of it
  // is what a group of this ramp can lose.
  assert_true(q23_worst(x, y) <= 0.5 / 6.0)
}

test "a q2_k and a q3_k block of zeros is all zero bytes" {
  let zeros = Array::make(256, 0.0)
  for payload in [quantize_q2_k(zeros), quantize_q3_k(zeros)] {
    let mut nonzero = 0
    for i = 0; i < payload.length(); i = i + 1 {
      if payload[i].to_int() != 0 {
        nonzero = nonzero + 1
      }
    }
    assert_eq(nonzero, 0)
  }
}

test "a constant block keeps its value in five or eight codes" {
  // No range at all. `Q2_K` has to put its floor on zero and climb with three
  // codes, `Q3_K` has to reach with 3 or fall with -4; both must return the
  // value rather than a zero block.
  let up = Array::make(256, 0.75)
  let down = Array::make(256, -0.75)
  let outs : Array[GgufTensorOut] = [
    { name: "q2_up", dims: [256], kind: 10, payload: quantize_q2_k(up) },
    { name: "q2_down", dims: [256], kind: 10, payload: quantize_q2_k(down) },
    { name: "q3_up", dims: [256], kind: 11, payload: quantize_q3_k(up) },
    { name: "q3_down", dims: [256], kind: 11, payload: quantize_q3_k(down) },
  ]
  let bytes = build_gguf(outs, 32)
  let file = parse_gguf(bytes).unwrap()
  assert_true(q23_worst(up, dequantize_tensor(bytes, file, file.tensors[0])) <= 0.75 / 6.0)
  assert_true(q23_worst(down, dequantize_tensor(bytes, file, file.tensors[1])) <= 0.75 / 6.0)
  assert_true(q23_worst(up, dequantize_tensor(bytes, file, file.tensors[2])) <= 0.75 / 6.0)
  assert_true(q23_worst(down, dequantize_tensor(bytes, file, file.tensors[3])) <= 0.75 / 6.0)
}

test "the two smallest k-quants sit next to the old blocks in one container" {
  let x = q23_ramp(1)
  let outs : Array[GgufTensorOut] = [
    { name: "small_q2_k", dims: [256], kind: 10, payload: quantize_q2_k(x) },
    { name: "small_q3_k", dims: [256], kind: 11, payload: quantize_q3_k(x) },
    { name: "small_q4_0", dims: [256], kind: 2, payload: quantize_q4_0(x) },
  ]
  let bytes = build_gguf(outs, 32)
  let file = parse_gguf(bytes).unwrap()
  assert_eq(file.tensors.length(), 3)
  let a = dequantize_tensor(bytes, file, file.tensors[0])
  let b = dequantize_tensor(bytes, file, file.tensors[1])
  let c = dequantize_tensor(bytes, file, file.tensors[2])
  assert_true(q23_worst(x, a) <= 0.5 / 6.0)
  assert_true(q23_worst(x, b) <= 0.5 / 6.0)
  assert_true(q23_worst(x, c) <= 0.5 / 8.0)
}