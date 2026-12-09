/// The two unpacked tensor types. `F16` and `BF16` payloads are two bytes per
/// weight with no block structure, so the reader must return exactly the value
/// the pattern denotes — and the writer must be the only thing that rounded.

fn half_ramp() -> Array[Double] {
  let v = Array::make(256, 0.0)
  for i = 0; i < 256; i = i + 1 {
    v[i] = (Double::from_int(i - 128) / 256.0) * 1.5
  }
  v
}

test "an f16 tensor round trips bit for bit" {
  let x = half_ramp()
  let payload = payload_f16(x)
  assert_eq(payload.length(), 512)
  let outs : Array[GgufTensorOut] = [{ name: "half", dims: [256], kind: 1, payload }]
  let bytes = build_gguf(outs, 32)
  let file = parse_gguf(bytes).unwrap()
  assert_eq(file.tensors[0].kind, 1)
  assert_eq(file.tensors[0].byte_size(), 512)
  let y = dequantize_tensor(bytes, file, file.tensors[0])
  for i = 0; i < 256; i = i + 1 {
    let want = F16::from_double(x[i]).to_double()
    assert_true(y[i] == want)
  }
}

test "a bf16 tensor carries the rounded half of the binary32" {
  let x = half_ramp()
  let payload = payload_bf16(x)
  assert_eq(payload.length(), 512)
  let outs : Array[GgufTensorOut] = [{ name: "half", dims: [256], kind: 30, payload }]
  let bytes = build_gguf(outs, 32)
  let file = parse_gguf(bytes).unwrap()
  assert_eq(file.tensors[0].kind, 30)
  assert_eq(file.tensors[0].byte_size(), 512)
  let y = dequantize_tensor(bytes, file, file.tensors[0])
  for i = 0; i < 256; i = i + 1 {
    let bits = BF16::from_double(x[i]).bits()
    let stored = (payload[i * 2].to_int() & 255) | ((payload[i * 2 + 1].to_int() & 255) << 8)
    assert_eq(stored, bits)
    assert_true(y[i] == BF16::from_bits(bits).to_double())
    // bfloat16 keeps eight significand bits, so a value under 1/256 of the
    // largest weight is within one part in 512 of the input, never exact.
    let e = if y[i] > x[i] { y[i] - x[i] } else { x[i] - y[i] }
    assert_true(e <= 0.75 / 256.0)
  }
}

test "the two half types share the container with the block formats" {
  // Payload offsets are computed from byte_size, so a wrong size for types 1
  // and 30 would misplace every tensor that follows them.
  let x = half_ramp()
  let small = Array::make(32, 0.0)
  for i = 0; i < 32; i = i + 1 {
    small[i] = Double::from_int(i - 16) / 16.0
  }
  let outs : Array[GgufTensorOut] = [
    { name: "half", dims: [256], kind: 1, payload: payload_f16(x) },
    { name: "block", dims: [32], kind: 8, payload: quantize_q8_0(small) },
  ]
  let bytes = build_gguf(outs, 32)
  let file = parse_gguf(bytes).unwrap()
  let y = dequantize_tensor(bytes, file, file.tensors[1])
  for i = 0; i < 32; i = i + 1 {
    let e = if y[i] > small[i] { y[i] - small[i] } else { small[i] - y[i] }
    assert_true(e <= 0.5 / 127.0)
  }
}