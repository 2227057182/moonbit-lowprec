/// Float metadata round trips. The rejection this closes was that `put_kv`
/// refused F32/F64 values and `read_value` reported them as `Other`, so a
/// LLaMA header's normalization parameters could not survive a container.
/// The external check is `tools/check_float_meta.py` against the official
/// `gguf` package; these tests pin the byte-level round trip inside the
/// project.

test "f32 and f64 metadata scalars survive write and read bit for bit" {
  let kvs : Array[GgufKv] = [
    { key: "llama.attention.layer_norm_rms_epsilon", value: F32(0.00001) },
    { key: "llama.rope.freq_base", value: F32(10000.0) },
    { key: "demo.f64_probe", value: F64(3.141592653589793) },
    { key: "general.quantization_version", value: U32(2) },
  ]
  let tensors : Array[GgufTensorOut] = [
    { name: "w", dims: [4], kind: 0, payload: payload_f32([1.0, 2.0, 3.0, 4.0]) },
  ]
  let bytes = build_gguf_with_metadata(tensors, kvs, 32)
  let file = parse_gguf(bytes).unwrap()

  // 1e-5 is 0x3727C5AC in binary32; 10000.0 is 0x461C4000.
  let eps = file.float("llama.attention.layer_norm_rms_epsilon").unwrap()
  assert_eq(Float::from_double(eps).reinterpret_as_int(), 0x3727C5AC)
  let base = file.float("llama.rope.freq_base").unwrap()
  assert_eq(Float::from_double(base).reinterpret_as_int(), 0x461C4000)
  // The binary64 scalar is an exact double round trip.
  let probe = file.float("demo.f64_probe").unwrap()
  assert_eq(probe.reinterpret_as_int64(), 0x400921FB54442D18L)
  // The integer pair beside them is untouched.
  assert_eq(file.u32("general.quantization_version").unwrap(), 2)

  // The F32 tensor payload still parses and dequantizes exactly.
  let out = dequantize_tensor(bytes, file, file.tensors[0])
  assert_eq(out.length(), 4)
  for i = 0; i < 4; i = i + 1 {
    assert_eq(out[i], Double::from_int(i + 1))
  }
}

test "float arrays materialise with their element width" {
  let scores = [0.1, 0.2, 0.3, 0.4]
  let wide = [1.5, -2.25]
  let kvs : Array[GgufKv] = [
    { key: "tokenizer.ggml.scores", value: F32Arr(scores) },
    { key: "demo.f64_array", value: F64Arr(wide) },
  ]
  let bytes = build_gguf_with_metadata([], kvs, 32)
  let file = parse_gguf(bytes).unwrap()

  let got = file.float_array("tokenizer.ggml.scores").unwrap()
  assert_eq(got.length(), 4)
  // The four binary32 patterns of 0.1 .. 0.4.
  let want = [0x3DCCCCCD, 0x3E4CCCCD, 0x3E99999A, 0x3ECCCCCD]
  for i = 0; i < 4; i = i + 1 {
    assert_eq(Float::from_double(got[i]).reinterpret_as_int(), want[i])
  }

  let wide_back = file.float_array("demo.f64_array").unwrap()
  assert_eq(wide_back.length(), 2)
  assert_eq(wide_back[0].reinterpret_as_int64(), 0x3FF8000000000000L)
  assert_eq(wide_back[1].reinterpret_as_int64(), 0xC002000000000000L)

  // A missing key is None rather than an empty array.
  assert_eq(file.float_array("absent"), None)
  assert_eq(file.float("absent"), None)
}

test "float metadata accounts for header size and keeps payload aligned" {
  // Eight F32 scores add 12 + 32 = 44 bytes to the header; the writer's
  // size table and the reader's walk must agree, or data_start drifts.
  let scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
  let kvs : Array[GgufKv] = [
    { key: "general.architecture", value: Str("llama") },
    { key: "tokenizer.ggml.scores", value: F32Arr(scores) },
  ]
  let payload = payload_f32([1.0, 2.0, 3.0, 4.0])
  let tensors : Array[GgufTensorOut] = [
    { name: "w", dims: [4], kind: 0, payload },
  ]
  let bytes = build_gguf_with_metadata(tensors, kvs, 32)
  let file = parse_gguf(bytes).unwrap()
  assert_eq(file.data_start % 32, 0)
  // The first tensor's offset is relative to the payload section, so zero;
  // the parser's extent check already proved the 16-byte payload fits.
  assert_eq(file.tensors[0].offset, 0)
  assert_eq(file.tensors[0].byte_size(), 16)
  let out = dequantize_tensor(bytes, file, file.tensors[0])
  assert_eq(out[3], 4.0)
}

test "special float values survive as their bit patterns" {
  let inf = Float::reinterpret_from_int(0x7F800000).to_double()
  let kvs : Array[GgufKv] = [
    { key: "demo.inf", value: F32(inf) },
    { key: "demo.neg_zero", value: F64(-0.0) },
  ]
  let bytes = build_gguf_with_metadata([], kvs, 32)
  let file = parse_gguf(bytes).unwrap()
  let inf = file.float("demo.inf").unwrap()
  assert_eq(Float::from_double(inf).reinterpret_as_int(), 0x7F800000)
  let neg_zero = file.float("demo.neg_zero").unwrap()
  assert_eq(neg_zero.reinterpret_as_int64(), 0x8000000000000000L)
}