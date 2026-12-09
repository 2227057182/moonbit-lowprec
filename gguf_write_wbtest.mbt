fn slice_bytes(b : Array[Byte], start : Int, len : Int) -> Array[Byte] {
  let out : Array[Byte] = Array::make(len, Int::to_byte(0))
  for i = 0; i < len; i = i + 1 {
    out[i] = b[start + i]
  }
  out
}

fn same_bytes(a : Array[Byte], b : Array[Byte]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  let mut ok = true
  for i = 0; i < a.length(); i = i + 1 {
    if a[i].to_int() != b[i].to_int() {
      ok = false
    }
  }
  ok
}

test "a container written here reads back with the same payloads" {
  // Every block of the fixture is copied out, written into a fresh container
  // with no metadata, and read back: names, kinds, sizes and payload bytes
  // must be unchanged, which is the round trip the writer is for.
  let bytes = bytes_from_hex(fixture_gguf_hex)
  let file = parse_gguf(bytes).unwrap()
  let outs : Array[GgufTensorOut] = []
  for t in file.tensors {
    outs.push({
      name: t.name,
      dims: t.dims,
      kind: t.kind,
      payload: slice_bytes(bytes, file.data_start + t.offset, t.byte_size()),
    })
  }
  let written = build_gguf(outs, 32)
  let back = parse_gguf(written).unwrap()
  assert_eq(back.version, 3)
  assert_eq(back.alignment, 32)
  assert_eq(back.tensors.length(), 9)
  for i = 0; i < 9; i = i + 1 {
    assert_eq(back.tensors[i].name, file.tensors[i].name)
    assert_eq(back.tensors[i].kind, file.tensors[i].kind)
    assert_eq(back.tensors[i].byte_size(), file.tensors[i].byte_size())
    let a = slice_bytes(
      written,
      back.data_start + back.tensors[i].offset,
      back.tensors[i].byte_size(),
    )
    let b = slice_bytes(
      bytes,
      file.data_start + file.tensors[i].offset,
      file.tensors[i].byte_size(),
    )
    assert_eq(same_bytes(a, b), true)
  }
}

test "q8_0 quantization keeps every weight within half a step" {
  let values = Array::make(32, 0.0)
  for i = 0; i < 32; i = i + 1 {
    values[i] = Double::from_int(i - 16) / 16.0
  }
  let payload = quantize_q8_0(values)
  assert_eq(payload.length(), 34)
  // amax is 1.0, so the scale is 1/127 in binary16 and the step is 0.00787..
  let one : Array[GgufTensorOut] = [{ name: "q8", dims: [32], kind: 8, payload }]
  let written = build_gguf(one, 32)
  let file = parse_gguf(written).unwrap()
  let out = dequantize_tensor(written, file, file.tensors[0])
  for i = 0; i < 32; i = i + 1 {
    let diff = out[i] - values[i]
    let a = if diff < 0.0 { -diff } else { diff }
    assert_eq(a <= 0.004, true)
  }
}

test "q4_0 quantization keeps every weight within half a step" {
  // amax is 1.0 and the scale 0.125, so codes land in -8..8 and the step is
  // 0.125; half a step is 0.0625.
  let values = Array::make(32, 0.0)
  for i = 0; i < 32; i = i + 1 {
    values[i] = Double::from_int(i - 16) / 16.0
  }
  let payload = quantize_q4_0(values)
  assert_eq(payload.length(), 18)
  assert_eq(payload[0].to_int(), 0x00)
  assert_eq(payload[1].to_int(), 0x30)
  let one : Array[GgufTensorOut] = [{ name: "q4", dims: [32], kind: 2, payload }]
  let written = build_gguf(one, 32)
  let file = parse_gguf(written).unwrap()
  let out = dequantize_tensor(written, file, file.tensors[0])
  for i = 0; i < 32; i = i + 1 {
    let diff = out[i] - values[i]
    let a = if diff < 0.0 { -diff } else { diff }
    assert_eq(a <= 0.0625, true)
  }
}

test "the metadata a model container needs survives a write and a read" {
  // llama.cpp's loader reads the architecture and the quantization version
  // before it looks at a single block, so a container without them is not
  // interchangeable no matter how correct its payload is.
  let values = Array::make(32, 0.0)
  for i = 0; i < 32; i = i + 1 {
    values[i] = Double::from_int(i - 16) / 16.0
  }
  let tensors : Array[GgufTensorOut] = [
    { name: "token_embd.weight", dims: [32], kind: 8, payload: quantize_q8_0(values) },
  ]
  let written = build_gguf_with_metadata(
    tensors,
    standard_metadata("llama", "lowprec-emit"),
    32,
  )
  let file = parse_gguf(written).unwrap()
  assert_eq(file.kvs.length(), 3)
  assert_eq(file.kvs[0].key, "general.architecture")
  assert_eq(file.kvs[2].key, "general.quantization_version")
  assert_eq(file.string("general.architecture").unwrap(), "llama")
  assert_eq(file.string("general.name").unwrap(), "lowprec-emit")
  assert_eq(file.u32("general.quantization_version").unwrap(), 2)
  assert_eq(file.tensors.length(), 1)
  assert_eq(file.tensors[0].name, "token_embd.weight")
  // The table is longer by the metadata, so the payload starts later; the
  // reader has to agree with the writer about where. Three pairs plus one
  // tensor entry take the header to 207 bytes, aligned up to 224.
  assert_eq(file.data_start, 224)
  let out = dequantize_tensor(written, file, file.tensors[0])
  for i = 0; i < 32; i = i + 1 {
    let diff = out[i] - values[i]
    let a = if diff < 0.0 { -diff } else { diff }
    assert_eq(a <= 0.004, true)
  }
}

test "an alignment written as metadata decides where the payload starts" {
  let payload = quantize_q4_0(Array::make(32, 0.5))
  let tensors : Array[GgufTensorOut] = [{ name: "q4", dims: [32], kind: 2, payload }]
  let kvs : Array[GgufKv] = [{ key: "general.alignment", value: U32(64) }]
  let written = build_gguf_with_metadata(tensors, kvs, 32)
  let file = parse_gguf(written).unwrap()
  assert_eq(file.alignment, 64)
  assert_eq(file.data_start % 64, 0)
  assert_eq(file.u32("general.alignment").unwrap(), 64)
}

test "the container the inspector prints is a complete version 3 file" {
  // Same construction as `moon run cmd/main -- emit-gguf`, pinned: three
  // metadata pairs push the table to 249 bytes, so the payload starts at
  // 256, and the two blocks end the file at 338.
  let values = Array::make(32, 0.0)
  for i = 0; i < 32; i = i + 1 {
    values[i] = Double::from_int(i - 16) / 16.0
  }
  let tensors : Array[GgufTensorOut] = [
    { name: "block_q8_0", dims: [32], kind: 8, payload: quantize_q8_0(values) },
    { name: "block_q4_0", dims: [32], kind: 2, payload: quantize_q4_0(values) },
  ]
  let bytes = build_gguf_with_metadata(
    tensors,
    standard_metadata("llama", "lowprec-emit"),
    32,
  )
  assert_eq(bytes.length(), 338)
  assert_eq(bytes[4].to_int(), 3) // version
  assert_eq(bytes[8].to_int(), 2) // tensor count
  assert_eq(bytes[16].to_int(), 3) // metadata pairs
  let file = parse_gguf(bytes).unwrap()
  assert_eq(file.data_start, 256)
  assert_eq(file.alignment, 32)
  assert_eq(file.string("general.architecture").unwrap(), "llama")
  assert_eq(file.u32("general.quantization_version").unwrap(), 2)
}

test "integer and boolean metadata round-trip through the writer" {
  let none : Array[GgufTensorOut] = []
  let kvs : Array[GgufKv] = [
    { key: "general.file_type", value: U32(2) },
    { key: "probe.i8", value: I8(-3) },
    { key: "probe.u16", value: U16(600) },
    { key: "probe.bool", value: Bool(true) },
    { key: "probe.u64", value: U64(Int64::from_int(7)) },
  ]
  let written = build_gguf_with_metadata(none, kvs, 32)
  let file = parse_gguf(written).unwrap()
  assert_eq(file.kvs.length(), 5)
  assert_eq(file.u32("general.file_type").unwrap(), 2)
  match file.kvs[1].value {
    I8(v) => assert_eq(v, -3)
    _ => assert_eq(0, 1)
  }
  match file.kvs[2].value {
    U16(v) => assert_eq(v, 600)
    _ => assert_eq(0, 1)
  }
  match file.kvs[3].value {
    Bool(v) => assert_eq(v, true)
    _ => assert_eq(0, 1)
  }
  match file.kvs[4].value {
    U64(v) => assert_eq(v.to_int(), 7)
    _ => assert_eq(0, 1)
  }
}
