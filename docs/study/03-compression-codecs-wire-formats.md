# Meshoptimizer Compression Codecs: Wire Formats, Filters, SIMD Invariants, and Contracts

Source files studied (read-only):
- [src/vertexcodec.cpp](file:///C:/Users/ADMIN/.agent/worktrees/67b6d/meshoptimizer/src/vertexcodec.cpp)
- [src/vertexfilter.cpp](file:///C:/Users/ADMIN/.agent/worktrees/67b6d/meshoptimizer/src/vertexfilter.cpp)
- [src/indexcodec.cpp](file:///C:/Users/ADMIN/.agent/worktrees/67b6d/meshoptimizer/src/indexcodec.cpp)
- [src/meshletcodec.cpp](file:///C:/Users/ADMIN/.agent/worktrees/67b6d/meshoptimizer/src/meshletcodec.cpp)
- [src/meshoptimizer.h](file:///C:/Users/ADMIN/.agent/worktrees/67b6d/meshoptimizer/src/meshoptimizer.h)

All multi-byte integers in encoded streams and in-memory vertex/index/meshlet elements are **little-endian**.

---

## 1. API Inventory & Version Header Constants

### 1.1 Header Bytes & Version Constants

| Codec | Header Constant | Version Range | Default Encode Version | Max Decode Version | Version Query / Setter |
|---|---|---|---|---|---|
| Vertex Buffer | `kVertexHeader = 0xa0` | `0..=1` (`0xa0` / `0xa1`) | `gEncodeVertexVersion = 1` | `kDecodeVertexVersion = 1` | `meshopt_encodeVertexVersion`, `meshopt_decodeVertexVersion` |
| Index Buffer | `kIndexHeader = 0xe0` | `0..=1` (`0xe0` / `0xe1`) | `gEncodeIndexVersion = 1` | `kDecodeIndexVersion = 1` | `meshopt_encodeIndexVersion`, `meshopt_decodeIndexVersion` |
| Index Sequence | `kSequenceHeader = 0xd0` | `0..=1` (`0xd0` / `0xd1`) | `gEncodeIndexVersion = 1` | `kDecodeIndexVersion = 1` | `meshopt_encodeIndexVersion`, `meshopt_decodeIndexVersion` |
| Meshlet | *None (headerless)* | N/A | N/A | N/A | N/A |

- `meshopt_decodeVertexVersion(buffer, buffer_size)`:
  - Returns `-1` if `buffer_size < 1`, `(buffer[0] & 0xf0) != 0xa0`, or `(buffer[0] & 0x0f) > 1`.
  - Otherwise returns `buffer[0] & 0x0f` (`0` or `1`).
- `meshopt_decodeIndexVersion(buffer, buffer_size)`:
  - Returns `-1` if `buffer_size < 1`, `((buffer[0] & 0xf0) != 0xe0 && (buffer[0] & 0xf0) != 0xd0)`, or `(buffer[0] & 0x0f) > 1`.
  - Otherwise returns `buffer[0] & 0x0f` (`0` or `1`).
- `meshopt_encodeVertexVersion(version)` / `meshopt_encodeIndexVersion(version)`:
  - Asserts `unsigned(version) <= 1` and updates the non-thread-safe global `gEncodeVertexVersion` / `gEncodeIndexVersion`.

### 1.2 Public Codec & Filter APIs

- **Vertex Codec** (`src/vertexcodec.cpp`):
  - `meshopt_encodeVertexBuffer`
  - `meshopt_encodeVertexBufferLevel`
  - `meshopt_encodeVertexBufferBound`
  - `meshopt_encodeVertexVersion`
  - `meshopt_decodeVertexBuffer`
  - `meshopt_decodeVertexVersion`
- **Vertex Filters** (`src/vertexfilter.cpp`):
  - `meshopt_encodeFilterOct`, `meshopt_decodeFilterOct`
  - `meshopt_encodeFilterQuat`, `meshopt_decodeFilterQuat`
  - `meshopt_encodeFilterExp`, `meshopt_decodeFilterExp` (with `enum meshopt_EncodeExpMode`)
  - `meshopt_encodeFilterColor`, `meshopt_decodeFilterColor`
- **Index & Sequence Codecs** (`src/indexcodec.cpp`):
  - `meshopt_encodeIndexBuffer`, `meshopt_encodeIndexBufferBound`, `meshopt_decodeIndexBuffer`
  - `meshopt_encodeIndexSequence`, `meshopt_encodeIndexSequenceBound`, `meshopt_decodeIndexSequence`
  - `meshopt_encodeIndexVersion`, `meshopt_decodeIndexVersion`
- **Meshlet Codec** (`src/meshletcodec.cpp`):
  - `meshopt_encodeMeshlet`, `meshopt_encodeMeshletBound`
  - `meshopt_decodeMeshlet`, `meshopt_decodeMeshletRaw`

---

## 2. Vertex Buffer Codec (`src/vertexcodec.cpp`)

### 2.1 Constants & Block Sizing

- `kVertexBlockSizeBytes = 8192`
- `kVertexBlockMaxSize = 256`
- `kByteGroupSize = 16`
- `kByteGroupDecodeLimit = 24`
- `kTailMinSizeV0 = 32`
- `kTailMinSizeV1 = 24`
- `kBitsV0[4] = {0, 2, 4, 8}`
- `kBitsV1[5] = {0, 1, 2, 4, 8}`
- `kEncodeDefaultLevel = 2`

Constraints asserted on `vertex_size`: `0 < vertex_size <= 256` and `vertex_size % 4 == 0`.
`meshopt_encodeVertexBufferLevel` also asserts `0 <= level <= 9` and `version < 0 || unsigned(version) <= 1`.

Block vertex count:
```text
vertex_block_size = min((8192 / vertex_size) & ~15, 256)
```
For each block of `block_size = min(vertex_block_size, remaining)` vertices (`1..=256`):
```text
vertex_count_aligned = (block_size + 15) & ~15
```

### 2.2 Stream Layout

```text
+--------+----------+----------+-----+----------+--------------+--------------+------------------+
| Header | Block 0  | Block 1  | ... | Block N  | Zero Padding | first_vertex | channels (v1)    |
|  1 B   | var B    | var B    |     | var B    | 0..pad B     | vertex_size  | vertex_size / 4  |
+--------+----------+----------+-----+----------+--------------+--------------+------------------+
                                                |<--------------- tail_size_pad ----------------->|
```

1. **Header** (`1` byte): `0xa0 | version` (`0xa0` for v0, `0xa1` for v1).
2. **Blocks**: `ceil(vertex_count / vertex_block_size)` blocks (0 blocks if `vertex_count == 0`).
3. **Tail & Zero Padding**:
   - `tail_size = vertex_size + (version == 0 ? 0 : vertex_size / 4)`
   - `tail_size_min = (version == 0) ? 32 : 24`
   - `tail_size_pad = max(tail_size, tail_size_min)`
   - Encoder writes `tail_size_pad - tail_size` zero bytes before `first_vertex` so that `tail_size_pad >= 24` bytes always follow the last encoded block (ensuring SIMD `kByteGroupDecodeLimit = 24` over-reads are in-bounds).
   - `first_vertex`: `vertices[0]` (`vertex_size` bytes), or all zeros if `vertex_count == 0`.
   - `channels` (v1 only, `vertex_size / 4` bytes): one byte per 4-byte attribute channel `k / 4`.
     - `version == 0` or `level <= 1` or `vertex_count <= 1`: all `channels[k / 4] = 0`.
     - `level == 2`: evaluates channels `0` and `1` (`rot = 0`) across every 3rd block (`block_skip = 3`).
     - `level >= 3`: evaluates `rot in 0..8` via `estimateRotate` (16-vertex groups) and channels `0, 1, 2` (`max_channel = 3`).

### 2.3 Per-Block Layout

Each block encodes `block_size` vertices, starting from `last_vertex` (initialized to `first_vertex` from the tail before Block 0, and updated to the last vertex of each block afterwards):

1. **Control bytes** (v1 only; `0` bytes in v0): `vertex_size / 4` bytes.
   - For byte index `k in 0..vertex_size`, its 2-bit control code is `(control[k / 4] >> ((k % 4) * 2)) & 3`:
     - `0`: Byte-group stream using `kBitsV1[0..4] = {0, 1, 2, 4}` (`hshift = 4`).
     - `1`: Byte-group stream using `kBitsV1[1..5] = {1, 2, 4, 8}` (`hshift = 5`).
     - `2`: All-zero plane (`0` payload bytes; `block_size` zeros).
     - `3`: Literal plane (`block_size` raw bytes, **not** padded to `vertex_count_aligned`).
   - In v0, all byte planes use `ctrl = 0` with `kBitsV0 = {0, 2, 4, 8}` (`hshift = 0`).

2. **Byte-group stream** (when `ctrl` is `0` or `1`):
   - Encodes `vertex_count_aligned` bytes (trailing `vertex_count_aligned - block_size` bytes are 0 in encoder, ignored by delta decoder).
   - `group_count = vertex_count_aligned / 16`.
   - **Group header**: `header_size = (group_count + 3) / 4` bytes. Group `g` uses 2-bit selector `(header[g / 4] >> ((g % 4) * 2)) & 3` indexing into the active `bits[4]` table.
   - **Group payloads** (16 bytes per group):
     - `bits == 0`: `0` bytes; decodes to 16 zero bytes.
     - `bits == 1`: `2` fixed bytes + `rest` (`0..=16`) escape bytes.
       - Each fixed byte holds 8 × 1-bit values in **reverse bit order** (LSB = first byte in group, MSB = 8th byte), computed via `((byte * 0x80200802ull) & 0x0884422110ull) * 0x0101010101ull >> 32`.
       - Value `0` -> `0x00`; sentinel `1` -> next byte from `data_var` (after the 2 fixed bytes).
     - `bits == 2`: `4` fixed bytes + `rest` (`0..=16`) escape bytes.
       - Each fixed byte holds 4 × 2-bit values in **MSB-first** order (bits `7..6`, `5..4`, `3..2`, `1..0`).
       - Values `0..=2` -> literal; sentinel `3` -> next byte from `data_var` (after the 4 fixed bytes).
     - `bits == 4`: `8` fixed bytes + `rest` (`0..=16`) escape bytes.
       - Each fixed byte holds 2 × 4-bit values in **MSB-first** order (bits `7..4`, `3..0`).
       - Values `0..=14` -> literal; sentinel `15` -> next byte from `data_var` (after the 8 fixed bytes).
     - `bits == 8`: `16` raw bytes.

3. **Channel Delta / XOR-Rotate Coding** (per 4-byte chunk `k = 0, 4, 8, ...`):
   - Byte planes `j = 0..4` store the transposed bytes of each vertex in the block. For multi-byte lanes (`sizeof(T) > 1`), byte `b` of lane `l` is stored in plane `l * sizeof(T) + b`.
   - `channel = (version == 0) ? 0 : channels[k / 4]`.
   - `channel & 3 == 0` (4 × `u8` arithmetic delta + ZigZag):
     - Encode: `d = zigzag8(u8(v - p))` where `zigzag8(x) = (0 - (x >> 7)) ^ (x << 1)`.
     - Decode: `v = unzigzag8(d) + p` (mod 256) where `unzigzag8(x) = (0 - (x & 1)) ^ (x >> 1)`.
   - `channel & 3 == 1` (2 × `u16` LE arithmetic delta + ZigZag):
     - Encode: `d = zigzag16(u16(v - p))`.
     - Decode: `v = unzigzag16(d) + p` (mod 65536).
   - `channel & 3 == 2` (1 × `u32` LE XOR + rotate):
     - `rot = (channel >> 4) & 0xf` (`0..=7` produced by encoder; `0..=15` accepted by decoder).
     - Encode: `d = rotl32(v ^ p, rot)`.
     - Decode: `v = rotl32(d, (32 - rot) & 31) ^ p` (i.e., `rotr32(d, rot) ^ p`).
   - `channel & 3 == 3`: **Invalid** — decoder returns `-2`.

### 2.4 Bounds, Error Codes, and SIMD/Scalar Equivalence

- `meshopt_encodeVertexBufferBound(vertex_count, vertex_size)`:
  ```text
  block_size = getVertexBlockSize(vertex_size)
  block_count = (vertex_count + block_size - 1) / block_size
  byte_header_size = (block_size / 16 + 3) / 4
  tail_size_pad = max(vertex_size + vertex_size / 4, 32)
  bound = 1 + block_count * (vertex_size / 4 + vertex_size * (byte_header_size + block_size)) + tail_size_pad
  ```
- `meshopt_decodeVertexBuffer` error codes:
  - `-1`: `(header & 0xf0) != 0xa0` or `(header & 0x0f) > 1`.
  - `-2`: `buffer_size < 1`, `(buffer_size - 1) < tail_size_pad`, `data_end - data < control_size`, `data_end - data < header_size`, `data_end - data < 24` before any byte group, `data_end - data < block_size` (scalar) or `< vertex_count_aligned` (SIMD) for literal `ctrl == 3`, or `channel & 3 == 3`.
  - `-3`: After decoding all blocks, `size_t(data_end - data) != tail_size_pad`.
  - `0`: Success.
- **SIMD vs Scalar Equivalence**:
  - `decodeVertexBlockSimd` (SSE/SSSE3+POPCNT, AVX-512 VBMI2/VBMI/VL, NEON, WASM SIMD128) is **bit-exact** with scalar `decodeVertexBlock`.
  - Note: For `ctrl == 3` (literal), SIMD checks `data_end - data >= vertex_count_aligned` (safe because `tail_size_pad >= 24 >= 16`), whereas scalar checks `>= vertex_count`. Both advance `data` by `vertex_count`.

---

## 3. Vertex Buffer Filters (`src/vertexfilter.cpp`)

All filters operate in-place on `decodeVertexBuffer` output (`decodeFilter*`) or from `float* data` to `destination` (`encodeFilter*`).
Shared quantization helpers in `src/meshoptimizer.h`:
- `meshopt_quantizeUnorm(v, N)`: clamps `v` to `[0, 1]`, returns `int(v * ((1 << N) - 1) + 0.5f)`.
- `meshopt_quantizeSnorm(v, N)`: clamps `v` to `[-1, 1]`, returns `int(v * ((1 << (N - 1)) - 1) + (v >= 0 ? 0.5f : -0.5f))`.

### 3.1 Octahedral Normal Filter (`Oct`)

- **Constraints**: `stride == 4 || stride == 8`; encode `2 <= bits <= 16` and `stride == 8 || bits <= 8`.
- **Wire / In-Memory Layout** per element (4 components of `i8` for `stride == 4`, or `i16` for `stride == 8`):
  - `[0]` = `fu` (`K`-bit snorm octahedral `u`), `[1]` = `fv` (`K`-bit snorm octahedral `v`), `[2]` = `fo` (`meshopt_quantizeSnorm(1.f, K)` = `(1 << (K - 1)) - 1`, encoding `1.0f`), `[3]` = `fw` (`stride * 2`-bit snorm of `n[3]`, preserved verbatim by decode).
- **Encode**: `nl = |nx| + |ny| + |nz|`; `nx /= nl, ny /= nl` (or `0` if `nl == 0`); if `nz < 0`, `u = (1 - |ny|) * sign(nx)`, `v = (1 - |nx|) * sign(ny)`; quantize `u, v, 1.0f` with `K` bits and `nw` with `stride * 2` bits.
- **Decode**:
  - `z = float(data[2]) - |x| - |y|`; if `z < 0`, `x += (x >= 0 ? z : -z)`, `y += (y >= 0 ? z : -z)`.
  - Normalize `(x, y, z)` to `max = (1 << (sizeof(T)*8 - 1)) - 1` (`127.0f` or `32767.0f`) and round to `T`.

### 3.2 Quaternion Filter (`Quat`)

- **Constraints**: `stride == 8` (4 × `i16`); encode `4 <= bits <= 16`.
- **Layout**:
  - Encoder finds `qc = argmax_i |q[i]|` (`0..=3`), `sign = q[qc] < 0 ? -1.0f : 1.0f`.
  - `d[0..2]` = `quantizeSnorm(q[(qc + 1..3) & 3] * sqrt(2) * sign, bits)`.
  - `d[3]` = `(quantizeSnorm(1.0f, bits) & ~3) | qc`.
- **Decode**:
  - `sf = data[3] | 3` (recovers `1.0f` scale in fixed point).
  - `ww = 2 * sf^2 - x^2 - y^2 - z^2`; `w = sqrt(max(ww, 0.0f))`.
  - Scale `(x, y, z, w)` by `(32767.0f / sqrt(2.0f)) / float(sf)`, round to `i16`, and cyclically rotate into `data[(qc + 1..3, 0) & 3]`.

### 3.3 Exponential Float Filter (`Exp`)

- **Constraints**: `stride > 0 && stride % 4 == 0`; encode also asserts `stride <= 256` and `1 <= bits <= 24`.
- **Layout** per 32-bit element (`u32`):
  - Bits `[23:0]` = 24-bit signed two's-complement mantissa `m` (`int(v << 8) >> 8`).
  - Bits `[31:24]` = 8-bit signed two's-complement exponent `e` (`int(v) >> 24`), shifted by `-(bits - 1)` during encode.
- **Encode Modes** (`enum meshopt_EncodeExpMode`, `min_exp = -100`):
  - `meshopt_EncodeExpSeparate`: per-component exponent; `v[j] == 0` reuses previous `component_exp[j]` (initially `0`).
  - `meshopt_EncodeExpSharedVector`: max `optlog2(v[j])` across all components of each vector (clamped to `>= -100`).
  - `meshopt_EncodeExpSharedComponent`: max `optlog2(v[j])` across all vectors for each component `j` (clamped to `>= -100`).
  - `meshopt_EncodeExpClamped`: per-component `max(0, optlog2(v[j]))`.
- **Decode**: `2^e * float(m)` via IEEE-754 bit assembly `u.ui = unsigned(e + 127) << 23; u.f *= float(m)`.
  - **Bit-exact** between scalar and all SIMD paths (SSE/NEON/WASM), assuming normal exponent range (`e + 127 in 1..254`).

### 3.4 Color Filter (`Color`, YCoCg-R + Alpha)

- **Constraints**: `stride == 4 || stride == 8`; encode `2 <= bits <= 16` and `stride == 8 || bits <= 8`.
- **Layout** per element (`u8` × 4 or `u16` × 4):
  - `fr, fg, fb = quantizeUnorm(c[0..2], bits)`.
  - `fco = (fr - fb) / 2`, `tmp = fb + fco`, `fcg = (fg - tmp) / 2`, `fy = tmp + fcg` (integer truncation).
  - `fa = (quantizeUnorm(c[3], bits) >> 1) | (1 << (bits - 1))` (`K-1` bits for alpha, MSB set to `1` to encode `K`).
- **Decode**:
  - `as` = bit-smear of `a` (`as |= as >> 1; >> 2; >> 4; >> 8`), recovering `(1 << K) - 1`.
  - `r = y + co - cg`, `g = y + cg`, `b = y - co - cg` (with `co, cg` sign-extended from `i8`/`i16`).
  - `a = ((a << 1) & as) | (a & 1)`.
  - Scale `r, g, b, a` by `max / float(as)` (`255.0f` or `65535.0f`) and round to `u8`/`u16`.

### 3.5 SIMD vs Scalar Precision & Tail Handling (`vertexfilter.cpp`)

- **Tail handling (`dispatchSimd`)**: processes `count & ~3` elements in 4-element SIMD batches; if `count % 4 != 0` (and `MESHOPTIMIZER_VERTEXFILTER_SIMDNOTAIL` is not defined), copies the 1–3 remaining elements into a zero-initialized `T tail[16]` stack buffer, runs the SIMD kernel on it, and copies `tail_size` bytes back.
- **Approximation & Rounding Differences (NOT bit-exact with scalar)**:
  - **SSE2**: `decodeFilterOctSimd8` uses `_mm_rsqrt_ps` (12-bit reciprocal sqrt approximation); `decodeFilterColorSimd8` uses `_mm_rcp_ps` (12-bit reciprocal approximation); float-to-int uses `_mm_cvtps_epi32` (round-to-nearest-even) vs scalar `int(x + +/-0.5f)` (round-half-away-from-zero).
  - **NEON**: `decodeFilterOctSimd8` uses `vrsqrteq_f32` (~8-bit estimate, no Newton-Raphson step); 32-bit ARM `decodeFilterOctSimd16` uses 1-step refined `vrsqrteq_f32`; `decodeFilterColorSimd8` uses `vrecpeq_f32` (~8-bit estimate); float-to-int uses `vfmaq_f32(3 << 22, ...)` (`fsnap` magic-number round-to-nearest-even).
  - **WASM SIMD128**: uses exact `wasm_f32x4_sqrt` / `wasm_f32x4_div` and `fsnap` (`3 << 22`, round-to-nearest-even).
  - **`decodeFilterExp`**: **bit-exact** across scalar, SSE2, NEON, and WASM SIMD128.

---

## 4. Index Buffer & Index Sequence Codecs (`src/indexcodec.cpp`)

### 4.1 Triangle Index Buffer (`encodeIndexBuffer` / `decodeIndexBuffer`)

- **Stream Layout**:
  ```text
  +--------+------------------+------------------+-------------------+
  | Header | Triangle Codes   | Variable Data    | codeaux_table     |
  |  1 B   | index_count / 3  | var B            | 16 B              |
  +--------+------------------+------------------+-------------------+
  ```
  - `Header`: `0xe0 | version` (`0xe0` for v0, `0xe1` for v1).
  - `codeaux_table` (last 16 bytes): static frequency table in encoder:
    ```text
    { 0x00, 0x76, 0x87, 0x56, 0x67, 0x78, 0xa9, 0x86,
      0x65, 0x89, 0x68, 0x98, 0x01, 0x69, 0x00, 0x00 }
    ```
    (Decoder reads `codeaux_table` from `buffer + buffer_size - 16`; it also serves as 16-byte padding so worst-case 16 bytes per triangle can be read without per-varint bounds checks.)

- **State**:
  - `EdgeFifo` (`16 × [2]` `u32`, initialized to `0xffffffff`), `edgefifooffset = 0`.
  - `VertexFifo` (`16 × u32`, initialized to `0xffffffff`), `vertexfifooffset = 0`.
  - `next = 0`, `last = 0`.
  - `fecmax = (version >= 1) ? 13 : 15`.

- **Per-Triangle Code Byte (`codetri`)**:
  - **`codetri < 0xf0` (Edge FIFO hit)**:
    - `fe = codetri >> 4` (`0..=14`): edge `(a, b) = edgefifo[(edgefifooffset - 1 - fe) & 15]`.
    - `fec = codetri & 15`:
      - `fec == 0`: `c = next++`; push `c` to `vertexfifo`.
      - `1 <= fec < fecmax`: `c = vertexfifo[(vertexfifooffset - 1 - fec) & 15]` (no vertex FIFO push).
      - `fec == 13` (v1 only): `c = last - 1`; `last = c`; push `c` to `vertexfifo`.
      - `fec == 14` (v1 only): `c = last + 1`; `last = c`; push `c` to `vertexfifo`.
      - `fec == 15`: `c = decodeIndex(data, last)`; `last = c`; push `c` to `vertexfifo`.
    - Push edges `(c, b)` and `(a, c)` to `edgefifo`.
  - **`0xf0 <= codetri < 0xfe` (Restart via `codeaux_table`)**:
    - `codeaux = codeaux_table[codetri & 15]`; `feb = codeaux >> 4`, `fec = codeaux & 15` (neither may be `15`).
    - `a = next++`.
    - `b = (feb == 0) ? next++ : vertexfifo[(vertexfifooffset - feb) & 15]`.
    - `c = (fec == 0) ? next++ : vertexfifo[(vertexfifooffset - fec) & 15]`.
    - Push `a` (always), `b` (if `feb == 0`), `c` (if `fec == 0`) to `vertexfifo`.
    - Push edges `(b, a)`, `(c, b)`, `(a, c)` to `edgefifo`.
  - **`codetri >= 0xfe` (Explicit `codeaux` byte)**:
    - Read `codeaux = *data++`. `fea = (codetri == 0xfe) ? 0 : 15`, `feb = codeaux >> 4`, `fec = codeaux & 15`.
    - **Reset**: if `codeaux == 0`, set `next = 0` (encoder emits this when rotated `(a, b, c) == (0, 1, 2)` and `next > 0` in v1, and also clears `vertexfifo` to `-1`).
    - Decode `a, b, c` in order (`0` -> `next++`, `1..=14` -> `vertexfifo[(vertexfifooffset - f) & 15]`, `15` -> `last = decodeIndex(data, last)`).
    - Push `a` (always), `b` (if `feb == 0 || feb == 15`), `c` (if `fec == 0 || fec == 15`) to `vertexfifo`.
    - Push edges `(b, a)`, `(c, b)`, `(a, c)` to `edgefifo`.

- **VByte & ZigZag Delta (`encodeIndex` / `decodeIndex`)**:
  - `d = index - last` (mod `2^32`); `v = (d << 1) ^ (int(d) >> 31)` (ZigZag).
  - VByte: 7 bits per byte, LSB-first, bit 7 (`0x80`) continuation flag, **max 5 bytes** (`decodeVByte` reads 1 lead byte + at most 4 extra bytes even on malformed input).
  - Unzigzag: `d = (v >> 1) ^ -int(v & 1)`; `index = last + d`.

- **Bounds & Errors**:
  - `meshopt_encodeIndexBufferBound(index_count, vertex_count)`: `1 + (index_count / 3) * (2 + 3 * ceil((vertex_bits + 1) / 7)) + 16` where `vertex_bits = max(1, ceil_log2(vertex_count))`.
  - `meshopt_decodeIndexBuffer` errors: `-2` if `buffer_size < 1 + index_count / 3 + 16` or `data > data_safe_end` before reading variable data; `-1` if `(buffer[0] & 0xf0) != 0xe0` or `(buffer[0] & 0x0f) > 1`; `-3` if `data != data_safe_end` at end; `0` on success.

### 4.2 Index Sequence (`encodeIndexSequence` / `decodeIndexSequence`)

- **Stream Layout**:
  ```text
  +--------+--------------------+------------+
  | Header | VByte Stream       | Zero Tail  |
  |  1 B   | var B (>= 1/index) | 4 B (0x00) |
  +--------+--------------------+------------+
  ```
  - `Header`: `0xd0 | version` (`0xd0` for v0, `0xd1` for v1).
  - Maintains 2 baselines `last[2] = {0, 0}`.
  - Encoder switches baseline `current ^= (|int(index - last[current])| >= 30)`, computes ZigZag delta `v = zigzag32(index - last[current])`, and encodes `(v << 1) | current` as VByte.
  - Decoder reads `v = decodeVByte(data)`, extracts `current = v & 1`, `v >>= 1`, `index = last[current] + unzigzag32(v)`, updates `last[current] = index`.
- **Bounds & Errors**:
  - `meshopt_encodeIndexSequenceBound(index_count, vertex_count)`: `1 + index_count * ceil((vertex_bits + 2) / 7) + 4`.
  - `meshopt_decodeIndexSequence` errors: `-2` if `buffer_size < 1 + index_count + 4` or `data >= data_safe_end` (`buffer + buffer_size - 4`) during loop; `-1` if `(buffer[0] & 0xf0) != 0xd0` or `version > 1`; `-3` if `data != data_safe_end` at end; `0` on success.

---

## 5. Meshlet Codec (`src/meshletcodec.cpp`)

### 5.1 Stream Layout (Headerless)

Asserts `vertex_count <= 256` and `triangle_count <= 256`.

```text
+---------------+----------------+-------------+--------------+---------------+
| data          | extra          | gap         | ctrl         | codes         |
| var B         | var B          | gap_size B  | ctrl_size B  | codes_size B  |
+---------------+----------------+-------------+--------------+---------------+
                                 ^ bound
```
- `codes_size = (triangle_count + 1) / 2`
- `ctrl_size = (vertex_count + 3) / 4`
- `gap_size = (codes_size + ctrl_size < 16) ? 16 - (codes_size + ctrl_size) : 0`
- `bound = buffer + buffer_size - codes_size - ctrl_size - gap_size` (guaranteed `bound + 16 <= buffer + buffer_size` so SIMD decoders can safely over-read 16 bytes).

### 5.2 Vertex Reference Encoding (`ctrl` + `data`)

- Grouped varint in groups of 4 vertices (`last` initialized to `~0u = 0xffffffff`).
- For each vertex `k in 0..4`: `d = vertices[i + k] - last - 1` (mod `2^32`), `v = (d << 1) ^ (int(d) >> 31)` (ZigZag).
- `use4 = (gv[0] | gv[1] | gv[2] | gv[3]) > 0xffffff || (all gv[k] > 0xffff)`:
  - If `use4`: all 4 values encode as **4 bytes** each, and `ctrl[i / 4] = 0xff`.
  - Otherwise: each value uses `0` (`v == 0`), `1` (`v < 256`), `2` (`v < 65536`), or `3` (`v < 16777216`) bytes (little-endian).
- **Split-nibble `ctrl` byte**: `ctrl[i / 4] |= ((code & 1) << k) | ((code >> 1) << (k + 4))`.
  - Decoding `code` for lane `k`: `((code4 >> k) & 1) | ((code4 >> (k + 3)) & 2)`; `length = (code4 == 0xff) ? 4 : code`.

### 5.3 Triangle Encoding (`codes` + `extra`)

- 8-entry `EdgeFifo8` (initialized to `-1`), `next = 0`.
- 4-bit code per triangle packed 2 per byte: `codes[i / 2] |= code << ((i & 1) * 4)` (even triangle in low nibble, odd in high nibble).
- **`code < 12` (Edge reuse from last 3 triangles = 6 edges)**:
  - `edge_idx = code >> 1` (`0..=5`, where `code / 4` selects triangle `0..=2` in history and `(code >> 1) & 1` selects edge `0` or `1`).
  - `fec = code & 1`: `0` -> `c = next++`; `1` -> `c = *extra++` (1 byte).
  - Pushes edges `(c, b)` and `(a, c)` to `EdgeFifo8`.
- **`code >= 12` (Restart)**:
  - Rotates triangle so largest vertex is first (`rotateTriangle`), then `fea, feb, fec` are contiguous (`1` before `0`): `code = 12 + (fea + feb + fec)`.
  - `fea = code > 12`, `feb = code > 13`, `fec = code > 14`; each `1` reads 1 byte from `extra`, each `0` uses `next++`.
  - Pushes edges `(c, b)` and `(a, c)` to `EdgeFifo8` (note: unlike `indexcodec.cpp`, `(b, a)` is NOT pushed).

### 5.4 `decodeMeshlet` vs `decodeMeshletRaw`, Bounds, and SIMD Equivalence

- `meshopt_encodeMeshletBound(max_vertices, max_triangles)`:
  `codes_size + max_triangles * 3 + ctrl_size + ctrl_size * 16 + gap_size`.
- Output contracts:
  - `meshopt_decodeMeshlet`: `vertex_size` must be `2` or `4`; `triangle_size` must be `3` or `4`. Output buffers must be aligned to 4 bytes (`align(count * elem_size, 4)`), as SIMD tail writes up to 4 bytes.
  - `meshopt_decodeMeshletRaw`: `vertices` and `triangles` are `unsigned int*` with space aligned to **16 bytes** (rounds `vertex_count` up to multiple of 4 and `triangle_count` up to multiple of 2, reading trailing 0 `ctrl`/`codes`).
- Error codes: `-2` if `buffer_size < codes_size + ctrl_size + gap_size` or `data > bound` during vertex/triangle loops; `-3` if `data != bound` at end; `0` on success.
- **SIMD vs Scalar Equivalence**: `decodeMeshletSimd` (SSE4.1 via runtime CPUID or AArch64 NEON) uses precomputed `kDecodeTableMasks[256][16]`, `kDecodeTableExtra[256]`, `kDecodeTableVerts[256][16]`, and `kDecodeTableLength[256]`. It is **bit-exact** with scalar `decodeMeshlet`.
