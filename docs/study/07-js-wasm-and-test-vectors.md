# Study 07: JS/WASM Bindings, Reference Decoder, and Test/Fuzzing Verification Oracle

This document catalogs the JavaScript/WebAssembly API surface (`js/`), compares the pure-JS reference decoder (`js/meshopt_decoder_reference.js`) against the C++ decoder (`src/vertexcodec.cpp`, `src/indexcodec.cpp`, `src/vertexfilter.cpp`), and inventories every unit test, edge-case assertion, and fuzzing invariant in `demo/tests.cpp`, `js/*.test.js`, and `tools/*fuzz.cpp` so the Rust port has a complete verification oracle.

---

## 1. JS/WASM Package Architecture & Build Tooling

### 1.1 Package Layout (`js/package.json`, `js/index.js`, `js/index.d.ts`)

- Package: `meshoptimizer` v`1.3.0` (`"type": "module"`, MIT license).
- Entrypoints in `exports`:
  - `.` -> `index.js` / `index.d.ts` (re-exports all 5 modules: `meshopt_encoder.js`, `meshopt_decoder.mjs`, `meshopt_simplifier.js`, `meshopt_clusterizer.js`, `meshopt_tangents.js`)
  - `./encoder` -> `meshopt_encoder.js` / `meshopt_encoder.d.ts`
  - `./decoder` -> `meshopt_decoder.mjs` / `meshopt_decoder.d.ts`
  - `./decoder.cjs` -> `meshopt_decoder.cjs` (CommonJS / AMD / global `MeshoptDecoder` UMD-style wrapper)
  - `./simplifier` -> `meshopt_simplifier.js` / `meshopt_simplifier.d.ts`
  - `./clusterizer` -> `meshopt_clusterizer.js` / `meshopt_clusterizer.d.ts`
  - `./tangents` -> `meshopt_tangents.js` / `meshopt_tangents.d.ts`
- `npm test` runs all 5 Node test files sequentially:
  `node meshopt_encoder.test.js && node meshopt_decoder.test.js && node meshopt_simplifier.test.js && node meshopt_clusterizer.test.js && node meshopt_tangents.test.js`

### 1.2 WASM Packing & WASI Stubs (`tools/wasmpack.py`, `tools/wasmstubs.cpp`, `js/wasi_trace.js`)

1. **`tools/wasmpack.py`**:
   - Compresses compiled `.wasm` binaries into ASCII strings embedded in `js/meshopt_*.js` (`// embed! wasm`, `// embed! wasm_base`, `// embed! wasm_simd`).
   - Uses a 60-byte frequency table (`table`) mapped to the first 60 characters of a 64-character `palette` (`a-zA-Z0-9:;`). Any byte not in `table` is encoded as two characters: `palette[60 + ch // 64]` followed by `palette[ch % 64]`.
   - Every JS module's `unpack(data)` reverses this encoding into an `ArrayBuffer`.
2. **`tools/wasmstubs.cpp`**:
   - Minimal libc/C++ runtime for WASI SDK (`#ifndef __wasi__` error guard):
     - `sbrk(intptr_t increment)`: 4-byte aligned bump allocator starting at `&__heap_base`, growing WASM linear memory in 64 KiB (`64 * 1024`) pages via `__builtin_wasm_memory_grow(0, diff)`. Negative increments rewind `sbrkp` to free temporary allocations.
     - `memcpy` / `memset`: 16-byte / 4-byte aligned fast paths with byte tail loops.
     - `operator new(size_t)` (8-byte aligned `sbrk`) and `operator delete(void*)` (asserts `ptr <= brk`, rewinds `sbrk`).
3. **`js/wasi_trace.js`**:
   - Minimal `wasi_snapshot_preview1` import object for debugging WASM builds with `printf`/`stdout`:
     - `fd_close()` -> `8` (`EBADF`), `fd_seek()` -> `8` (`EBADF`).
     - `fd_fdstat_get(fd, stat)` -> writes `2` (`FILETYPE_CHARACTER_DEVICE`) at `stat` and zeroes bytes `1..23` so `isatty()` enables line buffering, returns `0`.
     - `fd_write(fd, iovs, iovs_len, nwritten)` -> reads `(buf, buf_len)` pairs from `instance.exports.memory.buffer`, decodes ASCII via `String.fromCharCode`, logs via `console.log(str)`, writes `written` to `nwritten`, returns `0`.
     - `wasi_trace.init(instance)` binds the instantiated `WebAssembly.Instance`.

### 1.3 CommonJS / ESM Wrapper Mechanics

All 5 WASM-backed modules share the same lifecycle and memory-management pattern:
- If `typeof WebAssembly !== 'object'`, return `{ supported: false }`.
- Otherwise, `WebAssembly.instantiate(wasm, {}).then(...)` sets `instance = result.instance`, calls `instance.exports.__wasm_call_ctors()`, and resolves `ready`.
- `supported: true`, `ready: Promise<void>`.
- **Memory convention**: Every call bump-allocates inputs and outputs via `sbrk`, copies typed array bytes into `memory.buffer`, invokes the C export, **re-acquires `heap = new Uint8Array(instance.exports.memory.buffer)`** (because `sbrk` inside C++ allocations may have triggered `memory.grow`), copies outputs back to JS typed arrays, and rewinds the bump pointer via `sbrk(basePtr - sbrk(0))`.

---

## 2. JS/WASM API Surface

### 2.1 `MeshoptDecoder` (`js/meshopt_decoder.mjs`, `js/meshopt_decoder.cjs`, `js/meshopt_decoder.d.ts`)

- **SIMD Selection**: Validates a 51-byte probe WASM module (`detector`, containing `memory.fill` + `v128.const`) with `WebAssembly.validate(detector)`; selects `wasm_simd` if true, else `wasm_base`.
- **Functions**:
  - `decodeVertexBuffer(target: Uint8Array, count: number, size: number, source: Uint8Array, filter?: string): void`
  - `decodeIndexBuffer(target: Uint8Array, count: number, size: number, source: Uint8Array): void`
  - `decodeIndexSequence(target: Uint8Array, count: number, size: number, source: Uint8Array): void`
  - `decodeGltfBuffer(target: Uint8Array, count: number, size: number, source: Uint8Array, mode: string, filter?: string): void`
  - `useWorkers(count: number): void`
  - `decodeGltfBufferAsync(count: number, size: number, source: Uint8Array, mode: string, filter?: string): Promise<Uint8Array>`
- **Mode & Filter Mappings**:
  - `decoders`: `'ATTRIBUTES' -> meshopt_decodeVertexBuffer`, `'TRIANGLES' -> meshopt_decodeIndexBuffer`, `'INDICES' -> meshopt_decodeIndexSequence`.
  - `filters`: `'NONE' -> ''`, `'OCTAHEDRAL' -> meshopt_decodeFilterOct`, `'QUATERNION' -> meshopt_decodeFilterQuat`, `'EXPONENTIAL' -> meshopt_decodeFilterExp`, `'COLOR' -> meshopt_decodeFilterColor`.
- **SIMD Tail Padding & Error Handling**:
  - Allocates `count4 = (count + 3) & ~3` elements for `tp` so SIMD filters can safely process 4-element groups, then copies only `count * size` bytes into `target`.
  - On non-zero return `res`, rewinds `sbrk` first and throws `new Error('Malformed buffer data: ' + res)`.
- **WebWorkers**:
  - `useWorkers(count)` builds an inline Blob worker embedding the selected WASM bytes (`new Uint8Array(wasm)`), `decode.toString()`, and `workerProcess.toString()`.
  - `decodeGltfBufferAsync` dispatches to the worker with the lowest `pending` element count (transferring a copy of `source` buffer and receiving transferred `target.buffer`), or falls back to `ready.then(...)` synchronously if `workers.length === 0`.

### 2.2 `MeshoptEncoder` (`js/meshopt_encoder.js`, `js/meshopt_encoder.d.ts`)

- **Initialization**: Calls `meshopt_encodeVertexVersion(1)` and `meshopt_encodeIndexVersion(1)` inside `ready`.
- **Functions & Assertions**:
  - `reorderMesh(indices: Uint32Array, triangles: boolean, optsize: boolean): [Uint32Array, number]`
    - Asserts `indices instanceof Uint32Array || indices instanceof Int32Array`; if `triangles`, asserts `indices.length % 3 == 0`.
    - When `triangles=true`: runs `meshopt_optimizeVertexCacheStrip` if `optsize=true`, else `meshopt_optimizeVertexCache`.
    - Always runs `meshopt_optimizeVertexFetchRemap` with `vertices = maxindex(indices) + 1`, mutates `indices` in-place via `remap[indices[i]]`, returns `[remap, unique]`.
  - `reorderPoints(positions: Float32Array, positions_stride: number): Uint32Array`
    - Asserts `Float32Array`, `positions.length % positions_stride == 0`, `positions_stride >= 3`. Calls `meshopt_spatialSortRemap` with byte stride `positions_stride * 4`.
  - `encodeVertexBuffer(source: Uint8Array, count: number, size: number): Uint8Array`
    - Asserts `size > 0 && size <= 256`, `size % 4 == 0`. Uses `meshopt_encodeVertexBufferBound(count, size)`.
  - `encodeVertexBufferLevel(source: Uint8Array, count: number, size: number, level: number, version?: number): Uint8Array`
    - Asserts `size > 0 && size <= 256`, `size % 4 == 0`, `level >= 0 && level <= 3`, `version === undefined || version == 0 || version == 1` (passes `-1` for `undefined`).
  - `encodeIndexBuffer(source: Uint8Array, count: number, size: number): Uint8Array`
    - Asserts `size == 2 || size == 4`, `count % 3 == 0`. Widens 16-bit indices to `Uint32Array` before calling `meshopt_encodeIndexBuffer`.
  - `encodeIndexSequence(source: Uint8Array, count: number, size: number): Uint8Array`
    - Asserts `size == 2 || size == 4`. Widens 16-bit indices to `Uint32Array` before calling `meshopt_encodeIndexSequence`.
  - `encodeGltfBuffer(source: Uint8Array, count: number, size: number, mode: string, version?: number): Uint8Array`
    - Dispatches `'ATTRIBUTES' | 'TRIANGLES' | 'INDICES'` with `level = 2` and `version === undefined ? 0 : version` (note: defaults to **v0** for `EXT_meshopt_compression` compatibility, unlike `encodeVertexBuffer` which defaults to **v1**).
  - `encodeFilterOct(source: Float32Array, count: number, stride: number, bits: number): Uint8Array` — asserts `stride == 4 || stride == 8`, `bits in [2..16]`.
  - `encodeFilterQuat(source: Float32Array, count: number, stride: number, bits: number): Uint8Array` — asserts `stride == 8`, `bits in [4..16]`.
  - `encodeFilterExp(source: Float32Array, count: number, stride: number, bits: number, mode?: ExpMode): Uint8Array` — asserts `stride > 0 && stride % 4 == 0`, `bits in [1..24]`; `ExpMode` maps `'Separate'->0`, `'SharedVector'->1` (default), `'SharedComponent'->2`, `'Clamped'->3`.
  - `encodeFilterColor(source: Float32Array, count: number, stride: number, bits: number): Uint8Array` — asserts `stride == 4 || stride == 8`, `bits in [2..16]`.

### 2.3 `MeshoptSimplifier` (`js/meshopt_simplifier.js`, `js/meshopt_simplifier.d.ts`)

- **Flag Types & Bitmasks** (`SimplifierFlags` union, deprecated alias `Flags`, and `RemesherFlags` union):
  - `SimplifierFlags` / `simplifyOptions`: `LockBorder=1`, `Sparse=2`, `ErrorAbsolute=4`, `Prune=8`, `Regularize=16`, `Permissive=32`, `RegularizeLight=64`, `PreserveFolds=128`, `ErrorClamped=256`, `_InternalDebug=1<<30`.
  - `RemesherFlags` / `remeshOptions`: `Shell=1`, `Solve=2`, `Thicken=0`, `_InternalDebug=1<<30`.
- **Functions**:
  - `compactMesh(indices)` -> mutates `indices` in-place via `meshopt_optimizeVertexFetchRemap`, returns `[remap, unique]`. Accepts `Uint32Array | Int32Array | Uint16Array | Int16Array`.
  - `generatePositionRemap(vertex_positions, vertex_positions_stride)` -> `Uint32Array` via `meshopt_generatePositionRemap`.
  - `simplify(indices, vertex_positions, vertex_positions_stride, target_index_count, target_error, flags?)` -> `[resultIndices, error]` (preserves input typed-array constructor).
  - `simplifyWithAttributes(indices, vertex_positions, vertex_positions_stride, vertex_attributes, vertex_attributes_stride, attribute_weights, vertex_lock, target_index_count, target_error, flags?)` -> asserts `attribute_weights.length <= 32`, `vertex_attributes_stride >= attribute_weights.length`, `attribute_weights[i] >= 0`, `vertex_lock == null || Uint8Array` of length `vertex_count`.
  - `simplifyWithUpdate(...)` -> mutates `indices`, `vertex_positions`, and `vertex_attributes` in-place, returns `[result_index_count, error]`.
  - `simplifySloppy(indices, vertex_positions, vertex_positions_stride, vertex_lock, target_index_count, target_error)` -> `[resultIndices, error]`.
  - `getScale(vertex_positions, vertex_positions_stride)` -> `number` (`meshopt_simplifyScale`).
  - `simplifyPoints(vertex_positions, vertex_positions_stride, target_vertex_count, vertex_colors?, vertex_colors_stride?, color_weight?)` -> `Uint32Array`.
  - `simplifyPrune(indices, vertex_positions, vertex_positions_stride, target_error)` -> `Uint32Array` (or input constructor).
  - `remesh(indices, vertex_positions, vertex_positions_stride, resolution, flags?)` -> asserts `resolution in [4..256]`, two-pass `meshopt_remesh` (capacity query then fill), returns `Float32Array` of `count * 9` floats (unindexed triangle positions).

### 2.4 `MeshoptClusterizer` (`js/meshopt_clusterizer.js`, `js/meshopt_clusterizer.d.ts`)

- **Exported Classes & Struct Sizes**: `Bounds` (`BOUNDS_SIZE = 48` bytes; first 11 `f32`s extracted: `centerX/Y/Z`, `radius`, `coneApexX/Y/Z`, `coneAxisX/Y/Z`, `coneCutoff`), `MeshletBuffers` (`{ meshlets: Uint32Array, vertices: Uint32Array, triangles: Uint8Array, meshletCount: number }`, `MESHLET_SIZE = 16` bytes = 4 × `u32`), and `Meshlet` (`{ vertices: Uint32Array, triangles: Uint8Array }`).
- **Functions**:
  - `buildMeshlets(indices, vertex_positions, vertex_positions_stride, max_vertices, max_triangles, cone_weight?)`: asserts `max_vertices in [3..256]`, `max_triangles in [1..512]`. Calls `meshopt_buildMeshletsFlex(..., min_triangles=max_triangles, max_triangles, cone_weight||0, 0.0)`, then runs `meshopt_optimizeMeshlet` on every generated meshlet!
  - `buildMeshletsFlex(..., min_triangles, max_triangles, cone_weight?, split_factor?)`: asserts `min_triangles >= 1 && max_triangles <= 512 && min_triangles <= max_triangles`, runs `meshopt_optimizeMeshlet` per meshlet.
  - `buildMeshletsSpatial(..., min_triangles, max_triangles, fill_weight?)`: calls `meshopt_buildMeshletsSpatial` + `meshopt_optimizeMeshlet` per meshlet.
  - `extractMeshlet(buffers: MeshletBuffers, index: number): Meshlet`: returns `{ vertices: Uint32Array.subarray(...), triangles: Uint8Array.subarray(...) }` (zero-copy views into `buffers`).
  - `computeClusterBounds(indices, vertex_positions, vertex_positions_stride)`: asserts `indices.length / 3 <= 512`, returns `Bounds`.
  - `computeMeshletBounds(buffers: MeshletBuffers, vertex_positions, vertex_positions_stride)`: returns `Bounds[]`.
  - `computeSphereBounds(positions, positions_stride, radii?, radii_stride?)`: returns `Bounds`.

### 2.5 `MeshoptTangents` (`js/meshopt_tangents.js`, `js/meshopt_tangents.d.ts`)

- `TangentsFlags` / `tangentOptions`: `'Compatible' = 1`, `'ZeroFallback' = 2`.
- `generateTangents(indices, vertex_positions, vertex_positions_stride, vertex_normals, vertex_normals_stride, vertex_uvs, vertex_uvs_stride, flags?)`:
  - `indices` may be `null` (unindexed, requires `vertex_count % 3 == 0`). Returns `Float32Array` of `index_count * 4` floats (`xyz` tangent + `w` orientation sign).
- `generateNormals(indices, vertex_positions, vertex_positions_stride, crease_angle, smoothing?)`:
  - Asserts `crease_angle >= 0 && crease_angle <= Math.PI`, `smoothing` defaults to `0.0`. Returns `Float32Array` of `index_count * 3` floats.

---

## 3. Pure-JS Reference Decoder (`js/meshopt_decoder_reference.js`) vs C++ Decoder

`js/meshopt_decoder_reference.js` is an educational pure-JS implementation of the decoder interface. The Rust port **must match the C++ decoder** (`src/vertexcodec.cpp`, `src/indexcodec.cpp`, `src/vertexfilter.cpp`), not the reference JS where they diverge.

| Area | `js/meshopt_decoder_reference.js` | C++ Decoder (`src/*.cpp`) | Impact for Rust Oracle |
|---|---|---|---|
| **Vertex version** | Accepts `0xa0` (v0) & `0xa1` (v1) | Accepts `0xa0` (v0) & `0xa1` (v1) | Matches. |
| **Vertex block size** | `min((0x2000 / byteStride) & ~0xf, 0x100)` | `getVertexBlockSize(vertex_size)`: same (`kVertexBlockSizeBytes=8192`, `kVertexBlockMaxSize=256`, aligned to 16) | Matches. |
| **Vertex tail padding** | `max(tailSize, version === 0 ? 32 : 24)` | `kTailMinSizeV0 = 32`, `kTailMinSizeV1 = 24` | Matches. |
| **Vertex Channel 2 (4-byte XOR-rotate)** | **Line 171**: `(delta >>> rot) \| (delta << (32 - rot))` (**rotate RIGHT**) | **`src/vertexcodec.cpp:151`**: `rotate(v, r) = (v << r) \| (v >> ((32 - r) & 31))` (**rotate LEFT**) | **Bug in reference JS!** Rust must implement **left rotation** `(v << r) \| (v >> ((32 - r) & 31))` (or `u32::rotate_left(rot)`). |
| **Vertex trailing bytes** | `assert(srcOffs == source.length - tailSizePadded)` | `if (size_t(data_end - data) != tail_size_pad) return -3;` | Matches (`-3` on extra/missing bytes). |
| **Octahedral/Quat/Color filter rounding** | Uses `Math.round(x)` (ties toward `+Infinity`) | Scalar C++ uses `int(x + (x >= 0 ? 0.5f : -0.5f))` (half away from zero) or SIMD rounding | Rust should match C++ rounding (`vertexfilter.cpp`). |
| **Color filter `alpha=0`** | `alphaBit = 31 - Math.clz32(0) = -1` -> `as = 0` -> `Infinity` | Valid streams have high bit set; C++ handles via bit scan | Guard against `alpha == 0` in Rust. |
| **Index buffer version** | **Line 292**: `assert(source[0] === 0xe1)` (**v1 only**) | Accepts `0xe0` (v0, `fecmax=15`) and `0xe1` (v1, `fecmax=13`) | Rust must support both **v0 and v1**. |
| **Index buffer `target.byteOffset`** | **Lines 297–298, 428–429**: `new Uint16Array(target.buffer)` (ignores `target.byteOffset`) | Writes directly to `destination` pointer | Reference JS bug if `target` is a subarray. |
| **Index buffer FIFO init** | Zero-initialized (`new Uint32Array(32)`) | `memset(edgefifo, -1, ...)`, `memset(vertexfifo, -1, ...)` (`0xffffffff`) | Rust must initialize FIFOs to `0xffffffff`. |
| **Index buffer bounds & trailing check** | No check on `buffer_size`, `dataOffs` overrun, or trailing bytes | Checks `buffer_size < 1 + index_count/3 + 16` (`-2`), `data > data_safe_end` (`-2`), `data != data_safe_end` (`-3`) | Rust must implement all `-1`, `-2`, `-3` error checks. |
| **Index sequence version** | **Line 424**: `assert(source[0] === 0xd1)` (**v1 only**) | Accepts `0xd0` (v0) and `0xd1` (v1) | Rust must support both **v0 and v1**. |
| **Index sequence trailing check** | No check at end | `if (data != data_safe_end) return -3;` | Rust must return `-3` on trailing/short bytes. |
| **Workers / Async** | `useWorkers` absent; `decodeGltfBufferAsync` is synchronous `Promise.resolve` | N/A (JS wrapper feature) | N/A for core Rust crate. |

---

## 4. JS Test Suite Inventory (`js/*.test.js`) — 57 Tests

- **`js/meshopt_decoder.test.js` (21 tests)**:
  `decodeVertexBuffer`, `decodeVertexBuffer_More`, `decodeVertexBuffer_Mode2`, `decodeVertexBufferV1`, `decodeVertexBufferV1_Custom`, `decodeVertexBufferV1_Deltas`, `decodeVertexBufferV1_BitXorRotate`, `decodeIndexBuffer16`, `decodeIndexBuffer32`, `decodeIndexBufferV1`, `decodeIndexBufferV1_More`, `decodeIndexBufferV1_3Edges`, `decodeIndexSequence`, `decodeFilterOct8`, `decodeFilterOct12`, `decodeFilterQuat12`, `decodeFilterExp`, `decodeFilterColor8`, `decodeFilterColor12`, `decodeGltfBuffer`, `decodeGltfBufferAsync` (all run synchronously except `decodeGltfBufferAsync` which chains `.then`).
- **`js/meshopt_encoder.test.js` (19 tests)**:
  `reorderMesh`, `reorderPoints`, `roundtripVertexBuffer` (asserts `0xa1`), `roundtripVertexBufferV1`, `roundtripIndexBuffer`, `roundtripIndexBuffer16`, `roundtripIndexSequence`, `roundtripIndexSequence16`, `encodeFilterOct8`, `encodeFilterOct12`, `encodeFilterQuat12`, `encodeFilterExp`, `encodeFilterExpMode` (`SharedComponent`), `encodeFilterExpClamp` (`Clamped`), `encodeFilterColor8`, `encodeFilterColor12`, `encodeGltfBuffer` (`TRIANGLES`, asserts `0xe1`), `encodeGltfBufferAttribute` (`ATTRIBUTES`, asserts `0xa0`), `encodeGltfBufferAttributeV1` (`ATTRIBUTES`, version=1, asserts `0xa1`).
- **`js/meshopt_simplifier.test.js` (10 tests)**:
  `compactMesh`, `simplify`, `simplify16`, `simplifyLockBorder`, `simplifyAttr`, `simplifyUpdate`, `simplifyLockFlags`, `getScale`, `simplifyPoints` (with/without color & `color_weight` `1e-1` vs `1e-2`), `simplifyPrune`.
- **`js/meshopt_clusterizer.test.js` (4 tests)**:
  `buildMeshlets` (cubeWithNormals, `maxVertices=4`), `computeClusterBounds`, `computeMeshletBounds`, `computeSphereBounds` (with/without radii).
- **`js/meshopt_tangents.test.js` (3 tests)**:
  `tangentsBasic` (unindexed quad, `indices=null`), `tangentDegenerate` (`Compatible`), `normalsBasic` (flattened tetrahedron, `Math.PI / 3`).

---

## 5. C++ Unit Test Suite (`demo/tests.cpp` & `demo/main.cpp`)

`demo/main.cpp` invokes `runTests()` when `argc == 1` or after `process(argv[i])`. `demo/tests.cpp` defines `#undef NDEBUG` and executes **117 test call sites (129 test executions)** across **8 functional subsections** in `runTests()`:

### 5.1 Index Buffer Codec (13 tests)
- `decodeIndexV0`, `decodeIndexV1`, `decodeIndexV1More`, `decodeIndexV1ThreeEdges`, `decodeIndex16`: exact byte-vector decode verification for v0 (`0xe0`), v1 (`0xe1`), restarts (`0 1 2`), `last` deltas (`0x0d`/`0x0e`), 3-edge `codeaux` reuse, and 16-bit output.
- `encodeIndexMemorySafe`: tests every buffer size `0..exact_size`; must return `0` for `i < exact_size` and `exact_size` for `i == exact_size`.
- `decodeIndexMemorySafe`: tests every prefix length `0..exact_size`; must return `< 0` for `i < exact_size` and `0` for `i == exact_size`.
- `decodeIndexRejectExtraBytes`: appending 1 byte to valid stream must return `< 0`.
- `decodeIndexRejectMalformedHeaders`: `buffer[0] = 0` must return `< 0`.
- `decodeIndexRejectInvalidVersion`: `buffer[0] |= 0x0f` must return `< 0`.
- `decodeIndexMalformedVByte`: 39-byte crafted `0xe1` stream with `0xff` VByte continuation must return `< 0` (66 indices) without out-of-bounds read.
- `roundtripIndexTricky`: encodes & decodes `kIndexBufferTricky` (`{0,1,2, 2,1,3, 0,1,2, 2,1,5, 2,1,4}`).
- `encodeIndexEmpty`: 0 indices encodes/decodes with `NULL` pointer and returns `0`.

### 5.2 Index Sequence Codec (8 tests)
- `decodeIndexSequence`, `decodeIndexSequence16`: exact vector `kIndexSequenceV1` (`0xd1`) -> `{0, 1, 51, 2, 49, 1000}` and 16-bit roundtrip.
- `encodeIndexSequenceMemorySafe`, `decodeIndexSequenceMemorySafe`: exact-size / prefix-length memory safety sweeps.
- `decodeIndexSequenceRejectExtraBytes`, `decodeIndexSequenceRejectMalformedHeaders`, `decodeIndexSequenceRejectInvalidVersion`: must return `< 0`.
- `encodeIndexSequenceEmpty`: 0 indices roundtrip with `NULL`.

### 5.3 Vertex Buffer Codec (6 fixed-version + 12 x 2 versions + `decodeVersion` = 31 executions)
- Fixed-version vector tests: `decodeVertexV0`, `decodeVertexV0More`, `decodeVertexV0Mode2`, `decodeVertexV1`, `decodeVertexV1Custom` (hand-crafted v1 exercising all control/channel features), `decodeVertexV1Deltas`.
- Version-parameterized (`version = 0, 1` via `meshopt_encodeVertexVersion`):
  - `decodeVertexMemorySafe`, `encodeVertexMemorySafe`: 0..exact_size sweeps.
  - `decodeVertexRejectExtraBytes`, `decodeVertexRejectMalformedHeaders`: must return `< 0`.
  - `decodeVertexBitGroups` (0/2/4/8-bit groups), `decodeVertexBitGroupSentinels` (sentinel escapes at indices 7, 13), `decodeVertexBitGroupSentinelCount` (13 vertices, lane 12 sentinel with lane 3 clear — tests bit 30 aliasing).
  - `decodeVertexDeltas` (16-bit byte-boundary crossing), `decodeVertexBitXor` (32-bit shifted bit patterns at level 3), `decodeVertexLarge` (128 vertices), `decodeVertexSmall` (13 vertices), `encodeVertexEmpty` (0 vertices, stride 16).
- `decodeVersion`: verifies `meshopt_decodeVertexVersion` (`0xa0`->0, `0xa1`->1, `NULL`/empty->-1, `0xa7`->-1, `0xb1`->-1) and `meshopt_decodeIndexVersion` (`0xe0`->0, `0xd1`->1, `0xe1`->1, `NULL`/empty->-1, `0xa7`->-1, `0xa1`->-1).

### 5.4 Vertex Filters (15 tests)
- Decode-only vectors (tested at both `count=4` SIMD-aligned and `count=3` tail-unaligned): `decodeFilterOct8`, `decodeFilterOct12`, `decodeFilterQuat12`, `decodeFilterExp`.
- Encode + roundtrip vectors: `encodeFilterOct8`, `encodeFilterOct12`, `encodeFilterQuat12`, `encodeFilterExp` (`Separate`, `SharedVector`, `SharedComponent`), `encodeFilterExpZero` (`0.f`, `-0.f`, `1.1754944e-38f`, `-1.1754944e-38f`), `encodeFilterExpOverflow` (`bits=24` mantissa rounding clamp for `0.99999994f`, `-0.99999994f`, `255.99998f`, `1.f`), `encodeFilterExpZeroShared`, `encodeFilterExpAlias` (in-place aliasing `input == output`), `encodeFilterExpClamp` (`Clamped`), `encodeFilterColor8` (verifies grayscale `r==g==b`), `encodeFilterColor12` (verifies grayscale `r==g==b`).

### 5.5 Bounds, Meshlets, and Cluster Partitioning (13 tests)
- `clusterBoundsDegenerate`: 0 triangles, topology-degenerate `{0,0,0}`, position-degenerate `{0,0,0}x3` -> zero sphere; opposite-winding pair -> `cone_axis=0`, `cone_cutoff=1`, `cone_cutoff_s8=127`, valid sphere.
- `sphereBounds`: tetrahedron with/without radii (`radius=3` enveloping).
- `extractMeshlet`: `indices={0,7,15,1039,7,15}` (10-bit hash collision between 15 and 1039), invariant `vertices[triangles[i]] == indices[i]`.
- `meshletsEmpty`, `meshletsDense`, `meshletsSparse`, `meshletsFlex` (split_factor `0` vs `10` vs `1`), `meshletsMax` (16x16 grid = 450 tris, 256 verts, sequential vertex ordering invariant `mt[i] <= vmax + 1`), `meshletsSpatial`, `meshletsSpatialDeep` (400-triangle exponential chain `1.2^i` testing deep BVH split).
- `partitionBasic`, `partitionSpatial`, `partitionSpatialMerge`.

### 5.6 Remap, Allocator, & Optimizer Edge Cases (4 tests)
- `remapCustom`: `meshopt_generateVertexRemapCustom` with `NULL`, `remapCustomTrue`, `remapCustomFalse`, including `-0.f` vs `+0.f` equality.
- `customAllocator`, `customAllocatorCache`: verifies exact allocation/free counts for `IndexAdapter`, `optimizeVertexFetch`, and `meshopt_setAllocatorCache`.
- `emptyMesh`: 0-count `optimizeVertexCache`, `optimizeVertexCacheFifo`, `optimizeOverdraw` with `NULL` pointers.

### 5.7 Simplifier (26 test calls)
- Core: `simplify`, `simplifyStuck` (tetrahedron error limit, flipped-winding strip, locked-corner quad), `simplifySloppyStuck` (0 target, all degenerate), `simplifySloppyLocks`, `simplifyPointsStuck`, `simplifyFlip` (9-vertex irregular grid non-flip collapse `7->0`), `simplifyScale`, `simplifyDegenerate` (fake reverse edge from degenerate triangles).
- Flags & Locks: `simplifyLockBorder`, `simplifyAttr(false)` / `simplifyAttr(true)` (zero attribute weight skip), `simplifyLockFlags`, `simplifyLockFlagsSeam` (symmetry of locking either side of seam), `simplifySparse` (including in-place `destination == indices`), `simplifyErrorAbsolute`.
- Seams & Debug: `simplifySeam`, `simplifySeamFake`, `simplifySeamAttr`, `simplifyDebug` (`1<<30` tags output indices with `9u << 28`).
- Prune, Update, Folds: `simplifyPrune`, `simplifyPruneCleanup`, `simplifyPruneFunc`, `simplifyUpdate`, `simplifyUpdateLocked(0)`, `simplifyUpdateLocked(Sparse)`, `simplifyFolds` (`PreserveFolds`).

### 5.8 Index/Vertex Helpers, Quantization, Meshlet Codec, OMM, Tangents/Normals (19 tests)
- Mesh helpers: `filterTriangles` (`filterIndexBuffer` & `filterIndexBufferMulti`), `adjacency`, `tessellation`, `provoking` (`generateProvokingIndexBuffer`, `res == 6`).
- Quantization: `quantizeFloat` (bits `23,16,8,4,1,0`, `+-Inf`, `NaN`), `quantizeHalf` (normal, overflow `65535`, large `65000`, small `0.125`, very small `1e-4`, underflow `1e-5`, exp under/overflow, `+-Inf`, `NaN`), `dequantizeHalf` (including `-0.f` preservation on `0x80ff`), `computePositionExponent` (16 test cases verifying 24-bit signed anchor bounds under both round-half tie-breaks and `max_bits` range).
- Meshlet codec: `encodeMeshletBound`, `decodeMeshletSafety` (4 combinations of 2/4-byte vertices x 3/4-byte triangles with end-of-buffer alignment, prefix/suffix truncation sweeps, and `decodeMeshlet` == `decodeMeshletRaw`), `decodeMeshletBasic`, `decodeMeshletTypical`.
- Opacity Micromaps (OMM): `opacityMap` (2-state & 4-state `Measure`, `EntrySize`, `Rasterize`, `Compact`, special indices `-4..-1`, histogram invariants), `opacityMapRasterize0`, `opacityMapSpecial`.
- Tangents & Normals: `tangentsBasic`, `tangentDegenerate`, `normalsBasic`, `normalsDegenerate` (degenerate bridge triangle across hard edge).

---

## 6. Fuzzers & Auxiliary Tools (`tools/`)

### 6.1 `tools/codecfuzz.cpp` (libFuzzer)
- **Untrusted decoder safety** (`count = 66`, covering `count % 3 == 0` and `>= 64` for large vertex blocks):
  - `meshopt_decodeIndexBuffer` (strides 2, 4)
  - `meshopt_decodeIndexSequence` (strides 2, 4)
  - `meshopt_decodeVertexBuffer` (strides 4, 16, 24, 32)
  - `meshopt_decodeMeshletRaw` and `meshopt_decodeMeshlet` (with `vertex_count = data[0]+1`, `triangle_count = data[1]+1`, checking exact 4-byte aligned end-of-buffer write limits `align(count * size, 4)`).
- **Roundtrip & Determinism Invariants**:
  - `fuzzRoundtrip` (vertex buffer, strides 4/16/24/32, levels `0..4`, biased 80% v1 / 20% v0):
    1. `res > 0 && res <= bound`
    2. Encoding into an exact-size tail slice `encoded + bound - res` must return `rese == res` (determinism & no out-of-bounds write).
    3. `decodeVertexBuffer` returns `0` and `decoded == data` byte-for-byte.
  - `fuzzRoundtripMeshlet` (triangles, up to 256): `enc > 0 && enc <= bound`, `decodeMeshlet` returns `0` for both 3-byte and 4-byte triangle outputs, and each decoded triangle `(a,b,c)` matches input **modulo cyclic rotation** (`abc`, `bca`, or `cba`).
  - `fuzzRoundtripMeshletV` (vertices, up to 256): `enc > 0 && enc <= bound`, `decodeMeshlet` returns `0` for both 4-byte (`rv4[i] == v[i]`) and 2-byte (`rv2[i] == uint16_t(v[i])`).

### 6.2 `tools/simplifyfuzz.cpp` (libFuzzer)
- Generates 100 vertices with integer coordinates in `[0..9]` (`float vb[100][4]`, seeded by `buffer[0]`) and up to 333 triangles (`indices = min(size-1, 999) / 3 * 3`) with `ib[i] = buffer[1+i] % 100`.
- Must not crash/UB/hang across: `simplify(target_error=0.1)`, `simplify(FLT_MAX)` with `0`, `LockBorder`, `Sparse`, `Prune`, `Permissive`, `simplifyWithAttributes`, and `simplifyWithUpdate`.

### 6.3 `tools/clusterfuzz.cpp` (libFuzzer)
- Same 100-vertex / up-to-333-triangle random mesh generator.
- Must not crash/UB/hang across: `buildMeshlets(4, 4)`, `buildMeshletsScan(4, 4 / 4, 8)`, `buildMeshletsFlex` (`(4,4,8)`, `(8,8,16)`, `(16,8,32)`, `(16,16,32)` with `split_factor=2.f`), `buildMeshletsSpatial` (6 configs from `(4,4,8)` to `(16,32,32)`), and `partitionClusters(target_group_size=12)` with `clsize[t] = 3`.

### 6.4 Other `tools/` Files
- `tools/codectest.cpp`: CLI benchmark/verifier comparing `meshopt_encodeVertexBufferLevel` vs `lz4` and `zstd` on `v<count>_s<stride>_*` corpus files or stdin/stdout.
- `tools/bitmask.py`: Z3 SMT script solving for a 64-bit magic multiplier mapping `{0x00, 0xff}` bytes to top-byte bits.
- `tools/gltfbasis.py`: BasisU UASTC RDO sweep plotting `bpp`, `rms`, `psnr`, `ratio`.

---

## 7. Rust Port Verification Checklist

1. **Exact Test Vector Parity**: Port all 117 C++ test call sites (129 executions) from `demo/tests.cpp` and the 57 JS test vectors from `js/*.test.js` (note: `js/meshopt_encoder.test.js` and `js/meshopt_decoder.test.js` share the same core byte vectors as `demo/tests.cpp`, plus JS-specific `encodeGltfBuffer` / `decodeGltfBuffer` dispatch tests).
2. **Error Code & Rejection Parity**: Verify `-1` (bad header/version), `-2` (truncated/underflow), and `-3` (trailing bytes) on all prefix/suffix truncations and `+1` byte appends.
3. **Reference JS Divergence Guard**: Do **not** use `js/meshopt_decoder_reference.js` as an oracle for Channel 2 XOR-rotate (`rot != 0`) or v0 index streams (`0xe0`, `0xd0`); validate against C++ `src/vertexcodec.cpp` and `src/indexcodec.cpp`.
4. **Property/Fuzz Tests**: Port the 3 libFuzzer harnesses (`codecfuzz`, `simplifyfuzz`, `clusterfuzz`) as `cargo fuzz` or `proptest` targets, asserting exact roundtrip, cyclic-rotation equivalence for meshlets, and no panics/OOB on arbitrary byte slices.
