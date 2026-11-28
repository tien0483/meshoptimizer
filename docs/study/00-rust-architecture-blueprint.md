# Master Rust Crate Architecture Blueprint (`meshoptimizer` v1.3)

> **Provenance & Scope**: Synthesized from verified study specifications [01](01-core-abi-allocator-quantization.md)–[07](07-js-wasm-and-test-vectors.md), cross-checked against `src/meshoptimizer.h` (`MESHOPTIMIZER_VERSION = 1030`, 88 `MESHOPTIMIZER_API`/`MESHOPTIMIZER_EXPERIMENTAL` functions, 7 structs, 1 enum, 16 enum constants, 2 inline quantization functions, `meshopt_Allocator`, `meshopt_IndexAdapter`), `demo/clusterlod.h` (13 `clod*` symbols), `gltf/gltfpack.cpp` (54 CLI flags), `js/*.d.ts` (all 5 JS/WASM modules), `demo/tests.cpp` (117 call sites / 129 test executions), and `js/*.test.js` (57 tests).

---

## 1. Rust Workspace, Crate & Module Layout

### 1.1 Workspace Topology

```text
meshopt-workspace/
├── Cargo.toml                  # Workspace manifest (resolver = "2", edition = "2021")
├── crates/
│   ├── meshopt/                # Core library crate (#![no_std] + optional alloc / std)
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs          # Crate root, feature gates, re-exports, Error enum
│   │       ├── index.rs        # Sealed Index trait (u16/u32), IndexSlice, IndexMutGuard
│   │       ├── stream.rs       # VertexStream<'a>, PositionView<'a>, AttributeView<'a>
│   │       ├── scratch.rs      # Scratch trait, VecScratch, BumpScratch, AtomicBlockPool<64>
│   │       ├── quant.rs        # quantize_half, dequantize_half, quantize_float, quantize_unorm/snorm, compute_position_exponent
│   │       ├── hash.rs         # MurmurHash2/Teschner/Murmur64B open-addressed quadratic hash table
│   │       ├── remap.rs        # generate_vertex_remap*, remap_vertex/index_buffer, filter_index_buffer*, shadow*, generate_position_remap
│   │       ├── topology.rs     # adjacency, tessellation, provoking index buffers
│   │       ├── vcache.rs       # Forsyth LRU (vcache / vcache_strip) + Tipsify FIFO + CSR TriangleAdjacency
│   │       ├── overdraw.rs     # Hard/soft cluster boundaries + 11-bit counting sort
│   │       ├── vfetch.rs       # optimize_vertex_fetch, optimize_vertex_fetch_remap
│   │       ├── stripify.rs     # stripify, unstripify + bounds
│   │       ├── analyze.rs      # analyze_vertex_cache, analyze_vertex_fetch, analyze_overdraw, analyze_coverage + 256x256x2 rasterizer
│   │       ├── codec/
│   │       │   ├── mod.rs      # CodecError (-1/-2/-3), EncodeVersion, version headers
│   │       │   ├── vertex.rs   # encode/decode_vertex_buffer*, byte-group coding, SIMD/scalar parity
│   │       │   ├── index.rs    # encode/decode_index_buffer, encode/decode_index_sequence, EdgeFifo16/VertexFifo16
│   │       │   ├── meshlet.rs  # encode/decode_meshlet, decode_meshlet_raw, EdgeFifo8, 4-lane grouped varint
│   │       │   └── filter.rs   # encode/decode_filter_{oct,quat,exp,color}, EncodeExpMode
│   │       ├── simplify.rs     # QEM simplifier (simplify, with_attributes, with_update), sloppy, prune, points, scale
│   │       ├── remesh.rs       # Experimental voxel remesher (Shell/Solve)
│   │       ├── omm.rs          # opacity_map_{measure,entry_size,rasterize,compact}
│   │       ├── tangent.rs      # generate_tangents (MikkTSpace), generate_normals (experimental)
│   │       ├── cluster.rs      # build_meshlets{,_scan,_flex,_spatial}, optimize_meshlet{,_level}, extract_meshlet_indices, bounds
│   │       ├── partition.rs    # partition_clusters (Kurita agglomerative + Welford spatial cleanup)
│   │       ├── spatial.rs      # spatial_sort_remap, spatial_sort_triangles, spatial_cluster_points
│   │       └── clusterlod.rs   # (feature = "clusterlod") Continuous LOD DAG + per-level BVH forest
│   ├── meshopt-ffi/            # Optional cdylib/staticlib exposing exact C ABI (88 MESHOPTIMIZER_API symbols)
│   ├── meshopt-wasm/           # Optional WASM bindings matching js/*.d.ts (Decoder/Encoder/Simplifier/Clusterizer/Tangents)
│   └── gltfpack/               # Optional CLI binary crate (54 flags, glTF/GLB/OBJ/3DGS PLY, KTX2/WebP features)
└── tests/                      # Cross-validation harness (129 C++ test executions + 57 JS vectors + cargo-fuzz targets)
```

### 1.2 Feature Flags (`crates/meshopt/Cargo.toml`)

| Feature | Default | Dependencies | Scope |
|---|---|---|---|
| `alloc` | Yes | `alloc` crate | Required for encoding, indexing, simplification, meshlets, partitioning, spatial sorting, remeshing, tangents, OMM compaction. |
| `std` | Yes (implies `alloc`) | `std` | Enables `f32` math intrinsics (`sqrt`, `cos`, `log2`, `floor`, `ceil`), thread-local `AtomicBlockPool`, and `std::error::Error`. |
| `libm` | No | `libm` crate | Enables float math (`frexpf`, `ldexpf`, `sqrtf`, `cosf`, `log2f`, `floorf`, `ceilf`) in `#![no_std]` builds without `std`. |
| `clusterlod` | Yes (requires `alloc`) | — | Exposes `clusterlod` module (`clodConfig`, `clodBuild`, `clodBuildHierarchy`, etc.). |
| `experimental` | Yes | — | Exposes `generate_normals`, `remesh`, `SimplifyOptions::PRESERVE_FOLDS` / `ERROR_CLAMPED`, and `AtomicBlockPool` cache. |
| `simd` | Yes | `core::arch` / `portable_simd` | Enables SSE4.1/SSSE3/AVX2/NEON/WASM128 paths for `codec::vertex`, `codec::meshlet`, `codec::filter`, `cluster::bvh`. |

**Pure `#![no_std]` without `alloc` profile**: Disabling `default-features` leaves `quant`, `codec::vertex::decode_vertex_buffer*`, `codec::index::decode_index_*`, `codec::meshlet::decode_meshlet*`, `codec::filter::decode_filter_*`, `omm::opacity_map_{entry_size,rasterize}`, and `cluster::extract_meshlet_indices` fully functional using only caller-provided slices and fixed stack buffers (`[u8; 8192]` for vertex blocks, `[u32; 32]` for index FIFOs).

### 1.3 Complete C/C++ Symbol to Rust Module Mapping

All 88 `MESHOPTIMIZER_API` / `MESHOPTIMIZER_EXPERIMENTAL` functions, 7 structs, 1 enum, 16 option flags, 2 inline quantization helpers, C++ allocator/adapter helpers, and 13 `clusterlod.h` symbols map 1-to-1 as follows:

| C/C++ Symbol(s) | Rust Module | Rust Entry Point(s) / Type(s) |
|---|---|---|
| `MESHOPTIMIZER_VERSION`, `MESHOPTIMIZER_API`, `MESHOPTIMIZER_EXPERIMENTAL`, `MESHOPTIMIZER_ALLOC_CALLCONV`, `MESHOPTIMIZER_ALLOC_EXPORT`, `MESHOPTIMIZER_NO_WRAPPERS` | `lib.rs` / `meshopt-ffi` | `pub const VERSION: u32 = 1030;` (`meshopt-ffi` handles C export visibility & calling convention). |
| `meshopt_Stream` | `stream.rs` | `VertexStream<'a> { data: &'a [u8], size: usize, stride: usize }` |
| `meshopt_Allocator`, `meshopt_setAllocator`, `meshopt_setAllocatorCache` | `scratch.rs` / `meshopt-ffi` | `trait Scratch`, `BumpScratch`, `AtomicBlockPool<64>` (`meshopt-ffi` bridges global callbacks). |
| `meshopt_IndexAdapter` | `index.rs` | `trait Index` (`u16`, `u32`), `IndexSlice<'a>`, `IndexMutGuard<'a, T>` |
| `meshopt_quantizeHalf`, `meshopt_dequantizeHalf`, `meshopt_quantizeFloat`, `meshopt_computePositionExponent`, `meshopt_quantizeUnorm`, `meshopt_quantizeSnorm` | `quant.rs` | `quantize_half`, `dequantize_half`, `quantize_float`, `compute_position_exponent`, `quantize_unorm`, `quantize_snorm` |
| `meshopt_generateVertexRemap{,Multi,Custom}`, `meshopt_remapVertexBuffer`, `meshopt_remapIndexBuffer`, `meshopt_filterIndexBuffer{,Multi}`, `meshopt_generateShadowIndexBuffer{,Multi}`, `meshopt_generatePositionRemap` | `remap.rs` | `generate_vertex_remap{,_multi,_custom}`, `remap_vertex_buffer{,_in_place}`, `remap_index_buffer{,_in_place}`, `filter_index_buffer{,_multi,_in_place}`, `generate_shadow_index_buffer{,_multi}`, `generate_position_remap` |
| `meshopt_generateAdjacencyIndexBuffer`, `meshopt_generateTessellationIndexBuffer`, `meshopt_generateProvokingIndexBuffer` | `topology.rs` | `generate_adjacency_index_buffer`, `generate_tessellation_index_buffer`, `generate_provoking_index_buffer` |
| `meshopt_optimizeVertexCache{,Strip,Fifo}` | `vcache.rs` | `optimize_vertex_cache{,_in_place}`, `optimize_vertex_cache_strip{,_in_place}`, `optimize_vertex_cache_fifo{,_in_place}` |
| `meshopt_optimizeOverdraw` | `overdraw.rs` | `optimize_overdraw{,_in_place}` |
| `meshopt_optimizeVertexFetch{,Remap}` | `vfetch.rs` | `optimize_vertex_fetch{,_in_place}`, `optimize_vertex_fetch_remap` |
| `meshopt_stripify{,Bound}`, `meshopt_unstripify{,Bound}` | `stripify.rs` | `stripify`, `stripify_bound`, `unstripify`, `unstripify_bound` |
| `meshopt_VertexCacheStatistics`, `meshopt_VertexFetchStatistics`, `meshopt_OverdrawStatistics`, `meshopt_CoverageStatistics`, `meshopt_analyzeVertexCache`, `meshopt_analyzeVertexFetch`, `meshopt_analyzeOverdraw`, `meshopt_analyzeCoverage` | `analyze.rs` | `VertexCacheStatistics`, `VertexFetchStatistics`, `OverdrawStatistics`, `CoverageStatistics`, `analyze_vertex_cache`, `analyze_vertex_fetch`, `analyze_overdraw`, `analyze_coverage` |
| `meshopt_encodeVertexBuffer{,Level,Bound}`, `meshopt_encodeVertexVersion`, `meshopt_decodeVertexBuffer`, `meshopt_decodeVertexVersion` | `codec::vertex` | `encode_vertex_buffer{,_level,_bound}`, `decode_vertex_buffer`, `decode_vertex_version` (`EncodeVersion` param replaces global setter; `ffi` keeps atomic global). |
| `meshopt_encodeIndexBuffer{,Bound}`, `meshopt_encodeIndexSequence{,Bound}`, `meshopt_encodeIndexVersion`, `meshopt_decodeIndexBuffer`, `meshopt_decodeIndexSequence`, `meshopt_decodeIndexVersion` | `codec::index` | `encode_index_buffer{,_bound}`, `encode_index_sequence{,_bound}`, `decode_index_buffer`, `decode_index_sequence`, `decode_index_version` |
| `meshopt_encodeMeshlet{,Bound}`, `meshopt_decodeMeshlet{,Raw}` | `codec::meshlet` | `encode_meshlet{,_bound}`, `decode_meshlet`, `decode_meshlet_raw` |
| `meshopt_EncodeExpMode`, `meshopt_encodeFilter{Oct,Quat,Exp,Color}`, `meshopt_decodeFilter{Oct,Quat,Exp,Color}` | `codec::filter` | `EncodeExpMode`, `encode_filter_{oct,quat,exp,color}`, `decode_filter_{oct,quat,exp,color}` |
| `meshopt_Simplify{LockBorder,Sparse,ErrorAbsolute,Prune,Regularize,Permissive,RegularizeLight,PreserveFolds,ErrorClamped}`, `meshopt_SimplifyVertex_{Lock,Protect,Priority}`, `meshopt_simplify{,WithAttributes,WithUpdate,Sloppy,Prune,Points,Scale}` | `simplify.rs` | `SimplifyOptions` (`bitflags`), `VertexLock` (`bitflags`), `simplify{,_with_attributes,_with_update,_sloppy,_prune,_points,_scale}` |
| `meshopt_Remesh{Shell,Solve}`, `meshopt_remesh` | `remesh.rs` | `RemeshOptions` (`bitflags`), `remesh`, `remesh_bound` |
| `meshopt_opacityMap{Measure,EntrySize,Rasterize,Compact}` | `omm.rs` | `opacity_map_{measure,entry_size,rasterize,compact}` |
| `meshopt_Tangent{Compatible,ZeroFallback}`, `meshopt_generateTangents`, `meshopt_generateNormals` | `tangent.rs` | `TangentOptions` (`bitflags`), `generate_tangents`, `generate_normals` |
| `meshopt_Meshlet`, `meshopt_Bounds`, `meshopt_buildMeshlets{,Scan,Flex,Spatial,Bound}`, `meshopt_optimizeMeshlet{,Level}`, `meshopt_extractMeshletIndices`, `meshopt_compute{Cluster,Meshlet,Sphere}Bounds` | `cluster.rs` | `Meshlet`, `Bounds`, `build_meshlets{,_scan,_flex,_spatial,_bound}`, `optimize_meshlet{,_level}`, `extract_meshlet_indices`, `compute_{cluster,meshlet,sphere}_bounds` |
| `meshopt_partitionClusters` | `partition.rs` | `partition_clusters` |
| `meshopt_spatial{SortRemap,SortTriangles,ClusterPoints}` | `spatial.rs` | `spatial_sort_remap`, `spatial_sort_triangles{,_in_place}`, `spatial_cluster_points` |
| `clodConfig`, `clodMesh`, `clodBounds`, `clodCluster`, `clodGroup`, `clodNode`, `clodOutput`, `clodDefaultConfig`, `clodDefaultConfigRT`, `clodBuild`, `clodLocalIndices`, `clodBuildHierarchyBound`, `clodBuildHierarchy` | `clusterlod.rs` | `Config`, `Mesh`, `Bounds`, `Cluster`, `Group`, `Node`, `Config::default_raster`, `Config::default_rt`, `build`, `local_indices`, `build_hierarchy{,_bound}` |

---

## 2. Idiomatic Rust Traits, Generics & Memory Strategy

### 2.1 Index Type Abstraction (`meshopt_IndexAdapter` Replacement)

```rust
mod sealed {
    pub trait Sealed {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
}

/// Supported vertex index widths (`u16` and `u32`), mirroring `meshopt_IndexAdapter<T>`.
pub trait Index: sealed::Sealed + Copy + Default + 'static {
    const IS_U32: bool;
    fn to_u32(self) -> u32;
    fn from_u32(v: u32) -> Self;
    fn as_u32_slice(slice: &[Self]) -> Option<&[u32]>;
    fn as_u32_slice_mut(slice: &mut [Self]) -> Option<&mut [u32]>;
}
```

- **Zero-copy `u32` fast path**: For `T = u32`, `as_u32_slice` / `as_u32_slice_mut` return `Some` via safe slice reinterpretation (`bytemuck` or `size_of`/`align_of` verified cast); no scratch allocation occurs.
- **Widening/narrowing `u16` path**:
  - Read-only `IndexSlice<'a>` borrows `&'a [u32]` for `u32` or widens `u16` into a scratch `[u32]` buffer.
  - Read/write `IndexMutGuard<'a, T>` borrows `&'a mut [u32]` for `u32`, or allocates a scratch `u32` buffer (pre-populated if in-place) and narrows back into `&'a mut [T]` on `finish()`/`Drop` (matching `~meshopt_IndexAdapter` LIFO order).
- **Meshlet decode types**: Separate `MeshletVertex: u16 | u32` (`vertex_size` 2 or 4) and `MeshletTriangle: [u8; 3] | u32` (`triangle_size` 3 or 4) traits enforcing alignment and valid widths at compile time.
- **Overflow guard for `generate_provoking_index_buffer`**: Matches `src/meshoptimizer.h:1421` by checking in `usize` that `bound == 0 || bound - 1 <= T::MAX as usize` (where `bound = vertex_count + index_count / 3`) before narrowing.

### 2.2 Vertex Streams & Attribute Views (`VertexStream` / `VertexData`)

```rust
/// Safe equivalent of `meshopt_Stream` (`src/meshoptimizer.h:46-51`).
#[derive(Clone, Copy)]
pub struct VertexStream<'a> {
    pub data: &'a [u8],
    pub size: usize,
    pub stride: usize,
}

/// Safe descriptor for typed/strided float3 position views (stride in 12..=256, % 4 == 0).
#[derive(Clone, Copy)]
pub struct PositionView<'a> {
    bytes: &'a [u8],
    stride: usize,
    vertex_count: usize,
}

/// Safe descriptor for strided float[attribute_count] views (attribute_count <= 32, stride <= 256, % 4 == 0).
#[derive(Clone, Copy)]
pub struct AttributeView<'a> {
    bytes: &'a [u8],
    stride: usize,
    attribute_count: usize,
    vertex_count: usize,
}
```

- **Up-front validation (`Result<_, Error>`)**:
  - `VertexStream::new(data, size, stride)` verifies `1 <= size <= 256`, `stride >= size`, and `data.len() >= (vertex_count - 1) * stride + size` when `vertex_count > 0`.
  - Multi-stream functions verify `1 <= streams.len() <= 16`.
  - Convenience typed trait `pub unsafe trait VertexBytes: Copy` (or `bytemuck::Pod` / `#[repr(C)]` wrapper) allows passing `&[V]` directly; padding bytes must still be zeroed for binary-equivalence hashing (`generate_vertex_remap`, `encode_vertex_buffer`).
- **Explicit in-place vs separate-buffer APIs**: Because Rust forbids aliasing `&[T]` and `&mut [T]`, every C function that permits `dst == src` exposes both forms cleanly:
  - Separate: `optimize_vertex_cache(dst: &mut [T], indices: &[T], vertex_count: usize)`
  - In-place: `optimize_vertex_cache_in_place(indices: &mut [T], vertex_count: usize)`
  - Disjoint-only (like C `assert(destination != indices)`): `stripify`, `unstripify`, `generate_adjacency_index_buffer`, `generate_tessellation_index_buffer`, `generate_provoking_index_buffer` naturally enforce disjointness via Rust's borrow checker.

### 2.3 Custom Allocator & LIFO Scratch Arena Strategy (`no_std + alloc`)

All temporary allocations in `meshoptimizer` follow strict **LIFO stack order** (at most 24 active blocks per `meshopt_Allocator` instance in C++). Rust replaces global mutable callback pointers (`meshopt_setAllocator`) with explicit scoped scratch contexts:

```rust
/// LIFO temporary scratch allocator mirroring `meshopt_Allocator` (max 24 nested blocks).
pub trait Scratch {
    /// Allocates space for `len` initialized/zeroed `T` values, returning a scoped guard
    /// that releases the block in LIFO order on drop.
    fn alloc_slice<T: Copy + Default>(&mut self, len: usize) -> Result<ScratchSlice<'_, T>, Error>;
}
```

1. **Default ergonomic entry points (`std` / `alloc`)**: Functions like `simplify(...)` create a lightweight local `VecScratch` (or thread-local `AtomicBlockPool<64>` when configured) internally, so callers pay zero API boilerplate.
2. **Zero-allocation reuse (`*_with_scratch`)**: Hot loops (e.g., `clusterlod::build`, `gltfpack` per-primitive loop, game-engine asset cookers) pass `&mut scratch` (`BumpScratch` or `AtomicBlockPool<64>`), mirroring `meshopt_setAllocatorCache(block_count, block_size)`:
   - **`AtomicBlockPool<const MAX_BLOCKS: usize = 64>`**: Cache-line padded (`#[repr(align(128))]`) `AtomicU64` free-block bitmask + contiguous backing allocation, feeding per-thread 16-byte-aligned bump pointers with single-bit affinity (`local.block_mask`) and overflow fallback to the global allocator—safe in Rust without exposing raw function pointers.
3. **Overflow & Zero-Byte Safety**: Byte-size computation uses `len.checked_mul(size_of::<T>())` returning `Error::AllocationOverflow` (mirroring C++ `size_t(-1)` saturation), and zero-length slices avoid UB on null pointers.
4. **Thread-Safe Codec Versioning**: `EncodeVertexOptions { level: u8, version: VertexVersion }` (`level in 0..=3` public, `0..=9` internal; `version in {V0, V1}`) and `EncodeIndexOptions { version: IndexVersion }` eliminate the non-thread-safe globals `meshopt_encodeVertexVersion` and `meshopt_encodeIndexVersion`. Only `meshopt-ffi` retains `AtomicI32` globals to match the C ABI.

---

## 3. Cross-Module Interaction Diagram & Data-Flow Invariants

### 3.1 End-to-End Pipeline & Module Dependencies

```text
  [Raw Mesh / glTF / OBJ / 3DGS PLY]
           │
           ├──► quant (quantize_half/float/unorm/snorm, compute_position_exponent)
           │
           ▼ [1. Indexing & Topology Prep: remap / topology]
           │  generate_vertex_remap{,_multi,_custom} ──► remap_vertex_buffer + remap_index_buffer
           │  filter_index_buffer{,_multi}           ──► degenerate & duplicate removal (winding-preserving)
           │  generate_position_remap                ──► positional wedge welding (shared by simplifier & clod)
           │  generate_{shadow,adjacency,tessellation}_index_buffer
           │
           ├──► [2a. Geometry Synthesis: tangent / remesh]
           │       generate_normals (crease angle + smoothing) ──► split/reindex via remap
           │       generate_tangents (MikkTSpace, ±w)          ──► split/reindex via remap
           │       remesh (voxel grid [4..256], Shell/Solve)   ──► triangle soup -> remap
           │
           ├──► [2b. Simplification: simplify]
           │       simplify / simplify_with_attributes / simplify_with_update / sloppy / prune / points
           │       (returns indices into original VB -> compact via vfetch!)
           │
           ▼ [3. GPU Pipeline: vcache ──► overdraw ──► vfetch ──► stripify / provoking]
           │  optimize_vertex_cache{,_strip,_fifo} (MUST precede overdraw & stripify)
           │  optimize_overdraw (hard/soft clusters within ACMR threshold)
           │  optimize_vertex_fetch{,_remap} (compacts unreferenced vertices from simplify/filter)
           │  stripify / generate_provoking_index_buffer (rotates corners; MUST precede OMM if used!)
           │  analyze_{vertex_cache,vertex_fetch,overdraw,coverage} (telemetry)
           │
           ├──► [4. Clusterization & Continuous LOD: cluster / partition / spatial / clusterlod]
           │       build_meshlets{,_scan,_flex,_spatial} ──► optimize_meshlet{,_level}
           │       compute_{cluster,meshlet,sphere}_bounds (sphere + normal cone)
           │       partition_clusters ──► spatial_sort_remap / spatial_sort_triangles / spatial_cluster_points
           │       clusterlod::build (DAG loop: partition -> lockBoundary -> simplify -> dilateBorders -> clusterize)
           │       clusterlod::build_hierarchy (per-level BVH forest via spatial_cluster_points)
           │
           ├──► [5. Opacity Micromaps: omm]
           │       opacity_map_measure ──► opacity_map_rasterize (2/4-state bird order) ──► opacity_map_compact
           │
           ▼ [6. Compression & Scene Packing: codec::{filter,vertex,index,meshlet} ──► gltfpack]
              encode_filter_{oct,quat,exp,color} ──► encode_vertex_buffer_level (0xa0/0xa1)
              encode_index_buffer (0xe0/0xe1) | encode_index_sequence (0xd0/0xd1) | encode_meshlet (headerless)
```

### 3.2 Critical Cross-Module Data-Flow Invariants & Seam Hazards

1. **Overdraw & Stripifier Ordering**: `optimize_overdraw` and `stripify` require `indices` to already be vertex-cache optimized (`optimize_vertex_cache` / `optimize_vertex_cache_strip`). Running `optimize_overdraw` on unoptimized triangle soups treats every triangle as a hard-cluster boundary.
2. **Simplification Compaction**: `simplify*`, `simplify_sloppy`, `simplify_prune`, and `simplify_points` emit indices referring to the *original* vertex buffer; callers must run `optimize_vertex_fetch{,_remap}` afterward to reclaim unused vertices.
3. **In-Place Simplification vs Prior Quantization**: `simplify_with_update` mutates `vertex_positions` and `vertex_attributes` in-place as `f32`s. Any prior quantization must occur *after* `simplify_with_update`; conversely, quantizing positions *before* `simplify` welds co-located grid vertices in `buildPositionRemap` and alters topological seam classification.
4. **Corner-Order Sensitivity (`omm` vs `meshlet` / `provoking`)**: `meshopt_optimizeMeshletLevel` (`level >= 1`) and `meshopt_generateProvokingIndexBuffer` rotate triangle corners (`abc -> bca` / `cab`). Because `opacityMapRasterize` traverses Vulkan "bird" sub-triangles anchored at corner `(uv0, uv1, uv2)`, OMM measurement/rasterization must occur *after* final triangle corner rotation (or rotate OMMs consistently).
5. **`SimplifySparse` Error Scaling**: With `SimplifyOptions::SPARSE`, `rescalePositions` runs *after* `buildSparseRemap`, so `target_error` and `result_error` are relative to the **subset's** bounding extent rather than the full mesh extent (`clusterlod` combines `SPARSE | ERROR_ABSOLUTE` to keep group errors in world space).
6. **`build_meshlets_bound` Under Flex/Spatial**: For `build_meshlets_flex` and `build_meshlets_spatial`, callers must pass **`min_triangles`** (not `max_triangles`) to `build_meshlets_bound`.
7. **Meshlet Decode Alignment & Tail Writes**:
   - `decode_meshlet` requires `vertices` and `triangles` byte lengths to be padded up to a 4-byte boundary (`align4(count * elem_size)`).
   - `decode_meshlet_raw` requires both buffers aligned to **16 bytes** (`vertex_count` rounded up to 4, `triangle_count` rounded up to 2).
8. **Vertex/Index Codec Version Defaults Across Frontends**:
   - Core C++ & Rust defaults: `vertex_version = 1`, `index_version = 1`.
   - `gltfpack` CLI pins `vertex_version = 0`, `index_version = 1` for `EXT_meshopt_compression` / `KHR_meshopt_compression` decoder compatibility.
   - JS `MeshoptEncoder` initializes `vertex_version = 1, index_version = 1`, except `encodeGltfBuffer` which defaults `version = 0`.
9. **Negative-Zero (`-0.0f`) Canonicalization**: `VertexCustomHasher` (`remap.rs`), `PositionHasher` (`simplify.rs`), and `VertexHasherF` (`tangent.rs`) map `0x8000_0000` (`-0.0f`) to `0` before hashing while comparing floats with IEEE `==`. `quantize_float` flushes `-0.0f` to `+0.0f`; `dequantize_half` preserves `-0.0f` on `0x80ff`.
10. **NaN Behavior in `quantize_unorm` / `quantize_snorm`**: C++ ternary clamping `(v >= 0) ? v : 0` turns `NaN` into `0` (unorm) or `-1` (snorm), whereas Rust `f32::clamp` propagates `NaN`. Match the C++ ternary comparisons for exact parity.

---

## 4. Bit-Exact Codec & Test-Vector Verification Checklist

### 4.1 Bit-Exactness & Precision Tiers

| Tier | Scope | Verification Standard | Notes & Known Divergences |
|---|---|---|---|
| **Tier 1: Bit-Exact** | `codec::vertex`, `codec::index`, `codec::meshlet`, `decode_filter_exp`, `encode_filter_color`, `quant::{quantize_half,dequantize_half,quantize_float,quantize_unorm,quantize_snorm}`, `remap::*`, `vfetch`, `vcache`, `overdraw`, `stripify`, `analyze_vertex_*`, `extract_meshlet_indices` | **0-byte diff** against C++ (`src/*.cpp`) across all `demo/tests.cpp` codec/quant vectors & roundtrips | SIMD paths in `vertexcodec.cpp` and `meshletcodec.cpp` are bit-exact with scalar; `decodeFilterExp` is bit-exact across scalar/SSE2/NEON/WASM. |
| **Tier 2: Bounded ULP / Geometry** | `decode_filter_{oct,quat,color}`, `encode_filter_{oct,quat,exp}`, `compute_position_exponent`, `simplify*`, `remesh`, `omm`, `tangent`, `cluster`, `partition`, `spatial`, `clusterlod` | Match C++ scalar reference within documented tolerances (`< 1e-3f` for normals/tangents, `<= target_error` / exact index equality with `-ffp-contract=off`) | **Causes of 1-ULP variance**: (a) SSE2 `_mm_rsqrt_ps`/`_mm_rcp_ps` & NEON `vrsqrteq`/`vrecpeq` estimates in `vertexfilter.cpp`; (b) `_mm_cvtps_epi32` (round-half-even) vs C++ scalar `int(x + 0.5f)` (half-away-from-zero); (c) C++ compiler FMA contraction vs Rust non-contracted `a * b + c`; (d) `libm` vs OS `math.h` in `sqrtf`/`frexpf`/`ldexpf`/`cosf`/`log2f`/`floorf`/`ceilf`. |
| **Tier 3: Excluded Reference Bugs** | `js/meshopt_decoder_reference.js` | **Do NOT use as oracle** for Vertex Channel 2 (`rot != 0`) or v0 index streams (`0xe0`/`0xd0`) | `meshopt_decoder_reference.js:171` uses right-rotate instead of left-rotate; lines 292 & 424 reject v0 streams; lines 297–298 ignore `target.byteOffset`; lacks `-1/-2/-3` bounds checks. |

### 4.2 Codec Error-Code & Bounds Verification Matrix

| Function | `-1` (Bad Header/Version) | `-2` (Truncated / Corrupt) | `-3` (Trailing / Length Mismatch) | Bounds / Fuzz Invariant |
|---|---|---|---|---|
| `decode_vertex_buffer` | `(h & 0xf0) != 0xa0` or `(h & 0x0f) > 1` | `len < 1`, `len - 1 < tail_size_pad`, short control/header/`24`-byte group limit, short literal, or `channel & 3 == 3` | Remaining bytes after all blocks `!= tail_size_pad` | All `0..exact_size` prefix truncations return `Err`; `+1` trailing byte returns `-3`; roundtrip at levels `0..=3`, v0 & v1, `len == exact` determinism. |
| `decode_index_buffer` | `(h & 0xf0) != 0xe0` or `(h & 0x0f) > 1` | `len < 1 + index_count / 3 + 16` or `data > data_safe_end` (16-byte `codeaux_table` tail) | `data != data_safe_end` after `index_count / 3` triangles | FIFOs initialized to `0xffff_ffff`; VByte capped at 5 bytes; `fecmax` = 15 (v0) / 13 (v1); `codeaux == 0` resets `next = 0`. |
| `decode_index_sequence` | `(h & 0xf0) != 0xd0` or `(h & 0x0f) > 1` | `len < 1 + index_count + 4` or `data >= data_safe_end` (4-byte zero tail) | `data != data_safe_end` after `index_count` indices | Dual baseline `last[2] = {0, 0}`; VByte capped at 5 bytes. |
| `decode_meshlet{,_raw}` | N/A (headerless) | `len < codes_size + ctrl_size + gap_size` or `data > bound` | `data != bound` after vertex & triangle loops | `vertex_count <= 256`, `triangle_count <= 256`; decoded triangles match input modulo cyclic rotation `(abc/bca/cab)`. |

### 4.3 Test & Fuzzing Port Checklist (`demo/tests.cpp` + `js/*.test.js` + `tools/*fuzz.cpp`)

`demo/tests.cpp` (`runTests()`) has **117 call sites** and **129 total test executions** (the 12 parameterized vertex tests run for both `version = 0` and `version = 1`):

1. **Codec Vectors (56 C++ executions + JS `encodeGltfBuffer`/`decodeGltfBuffer`)**:
   - Index buffer (13): `decodeIndexV0`, `decodeIndexV1`, `decodeIndexV1More`, `decodeIndexV1ThreeEdges`, `decodeIndex16`, `encodeIndexMemorySafe`, `decodeIndexMemorySafe`, `decodeIndexRejectExtraBytes`, `decodeIndexRejectMalformedHeaders`, `decodeIndexRejectInvalidVersion`, `decodeIndexMalformedVByte`, `roundtripIndexTricky`, `encodeIndexEmpty`.
   - Index sequence (8): `decodeIndexSequence`, `decodeIndexSequence16`, `encodeIndexSequenceMemorySafe`, `decodeIndexSequenceMemorySafe`, `decodeIndexSequenceRejectExtraBytes`, `decodeIndexSequenceRejectMalformedHeaders`, `decodeIndexSequenceRejectInvalidVersion`, `encodeIndexSequenceEmpty`.
   - Vertex buffer (31 executions across 19 call sites): `decodeVertexV0{,More,Mode2}`, `decodeVertexV1{,Custom,Deltas}`, version `0/1` sweeps of `{decode,encode}VertexMemorySafe`, `decodeVertexReject{ExtraBytes,MalformedHeaders}`, `decodeVertexBitGroups`, `decodeVertexBitGroupSentinels`, `decodeVertexBitGroupSentinelCount`, `decodeVertexDeltas`, `decodeVertexBitXor`, `decodeVertexLarge`, `decodeVertexSmall`, `encodeVertexEmpty`, plus `decodeVersion`.
   - Meshlet codec (4): `encodeMeshletBound`, `decodeMeshletSafety` (all 4 `{2,4} x {3,4}` layouts + `Raw` parity), `decodeMeshletBasic`, `decodeMeshletTypical`.
2. **Filter & Quantization Vectors (19 C++ executions)**:
   - Filters (15, tested at both `count = 4` and tail-unaligned `count = 3`): `decodeFilter{Oct8,Oct12,Quat12,Exp}`, `encodeFilter{Oct8,Oct12,Quat12,Exp,ExpZero,ExpOverflow,ExpZeroShared,ExpAlias,ExpClamp,Color8,Color12}`.
   - Quantization (4): `quantizeFloat`, `quantizeHalf`, `dequantizeHalf`, `computePositionExponent` (16 anchor/range cases).
3. **Geometry, Clusterizer, OMM, Simplifier, & Helpers (54 C++ executions)**:
   - Bounds/Meshlets/Partition (13): `clusterBoundsDegenerate`, `sphereBounds`, `extractMeshlet` (10-bit hash collision), `meshlets{Empty,Dense,Sparse,Flex,Max,Spatial,SpatialDeep}`, `partition{Basic,Spatial,SpatialMerge}`.
   - Indexing/Allocator/Optimizers (8): `remapCustom`, `customAllocator{,Cache}`, `emptyMesh`, `filterTriangles`, `adjacency`, `tessellation`, `provoking`.
   - Simplifier (26): `simplify`, `simplify{Stuck,SloppyStuck,SloppyLocks,PointsStuck,Flip,Scale,Degenerate,LockBorder}`, `simplifyAttr(false/true)`, `simplifyLockFlags{,Seam}`, `simplify{Sparse,ErrorAbsolute,Seam,SeamFake,SeamAttr,Debug}`, `simplifyPrune{,Cleanup,Func}`, `simplifyUpdate`, `simplifyUpdateLocked(0/Sparse)`, `simplifyFolds`.
   - OMM & Tangents/Normals (7): `opacityMap{,Rasterize0,Special}`, `tangentsBasic`, `tangentDegenerate`, `normalsBasic`, `normalsDegenerate`.
4. **JS Wrapper & Reference Parity (57 JS tests)** + **`clusterlod` (`demo/nanite.cpp`)**:
   - Port `meshopt_{decoder,encoder,simplifier,clusterizer,tangents}.test.js` semantics into `meshopt-wasm` integration tests, plus `clodBuild` DAG invariants (`clodCluster::bounds.error` monotonicity on `clodGroup::simplified`, `FLT_MAX` terminal groups, `clodLocalIndices` roundtrip, `clodBuildHierarchy` bound).
5. **Fuzz & Property Harnesses (`tools/{codecfuzz,simplifyfuzz,clusterfuzz}.cpp`, `gltf/gltfpack.cpp`)**:
   - Port `codecfuzz` (arbitrary 66-element decode + exact-tail roundtrip determinism), `simplifyfuzz` (100-vertex `[0..9]^3` random soups), `clusterfuzz` (all 4 builders + `partitionClusters`), and `gltfpack` GLB fuzzer (`LLVMFuzzerTestOneInput`) under `cargo fuzz` / `proptest` with zero panics, zero UB, and zero OOB writes.
