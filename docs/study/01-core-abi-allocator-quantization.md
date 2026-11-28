# Core C/C++ ABI, Custom Allocator Architecture, and Quantization Primitives

Study specification derived from:
- `src/meshoptimizer.h` (lines 1–52, 997–1710)
- `src/allocator.cpp` (lines 1–192)
- `src/quantization.cpp` (lines 1–127)
- `CMakeLists.txt` (lines 90–135, for shared/static ABI macro configuration)

---

## 1. Core C/C++ ABI & Build Configuration

### 1.1 ABI & Visibility Macros (`src/meshoptimizer.h:14-35`)

| Macro | Default Definition | Shared Library (`CMakeLists.txt:108-119`) | Purpose |
|---|---|---|---|
| `MESHOPTIMIZER_VERSION` | `1030` | Same | Version encoded as `major * 1000 + minor * 10 + patch` (1.3). |
| `MESHOPTIMIZER_API` | *(empty)* | Win32: `__declspec(dllexport)` (PRIVATE) / `__declspec(dllimport)` (INTERFACE). Non-Win32: `__attribute__((visibility("default")))` (PUBLIC). | Controls symbol export/import on public C API functions and `meshopt_Allocator::storage()`. |
| `MESHOPTIMIZER_ALLOC_CALLCONV` | `__cdecl` on `_MSC_VER`, *(empty)* otherwise | Same | Calling convention for `allocate`/`deallocate` function pointers passed to `meshopt_setAllocator` and stored in `meshopt_Allocator::Storage`. |
| `MESHOPTIMIZER_EXPERIMENTAL` | `MESHOPTIMIZER_API` | Cleared to empty (`""`) when `MESHOPT_STABLE_EXPORTS` is enabled in shared builds. | Marks experimental APIs (e.g., `meshopt_setAllocatorCache`, `meshopt_generateNormals`, `meshopt_remesh`) that are not ABI-stable and are hidden when `CXX_VISIBILITY_PRESET hidden` + `MESHOPT_STABLE_EXPORTS` are active. |
| `MESHOPTIMIZER_ALLOC_EXPORT` | *(undefined)* | Defined `PUBLIC` in shared builds (`CMakeLists.txt:115`). | When defined, `meshopt_Allocator::storage()` is declared `MESHOPTIMIZER_API static Storage& storage();` in the header and compiled into `allocator.cpp` so header-only C++ template wrappers share the DLL's global allocator state instead of creating a per-TU static `Storage`. |
| `MESHOPTIMIZER_NO_WRAPPERS` | *(undefined)* | *(user-defined)* | Disables the C++ template wrappers and `meshopt_IndexAdapter` (`src/meshoptimizer.h:1086, 1261`). |
| `MESHOPTIMIZER_ALLOC_NOCACHE` | Auto-defined in `src/allocator.cpp:8-10` if `__cplusplus < 201103L && !(defined(_MSC_VER) && _MSC_VER >= 1900)` | *(user-defined)* | Disables `meshopt_setAllocatorCache` and the `std::atomic` / `thread_local` cache machinery when C++11 atomics/TLS are unavailable or opted out. |

All C API functions are wrapped in `extern "C" { ... }` when `__cplusplus` is defined (`src/meshoptimizer.h:37-40, 1057-1059`).

### 1.2 `struct meshopt_Stream` (`src/meshoptimizer.h:46-51`)

```c
struct meshopt_Stream
{
    const void* data;
    size_t size;
    size_t stride;
};
```

- **Purpose**: Describes a single vertex attribute stream for multi-stream functions (`meshopt_generateVertexRemapMulti`, `meshopt_filterIndexBufferMulti`, `meshopt_generateShadowIndexBufferMulti`).
- **Preconditions**:
  - `data`: Non-null pointer to the first element of the stream (for `vertex_count > 0`).
  - `size`: Byte size of each element in the stream. Binary equivalence checks compare all `size` bytes, including any internal struct padding (callers must zero-initialize padding).
  - `stride`: Byte spacing between consecutive elements; must satisfy `stride >= size`.
  - Multi-stream APIs enforce `stream_count <= 16`.

---

## 2. Custom Allocator Architecture

### 2.1 Overview & Design Contract

Every algorithm in `meshoptimizer` allocates memory **only for temporary scratch use**. All allocations/deallocations follow a strict **LIFO (stack-like) order** within a single thread's call stack: the last pointer allocated by a `meshopt_Allocator` instance must be the first pointer deallocated.

### 2.2 `class meshopt_Allocator` (`src/meshoptimizer.h:1207-1257`)

C++-only RAII helper used internally by algorithms and `meshopt_IndexAdapter`.

- **Nested `struct Storage`**:
  ```cpp
  struct Storage
  {
      void* (MESHOPTIMIZER_ALLOC_CALLCONV* allocate)(size_t);
      void (MESHOPTIMIZER_ALLOC_CALLCONV* deallocate)(void*);
  };
  ```
- **`static Storage& storage()`**:
  - If `MESHOPTIMIZER_ALLOC_EXPORT` is defined: declared `MESHOPTIMIZER_API static Storage& storage();` in `src/meshoptimizer.h:1217` and defined in `src/allocator.cpp:123-127` with initial values `{::operator new, ::operator delete}`.
  - Otherwise: defined inline in `src/meshoptimizer.h:1219-1223` with `static Storage s = {::operator new, ::operator delete};`.
- **State**:
  - `void* blocks[24]`: Fixed-capacity stack of up to **24** active allocations per `meshopt_Allocator` instance.
  - `size_t count`: Number of currently live allocations (initialized to `0`).
- **Methods**:
  - `meshopt_Allocator()`: Zero-initializes `blocks` and sets `count = 0`.
  - `~meshopt_Allocator()`: Deallocates all remaining live blocks in reverse (LIFO) order: `for (size_t i = count; i > 0; --i) storage().deallocate(blocks[i - 1]);`.
  - `template <typename T> T* allocate(size_t size)`:
    - Asserts `count < 24` (`sizeof(blocks) / sizeof(blocks[0])`).
    - Overflow guard: computes byte size as `size > size_t(-1) / sizeof(T) ? size_t(-1) : size * sizeof(T)` (saturates to `SIZE_MAX` on overflow so the underlying allocator rejects it rather than wrapping around to a small allocation).
    - Calls `storage().allocate(...)`, pushes `result` onto `blocks[count++]`, and returns `static_cast<T*>(result)`.
  - `void deallocate(void* ptr)`:
    - Asserts `count > 0 && blocks[count - 1] == ptr` (strict LIFO enforcement).
    - Calls `storage().deallocate(ptr)` and decrements `count--`.

### 2.3 `meshopt_setAllocator` (`src/meshoptimizer.h:1044`, `src/allocator.cpp:130-141`)

```c
MESHOPTIMIZER_API void meshopt_setAllocator(
    void* (MESHOPTIMIZER_ALLOC_CALLCONV* allocate)(size_t),
    void (MESHOPTIMIZER_ALLOC_CALLCONV* deallocate)(void*));
```

- **Preconditions**:
  - `allocate != NULL && deallocate != NULL` (asserted).
  - If allocator cache is enabled (`!defined(MESHOPTIMIZER_ALLOC_NOCACHE)`), `meshopt::gCache.data == NULL` is asserted: changing callbacks while the cache is active is prohibited (caller must disable the cache via `meshopt_setAllocatorCache(0, 0)` first).
  - **Not thread-safe**: Must not be called concurrently with any other `meshopt_*` function.
- **Behavior**: Updates `meshopt_Allocator::storage().allocate` and `.deallocate`.

### 2.4 `meshopt_setAllocatorCache` & Thread-Local Block Pool (`src/meshoptimizer.h:1055`, `src/allocator.cpp:16-120, 143-192`)

```c
MESHOPTIMIZER_EXPERIMENTAL void meshopt_setAllocatorCache(size_t block_count, size_t block_size);
```

When `MESHOPTIMIZER_ALLOC_NOCACHE` is not defined, `allocator.cpp` provides a 64-slot lock-free block pool feeding per-thread bump allocators:

- **`meshopt::GlobalCache`** (`alignas(128) static GlobalCache gCache = {}`):
  - `std::atomic<uint64_t> blocks`: Bitmask of available blocks (bit `i == 1` means block `i` is free).
  - `char padding[120]`: Separates the atomic `blocks` word from read-only metadata to prevent false sharing across CPU cache lines.
  - `void* data`: Base pointer of the contiguous backing buffer.
  - `size_t data_size`: Total byte size of the backing buffer.
  - `size_t block_size`: 16-byte-aligned size of each block.
  - `uint64_t all_blocks`: Bitmask of all configured blocks (`(block_count >= 64) ? ~0ull : (1ull << block_count) - 1`).
  - `meshopt_Allocator::Storage fallback`: Saved underlying `allocate`/`deallocate` callbacks used both for allocations that don't fit in the cache and to free `gCache.data` when the cache is torn down.
- **`meshopt::LocalCache`** (`thread_local static LocalCache gCacheLocal`):
  - `void* block`: Currently owned block base pointer (`NULL` when no block is held).
  - `size_t offset`: Current bump offset within `block` (always 16-byte aligned).
  - `uint64_t block_mask`: Single-bit mask of the last acquired block (retained after release as a cache-affinity hint).
- **`meshopt::cacheIndex(uint64_t mask)`** (`src/allocator.cpp:42-48`):
  - Counts shifts until `mask == 0` to compute the 0-based bit index (returns `-1` if `mask == 0`).
- **`meshopt::cacheAllocate(size_t size)`** (`src/allocator.cpp:50-92`):
  1. If `local.block == NULL && size < global.block_size && global.blocks.load(relaxed) != 0`:
     - CAS loop (`compare_exchange_weak` with `acquire` on success, `relaxed` on failure) tries to claim a bit from `global.blocks`.
     - Prefers `local.block_mask` if still available (`(blocks & local.block_mask)`), otherwise takes the lowest set bit (`blocks & (0 - blocks)`).
     - On success, sets `local.block = (char*)global.data + index * global.block_size` and `local.block_mask = mask`.
  2. If `local.block && size < global.block_size && local.offset < global.block_size - size`:
     - Note strict `<`: an allocation whose size equals `global.block_size` or exhausts `local.offset + size == global.block_size` falls through to `fallback`.
     - Returns `(char*)local.block + local.offset`.
     - Advances `local.offset += size ? size : 1` (ensuring 0-byte allocations get distinct pointers) and rounds up to 16-byte alignment: `local.offset = (local.offset + 15) & ~size_t(15)`.
  3. Otherwise calls `global.fallback.allocate(size)`.
- **`meshopt::cacheDeallocate(void* ptr)`** (`src/allocator.cpp:94-117`):
  - If `global.data && ptr >= global.data && ptr < (char*)global.data + global.data_size`:
    - Asserts `local.block && ptr >= local.block && ptr < (char*)local.block + local.offset` (verifies thread-local LIFO order).
    - Rewinds `local.offset = (char*)ptr - (char*)local.block`.
    - If `local.offset == 0`, releases the block back to the pool via `global.blocks.fetch_or(local.block_mask, std::memory_order_release)` and sets `local.block = NULL` (keeping `local.block_mask` for affinity).
  - Otherwise calls `global.fallback.deallocate(ptr)`.
- **`meshopt_setAllocatorCache(size_t block_count, size_t block_size)`** (`src/allocator.cpp:144-191`):
  - Preconditions: `block_count <= 64`; `block_count == 0 || block_size >= 16`; must not run concurrently with any `meshopt_*` function.
  - Teardown of prior cache (if `gCache.data != NULL`): asserts `gCache.blocks.load() == gCache.all_blocks` (all blocks returned), calls `gCache.fallback.deallocate(gCache.data)`, resets `gCache` fields to zero/null, and restores `meshopt_Allocator::storage() = gCache.fallback`.
  - Truncates `block_size &= ~size_t(15)`.
  - If `block_count && block_size`:
    - Computes `data_size = block_count > size_t(-1) / block_size ? size_t(-1) : block_count * block_size`.
    - Allocates `gCache.data = allocator.allocate(data_size)`. If allocation returns `NULL`, returns silently leaving the cache disabled.
    - Initializes `gCache` metadata, saves `gCache.fallback = allocator`, and installs `cacheAllocate` / `cacheDeallocate` into `meshopt_Allocator::storage()`.

---

## 3. C++ Template Wrappers & `meshopt_IndexAdapter`

Enabled when `__cplusplus` is defined and `MESHOPTIMIZER_NO_WRAPPERS` is **not** defined (`src/meshoptimizer.h:1086-1178, 1261-1710`).

### 3.1 `meshopt_IndexAdapter<T, bool ZeroCopy = sizeof(T) == sizeof(unsigned int)>` (`src/meshoptimizer.h:1262-1309`)

Bridges arbitrary user index types `T` (e.g., `uint16_t`, `uint8_t`, `uint32_t`, `int`) to the C API's `unsigned int*` buffers:

- **Zero-copy specialization (`ZeroCopy == true`, `sizeof(T) == 4`)**:
  - `unsigned int* data;`
  - Constructor `meshopt_IndexAdapter(T* result, const T* input, size_t)` sets `data = reinterpret_cast<unsigned int*>(result ? result : const_cast<T*>(input))`.
  - No heap allocation, no destructor work.
- **Converting specialization (`ZeroCopy == false`, `sizeof(T) != 4`)**:
  - `T* result; unsigned int* data; size_t count;`
  - Constructor `meshopt_IndexAdapter(T* result_, const T* input, size_t count_)`:
    - Computes `size = count > size_t(-1) / sizeof(unsigned int) ? size_t(-1) : count * sizeof(unsigned int)`.
    - Allocates `data` directly via `meshopt_Allocator::storage().allocate(size)` (note: bypasses `meshopt_Allocator` 24-block limit, still uses `Storage` + cache).
    - If `input != NULL`, widens each element: `data[i] = input[i]`.
  - Destructor `~meshopt_IndexAdapter()`:
    - If `result != NULL`, narrows each element back: `result[i] = T(data[i])`.
    - Calls `meshopt_Allocator::storage().deallocate(data)`.
  - **LIFO ordering note**: When a wrapper declares `in` then `out`, `out` is constructed second and destroyed first, maintaining strict LIFO order with `meshopt_Allocator::storage()`.

### 3.2 Complete Inventory of C++ Template & Inline Wrappers (`src/meshoptimizer.h:1087-1177, 1311-1709`)

1. **Index-adapting `IndexAdapter<T>` wrappers**:
   - `meshopt_generateVertexRemap<T>`: `in(NULL, indices, indices ? index_count : 0)`
   - `meshopt_generateVertexRemapMulti<T>`: `in(NULL, indices, indices ? index_count : 0)`
   - `meshopt_generateVertexRemapCustom<F>` (`const unsigned int*` + callable `F`): wraps `F` via `Call::compare(void*, unsigned int, unsigned int)` returning `(*static_cast<F*>(context))(lhs, rhs) ? 1 : 0`
   - `meshopt_generateVertexRemapCustom<T, F>` (`const T*` + callable `F`): `in` adapter + `Call::compare` trampoline
   - `meshopt_remapIndexBuffer<T>`: `in` (`indices ? index_count : 0`), `out` (`index_count`)
   - `meshopt_filterIndexBuffer<T>`: `in`, `out` (`index_count`)
   - `meshopt_filterIndexBufferMulti<T>`: `in`, `out` (`index_count`)
   - `meshopt_generateShadowIndexBuffer<T>`: `in`, `out` (`index_count`)
   - `meshopt_generateShadowIndexBufferMulti<T>`: `in`, `out` (`index_count`)
   - `meshopt_generateAdjacencyIndexBuffer<T>`: `in`, `out` (`index_count * 2`)
   - `meshopt_generateTessellationIndexBuffer<T>`: `in`, `out` (`index_count * 4`)
   - `meshopt_generateProvokingIndexBuffer<T>`: `in`, `out` (`index_count`), additionally asserts `bound == 0 || size_t(T(bound - 1)) == bound - 1` where `bound = vertex_count + (index_count / 3)`
   - `meshopt_optimizeVertexCache<T>`: `in`, `out` (`index_count`)
   - `meshopt_optimizeVertexCacheStrip<T>`: `in`, `out` (`index_count`)
   - `meshopt_optimizeVertexCacheFifo<T>`: `in`, `out` (`index_count`)
   - `meshopt_optimizeOverdraw<T>`: `in`, `out` (`index_count`)
   - `meshopt_optimizeVertexFetchRemap<T>`: `in`
   - `meshopt_optimizeVertexFetch<T>`: in-place `inout(indices, indices, index_count)`
   - `meshopt_encodeIndexBuffer<T>`: `in`
   - `meshopt_encodeIndexSequence<T>`: `in`
   - `meshopt_simplify<T>` (default `options = 0, result_error = NULL`): `in`, `out` (`index_count`)
   - `meshopt_simplifyWithAttributes<T>` (default `options = 0, result_error = NULL`): `in`, `out` (`index_count`)
   - `meshopt_simplifyWithUpdate<T>` (default `options = 0, result_error = NULL`): in-place `inout(indices, indices, index_count)`
   - `meshopt_simplifySloppy<T>` (9-arg overload without `vertex_lock`, default `result_error = NULL`): `in`, `out`, passes `NULL` for `vertex_lock`
   - `meshopt_simplifySloppy<T>` (10-arg overload with `vertex_lock`, default `result_error = NULL`): `in`, `out`
   - `meshopt_simplifyPrune<T>`: `in`, `out` (`index_count`)
   - `meshopt_stripify<T>`: `in`, `out` (`(index_count / 3) * 5`), casts `unsigned(restart_index)`
   - `meshopt_unstripify<T>`: `in`, `out` (`index_count == 0 ? 0 : (index_count - 2) * 3`), casts `unsigned(restart_index)`
   - `meshopt_analyzeVertexCache<T>`: `in`
   - `meshopt_analyzeVertexFetch<T>`: `in`
   - `meshopt_analyzeOverdraw<T>`: `in`
   - `meshopt_analyzeCoverage<T>`: `in`
   - `meshopt_buildMeshlets<T>`: `in`
   - `meshopt_buildMeshletsScan<T>`: `in`
   - `meshopt_buildMeshletsFlex<T>`: `in`
   - `meshopt_buildMeshletsSpatial<T>`: `in`
   - `meshopt_computeClusterBounds<T>`: `in`
   - `meshopt_partitionClusters<T>`: `in` (`total_index_count`)
   - `meshopt_spatialSortTriangles<T>`: `in`, `out` (`index_count`)
   - `meshopt_generateTangents<T>` (default `options = 0`): `in` (`indices ? index_count : 0`)
   - `meshopt_generateNormals<T>` (default `smoothing = 0.f`): `in` (`indices ? index_count : 0`)
   - `meshopt_remesh<T>` (default `options = 0`): `in`

2. **Direct size-checked decoding & convenience wrappers (no `IndexAdapter` allocation)**:
   - `meshopt_decodeIndexBuffer<T>`: compile-time negative-array-size check `sizeof(T) == 2 || sizeof(T) == 4`, forwards `sizeof(T)` as `index_size`.
   - `meshopt_decodeIndexSequence<T>`: compile-time check `sizeof(T) == 2 || sizeof(T) == 4`, forwards `sizeof(T)` as `index_size`.
   - `meshopt_decodeMeshlet<V, T>`: compile-time check `(sizeof(V) == 2 || sizeof(V) == 4) && (sizeof(T) == 1 || sizeof(T) == 4)`, forwards `sizeof(V)` as `vertex_size` and `sizeof(T) == 1 ? 3 : 4` as `triangle_size`.
   - `meshopt_encodeVertexBufferLevel` (non-template inline overload): forwards `(buffer, buffer_size, vertices, vertex_count, vertex_size, level, -1)`.

---

## 4. Quantization Primitives

### 4.1 `meshopt_quantizeHalf` (`src/meshoptimizer.h:1003`, `src/quantization.cpp:14-35`)

- **Signature**: `unsigned short meshopt_quantizeHalf(float v)`
- **Bit-level algorithm**:
  - Reinterprets `v` as 32-bit unsigned integer `ui` via `union FloatBits { float f; unsigned int ui; }`.
  - Extracts sign `s = (ui >> 16) & 0x8000` and unsigned exponent+mantissa `em = ui & 0x7fffffff`.
  - Re-biases exponent from fp32 bias 127 to fp16 bias 15 (`127 - 15 = 112`) and rounds to nearest (ties away from zero in magnitude):
    `int h = (em - (112 << 23) + (1 << 12)) >> 13;`
  - **Underflow / denormals**: `em < (113 << 23)` (fp32 exponent `< 113`, i.e., `|v| < 2^-14`) -> `h = 0`. Flushes all fp16 denormals to signed zero (`s | 0`).
  - **Overflow**: `em >= (143 << 23)` (fp32 exponent `>= 143`, i.e., `|v| >= 2^16 = 65536`) -> `h = 0x7c00` (`+-inf`). Note that values in `[65520, 65536)` have `em` with `exp = 142` and mantissa `>= 0x7ff000`, so adding `(1 << 12)` carries into exponent `143`, producing `(31 << 10) = 0x7c00` (`+-inf`).
  - **NaN**: `em > (255 << 23)` -> `h = 0x7e00`. Converts all sNaN and qNaN values to canonical quiet NaN (`s | 0x7e00`), preserving the sign bit.
  - **Returns**: `(unsigned short)(s | h)`.
- **Contract**: Representable normal magnitude range `[6e-5; 65504]`, max relative reconstruction error `5e-4`.

### 4.2 `meshopt_dequantizeHalf` (`src/meshoptimizer.h:1016`, `src/quantization.cpp:60-78`)

- **Signature**: `float meshopt_dequantizeHalf(unsigned short h)`
- **Bit-level algorithm**:
  - Extracts sign `s = unsigned(h & 0x8000) << 16` and `em = h & 0x7fff`.
  - Re-biases exponent and shifts mantissa: `int r = (em + (112 << 10)) << 13;`.
  - **Denormals / zero**: `em < (1 << 10)` -> `r = 0` (flushes fp16 denormals to signed zero `s | 0`).
  - **Inf / NaN**: `em >= (31 << 10)` -> `r += (112 << 23)`. Because `112 << 23` was already applied once, adding it a second time maps fp16 exponent `31` to `31 + 112 + 112 = 255` (fp32 Inf/NaN exponent) while preserving the 10-bit NaN payload shifted left by 13 bits.
  - **Returns**: `FloatBits { ui = s | r }.f`.

### 4.3 `meshopt_quantizeFloat` (`src/meshoptimizer.h:1010`, `src/quantization.cpp:37-58`)

- **Signature**: `float meshopt_quantizeFloat(float v, int N)`
- **Preconditions**: `assert(N >= 0 && N <= 23)` in `src/quantization.cpp:39` (header comment at `src/meshoptimizer.h:1008` states `1..23`, but `N = 0` is accepted by the implementation and keeps 0 explicit mantissa bits).
- **Bit-level algorithm**:
  - `mask = (1 << (23 - N)) - 1`, `round = (1 << (23 - N)) >> 1` (for `N = 23`, `mask = 0`, `round = 0`).
  - `e = ui & 0x7f800000` (fp32 exponent bits).
  - `rui = (ui + round) & ~mask` (rounds magnitude to nearest, ties away from zero; mantissa carry can increment the exponent, potentially turning large finite values near `FLT_MAX` into `+-inf`).
  - **Inf / NaN**: `e == 0x7f800000` -> `ui` is preserved untouched (avoids NaN payload overflow wrapping into `-0`).
  - **Zero / Denormals**: `e == 0` -> `ui = 0`. Flushes all fp32 denormals **and `-0.0f`** to `+0.0f` (`0x00000000`).

### 4.4 `meshopt_computePositionExponent` (`src/meshoptimizer.h:1033`, `src/quantization.cpp:80-127`)

- **Signature**: `int meshopt_computePositionExponent(const float* minv, const float* maxv, int min_exp, int max_bits)`
- **Preconditions**:
  - `minv`, `maxv`: non-null pointers to 3-element `float` arrays (AABB min/max).
  - `assert(min_exp >= -126)`
  - `assert(max_bits >= 2 && max_bits <= 24)`
- **Algorithm**:
  1. Initializes `int exp = min_exp`.
  2. Finds `maxc = max_{k=0..2}(fabsf(minv[k]), fabsf(maxv[k]))`.
  3. Decomposes `maxc_fr = frexpf(maxc, &maxc_exp)` (`maxc = maxc_fr * 2^maxc_exp`, `maxc_fr` in `[0.5, 1.0)` or `0`).
  4. Computes `maxc_off = 23 - (maxc_fr >= 1.f - FLT_EPSILON / 2)`: reserves 1 sign bit for a 24-bit signed integer grid, plus 1 extra exponent step in the corner case where `maxc_fr` is at `1.0 - FLT_EPSILON/2` and rounding could push the exponent up by 1.
  5. Clamps `exp = max(exp, maxc_exp - maxc_off)`.
  6. Computes `scale = ldexpf(1.f, -exp)` (`2^-exp`) and conservative quantized range across all 3 axes:
     `range = max_{k=0..2}(ceilf(maxv[k] * scale) - floorf(minv[k] * scale))`.
  7. Decomposes `range_fr = frexpf(range, &range_exp)`.
  8. If `range_exp > max_bits`, increments `exp += range_exp - max_bits`.
  9. Boundary guard: if `range_exp > max_bits && range_fr >= 1.f - 1.f / float((1 << max_bits) - 1)`, increments `exp += 1` so rounding cannot overflow `max_bits` unsigned offset bits.
- **Usage**: Caller quantizes positions via `scale = pow(2, exp)` (`ldexpf(1.f, exp)`), `iv = int(round(v / scale))`.

### 4.5 `meshopt_quantizeUnorm` & `meshopt_quantizeSnorm` (`src/meshoptimizer.h:1068, 1075, 1182-1202`)

Available as inline C++ functions only (`#ifdef __cplusplus`):

- **`inline int meshopt_quantizeUnorm(float v, int N)`**:
  - `scale = float((1 << N) - 1)`
  - Clamps `v` to `[0, 1]` via `v = (v >= 0) ? v : 0; v = (v <= 1) ? v : 1;` (note: `NaN` evaluates `NaN >= 0` as false -> becomes `0`).
  - Returns `int(v * scale + 0.5f)` (range `[0, 2^N - 1]`, max error `1 / 2^(N+1)`).
- **`inline int meshopt_quantizeSnorm(float v, int N)`**:
  - `scale = float((1 << (N - 1)) - 1)`
  - Computes `round = (v >= 0 ? 0.5f : -0.5f)` **before** clamping.
  - Clamps `v` to `[-1, +1]` via `v = (v >= -1) ? v : -1; v = (v <= +1) ? v : +1;` (note: `NaN` yields `round = -0.5f` and clamps to `-1`, returning `int(-scale - 0.5f)`).
  - Returns `int(v * scale + round)` (range `[-(2^(N-1)-1), +(2^(N-1)-1)]`, max error `1 / 2^N`).

---

## 5. Rust Port Mapping Notes

### 5.1 ABI & Slice APIs
- Replace raw `(pointer, count)` pairs with Rust slices (`&[T]`, `&mut [T]`).
- Replace `meshopt_Stream` with a safe struct:
  ```rust
  pub struct VertexStream<'a> {
      pub data: &'a [u8],
      pub size: usize,
      pub stride: usize,
  }
  ```
  Validate `stride >= size`, `data.len() >= (vertex_count - 1) * stride + size` (when `vertex_count > 0`), and `streams.len() <= 16` up front (returning `Result` or panicking consistently).
- No `MESHOPTIMIZER_API` / `MESHOPTIMIZER_ALLOC_EXPORT` / `__cdecl` is needed in pure Rust; if a C-ABI crate (`meshopt-ffi`) is layered on top, it can expose `extern "C"` shims.

### 5.2 Generics for Index Types (`meshopt_IndexAdapter` equivalent)
- Define a sealed `Index` trait implemented for `u16` and `u32` (and optionally `u8` if needed for meshlet triangles):
  - `fn to_u32(self) -> u32`
  - `fn from_u32(v: u32) -> Self`
- For read-only index inputs, use `Cow<'a, [u32]>` or an enum `IndexSlice<'a>(&'a [u32], Vec<u32>)`:
  - When `TypeId::of::<T>() == TypeId::of::<u32>()` (or `size_of::<T>() == 4` with safe slice transmutation via `bytemuck::cast_slice`), borrow zero-copy `&[u32]`.
  - Otherwise widen into a scratch `Vec<u32>` (or scratch allocator buffer).
- For mutable / output index buffers (`&mut [T]`), use a RAII guard that borrows `&mut [u32]` when `size_of::<T>() == 4`, or allocates a `Vec<u32>` and narrows back to `&mut [T]` on completion/drop.
- For `decode_index_buffer<T: Index>` / `decode_index_sequence<T: Index>` / `decode_meshlet<V, T>`, enforce valid sizes (`size_of::<T>() == 2 || size_of::<T>() == 4`, etc.) at compile time via `const { assert!(...) }`.

### 5.3 Scratch Allocator Design
- Pure Rust should **avoid** global mutable allocator function pointers (`meshopt_setAllocator`) and `thread_local` global caches (`meshopt_setAllocatorCache`) in the core safe API.
- Instead, pass an explicit `&mut Scratch` / arena context (e.g., `bumpalo::Bump` or a custom `ScratchPool` holding reusable `Vec<u8>`/`[u8]` blocks) to `_with_scratch` variants, while default top-level functions use a local `ScratchPool` or `Vec`.
- If exact parity with the 64-block cache is desired for high-concurrency workloads, a `ScratchPool` using `std::sync::atomic::AtomicU64` + `thread_local!` can mirror `GlobalCache`/`LocalCache` safely using `NonNull<u8>` slices without exposing unsafe global callback pointers.

### 5.4 Quantization Primitives
- `quantize_half(v: f32) -> u16` and `dequantize_half(h: u16) -> f32`: port directly using `v.to_bits()` and `f32::from_bits(...)` with `wrapping_add`/`wrapping_sub` on `u32`/`i32` to avoid UB from signed integer overflow in C++.
- `quantize_float(v: f32, n: u32) -> f32`: assert `n <= 23`, use `v.to_bits()`, `wrapping_add`, and `f32::from_bits`. Note that `-0.0f32` flushes to `+0.0f32`.
- `compute_position_exponent(minv: [f32; 3], maxv: [f32; 3], min_exp: i32, max_bits: u32) -> i32`: use `libm::frexpf` and `libm::ldexpf` (or `no_std`-compatible bit extraction) so `frexpf`/`ldexpf` match C `math.h` semantics exactly, including `f32::EPSILON / 2.0`.
- `quantize_unorm(v: f32, n: u32) -> i32` and `quantize_snorm(v: f32, n: u32) -> i32`: mark `#[inline]`, use `v.clamp(...)` carefully—note that in Rust `f32::clamp(0.0, 1.0)` returns `NaN` for `NaN`, whereas C++ `(v >= 0) ? v : 0` returns `0.0` for `NaN`! Replicate C++ ternary comparisons (`if v >= 0.0 { v } else { 0.0 }`) if exact `NaN` parity is required.
