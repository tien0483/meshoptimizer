# Indexing, Remapping, Filtering, GPU Optimizers, Stripifier, Rasterizer, and Analyzers

Study specification derived from:
- `src/meshoptimizer.h` (lines 46–260, 617–696, 1086–1157)
- `src/indexgenerator.cpp` (lines 1–825)
- `src/vcacheoptimizer.cpp` (lines 1–467)
- `src/overdrawoptimizer.cpp` (lines 1–333)
- `src/vfetchoptimizer.cpp` (lines 1–71)
- `src/stripifier.cpp` (lines 1–326)
- `src/indexanalyzer.cpp` (lines 1–125)
- `src/rasterizer.cpp` (lines 1–289)

---

## 1. Indexing, Remapping & Filtering (`src/indexgenerator.cpp`)

### 1.1 Shared Hashing & Open-Addressing Infrastructure (`src/indexgenerator.cpp:14–257`)

All deduplication and adjacency/tessellation edge lookups in `indexgenerator.cpp` share a single open-addressed hash table pattern:

- **`hashBuckets(size_t count)`** (`src/indexgenerator.cpp:201–208`):
  Computes the smallest power of two `buckets >= count + count / 4` (enforcing a maximum load factor of `<= 80%`).
- **`hashLookup(T* table, size_t buckets, const Hash& hash, const T& key, const T& empty)`** (`src/indexgenerator.cpp:210–235`):
  - Requires `buckets > 0` and power-of-two `buckets`.
  - Computes initial slot `bucket = hash.hash(key) & (buckets - 1)`.
  - Probes with **quadratic probing**: `bucket = (bucket + probe + 1) & hashmod` for `probe = 0..hashmod`.
  - Returns `&item` on first `item == empty` or `hash.equal(item, key)`.
- **`hashUpdate(unsigned int h, const unsigned char* key, size_t len)`** (`src/indexgenerator.cpp:14–44`):
  MurmurHash2-style 32-bit block mixer (`m = 0x5bd1e995`, `r = 24`) processing 4-byte chunks via `memcpy`, followed by a 1–3 byte tail mix `h ^= key[0] | (key[len / 2] << 8) | (key[len - 1] << 16)`.
- **Hashers**:
  - `VertexHasher` (`lines 46–61`): Hashes and `memcmp`-compares `vertex_size` bytes at `vertices + index * vertex_stride`.
  - `VertexStreamHasher` (`lines 63–96`): Chains `hashUpdate` across `stream_count` `meshopt_Stream` entries and `memcmp`-compares each stream's `size` bytes.
  - `VertexCustomHasher` (`lines 98–136`): Reads `float3` position as `unsigned int[3]`, normalizes `-0.0f` (`0x80000000`) to `+0.0f` (`0`), scrambles `x ^= x >> 17`, and applies Teschner spatial hashing (`(x * 73856093) ^ (y * 19349663) ^ (z * 83492791)`). Equality checks `lp[0..2] == rp[0..2]` (IEEE-754 float equality) and then invokes `callback(context, lhs, rhs)` if non-null.
  - `TriangleKey` & `TriangleKeyHasher` (`lines 138–160`): 3-tuple `{a, b, c}` hashed with the same Teschner primes.
  - `EdgeHasher` (`lines 162–199`): Hashes/compares packed 64-bit directed edges `((uint64_t)e0 << 32) | e1` through a position `remap[]` table using the MurmurHash64B finalizer, enabling edge matching across split attribute wedges that share positions.
- **`buildPositionRemap`** (`lines 237–257`): Maps each vertex `0..vertex_count-1` to the first vertex index with identical `float3` bytes (binary `memcmp` over `3 * sizeof(float)`).

### 1.2 Vertex Remapping & Buffer Reindexing

| API | Input / Output | Algorithm & Preconditions | Source |
|---|---|---|---|
| `meshopt_generateVertexRemap` | `destination[vertex_count]`, `indices` (nullable), `vertices` (`vertex_count * vertex_size`) | Allocates `table` (`hashBuckets(vertex_count)`), initializes `destination` to `~0u`. Iterates `i = 0..index_count-1` (`index = indices ? indices[i] : i`). Skips if `remap[index] != ~0u`; otherwise inserts into hash table with `VertexHasher` and assigns `next_vertex++` on miss or `remap[*entry]` on hit. Returns `unique_vertex_count`. Requires `vertex_size in [1, 256]`, `indices || index_count == vertex_count`. | `src/meshoptimizer.h:62`, `src/indexgenerator.cpp:398–409` |
| `meshopt_generateVertexRemapMulti` | `destination[vertex_count]`, `indices` (nullable), `streams[stream_count]` | Same `generateVertexRemap` template with `VertexStreamHasher`. Requires `stream_count in [1, 16]`, each `size in [1, 256]`, `size <= stride`. | `src/meshoptimizer.h:75`, `src/indexgenerator.cpp:411–428` |
| `meshopt_generateVertexRemapCustom` | `destination[vertex_count]`, `indices` (nullable), `vertex_positions`, `callback(ctx, a, b)` (nullable) | Same `generateVertexRemap` template with `VertexCustomHasher`. Requires `vertex_positions_stride in [12, 256]` and divisible by `sizeof(float)`. | `src/meshoptimizer.h:88`, `src/indexgenerator.cpp:430–442` |
| `meshopt_remapVertexBuffer` | `destination[unique_count * vertex_size]`, `vertices[vertex_count * vertex_size]`, `remap[vertex_count]` | If `destination == vertices`, copies `vertices` to a temporary buffer first. Iterates `i = 0..vertex_count-1`; if `remap[i] != ~0u`, copies `vertex_size` bytes from `vertices[i]` to `destination[remap[i]]`. Dispatches `remapVertices<BlockSize>` for `BlockSize` in `{4, 8, 12, 16, 0}` so small fixed sizes inline `memcpy`. | `src/meshoptimizer.h:96`, `src/indexgenerator.cpp:444–478` |
| `meshopt_remapIndexBuffer` | `destination[index_count]`, `indices` (nullable), `remap[vertex_count]` | Linear pass: `destination[i] = remap[indices ? indices[i] : i]`. Asserts `remap[index] != ~0u`. Supports `destination == indices`. | `src/meshoptimizer.h:104`, `src/indexgenerator.cpp:480–489` |

### 1.3 Index Filtering, Shadow Buffers & Position Remap

- **`meshopt_filterIndexBuffer`** (`src/meshoptimizer.h:114`, `src/indexgenerator.cpp:491–506`) and **`meshopt_filterIndexBufferMulti`** (`src/meshoptimizer.h:125`, `src/indexgenerator.cpp:508–528`):
  1. Computes `remap[vertex_count]` via `generateVertexRemap` using `VertexHasher` (first `vertex_size` bytes with `vertex_stride`) or `VertexStreamHasher`.
  2. Calls internal `filterIndexBuffer` (`lines 339–394`):
     - Allocates `TriangleKey` hash table (`hashBuckets(index_count / 3)`).
     - For each triangle `(a, b, c)`, resolves `(ra, rb, rc) = (remap[a], remap[b], remap[c])`.
     - **Degenerate check**: drops triangle if `ra == rb || ra == rc || rb == rc`.
     - **Winding-preserving canonicalization**: rotates `abc` (`abc -> bca` or `abc -> cab`) so the smallest remapped index is first. Opposite-winding triangles (e.g., `(0, 1, 2)` vs `(0, 2, 1)`) produce distinct keys and are preserved for double-sided geometry.
     - **Duplicate check**: inserts `TriangleKey{ra, rb, rc}` into hash table; drops if already present, else writes original `(a, b, c)` to `destination` and advances `write += 3`.
  - Returns the new index count (`<= index_count`).
- **`meshopt_generateShadowIndexBuffer`** (`src/meshoptimizer.h:135`, `src/indexgenerator.cpp:530–542`) and **`meshopt_generateShadowIndexBufferMulti`** (`src/meshoptimizer.h:146`, `src/indexgenerator.cpp:544–561`):
  - Calls `generateShadowBuffer` (`lines 310–337`): maps each referenced vertex to the **first original vertex index** with identical subset attributes (using `VertexHasher` or `VertexStreamHasher`) and writes `destination[i] = remap[indices[i]]`.
  - Unlike `generateVertexRemap`, this preserves original vertex buffer indices so Z pre-pass / shadowmap rendering can reuse the main vertex buffer without creating a second vertex buffer.
- **`meshopt_generatePositionRemap`** (`src/meshoptimizer.h:156`, `src/indexgenerator.cpp:563–586`):
  - Maps all `vertex_count` vertices with equal `float3` positions (via `VertexCustomHasher` with `callback = NULL`) to the first existing vertex index with that position (`destination[i] = *entry`). Useful for position-only connectivity and shadow rendering.

### 1.4 Topology-Derived & Visibility Index Buffers

- **`meshopt_generateAdjacencyIndexBuffer`** (`src/meshoptimizer.h:169`, `src/indexgenerator.cpp:588–657`):
  - Output size: `index_count * 2` (6 indices per input triangle).
  - Builds `remap[vertex_count]` via `buildPositionRemap`.
  - Inserts all directed edges `(i0, i1)` into `edge_table` (`hashBuckets(index_count)`) using `EdgeHasher{remap}` and records the opposite vertex `i2` in `edge_vertex_table`.
  - For each triangle edge `(i0, i1)`, looks up the opposite directed edge `(i1, i0)`. Emits `[i0, opp_vertex]` for each of the 3 edges (`0,2,4` = triangle corners; `1,3,5` = adjacent vertices, falling back to `i0` on boundary edges).
- **`meshopt_generateTessellationIndexBuffer`** (`src/meshoptimizer.h:185`, `src/indexgenerator.cpp:659–729`):
  - Output size: `index_count * 4` (12 indices per input triangle for PN-AEN tessellation).
  - Builds `remap` via `buildPositionRemap` and `edge_table` via `EdgeHasher{remap}`.
  - For each triangle, emits:
    - `[0..2]`: original corners `i0`
    - `[3..8]`: opposing edge endpoints `(oppe & 0xffffffff, oppe >> 32)` for edges `(0,1)`, `(1,2)`, `(2,0)` (falls back to `((uint64_t)i1 << 32) | i0` on borders)
    - `[9..11]`: dominant vertex indices `remap[i0]` for corners `0, 1, 2`.
- **`meshopt_generateProvokingIndexBuffer`** (`src/meshoptimizer.h:198`, `src/indexgenerator.cpp:731–825`):
  - Produces a new index buffer `destination[index_count]` and `reorder[<= vertex_count + index_count / 3]` table for visibility-buffer rendering where each triangle's provoking vertex (slot 0) equals `primitive_id`.
  - **Pass 1 (`lines 756–801`)**: Tracks 8-bit `valence[vertex_count]` and `remap[vertex_count]`. For each triangle `(a, b, c)`, rotates (`abc -> bca` or `abc -> cab`) to pick an unseen (`remap[v] == ~0u`) corner with minimum remaining `valence` as the provoking vertex `a` (reducing the chance future triangles have all 3 vertices already used). Assigns `newidx = reorder_offset`, sets `remap[a] = newidx` if unseen, appends `reorder[reorder_offset++] = a`, writes `(newidx, b, c)` to `destination`, and decrements `valence` of `a, b, c`.
  - **Pass 2 (`lines 804–821`)**: Iterates non-provoking slots (`i = 1, 2, 4, 5, ...` via `step ^= 3`). If `remap[index] == ~0u`, allocates a clone in `reorder` and records `remap[index] = newidx`; writes `destination[i] = remap[index]`.
  - Returns `reorder_offset` (the compacted `reorder` table length).

---

## 2. Vertex Cache Optimizers (`src/vcacheoptimizer.cpp`)

### 2.1 Shared CSR Triangle Adjacency (`src/vcacheoptimizer.cpp:34–88`)

`TriangleAdjacency` stores a Compressed Sparse Row (CSR) vertex-to-triangle map:
- `counts[vertex_count]`: number of incident triangles per vertex (also aliased as `live_triangles` in `optimizeVertexCacheTable`).
- `offsets[vertex_count]`: exclusive prefix-sum start offset in `data` for each vertex.
- `data[index_count]`: flat list of triangle indices (`0..face_count-1`).

`buildTriangleAdjacency` runs in 3 linear passes: count vertex incidences, prefix-sum offsets, scatter triangle IDs into `data`, then subtract `counts[i]` from `offsets[i]` to restore start offsets.

### 2.2 Forsyth-Based LRU Scoring Optimizer (`meshopt_optimizeVertexCache`, `meshopt_optimizeVertexCacheStrip`)

- **Public APIs**:
  - `meshopt_optimizeVertexCache` (`src/meshoptimizer.h:207`, `src/vcacheoptimizer.cpp:345–348`): uses `kVertexScoreTable` (tuned for minimal ACMR on NVidia/AMD-like caches).
  - `meshopt_optimizeVertexCacheStrip` (`src/meshoptimizer.h:216`, `src/vcacheoptimizer.cpp:350–353`): uses `kVertexScoreTableStrip` (tuned for strip length and index compression efficiency).
  - Internal driver: `meshopt_optimizeVertexCacheTable` (`src/vcacheoptimizer.cpp:169–343`).
- **Scoring Tables (`lines 13–32`)**:
  - `kCacheSizeMax = 16`, `kValenceMax = 8`.
  - `VertexScoreTable` holds `cache[1 + 16]` (indexed by `1 + cache_position`, where `-1` = not in cache -> `0.f`) and `live[1 + 8]` (clamped `live_triangles`).
  - `vertexScore(table, cache_position, live_triangles)` (`lines 144–151`) returns `table->cache[1 + cache_position] + table->live[min(live_triangles, 8)]`.
- **Algorithm (`lines 169–343`)**:
  1. Guards empty meshes (`index_count == 0 || vertex_count == 0`) and copies `indices` if `destination == indices`.
  2. Builds `TriangleAdjacency`; initializes `vertex_scores[vertex_count]` with `cache_position = -1` and `triangle_scores[face_count]` as the sum of its 3 vertex scores.
  3. Maintains a ping-pong LRU cache `cache_holder[2 * (kCacheSizeMax + 4)]` (`cache` and `cache_new`, active size `cache_size = 16`).
  4. In each step for `current_triangle`:
     - Emits `(a, b, c)` to `destination`, marks `emitted_flags[current_triangle] = true`, zeroes `triangle_scores[current_triangle]`.
     - Prepends `(a, b, c)` to `cache_new`, copies non-duplicate entries from `cache[0..cache_count-1]` (producing `cache_write <= 19` entries), swaps `cache` and `cache_new`, and clamps `cache_count = min(cache_write, 16)`.
     - Removes `current_triangle` from the adjacency lists of `a, b, c` via swap-with-last (`adjacency.counts[index]--`), keeping `live_triangles` exact and shrinking future neighbor scans.
     - Iterates all `cache_write` vertices (both the 16 in-cache vertices and up to 3 newly evicted vertices with `cache_position = -1`), recomputes `vertexScore`, and propagates `score_diff` to all incident unemitted triangles while tracking `best_triangle` / `best_score`.
     - If `best_triangle == ~0u` (dead end), `getNextTriangleDeadEnd` (`lines 153–165`) scans `input_cursor` forward to the next unemitted triangle.

### 2.3 Tipsify FIFO Optimizer (`meshopt_optimizeVertexCacheFifo`)

- **Public API**: `meshopt_optimizeVertexCacheFifo` (`src/meshoptimizer.h:227`, `src/vcacheoptimizer.cpp:355–467`).
- **Preconditions**: `index_count % 3 == 0`, `cache_size >= 3`.
- **Algorithm** (Sander, Nehab, Barczak 2007):
  - Uses `TriangleAdjacency` (with separate `live_triangles` copy), `cache_timestamps[vertex_count]` initialized to `0`, `timestamp = cache_size + 1`, `dead_end` stack of capacity `index_count`, and `emitted_flags[face_count]`.
  - Starting from `current_vertex = 0`:
    1. Emits all unemitted triangles incident to `current_vertex` (1-ring fan), pushing `(a, b, c)` onto `dead_end`, decrementing `live_triangles`, and inserting missing vertices into the simulated FIFO (`if (timestamp - cache_timestamps[v] > cache_size) cache_timestamps[v] = timestamp++`).
    2. `getNextVertexNeighbor` (`lines 113–142`) scans the just-pushed vertices `[next_candidates_begin, next_candidates_end)` with `live_triangles > 0`. If `2 * live_triangles[v] + timestamp - cache_timestamps[v] <= cache_size` (the vertex will still be in cache after fanning its remaining triangles), its priority is `timestamp - cache_timestamps[v]`; otherwise `0`. Picks the highest-priority candidate.
    3. On dead end (`~0u`), `getNextVertexDeadEnd` (`lines 90–111`) pops from `dead_end` until finding `live_triangles[v] > 0`, or advances `input_cursor` through `0..vertex_count-1`.
  - ~3x faster than `optimizeVertexCache`, with slightly higher ACMR.

---

## 3. Overdraw Optimizer & Software Rasterizer (`src/overdrawoptimizer.cpp`, `src/rasterizer.cpp`)

### 3.1 Overdraw Optimizer (`meshopt_optimizeOverdraw`)

- **Public API**: `meshopt_optimizeOverdraw` (`src/meshoptimizer.h:239`, `src/overdrawoptimizer.cpp:270–333`).
- **Precondition**: `indices` **must** already be vertex-cache optimized (`meshopt_optimizeVertexCache`); `vertex_positions_stride in [12, 256]` and divisible by `sizeof(float)`.
- **4-Step Pipeline**:
  1. **Hard Cluster Boundaries (`generateHardBoundaries`, `lines 161–188`)**:
     Simulates a 16-entry FIFO cache (`updateCache`, `lines 135–159`). Starts a new hard cluster at triangle `i` whenever `i == 0 || m == 3` (all 3 vertices missed the cache, indicating a topological discontinuity / patch start).
  2. **Soft Cluster Boundaries & Threshold Trade-off (`generateSoftBoundaries`, `lines 190–266`)**:
     For each hard cluster `[start, end)`:
     - Measures baseline cluster ACMR (`cluster_misses / (end - start)`) with a fresh cache.
     - Sets `cluster_threshold = threshold * cluster_acmr` (e.g., `threshold = 1.05f` permits up to 5% ACMR degradation).
     - Resets cache and greedily accumulates triangles into a soft sub-cluster until `running_misses / running_faces <= cluster_threshold`, at which point a new soft cluster boundary is emitted and the cache is reset.
     - Pops the last boundary if `destination[result - 1] != start` so the trailing incomplete sub-cluster merges with the preceding complete sub-cluster instead of forming a tiny high-ACMR tail.
     - **Trade-off**: `threshold = 1.0f` keeps clusters large (minimal ACMR loss, coarser overdraw sorting); higher `threshold` (e.g. `1.05f`) splits into finer clusters that sort more accurately front-to-back at a bounded cache-miss cost.
  3. **Cluster Sort Metric (`calculateSortData`, `lines 13–83`)**:
     - Computes `mesh_centroid` as the unweighted average of all `vertex_count` positions.
     - For each cluster, computes area-weighted `cluster_centroid` and summed unnormalized face normal `cluster_normal` (`p10 x p20`, `area = |normal|`), normalizes `cluster_normal`, and stores `sort_data[cluster] = dot(cluster_centroid - mesh_centroid, cluster_normal)`. Clusters facing outward away from the mesh centroid receive higher positive dot products.
  4. **11-Bit Counting Sort (`calculateSortOrderRadix`, `lines 85–133`)**:
     - Normalizes `sort_data` by `sort_data_max = max(1e-3f, max_i |sort_data[i]|)`.
     - Flips key `0.5f - 0.5f * (sort_data[i] / sort_data_max)` so **highest dot product sorts first** (front-to-back order for early-Z rejection), quantizes to 11 bits (`0..2047`) via `meshopt_quantizeUnorm`, and performs a 2048-bucket histogram counting sort to emit `sort_order`.
     - Copies cluster index ranges in `sort_order` to `destination`.

### 3.2 Software Rasterizer (`src/rasterizer.cpp`)

`rasterizer.cpp` provides the orthographic software rasterizer backing `meshopt_analyzeOverdraw` and `meshopt_analyzeCoverage`:

- **Viewport & `OverdrawBuffer` (`lines 13–19`)**:
  - `kViewport = 256` (`256 x 256` pixels).
  - `OverdrawBuffer` stores two depth/overdraw layers `[kViewport][kViewport][2]`: layer `0` for front-facing (`det <= 0`) and layer `1` for back-facing (`det > 0`) triangles.
- **`transformTriangles` (`lines 149–190`)**:
  Computes the mesh AABB `[minv, maxv]`, `extent = max(dx, dy, dz)`, and `scale = extent == 0 ? 0 : 256 / extent`. Transforms all `index_count` triangle corners into `[0, 256]^3` and returns `extent`.
- **View Directions (`rasterizeTriangles`, `lines 192–213`)**:
  Evaluates 3 orthogonal orthographic projections:
  - `axis = 0` (+X): `(z, y, depth=x)`
  - `axis = 1` (+Y): `(x, z, depth=y)`
  - `axis = 2` (+Z): `(y, x, depth=z)`
- **Half-Space Fixed-Point Rasterizer (`rasterize`, `lines 38–147`)**:
  - `computeDepthGradients` (`lines 21–35`) solves `dzdx, dzdy` via Cramer's rule from `(v1, v2, v3)`.
  - `sign = det > 0`: for back-facing triangles (`sign == 1`), swaps `v2 <-> v3` to flip winding and reverses depth (`v1z = kViewport - v1z`, `DZx = -DZx`, `DZy = -DZy`) so both layers test `ZX >= buffer->z[y][x][sign]`.
  - Converts `(x, y)` to **28.4 fixed-point** (`int(16.0f * v + 0.5f)`), clips bounding box to `[0, 256]`, applies top-left fill convention (`TL1/2/3`), samples pixel centers (`FX = (minx << 4) + 8`, `FY = (miny << 4) + 8`), and evaluates **24.8 fixed-point** half-edge equations (`(CX1 | CX2 | CX3) >= 0`).
  - On depth pass (`ZX >= buffer->z[y][x][sign]`), updates `z` and increments `overdraw[y][x][sign]`. (Because `z` is initialized to `0` and depth increases toward the viewer in `[0, 256]`, front-to-back order shades each pixel once while back-to-front order increments `overdraw` repeatedly.)

---

## 4. Vertex Fetch Optimizer (`src/vfetchoptimizer.cpp`)

| API | Signature & Behavior | Source |
|---|---|---|
| `meshopt_optimizeVertexFetchRemap` | `size_t meshopt_optimizeVertexFetchRemap(unsigned int* destination, const unsigned int* indices, size_t index_count, size_t vertex_count)` — Initializes `destination[0..vertex_count-1]` to `~0u`. Scans `indices[0..index_count-1]`; on first encounter of `index` (`destination[index] == ~0u`), assigns `next_vertex++`. Returns `next_vertex` (`<= vertex_count`, excluding unreferenced vertices). | `src/meshoptimizer.h:260`, `src/vfetchoptimizer.cpp:7–27` |
| `meshopt_optimizeVertexFetch` | `size_t meshopt_optimizeVertexFetch(void* destination, unsigned int* indices, size_t index_count, const void* vertices, size_t vertex_count, size_t vertex_size)` — Supports in-place `destination == vertices` (copies `vertices` to scratch first). Allocates `vertex_remap[vertex_count]`, scans `indices[0..index_count-1]`: on first encounter copies `vertex_size` bytes from `vertices[index]` to `destination[next_vertex]` and assigns `remap = next_vertex++`; rewrites `indices[i] = remap` in-place. Returns `next_vertex`. Requires `vertex_size in [1, 256]`. | `src/meshoptimizer.h:250`, `src/vfetchoptimizer.cpp:29–71` |

For multi-stream vertex buffers, use `meshopt_optimizeVertexFetchRemap` followed by `meshopt_remapVertexBuffer` per stream and `meshopt_remapIndexBuffer`.

---

## 5. Stripifier & Statistics Analyzers (`src/stripifier.cpp`, `src/indexanalyzer.cpp`, `src/rasterizer.cpp`)

### 5.1 Stripification (`src/stripifier.cpp`)

- **`meshopt_stripify`** (`src/meshoptimizer.h:627`, `src/stripifier.cpp:69–272`) & **`meshopt_stripifyBound`** (`src/meshoptimizer.h:628`, `src/stripifier.cpp:274–281`):
  - **Precondition**: `destination != indices`, `index_count % 3 == 0`. Input should be vertex-cache optimized (`optimizeVertexCacheStrip` or `optimizeVertexCache`).
  - **Worst-case bound**: `meshopt_stripifyBound(index_count) = (index_count / 3) * 5` (at most 3 indices + 2 degenerate or 1 restart index per triangle).
  - **Algorithm**:
    - Maintains an 8-bit `valence[vertex_count]` array and a 12-triangle sliding lookahead `buffer[12][3]` (`buffer_capacity = 12`).
    - When starting a new strip (`next < 0`): `findStripFirst` (`lines 14–35`) picks the `skipped` triangle (if present in `buffer`) or the triangle with the smallest minimum vertex valence. Evaluates `findStripNext` (`lines 37–58`) on all 3 edges `(c,b)`, `(a,c)`, `(b,a)` and rotates the triangle to match the earliest neighbor in `buffer` (`mine`). Emits `restart_index` (if non-zero) or 2 degenerate stitch indices `(strip[1], a)` (with parity-aware `e0, e1`) if `strip_size > 0`.
    - When continuing a strip (`next >= 0`): checks both `cont` (edge `(v, strip[1])` / `(strip[1], v)`) and `swap` (edge `(strip[0], v)` / `(v, strip[0])`). If both exist, `countSharedVertices` (`lines 60–65`) picks the candidate with fewer shared active vertices (`valence > 1`) to avoid dead ends, saving the unpicked triangle in `skipped`. A swap emits `[strip[0], v]` (keeping winding); a normal step emits `[v]` and flips `parity ^= 1`.
- **`meshopt_unstripify`** (`src/meshoptimizer.h:637`, `src/stripifier.cpp:283–319`) & **`meshopt_unstripifyBound`** (`src/meshoptimizer.h:638`, `src/stripifier.cpp:321–326`):
  - **Precondition**: `destination != indices`.
  - **Bound**: `meshopt_unstripifyBound(index_count) = (index_count == 0) ? 0 : (index_count - 2) * 3`.
  - **Algorithm**: Scans `indices`, resets `start = i + 1` on `restart_index`, flips `(a, b)` on odd triangles `(i - start) & 1`, and skips degenerate triangles (`a == b || a == c || b == c`).

### 5.2 Statistics Analyzers

Exact C result structs (`src/meshoptimizer.h:640–688`):
- `struct meshopt_VertexCacheStatistics { unsigned int vertices_transformed; unsigned int warps_executed; float acmr; float atvr; };`
- `struct meshopt_VertexFetchStatistics { unsigned int bytes_fetched; float overfetch; };`
- `struct meshopt_OverdrawStatistics { unsigned int pixels_covered; unsigned int pixels_shaded; float overdraw; };`
- `struct meshopt_CoverageStatistics { float coverage[3]; float extent; };`

| Analyzer | File & Lines | Model & Output Struct |
|---|---|---|
| `meshopt_analyzeVertexCache` | `src/meshoptimizer.h:653`, `src/indexanalyzer.cpp:7–73` | Simulates a FIFO cache of `cache_size` (`>= 3`) via `cache_timestamps[vertex_count]`. Flushes cache and increments `warps_executed` when `primgroup_size` triangles are reached or adding a triangle's misses exceeds `warp_size`. Returns `meshopt_VertexCacheStatistics { vertices_transformed, warps_executed, acmr, atvr }`. |
| `meshopt_analyzeVertexFetch` | `src/meshoptimizer.h:666`, `src/indexanalyzer.cpp:75–125` | Simulates a direct-mapped 128 KB cache (`kCacheSize = 128 * 1024`) with 64-byte cache lines (`kCacheLine = 64`, 2048 lines, storing `tag + 1`). Counts `bytes_fetched` in 64-byte increments and computes `overfetch = bytes_fetched / (unique_vertex_count * vertex_size)`, returning `meshopt_VertexFetchStatistics { bytes_fetched, overfetch }`. |
| `meshopt_analyzeOverdraw` | `src/meshoptimizer.h:682`, `src/rasterizer.cpp:217–253` | Rasterizes across all 3 orthographic axes into `OverdrawBuffer` (`256x256x2`). Sums `pixels_covered` (`overdraw > 0`) and `pixels_shaded` (`overdraw`), returning `meshopt_OverdrawStatistics { pixels_covered, pixels_shaded, overdraw = pixels_shaded / pixels_covered }`. |
| `meshopt_analyzeCoverage` | `src/meshoptimizer.h:696`, `src/rasterizer.cpp:255–289` | Rasterizes across all 3 axes; counts pixels where `(overdraw[y][x][0] \| overdraw[y][x][1]) > 0`. Returns `meshopt_CoverageStatistics { coverage[3], extent }`. |

Seam interaction note: `meshopt_generateProvokingIndexBuffer` should run *after* `meshopt_optimizeVertexCache` (so triangles are already cache-ordered), and *before* `meshopt_opacityMapMeasure`/`meshopt_opacityMapRasterize` because rotating triangle corners (`abc -> bca` or `cab`) changes the UV corner ordering expected by OMM "bird" traversal.

---

## 6. 7-Stage GPU Optimization Pipeline, Aliasing Rules & Rust Design

### 6.1 Stage-to-Stage Data Flow

```
Raw Vertices + Indices (optional)
  │
  ▼ [Stage 1: Indexing / Deduplication]
  │  generateVertexRemap{,Multi,Custom} -> remap[V] + unique_V
  │  remapIndexBuffer -> indices[I]
  │  remapVertexBuffer -> vertices[unique_V]
  │
  ▼ [Stage 2: Filtering / Auxiliary Index Buffers (optional)]
  │  filterIndexBuffer{,Multi} -> filtered indices[I'] (I' <= I)
  │  generateShadowIndexBuffer{,Multi} / generatePositionRemap -> shadow indices[I]
  │  generateAdjacencyIndexBuffer (2*I) / generateTessellationIndexBuffer (4*I)
  │
  ▼ [Stage 3: Vertex Cache Optimization]
  │  optimizeVertexCache (or optimizeVertexCacheStrip / optimizeVertexCacheFifo)
  │  -> reordered indices[I] (low ACMR / ATVR)
  │
  ▼ [Stage 4: Overdraw Optimization]  <-- MUST follow Stage 3
  │  optimizeOverdraw(..., threshold)
  │  -> cluster-sorted indices[I] (front-to-back within ACMR budget)
  │
  ▼ [Stage 5: Vertex Fetch Optimization]
  │  Single stream: optimizeVertexFetch(dst_V, indices_inout, src_V) -> unique_V'
  │  Multi-stream:  optimizeVertexFetchRemap -> remapIndexBuffer + remapVertexBuffer*
  │
  ▼ [Stage 6: Output Topology / Visibility Reordering (optional)]
  │  stripify -> triangle strip (<= 5/3 * I) | unstripify -> triangle list
  │  OR generateProvokingIndexBuffer -> indices[I] + reorder[<= V + I/3]
  │
  ▼ [Stage 7: Verification / Telemetry]
     analyzeVertexCache / analyzeOverdraw / analyzeVertexFetch / analyzeCoverage
```

### 6.2 In-Place Aliasing Rules

| Function | `dst == src` Allowed? | Mechanism / Notes |
|---|---|---|
| `meshopt_remapVertexBuffer` | **Yes** | Allocates temporary copy of `vertices` (`src/indexgenerator.cpp:453–458`). |
| `meshopt_remapIndexBuffer` | **Yes** | Element-wise `destination[i] = remap[indices[i]]` (`src/indexgenerator.cpp:480–489`). |
| `meshopt_filterIndexBuffer{,Multi}` | **Yes** (by construction) | Sequential read at `i * 3` and write at `write <= i * 3` (`src/indexgenerator.cpp:353–391`). |
| `meshopt_generateShadowIndexBuffer{,Multi}` | **Yes** (by construction) | Element-wise `destination[i] = remap[indices[i]]` (`src/indexgenerator.cpp:320–336`). |
| `meshopt_optimizeVertexCache{,Strip,Fifo}` | **Yes** | Allocates temporary copy of `indices` (`src/vcacheoptimizer.cpp:182–187, 369–374`). |
| `meshopt_optimizeOverdraw` | **Yes** | Allocates temporary copy of `indices` (`src/overdrawoptimizer.cpp:285–290`). |
| `meshopt_optimizeVertexFetch` | **Yes** (`dst == vertices`) | Allocates temporary copy of `vertices`; `indices` is always mutated in-place (`src/vfetchoptimizer.cpp:36–41, 65`). |
| `meshopt_stripify` / `meshopt_unstripify` | **No** | Explicitly forbidden: `assert(destination != indices)` (`src/stripifier.cpp:71, 285`). |
| `meshopt_generateAdjacencyIndexBuffer` / `Tessellation` / `Provoking` | **No** | Output sizes (`2*I`, `4*I`) or multi-pass reads (`Provoking` Pass 2) require disjoint `destination`. |

### 6.3 Rust Ownership & Borrowing Design

Because Rust forbids simultaneous `&[T]` and `&mut [T]` borrows of the same slice, functions that support in-place operation in C (`destination == indices` or `destination == vertices`) should be split into **separate-buffer** and **`_in_place`** entry points:

- **Indexing & Remapping**:
  - `generate_vertex_remap<V: Copy + Eq + Hash>(indices: Option<&[u32]>, vertices: &[V]) -> (Vec<u32>, usize)` or `generate_vertex_remap_into(dst_remap: &mut [u32], indices: Option<&[u32]>, vertices: &[u8], vertex_size: usize) -> usize`.
  - `remap_vertex_buffer<V: Copy>(dst: &mut [V], src: &[V], remap: &[u32])` and `remap_vertex_buffer_in_place<V: Copy>(vertices: &mut [V], remap: &[u32])`.
  - `remap_index_buffer_in_place(indices: &mut [u32], remap: &[u32])` and `remap_index_buffer(dst: &mut [u32], indices: Option<&[u32]>, remap: &[u32])`.
- **Cache, Overdraw, Fetch**:
  - `optimize_vertex_cache_in_place(indices: &mut [u32], vertex_count: usize)` / `optimize_vertex_cache(dst: &mut [u32], indices: &[u32], vertex_count: usize)` (same pattern for `_strip`, `_fifo`, and `optimize_overdraw`).
  - `optimize_vertex_fetch_in_place<V: Copy>(indices: &mut [u32], vertices: &mut [V]) -> usize` and `optimize_vertex_fetch<V: Copy>(dst_vertices: &mut [V], indices: &mut [u32], src_vertices: &[V]) -> usize`.
- **Stripifier & Auxiliary Builders** (disjoint output required by Rust borrow checker naturally):
  - `stripify(dst: &mut [u32], indices: &[u32], vertex_count: usize, restart_index: Option<u32>) -> usize`
  - `unstripify(dst: &mut [u32], indices: &[u32], restart_index: Option<u32>) -> usize`
  - `generate_provoking_index_buffer(dst: &mut [u32], reorder: &mut [u32], indices: &[u32], vertex_count: usize) -> usize`
- **Analyzers**: Take shared immutable borrows (`&[u32]`, `&[V]` / `&[[f32; 3]]`) and return value structs (`VertexCacheStatistics`, `VertexFetchStatistics`, `OverdrawStatistics`, `CoverageStatistics`).
