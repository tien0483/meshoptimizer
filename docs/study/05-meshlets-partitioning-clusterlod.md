# Meshlets, Cluster Bounds, Partitioning, Spatial Ordering, and Continuous LOD (`clusterlod`)

Study specification covering meshlet construction and optimization (`src/clusterizer.cpp`, `src/meshletutils.cpp`), cluster bounds and cone culling (`src/meshletutils.cpp`), cluster partitioning (`src/partition.cpp`), spatial sorting and point clustering (`src/spatialorder.cpp`), and the Nanite-style continuous LOD DAG (`demo/clusterlod.h`, `demo/nanite.cpp`), along with their public declarations in `src/meshoptimizer.h`.

---

## 1. Meshlet Construction (`src/clusterizer.cpp`, `src/meshoptimizer.h`)

### 1.1 Data Structures & Limits

`meshopt_Meshlet` (`src/meshoptimizer.h:705-714`) describes one cluster as slices into two flat buffers:
- `vertex_offset`, `vertex_count`: range `[vertex_offset, vertex_offset + vertex_count)` in `meshlet_vertices` (`unsigned int[]`), mapping local vertex indices `0..vertex_count-1` to original mesh vertex indices.
- `triangle_offset`, `triangle_count`: range `[triangle_offset, triangle_offset + triangle_count * 3)` in `meshlet_triangles` (`unsigned char[]`), storing 8-bit local vertex indices.

Implementation limits (`src/meshletutils.cpp:17-20`, enforced by assertions in `src/clusterizer.cpp` and `src/meshletutils.cpp`):
- `kMeshletMaxVertices = 256` (8-bit local indices)
- `kMeshletMaxTriangles = 512`
- `max_vertices >= 3 && max_vertices <= 256`
- `1 <= min_triangles <= max_triangles <= 512`

### 1.2 Worst-Case Allocation Bound

- `meshopt_buildMeshletsBound(index_count, max_vertices, max_triangles)` (`src/clusterizer.cpp:1029-1045`):
  - Assumes the worst case is an unindexed triangle stream where each meshlet may leave up to 2 vertex slots unpacked (`max_vertices_conservative = max_vertices - 2`).
  - Computes:
    - `meshlet_limit_vertices = (index_count + max_vertices_conservative - 1) / max_vertices_conservative`
    - `meshlet_limit_triangles = (index_count / 3 + max_triangles - 1) / max_triangles`
    - Returns `max(meshlet_limit_vertices, meshlet_limit_triangles)`.
  - **Important**: For `meshopt_buildMeshletsFlex` and `meshopt_buildMeshletsSpatial`, callers must pass `min_triangles` (not `max_triangles`) as the third argument.
  - Buffer sizing: `meshlet_vertices` and `meshlet_triangles` both require `index_count` elements in the worst case.

### 1.3 Topology + Cone-Aware Greedy Builders (`buildMeshletsFlex`, `buildMeshlets`)

- `meshopt_buildMeshlets(...)` (`src/clusterizer.cpp:1238-1241`):
  - Thin wrapper calling `meshopt_buildMeshletsFlex(..., min_triangles = max_triangles, max_triangles, cone_weight, split_factor = 0.0f)`.

- `meshopt_buildMeshletsFlex(...)` (`src/clusterizer.cpp:1047-1236`):
  1. **Adjacency**: Builds vertex-to-triangle adjacency (`TriangleAdjacency2`). Uses `buildTriangleAdjacencySparse` (using bit `1u << 31` in `counts` to avoid clearing all `vertex_count` entries) when `vertex_count > index_count && index_count < (1u << 31)`, otherwise `buildTriangleAdjacency`. `adjacency.counts` is aliased as `live_triangles` and decremented in-place as triangles are emitted.
  2. **Triangle Cones & Expected Radius**: `computeTriangleCones` computes each triangle's centroid `(px, py, pz)`, unit normal `(nx, ny, nz)`, and `mesh_area` (sum of `|cross(p1-p0, p2-p0)|`). Expected meshlet radius is:
     $$\text{meshlet\_expected\_radius} = \sqrt{\frac{\text{mesh\_area}}{\text{face\_count}} \cdot 0.5 \cdot \text{max\_triangles}} \cdot 0.5$$
  3. **Spatial Fallback KD-Tree**: Builds a 3D kd-tree (`KDNode`, `leaf_size = 8`, `kMeshletMaxTreeDepth = 50`, splitting by Welford mean on the maximum-variance axis) over triangle centroids (`kdtreeBuild`, `kdtreeNearest`) for disconnected components or exhausted adjacency.
  4. **Initial Seed**: Selects the triangle whose centroid is closest to the AABB minimum corner `(cornerx, cornery, cornerz)`.
  5. **Greedy Growth Loop**:
     - Computes current `meshlet_cone` via `getMeshletCone(meshlet_cone_acc, triangle_count)` (average centroid + normalized sum of normals).
     - `getNeighborTriangle` scans all triangles adjacent to vertices already in the current meshlet and ranks them by a strict two-level key `(priority, score)`:
       - **Topology priority** (lower is better):
         - `0`: `extra == 0` (all 3 vertices already in the meshlet)
         - `1`: at least one vertex has `live_triangles[v] == 1` (dangling triangle)
         - `1 + extra`: at least two vertices have `live_triangles[v] == 2`
         - `2 + extra`: all other cases (`3` or `4`)
       - **Geometric/cone score** (`getMeshletScore`):
         $$\text{cone} = \max(1 - \text{spread} \cdot \text{cone\_weight},\; 10^{-3})$$
         $$\text{score} = \left(1 + \frac{\text{distance}}{\text{meshlet\_expected\_radius}} \cdot (1 - \text{cone\_weight})\right) \cdot \text{cone}$$
         where `distance` is centroid-to-meshlet-centroid distance and `spread = dot(tri_normal, meshlet_cone_axis)`.
     - **Disconnected / Spatial Fallback & Flex Splitting**: If `getNeighborTriangle` returns `~0u`, `kdtreeNearest` finds the closest unemitted triangle to `meshlet_cone`. If `meshlet.triangle_count >= min_triangles && split_factor > 0 && distance > meshlet_expected_radius * split_factor`, `split = true` forces a new meshlet.
     - **Seed Queue on Meshlet Flush**: When `split` is true or adding `best_triangle` would exceed `max_vertices` or `max_triangles`, `pruneSeedTriangles` removes emitted seeds from `seeds[kMeshletMaxSeeds = 256]`, `appendSeedTriangles` adds up to `kMeshletAddSeeds = 4` low-valence boundary neighbors, and `selectSeedTriangle` picks the seed with minimum `live_triangles` sum (tie-breaking by distance to the mesh min corner).
     - **Emit**: `appendMeshlet` flushes the previous meshlet if full/split, resets `used[]`, assigns local vertex slots, writes `meshlet_triangles`, and optionally enforces `MESHOPTIMIZER_CLUSTERIZER_INDEXLIMIT` (`span_limit = 32 - 2` vertex reuse window when defined).

### 1.4 Scan-Order Builder (`buildMeshletsScan`)

- `meshopt_buildMeshletsScan(...)` (`src/clusterizer.cpp:1243-1276`):
  - Single linear pass over `indices` in triangle order, calling `appendMeshlet` with a `used[vertex_count]` table (`-1` when not in current meshlet).
  - Does not require `vertex_positions`; assumes the input index buffer is already vertex-cache optimized.

### 1.5 Raytracing BVH/SAH Spatial Builder (`buildMeshletsSpatial`)

- `meshopt_buildMeshletsSpatial(...)` (`src/clusterizer.cpp:1278-1377`):
  - Designed for raytracing BLAS/cluster acceleration structures where SAH quality matters more than vertex sharing.
  1. `bvhPrepare`: computes per-triangle AABBs (`BVHBox`) and centroids.
  2. **Radix Sort**: 3-pass 10-bit radix sort (`radixFloat` bit-flipping + `computeHistogram`/`radixPass`, dropping 2 LSBs) sorts triangle indices along X, Y, and Z centroids into `axes[3 * face_count]`.
  3. **Top-Down SAH Splitting (`bvhSplit`)**:
     - Base case: if `count <= max_triangles` and `bvhCountVertices(...) <= max_vertices`, marks a single leaf in `boundary[]` (`bvhPackLeaf`).
     - Otherwise evaluates all 3 sorted axes: `bvhComputeArea` computes prefix/suffix AABB surface areas (with SSE/NEON SIMD `boxMerge` when available), and `bvhPivot` chooses the split minimizing:
       $$\text{cost} = A_L \cdot N_L + A_R \cdot N_R + \text{fill\_weight} \cdot (\text{lrest} \cdot A_L + \text{rrest} \cdot A_R)$$
       subject to `bvhDivisible(split, min, max)` so both halves can be partitioned into `[min, max]`-sized clusters. When `count <= max_triangles` (vertex-bound), `bvhCountVertices` supplies prefix unique-vertex counts and `maxfill = max_vertices`.
     - If no valid split exists or `depth >= kMeshletMaxTreeDepth (50)`, falls back to `bvhPackTail`.
     - Partitions all 3 axis arrays in-place via `bvhPartition` preserving sorted order.
  4. **Packing**: Iterates `axes[0..face_count)` and splits at `boundary[i] == 1`, suppressing splits when `meshlet_count > meshlet_bound && meshlet_offset + meshlet_pending >= meshlet_bound` so the output never exceeds `meshopt_buildMeshletsBound(index_count, max_vertices, min_triangles)`.

---

## 2. Meshlet Optimization & Local Index Extraction (`src/meshletutils.cpp`)

### 2.1 `meshopt_optimizeMeshletLevel` and `meshopt_optimizeMeshlet`

- `meshopt_optimizeMeshlet(meshlet_vertices, meshlet_triangles, triangle_count, vertex_count)` (`src/meshletutils.cpp:557-560`):
  - Equivalent to `meshopt_optimizeMeshletLevel(..., level = 0)`.
- `meshopt_optimizeMeshletLevel(meshlet_vertices, vertex_count, meshlet_triangles, triangle_count, level)` (`src/meshletutils.cpp:367-555`, `level` in `[0, 9]`):
  1. **Greedy Triangle Reordering**: Uses an 8-bit timestamp `cache[kMeshletMaxVertices]` (`cache_cutoff = 3` triangles, `cache_last` starting at `128`) and 8-bit `valence[]` counts:
     - `level == 0`: scores candidate triangles by `match` (number of vertices in cache) and breaks on the first `match >= 2` (~linear time).
     - `level >= 1`: scores by `(match * 1024 + (1023 - ad - bd - cd)) * 256 + (255 - vmin)` (preferring recent cache hits and low minimum vertex valence) and stops after `edges >= level` (`match >= 2`).
     - Shifts skipped triangles forward via `memmove` to preserve relative ordering.
  2. **Corner Rotation (`level >= 1` only)**: Rotates triangle vertices (`abc -> bca` or `abc -> cab`) to keep newly introduced vertex indices sequential and avoid placing non-reusable `ab` edges when `bc`/`ca` are needed by the next `cache_cutoff = 3` triangles. (May alter provoking vertex / OMM data.)
  3. **Vertex Remapping**: Reorders `meshlet_vertices` and remaps `meshlet_triangles` in first-appearance order for sequential vertex fetch locality.

### 2.2 `meshopt_extractMeshletIndices`

- `meshopt_extractMeshletIndices(vertices, triangles, indices, index_count)` (`src/meshletutils.cpp:562-620`):
  - Extracts meshlet-local `triangles[index_count]` (`unsigned char`) and unique `vertices[unique]` (`unsigned int`) from absolute `indices[index_count]` (`index_count / 3 <= 512`, `<= 256` unique vertices) such that `vertices[triangles[i]] == indices[i]`.
  - Uses a 1024-entry direct-mapped `short cache[1024]` indexed by `v & 1023` with linear scan fallback on hash collision.

---

## 3. Cluster Bounds & Cone Culling (`src/meshletutils.cpp`, `src/meshoptimizer.h`)

### 3.1 `meshopt_Bounds`

`meshopt_Bounds` (`src/meshoptimizer.h:781-795`):
- `float center[3], radius`: bounding sphere for frustum/occlusion culling.
- `float cone_apex[3]`, `float cone_axis[3]`, `float cone_cutoff`: normal cone for backface culling (`cone_cutoff = sin(half_angle) = -cos(half_angle + 90°)`).
- `signed char cone_axis_s8[3]`, `signed char cone_cutoff_s8`: 8-bit SNORM quantized cone (`decode: x / 127.0f`), with conservative cutoff rounding.

### 3.2 Bounding Sphere & Cone Computation

- Internal `computeBoundingSphere<Axes>` (`src/meshletutils.cpp:22-133`):
  - Ritter/Larsson algorithm: finds extremal points (accounting for optional per-point `radii`) along `Axes` directions (`Axes = 7`: X, Y, Z + 4 cube diagonals `(±1,±1,±1)/sqrt(3)` for positions; `Axes = 3`: X, Y, Z for normals), initializes the sphere from the widest pair, then expands greedily for any point with `d + r > radius`.
- `meshopt_computeClusterBounds` (`src/meshletutils.cpp:279-310`) & `meshopt_computeMeshletBounds` (`src/meshletutils.cpp:312-338`):
  - Both extract unique vertices and delegate to internal `computeClusterBounds(...)` (`src/meshletutils.cpp:135-275`):
    1. Computes unit triangle normals + plane `d = -(n · p0)`, skipping degenerate zero-area triangles. If `triangles == 0`, returns zeroed `meshopt_Bounds`.
    2. Position bounding sphere via `computeBoundingSphere<7>`.
    3. Normal bounding sphere via `computeBoundingSphere<3>`; normalized sphere center gives `axis`, and `mindp = min_i(dot(n_i, axis)) = cos(half_angle)`.
    4. If `mindp <= 0.1f` (normal cone `>= ~168°`), sets `cone_cutoff = 1`, `cone_cutoff_s8 = 127` (trivial accept; cone culling disabled).
    5. Otherwise:
       - Computes `maxt = max(0, max_i((dot(center, n_i) + d_i) / dot(axis, n_i)))` and sets `cone_apex = center - axis * maxt` (placing the apex in the negative half-space of all triangles).
       - `cone_cutoff = sqrtf(1 - mindp * mindp)`.
       - Quantizes `cone_axis` via `meshopt_quantizeSnorm(..., 8)`, sums L1 axis quantization error `e0 + e1 + e2`, and sets `cone_cutoff_s8 = min(127, int(127 * (cone_cutoff + e0 + e1 + e2) + 1))`.
  - **Runtime Culling Formulas** (`src/meshoptimizer.h:801-810`):
    - Orthographic: `dot(view, cone_axis) >= cone_cutoff`
    - Perspective (with apex): `dot(normalize(cone_apex - camera_position), cone_axis) >= cone_cutoff`
    - Perspective (sphere-only, no apex): `dot(center - camera_position, cone_axis) >= cone_cutoff * length(center - camera_position) + radius`
- `meshopt_computeSphereBounds(positions, count, positions_stride, radii, radii_stride)` (`src/meshletutils.cpp:340-365`):
  - Calls `computeBoundingSphere<7>` over points or spheres; populates `center` and `radius` and leaves cone fields 0.

---

## 4. Cluster Partitioning (`src/partition.cpp`)

- `meshopt_partitionClusters(destination, cluster_indices, total_index_count, cluster_index_counts, cluster_count, vertex_positions, vertex_count, vertex_positions_stride, target_partition_size)` (`src/partition.cpp:480-621`):
  - Based on Takio Kurita's (1991) heap-accelerated agglomerative clustering.
  - Allows partitions up to `max_partition_size = target_partition_size + target_partition_size / 3`.
  1. **Deduplication & Adjacency**: `filterClusterIndices` strips duplicate vertex references per cluster; `buildClusterAdjacency` builds a CSR cluster-to-cluster graph storing `shared` vertex counts.
  2. **Initialization**: Creates one `ClusterGroup` per cluster (computing centroid-based bounding sphere via internal `computeClusterBounds` if `vertex_positions != NULL`) and pushes all groups onto a min-heap (`heapPush`/`heapPop`) ordered by `vertices` count.
  3. **Agglomerative Merge Loop**: Pops the smallest active group `top.id`; if `size < target_partition_size`, calls `pickGroupToMerge` to score all adjacent groups `other` with `size + other.size <= max_partition_size`:
     $$\text{score} = \text{shared} \cdot \left(\frac{1}{\sqrt{v_{\text{id}}}} + \frac{1}{\sqrt{v_{\text{other}}}}\right) \cdot \left(1 + 0.4 \cdot \text{boundsScore}\right)$$
     where `boundsScore = r1 / merged_radius` (enabled when `vertex_positions != NULL`). Merges `best_group` into `top.id`, approximates `vertices = max(1, v1 + v2 - best_shared)`, merges bounding spheres via `mergeBounds`, and re-inserts into the heap.
  4. **Spatial Cleanup (`vertex_positions != NULL`)**: `mergeSpatial` recursively partitions remaining groups along the max-variance axis mean (Welford's algorithm, `leaf_size = 8`, `kMergeDepthCutoff = 40`) and calls `mergeLeaf` to merge small/disconnected groups by `boundsScore` alone.
  5. **Output**: Writes contiguous partition IDs `0..next_group-1` to `destination[cluster_count]` and returns `next_group`.

---

## 5. Spatial Sorting & Point Clustering (`src/spatialorder.cpp`)

- `meshopt_spatialSortRemap(destination, vertex_positions, vertex_count, vertex_positions_stride)` (`src/spatialorder.cpp:218-251`):
  - `computeOrder(..., morton = true)` rescales positions to 16-bit integers inside the bounding cube and interleaves bits via `part1By2` (Fabian Giesen 2009) into 48-bit Morton codes.
  - Sorts indices with a 5-pass 10-bit radix sort (`radixSort10`), then inverts the permutation so `destination[old] = new`.
- `meshopt_spatialSortTriangles(destination, indices, index_count, vertex_positions, vertex_count, vertex_positions_stride)` (`src/spatialorder.cpp:253-305`):
  - Computes triangle centroids, calls `meshopt_spatialSortRemap` on centroids, and scatters triangles to `destination` (supports in-place `destination == indices`).
- `meshopt_spatialClusterPoints(destination, vertex_positions, vertex_count, vertex_positions_stride, cluster_size)` (`src/spatialorder.cpp:307-341`):
  - `computeOrder(..., morton = false)` quantizes positions to 16-bit integers packed at 20-bit offsets (`x | (y << 20) | (z << 40)`).
  - Radix-sorts indices independently along X, Y, Z (two 8-bit `radixPass`es per axis).
  - `splitPoints` recursively picks the axis with the largest span `max - min`, splits at `split = ceil((count / 2) / cluster_size) * cluster_size`, and partitions all 3 axis arrays (`partitionPoints`), guaranteeing every chunk except possibly the last has exact size `cluster_size`.

---

## 6. C++ Template Overloads in `src/meshoptimizer.h`

`src/meshoptimizer.h` (`lines 1161-1171`, `1631-1686`) provides `meshopt_IndexAdapter<T>` C++ template overloads accepting `unsigned short` / `unsigned int` / `const T*` index buffers for:
- `meshopt_buildMeshlets`
- `meshopt_buildMeshletsScan`
- `meshopt_buildMeshletsFlex`
- `meshopt_buildMeshletsSpatial`
- `meshopt_computeClusterBounds`
- `meshopt_partitionClusters`
- `meshopt_spatialSortTriangles`

---

## 7. Continuous LOD DAG (`demo/clusterlod.h`, `demo/nanite.cpp`)

### 7.1 Public API & Types (`demo/clusterlod.h`)

- **`clodConfig`** (`lines 15-74`): Controls clusterization (`max_vertices`, `min_triangles`, `max_triangles`, `cluster_spatial`, `cluster_fill_weight`, `cluster_split_factor`), partitioning (`partition_spatial`, `partition_sort`, `partition_size`), simplification (`simplify_ratio`, `simplify_threshold`, `simplify_error_merge_previous`, `simplify_error_merge_additive`, `simplify_error_factor_sloppy`, `simplify_error_edge_limit`, `simplify_error_clamped`, `simplify_permissive`, `simplify_fallback_permissive`, `simplify_fallback_sloppy`, `simplify_regularize`, `simplify_preserve_folds`, `simplify_dilate_borders`), and post-processing (`optimize_bounds`, `optimize_clusters`, `optimize_clusters_level`).
- **`clodDefaultConfig(max_triangles)`** (`lines 702-730`): Rasterization preset (`max_vertices = max_triangles`, `min_triangles = max_triangles / 3`, `partition_spatial = true`, `partition_size = 16`, `cluster_spatial = false`, `cluster_split_factor = 2.0f`, `optimize_clusters = true`, `optimize_clusters_level = 1`, `simplify_ratio = 0.5f`, `simplify_threshold = 0.85f`, `simplify_error_merge_previous = 1.0f`, `simplify_error_factor_sloppy = 2.0f`, `simplify_error_clamped = true`, `simplify_permissive = true`, `simplify_fallback_sloppy = true`).
- **`clodDefaultConfigRT(max_triangles)`** (`lines 732-746`): Raytracing preset overriding `min_triangles = max_triangles / 4`, `max_vertices = min(256, max_triangles * 2)`, `cluster_spatial = true`, `cluster_fill_weight = 0.5f`.
- **`clodMesh`** (`lines 76-102`): Input mesh pointers, strides, `vertex_lock`, `attribute_weights`, `attribute_count`, and `attribute_protect_mask`.
- **`clodBounds`** (`lines 108-116`): `{ center[3], radius, error }` in mesh space.
- **`clodCluster`** (`lines 118-132`): `{ refined, bounds, indices, index_count, vertex_count }`, where `refined` is the group ID of the finer group that simplified into this cluster (`-1` for LOD 0).
- **`clodGroup`** (`lines 134-144`): `{ depth, simplified }`, where `simplified` holds the group's conservative bounding sphere and error (`FLT_MAX` for terminal groups).
- **`clodOutput`** (`lines 148`, plus C++ template `clodBuild` at `lines 196-208`): Callback invoked per group, returning the integer group ID stored in child clusters' `refined`.
- **`clodNode`** (`lines 152-163`): BVH node `{ bounds, group, child_offset, child_count }`.

### 7.2 `clodBuild` DAG Construction Pipeline (`demo/clusterlod.h:748-869`)

1. **Position Remap & Seam Protection**: Calls `meshopt_generatePositionRemap` to unify colocated wedge vertices; if `attribute_protect_mask != 0`, sets `meshopt_SimplifyVertex_Protect` on vertices whose masked attributes differ from their canonical `remap[i]`.
2. **LOD 0 Clusterization**: `clusterize` calls `meshopt_buildMeshletsSpatial` (if `cluster_spatial`) or `meshopt_buildMeshletsFlex`, optionally runs `meshopt_optimizeMeshletLevel`, and computes initial `boundsCompute` (`error = 0.f`).
3. **Hierarchical Merge-Simplify Loop (`while (clusters.size() > 1)`)**:
   - **Partition**: `partition` calls `meshopt_partitionClusters` (with `remap` applied to indices so colocated seams share adjacency) and optionally `meshopt_spatialSortRemap` (`partition_sort`) on partition centers.
   - **Boundary Locking**: `lockBoundary` marks vertices shared by more than one group at this level (`locks[r] |= 1`) so groups simplify without cracking along shared boundaries.
   - **Per-Group Simplification**:
     - Concatenates group triangles into `merged`, sets `target_size = size_t((merged.size() / 3) * simplify_ratio) * 3`.
     - Computes conservative `bounds = boundsMerge(...)` (`meshopt_computeSphereBounds` + max child `error`).
     - `simplify` calls `meshopt_simplifyWithAttributes` with `meshopt_SimplifySparse | meshopt_SimplifyErrorAbsolute` (plus configured flags), optional `simplify_fallback_permissive`, optional `simplify_fallback_sloppy` (`simplifyFallback` deindexes the subset for `meshopt_simplifySloppy` + `meshopt_simplifyScale`, scaled by `simplify_error_factor_sloppy`), and optional `simplify_error_edge_limit` cap.
     - **Stuck Check**: If `simplified.size() > merged.size() * simplify_threshold`, marks `bounds.error = FLT_MAX`, emits the group via `outputGroup`, and does not re-clusterize.
     - **Monotonic Error & Emission**: Updates `bounds.error = max(bounds.error * simplify_error_merge_previous, error) + error * simplify_error_merge_additive`, emits the group via `outputGroup` (returning `refined`), optionally calls `dilateBorders` to offset open-border vertices outward and compensate for area loss, re-clusterizes `simplified` into `pending` with `refined`, and assigns `pending[j].bounds = bounds` so parent groups inherit conservative bounds.
4. **Terminal Root**: If a single cluster remains after the loop, emits it as a terminal group with `bounds.error = FLT_MAX`.

### 7.3 Local Indices & BVH Forest (`clodLocalIndices`, `clodBuildHierarchyBound`, `clodBuildHierarchy`)

- `clodLocalIndices` (`demo/clusterlod.h:871-874`): Forwards directly to `meshopt_extractMeshletIndices`.
- `clodBuildHierarchyBound` (`demo/clusterlod.h:876-884`): Upper bound on `clodNode` count across `level_count` per-level trees of branching factor `node_width`.
- `clodBuildHierarchy` (`demo/clusterlod.h:886-936`): Builds a forest with one BVH per DAG `depth` (`nodes[0..level_count-1]` are the per-level roots). Each level is built bottom-up by clustering node centers with `meshopt_spatialClusterPoints(..., node_width)` and merging bounds/errors via `mergeNodes`.

### 7.4 `demo/nanite.cpp` Integration & Cut Selection

- `nanite()` (`demo/nanite.cpp:70-264`) configures `clodDefaultConfig(128)` (or `clodDefaultConfigRT` when `CLRT` env var is set), sets `attribute_weights` for normals and `attribute_protect_mask = (1 << 3) | (1 << 4)` for UVs, and uses `meshopt_setAllocatorCache(1, 32 << 20)` during `clodBuild`.
- **Screen-Space Error (`boundsError`, `demo/nanite.cpp:27-32`)**:
  $$\text{screen\_error} = \frac{\text{bounds.error}}{\max(\|\text{bounds.center} - \text{camera}\| - \text{bounds.radius},\; z_{\text{near}})} \cdot \frac{\text{proj}_{11}}{2}$$
- **DAG Cut Condition** (`demo/nanite.cpp:183`, and BVH traversal `countTriangles` at `lines 42-68`):
  - A cluster is selected for rendering iff `boundsError(group.simplified) > threshold` AND (`cluster.refined < 0 || boundsError(groups[cluster.refined].simplified) <= threshold`).
  - `countTriangles` traverses each per-level BVH root, pruning subtrees where `boundsError(node.bounds) <= threshold`.
- **Diagnostics** (`demo/nanite.cpp:268-530`): `measureComponents` (union-find connected components per cluster), `measureBoundary` (cross-group shared vertices), and `sahOverhead` (binned SAH cost ratio of clusterized BLAS+TLAS vs flat triangle BVH).
