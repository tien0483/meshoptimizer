# Meshoptimizer Simplification, Remeshing, Opacity Micromaps, and Tangent/Normal Generation

Source files studied (read-only):
- [src/simplifier.cpp](file:///C:/Users/ADMIN/.agent/worktrees/67b6d/meshoptimizer/src/simplifier.cpp)
- [src/remesher.cpp](file:///C:/Users/ADMIN/.agent/worktrees/67b6d/meshoptimizer/src/remesher.cpp)
- [src/opacitymap.cpp](file:///C:/Users/ADMIN/.agent/worktrees/67b6d/meshoptimizer/src/opacitymap.cpp)
- [src/tangentspace.cpp](file:///C:/Users/ADMIN/.agent/worktrees/67b6d/meshoptimizer/src/tangentspace.cpp)
- [src/meshoptimizer.h](file:///C:/Users/ADMIN/.agent/worktrees/67b6d/meshoptimizer/src/meshoptimizer.h)

---

## 1. Exported Symbol Inventory

### 1.1 Simplification (`src/simplifier.cpp`)

| Symbol | Visibility | Role |
|---|---|---|
| `meshopt_simplify` | `MESHOPTIMIZER_API` (+ C++ template wrapper) | Edge-collapse QEM simplifier (positions only) |
| `meshopt_simplifyWithAttributes` | `MESHOPTIMIZER_API` (+ C++ template wrapper) | Edge-collapse QEM simplifier with Hoppe attribute quadrics & `vertex_lock` |
| `meshopt_simplifyWithUpdate` | `MESHOPTIMIZER_API` (+ C++ template wrapper) | In-place destructive position/attribute update during QEM simplification |
| `meshopt_simplifyEdge` | C++ linkage (internal entry point in `simplifier.cpp`, no header decl) | Shared implementation backing `simplify`, `simplifyWithAttributes`, and `simplifyWithUpdate` |
| `meshopt_simplifySloppy` | `MESHOPTIMIZER_API` (+ 2 C++ template wrappers) | Topology-ignoring grid-clustering simplifier |
| `meshopt_simplifyPrune` | `MESHOPTIMIZER_API` (+ C++ template wrapper) | Disconnected-component bounding-radius pruner |
| `meshopt_simplifyPoints` | `MESHOPTIMIZER_API` | Grid-clustering point-cloud simplifier with optional RGB color error |
| `meshopt_simplifyScale` | `MESHOPTIMIZER_API` | Returns bounding-box max extent used to convert between relative and absolute error |

**Simplification Option Flags** (`enum` in `meshoptimizer.h`, plus internal flags in `simplifier.cpp`):

| Flag | Value | Effect |
|---|---|---|
| `meshopt_SimplifyLockBorder` | `1 << 0` | Locks `Kind_Border` and `Kind_Fringe` vertices (`Kind_Locked`) |
| `meshopt_SimplifySparse` | `1 << 1` | Remaps active indices to dense subset before simplifying; errors become relative to subset extent |
| `meshopt_SimplifyErrorAbsolute` | `1 << 2` | Treats `target_error` and `result_error` as absolute units instead of relative to `extent` |
| `meshopt_SimplifyPrune` | `1 << 3` | Incrementally prunes small disconnected components whose squared bounding radius `<= error` |
| `meshopt_SimplifyRegularize` | `1 << 4` | Increases point-quadric regularization weight from `1e-7f` to `1e-1f` |
| `meshopt_SimplifyPermissive` | `1 << 5` | Promotes `Kind_Seam`/`Kind_Locked` (unless `Protect`) to `Kind_Complex` or `Kind_Fringe` |
| `meshopt_SimplifyRegularizeLight` | `1 << 6` | Increases point-quadric regularization weight from `1e-7f` to `1e-2f` |
| `meshopt_SimplifyPreserveFolds` | `1 << 7` | Experimental: adds fold-line edge quadrics for sharp creases (`dot < -0.85 * |n1| * |n2|`) |
| `meshopt_SimplifyErrorClamped` | `1 << 8` | Experimental: clamps per-vertex attribute error to `Q.w` (cumulative triangle area) |
| `meshopt_SimplifyInternalSolve` | `1 << 29` | Internal (`simplifier.cpp`): enables `solvePositions`/`solveAttributes`/`finalizeVertices` |
| `meshopt_SimplifyInternalDebug` | `1 << 30` | Internal (`simplifier.cpp`): packs `vertex_kind` (bits 28..30) and loop bit (bit 31) into output indices (disabled if sparse) |

**Per-Vertex Lock Flags** (`vertex_lock` byte array):
- `meshopt_SimplifyVertex_Lock = 1 << 0`: prevents vertex movement (propagated to all wedges sharing the same position).
- `meshopt_SimplifyVertex_Protect = 1 << 1`: blocks `meshopt_SimplifyPermissive` from promoting any wedge sharing this position to `Kind_Complex`/`Kind_Fringe`.
- `meshopt_SimplifyVertex_Priority = 1 << 2`: sets point-quadric regularization weight on primary vertex to `1.0f` (instead of `1e-7f`/`1e-2f`/`1e-1f`).

### 1.2 Experimental Remeshing (`src/remesher.cpp`)

| Symbol | Visibility | Role |
|---|---|---|
| `meshopt_remesh` | `MESHOPTIMIZER_EXPERIMENTAL` (+ C++ template wrapper) | Voxel-grid remesher with optional solidification and QEM vertex solving |
| `meshopt_RemeshShell` | `enum` (`1 << 0`) | Emits two-sided shell around surface instead of solidifying interior |
| `meshopt_RemeshSolve` | `enum` (`1 << 1`) | Solves optimal vertex positions via regularized plane quadrics and enables quadric diagonal decider |
| `meshopt_RemeshInternalDebug` | `enum` (`1 << 30`, `remesher.cpp` only) | Places vertices at voxel centers `cx + 0.5 * rscale` |

### 1.3 Opacity Micromaps (`src/opacitymap.cpp`)

| Symbol | Visibility | Role |
|---|---|---|
| `meshopt_opacityMapMeasure` | `MESHOPTIMIZER_API` | Computes per-triangle OMM subdivision level and deduplicates UV-identical requests |
| `meshopt_opacityMapEntrySize` | `MESHOPTIMIZER_API` | Returns byte size of a single OMM entry for `(level, states)` |
| `meshopt_opacityMapRasterize` | `MESHOPTIMIZER_API` | Recursively rasterizes 2-state or 4-state OMM in Vulkan "bird" order from UNORM8 alpha |
| `meshopt_opacityMapCompact` | `MESHOPTIMIZER_API` | Converts uniform OMMs to special indices (`-4..-1`), deduplicates entries, and compacts buffers |

### 1.4 Tangent Space & Normals (`src/tangentspace.cpp`)

| Symbol | Visibility | Role |
|---|---|---|
| `meshopt_generateTangents` | `MESHOPTIMIZER_API` (+ C++ template wrapper) | MikkTSpace-based per-corner tangent `(x, y, z, w)` generator |
| `meshopt_generateNormals` | `MESHOPTIMIZER_EXPERIMENTAL` (+ C++ template wrapper) | Crease-angle-aware per-corner normal generator with optional iterative smoothing |
| `meshopt_TangentCompatible` | `enum` (`1 << 0`) | Uses pure angle weighting (matching MikkTSpace) instead of `angle * dpl` area/edge weighting |
| `meshopt_TangentZeroFallback` | `enum` (`1 << 1`) | Outputs `(0, 0, 0)` instead of `(1, 0, 0)` for isolated degenerate triangles |

---

## 2. Simplification Algorithms (`src/simplifier.cpp`)

### 2.1 Common Preconditions & Rescaling
- All triangle functions assert `index_count % 3 == 0`, `vertex_positions_stride` in `[12, 256]` and divisible by `4`.
- `meshopt_simplifyEdge` additionally asserts `target_index_count <= index_count`, `target_error >= 0`, `attribute_count <= 32` (`kMaxAttributes = 32`), `vertex_attributes_stride >= attribute_count * 4 && <= 256 && % 4 == 0`, and `attribute_weights[i] >= 0`.
- **Position normalization (`rescalePositions`)**:
  - Computes AABB `[minv, maxv]` across `vertex_count` vertices (or sparse subset).
  - `extent = max(0, maxv[0] - minv[0], maxv[1] - minv[1], maxv[2] - minv[2])`.
  - `scale = (extent == 0) ? 0.f : 1.f / extent`.
  - Maps positions to `[0, 1]^3`: `p = (v - minv) * scale`.
  - `meshopt_simplifyScale` returns `extent`.
- **Attribute filtering (`rescaleAttributes`)**:
  - Attributes with `attribute_weights[i] == 0` are stripped via `attribute_remap[0..attributes_used)`.
  - Remaining attributes are scaled in-place into a compact buffer: `a_scaled = a * attribute_weights[rk]`.
- **Sparse subset (`meshopt_SimplifySparse`)**:
  - `buildSparseRemap` allocates a bitset of `ceil(vertex_count / 8)` bytes, counts unique referenced indices, builds `sparse_remap[0..unique)` (dense -> original), and rewrites `indices` to dense `[0..unique)`.
  - At the end of `meshopt_simplifyEdge`, surviving indices are mapped back: `result[i] = sparse_remap[result[i]]`.
  - Because `rescalePositions` runs after `buildSparseRemap`, relative `target_error` and `result_error` are normalized by the **subset's** `extent`, not the full mesh's `extent`.

### 2.2 Position Welding & Topological Classification
- **Position hashing (`buildPositionRemap`)**:
  - `PositionHasher` reads 3 `uint32_t` words of position, replaces `-0.0f` (`0x80000000`) with `0`, scrambles `x ^= x >> 17`, and hashes `(x * 73856093) ^ (y * 19349663) ^ (z * 83492791)`.
  - Equality uses IEEE-754 `==` (`-0.0f == +0.0f`).
  - Open-addressed hash table with quadratic probing (`bucket = (bucket + probe + 1) & hashmod`, power-of-2 size `>= count + count / 4`).
  - Produces `remap[i]` (lowest index sharing position `i`) and cyclic singly-linked ring `wedge[i]` of all vertices sharing that position.
- **Vertex classification (`classifyVertices`)**:
  - Scans `EdgeAdjacency` (built per-vertex before welding) to find unpaired half-edges (`!hasEdge(adjacency, target, vertex)`):
    - Self-edges (`target == vertex`) set `openinc[v] = openout[v] = v`, preventing degenerate triangles from falsely closing open boundaries.
    - Tracks single incoming (`openinc`) and outgoing (`openout`) open-edge neighbor; `> 1` open edges sets sentinel `v`.
  - Primary vertices (`remap[i] == i`) are classified into `VertexKind`:
    1. `Kind_Manifold` (`0`): `wedge[i] == i` and `openinc == ~0u && openout == ~0u`. (Note: non-manifold edges with 4 triangles sharing an edge have no open half-edges and are also classified as `Kind_Manifold`.)
    2. `Kind_Border` (`1`): `wedge[i] == i`, single open incoming and/or outgoing edge (`openi != i && openo != i`).
    3. `Kind_Seam` (`2`): either a *half-seam* (`wedge[i] == i` with `remap[openi] == remap[openo] && openi != i`) or a *2-wedge seam* (`wedge[wedge[i]] == i`) where both wedges have single open incoming/outgoing edges connecting to the same opposite-side post-remap vertices (`remap[openiv] == remap[openow] && remap[openov] == remap[openiw] && remap[openiv] != remap[openov]`).
    4. `Kind_Locked` (`5`): `> 1` open edges, mismatched seam endpoints, or `>= 3` wedges.
  - **`meshopt_SimplifyPermissive`**: for `Kind_Seam` or `Kind_Locked` primary vertices, if no wedge has `meshopt_SimplifyVertex_Protect`, checks if any adjoining edge across all wedges lacks an opposite edge (`!hasEdge(adjacency, edges[j].next, v, remap, wedge)`). If true -> `Kind_Fringe` (`4`); else -> `Kind_Complex` (`3`).
  - **`meshopt_SimplifyVertex_Lock`**: any locked wedge forces the primary vertex and all its wedges to `Kind_Locked`.
  - **`meshopt_SimplifyLockBorder`**: forces `Kind_Border` and `Kind_Fringe` to `Kind_Locked`.
- **Collapse Compatibility (`kCanCollapse[from][to]`)**:
  - `Manifold` -> any (`Manifold, Border, Seam, Complex, Fringe, Locked`).
  - `Border` -> `Border, Fringe, Locked`.
  - `Seam` -> `Seam, Locked`.
  - `Complex` -> `Complex, Fringe, Locked`.
  - `Fringe` -> `Fringe` only.
  - `Locked` -> none.

### 2.3 Quadric Error Metric & Weighting
A `Quadric` stores a symmetric quadratic form $Q(\mathbf{v}) = \mathbf{v}^T A \mathbf{v} + 2\mathbf{b}^T \mathbf{v} + c$ with scalar weight $w$:
- `quadricEval(Q, v)` computes $c + \mathbf{v} \cdot (2\mathbf{b} + A\mathbf{v})$.
- `quadricError(Q, v) = |quadricEval(Q, v)| / Q.w$ (or `0` if `Q.w == 0`).

**Quadric Construction**:
1. **Face quadrics (`fillFaceQuadrics`)**: for each triangle $(p_0, p_1, p_2)$, computes unit normal $\mathbf{n}$ and double-area $a = \|(p_1 - p_0) \times (p_2 - p_0)\|$. Adds plane quadric $(\mathbf{n}, -\mathbf{n}\cdot p_0)$ with weight $w = \sqrt{a}$ to all three welded primary vertices.
   - If `meshopt_SimplifyInternalSolve` is set, also accumulates `volume_gradients`: $G_V = (\mathbf{n} \cdot \frac{a}{2}, -(\mathbf{n}\cdot p_0) \cdot \frac{a}{2})$.
2. **Vertex regularization quadrics (`fillVertexQuadrics`)**: for each primary vertex, adds `quadricFromPoint(p, w)` with $w = Q_i.w \cdot \text{factor}$:
   - `1.0f` if `meshopt_SimplifyVertex_Priority` is set on the primary vertex.
   - `1e-2f` for `meshopt_SimplifyRegularizeLight`.
   - `1e-1f` for `meshopt_SimplifyRegularize`.
   - `1e-7f` by default (numerical stability).
3. **Border/Seam/Fringe edge quadrics (`fillEdgeQuadrics`)**: for each half-edge $(i_0, i_1)$ on a `Border`/`Seam`/`Fringe` matching `loop`/`loopback` (excluding `Fringe`-`Complex`), adds `quadricFromTriangleEdge` (perpendicular plane to edge in triangle plane, weight $\text{length} \cdot w_e$) plus `quadricFromTriangle` (with `QT.w = 0`), where $w_e = 0.5$ for `Seam` and $w_e = 10.0$ for `Border`/`Fringe`.
4. **Fold quadrics (`fillFoldQuadrics`, `meshopt_SimplifyPreserveFolds`)**: for paired edges where $\mathbf{n}_1 \cdot \mathbf{n}_2 < -0.85 \|\mathbf{n}_1\| \|\mathbf{n}_2\|$ (~$148^\circ$ dihedral / ~$32^\circ$ fold), adds `quadricFromTriangleEdge` from both adjacent triangles with weight `1.0f`.
5. **Attribute quadrics (`fillAttributeQuadrics`, Hoppe 1999)**:
   - For each triangle, computes triangle area $w = \frac{1}{2}\|(p_1 - p_0) \times (p_2 - p_0)\|$ and linear attribute gradients $g_k(\mathbf{p}) = \mathbf{g}_k \cdot \mathbf{p} + g_{k,w}$ via barycentric derivatives.
   - Accumulates $w \cdot \mathbf{g}_k \mathbf{g}_k^T$ into per-vertex (unwelded) `attribute_quadrics[v]` and $(w\mathbf{g}_k, wg_{k,w})$ into `attribute_gradients[v * attr_count + k]`.
   - `quadricError(Q_A, G, ..., v, a_v, clamped)` evaluates $|Q_A(v) + \sum_k a_k (a_k Q_A.w - 2(\mathbf{g}_k \cdot v + g_{k,w}))|$ **without** dividing by $Q_A.w$ (because $Q_A.w = \text{area} \propto d^2$, matching squared positional error units). If `meshopt_SimplifyErrorClamped` is set, clamps result to $\min(e, Q_A.w)$.

### 2.4 Collapse Selection, Ranking, Sorting, and Execution
Each pass in the `while (result_count > target_index_count)` loop:
1. `updateEdgeAdjacency` on current `result[0..result_count)` using welded `remap`.
2. `pickEdgeCollapses`: collects candidate half-edges where `remap[i0] != remap[i1]`, `kCanCollapse` permits at least one direction, `kHasOpposite` deduplicates `remap[i1] > remap[i0]`, and `loop`/`loopback` match for `Border`/`Seam` edges.
3. `rankEdgeCollapses`: computes `ei` (and `ej` if bidirectional), summing positional quadric error and attribute quadric errors (including `s0 -> s1` for `Kind_Seam` and all wedges `getComplexTarget` for `Kind_Complex`/`Kind_Fringe`). Picks cheaper direction.
4. `sortEdgeCollapses`: 12-bit counting sort on `(errorui << 1) >> 20` clamped to `sort_bins = 2560` (exponent range $[-127, 32)$).
5. `performEdgeCollapses`:
   - `error_limit = (target_error * target_error) / (error_scale * error_scale)`, where `error_scale = (options & meshopt_SimplifyErrorAbsolute) ? vertex_scale : 1.f`.
   - Terminates pass early if `c.error > error_limit`, `triangle_collapses >= triangle_collapse_goal`, or `c.error > error_goal && c.error > result_error && triangle_collapses > triangle_collapse_goal / 6`, where `error_goal = 1.5f * collapses[collapse_order[edge_collapse_goal]].error`.
   - Skips if `collapse_locked[r0] | collapse_locked[r1]` (one collapse per vertex neighborhood per pass).
   - **Flip check (`hasTriangleFlips`)**: rejects collapse if any surviving adjacent triangle $(a, b, v_0) \to (a, b, v_1)$ rotates normal by more than ~75.5 degrees: $\mathbf{n}_{bc} \cdot \mathbf{n}_{bd} \le 0.25 \sqrt{\|\mathbf{n}_{bc}\|^2 \|\mathbf{n}_{bd}\|^2}$.
   - Updates `collapse_remap` (including seam pair `s0 -> s1` or all complex/fringe wedges), locks `r0` and `r1`, and increments `triangle_collapses` by `1` (`Kind_Border`) or `2` (others).
6. `updateQuadrics` merges quadrics and gradients into target vertices (and updates `vertex_error` when attributes are present), `remapEdgeLoops` updates `loop`/`loopback`, and `remapIndexBuffer` compacts `result` dropping triangles with duplicate welded vertices.
7. Output error: `*out_result_error = sqrtf(result_error) * error_scale`.

### 2.5 Component Pruning (`meshopt_SimplifyPrune` & `meshopt_simplifyPrune`)
- `buildComponents`: union-find on welded vertices (`remap[i]`) assigning sequential component IDs.
- `measureComponents`: computes vertex-average centroid per component and maximum squared distance `r^2` from centroid (bounding sphere radius squared).
- `pruneComponents`: retains triangles whose component has `component_errors[c] > error_cutoff` and updates `nexterror` to minimum remaining `component_errors[c]`.
- In `meshopt_simplifyEdge`, pruning runs incrementally after each collapse pass when `component_nexterror <= vertex_error`, and in a post-loop growing `component_cutoff = min(component_nexterror * 1.5f, error_limit)` until `result_count <= target_index_count` or `component_nexterror > error_limit`.

### 2.6 In-Place Position & Attribute Update (`meshopt_simplifyWithUpdate`)
- `solvePositions`: for surviving `Kind_Manifold` and `Kind_Complex` primary vertices:
  - Regularizes `Q` with `quadricFromPoint(vp, Q.w * 1e-4f)`.
  - If `attribute_count > 0`, calls `quadricReduceAttributes` across all wedges (Schur complement $Q \mathrel{+}= Q.w A - \frac{Q.w}{A.w} \sum_k \mathbf{g}_k \mathbf{g}_k^T$) and uses `volume_gradients[i]` as a Lagrange-multiplier linear constraint.
  - Solves $LDL^T$ (`quadricSolve`, pivot threshold `eps = 1e-6f * Q.w`).
  - Rejects `p` if solve fails, `||p - vp|| > getNeighborhoodRadius`, `hasTriangleFlips`, or `quadricError(Q_orig, p) > quadricError(Q_orig, vp) * 1.5f + 1e-6f`.
- `solveAttributes`: evaluates $a_k = (\mathbf{g}_k \cdot \mathbf{p} + g_{k,w}) / A.w$. For `Complex`/`Fringe` vertices where all wedges originally shared the same attribute value, uses the highest-weight wedge's quadric/gradient so continuity is preserved.
- `finalizeVertices`: unscales positions (`p * vertex_scale + vertex_offset`) and attributes (`sa[k] / attribute_weights[rk]`), skipping `meshopt_SimplifyVertex_Lock` and `Kind_Locked` positions.

### 2.7 Sloppy Simplification (`meshopt_simplifySloppy`)
- Quantizes normalized `[0, 1]^3` positions onto a `grid_size^3` grid (`grid_size <= 1024`):
  - `vertex_ids[i] = (xi << 20) | (yi << 10) | zi` with `xi = int(v.x * (grid_size - 1) + 0.5f)`.
  - Locked vertices (`vertex_lock[i] & meshopt_SimplifyVertex_Lock`) receive unique IDs `(1 << 30) | i`.
- **Guided search**: `min_grid = int(1.f / clamp(target_error, 1e-3f, 1.f))`, `max_grid = 1025`, initial guess `int(sqrtf(target_index_count / 6) + 0.5f)`. Runs up to 5 passes of 3-point inverse interpolation (`interpolate`) followed by up to 10 passes of binary search to find the largest `min_grid` with `triangles <= target_index_count / 3`.
- Builds per-cell quadrics (`fillCellQuadrics`, weight `3.f` if all 3 corners map to the same cell, else `1.f`), picks the input vertex in each cell minimizing `quadricError` (`fillCellRemap`), and deduplicates surviving triangles (`filterTriangles`, rotating each triangle so its smallest index is first before hashing).

### 2.8 Point Cloud Simplification (`meshopt_simplifyPoints`)
- Uses the same `computeVertexIds` + 5-interpolation / 10-binary guided search on `countVertexCells` to find `min_grid` with `vertices <= target_vertex_count`.
- `fillCellReservoirs` averages vertex positions and optional RGB colors (`vertex_colors`) per cell.
- `fillCellRemap` selects the point in each cell minimizing `pos_error + color_weight_scaled^2 * col_error`, where `color_weight_scaled = color_weight * (min_grid == 1 ? 1.f : 1.f / (min_grid - 1))`.

---

## 3. Experimental Voxel Remeshing (`src/remesher.cpp`)

`meshopt_remesh` constructs a watertight (or two-sided shell) triangle soup approximating the input mesh on a uniform voxel grid of `resolution` in `[4, 256]`:

1. **Grid Measurement (`measureGrid`)**:
   - Computes AABB `[minv, maxv]` and `extent = max(maxv - minv) * (resolution + 1e-2f) / float(resolution)`.
   - `scale = (extent == 0) ? 0.f : (resolution - 2) / extent` (reserving a 1-voxel empty margin on all 6 faces of the `resolution^3` grid).
   - Centers mesh via `offset[j] = minv[j] - (extent - (maxv[j] - minv[j])) * 0.5f`.
2. **Pass 1 Voxelization (`voxelize`, `voxels == NULL`)**:
   - For each non-degenerate triangle, computes `samples = clamp(int(max_edge * scale * 2.f), 1, resolution * 2)` and samples barycentric grid `(u/samples, v/samples)` for `u + v <= samples`, tagging `grid[idx] = 1`.
3. **Row Packing (`rowpack`)**:
   - Compacts each `(y, z)` row of `grid`: empty rows get `rowmap[row] = ~0u`; non-empty rows assign 1-based local voxel offsets `1..count` (`assert(count < 255)`, reserving `0` for empty and `0xff` for interior).
4. **Solidification (`solidify`, skipped if `meshopt_RemeshShell`)**:
   - Marks `0` voxels in non-empty interior rows as `0xff` (`inside`), then flood-fills `0` (`outside`) from boundary rows using a row worklist (`worklist` + `queued`), propagating left-to-right, right-to-left, and to 4-connected `(y±1, z±1)` neighbors.
5. **Pass 2 Voxelization (`voxelize`, `voxels != NULL`)**:
   - Accumulates `octants` bitmask (`(hx & 1) | ((hy & 1) << 1) | ((hz & 1) << 2)`), weighted centroid `(px, py, pz, w)` with `weight = area / ((samples + 1) * (samples + 2))`, and (if `meshopt_RemeshSolve`) plane quadric `(nx, ny, nz, -(n·p))` with the same `weight`.
6. **Vertex Solving (`solve`)**:
   - Default: uses voxel centroid `vox.px / vox.w`.
   - `meshopt_RemeshSolve`: solves regularized 3x3 system $(A + \lambda w I)\mathbf{p} = \lambda w \bar{\mathbf{p}} - \mathbf{b}$ via $LDL^T$ (`voxelSolve`, $\lambda = 0.03$, `eps = 1e-6f * vox.w`). Accepts solution if `||s - p||^2 < 3.f / (scale * scale)` and clamps to `[cx, cx + rscale]^3`.
7. **Polygonization (`polygonize`)**:
   - Static table `kTriangleTable[256][2][5]` generated at startup from 24 `kBaseCases` via 90-degree X/Y rotations. Unlike classical Marching Cubes (which places vertices on edges), vertices are placed at **occupied voxel centers/solved positions** (corners of the dual grid).
   - For each `2x2x2` cube with `cube` bitmask neither `0` nor `0xff`:
     - If `destination == NULL`, adds `kTriangleCount[cube]` (exact upper bound without running Pass 2 or `solve`).
     - `kTriangleAlt[cube] == 1`: `octantDecider` selects alternate triangulation if all occupied/border corners have their interior octant `(7 - c)` empty.
     - `kTriangleAlt[cube] == 2` and `meshopt_RemeshSolve`: `quadricDecider` sums the 4 corner quadrics (`(a+d)+(b+c)`) and switches to alternate diagonal `ad` if `error0 > sum.w * (0.1f * rscale)^2` and `error1 < error0 * 0.85f^2`.
   - Emits up to `max_triangle_count` unindexed triangles (9 floats each), returning total triangle count.

---

## 4. Opacity Micromap (OMM) Pipeline (`src/opacitymap.cpp`)

1. **Entry Size (`meshopt_opacityMapEntrySize`)**:
   - Asserts `level in [0, 12]` and `states in {2, 4}`.
   - `getLevelSize(level, states) = ((1 << (level * 2)) * (states >> 1) + 7) >> 3` (1 bit/micro-triangle for 2-state, 2 bits/micro-triangle for 4-state, $4^{\text{level}}$ micro-triangles).
2. **Measurement & Deduplication (`meshopt_opacityMapMeasure`)**:
   - Asserts `texture_width, texture_height in [1, 16384]`, `max_level in [0, 12]`, `target_edge >= 0`.
   - If `target_edge > 0`: `uvarea = 0.5 * |cross_2d| * texture_width * texture_height`, `level = clamp(int(log2f(max(sqrtf(uvarea) / target_edge, 1.f)) + 0.5f), 0, max_level)`. Otherwise `level = max_level`.
   - Quantizes UVs to quarter-texel subpixels: `quantizeSubpixel(v, size) = int(v * float(int(size) * 4) + (v >= 0 ? 0.5f : -0.5f))`.
   - Deduplicates `(su0, sv0, su1, sv1, su2, sv2, level)` via MurmurHash2 (`TriangleOMMHasher`), outputting unique `levels`, `sources` (first triangle index), and per-triangle `omm_indices`.
3. **Rasterization (`meshopt_opacityMapRasterize`)**:
   - **Texture sampling (`sampleTexture`)**: wraps UVs outside `[0, 1]` via `u - floorf(u)` when `|u - 0.5f| > 0.5f`; converts to 16.8 fixed-point `uf = max(0, int(u * width * 256.f - 127.5f))`; performs integer bilinear interpolation on UNORM8 alpha (`stride` 1..4) with clamped edge offsets (`0` at right/bottom border), returning `axy / (255.f * 65536.f)`.
   - **Edge sampling**: `edgeres = clamp(int(uvedge * 0.75f), 0, 7)` (~2px spacing). Fast path `rasterizeOpacity1` at `level == 1 && edgeres > 0` shares edge samples across the 4 sub-triangles.
   - **Subdivision order**: Vulkan "bird" traversal (`0: (c0, c01, c20)`, `1: (c20, c12, c01)` [flipped], `2: (c01, c1, c12)`, `3: (c12, c20, c2)` [flipped]).
   - **State estimation (`rasterizeOpacity0`)**:
     - `coverage = (a0 + a1 + a2) * 0.12f + ac * 0.64f` (or `ac * 0.22f + edge_pass_frac_sum * 0.23f + (a0 + a1 + a2) * 0.03f` when `edgeres > 0`).
     - `states == 2`: bit `coverage >= 0.5f`.
     - `states == 4`: `0` (transparent) if all corners & center `< 0.5f` (and all edge samples `< 0.5f`); `1` (opaque) if all `> 0.5f` (and all edge samples `>= 0.5f`); otherwise `2 + (coverage >= 0.5f)` (`2` = unknown-transparent, `3` = unknown-opaque).
4. **Compaction (`meshopt_opacityMapCompact`)**:
   - `getSpecialIndex`: if all micro-triangles in an entry share the same state `first`, returns special index `-(1 + first)` (`-1`..-`4`, handling the 4-bit partial byte at `level == 1, states == 2`).
   - Otherwise deduplicates identical `(level, bytes)` entries via MurmurHash2 (`OMMHasher`), compacts `data`/`levels`/`offsets` in-place, and remaps `omm_indices[0..triangle_count)`.

---

## 5. Tangent Space & Normal Generation (`src/tangentspace.cpp`)

### 5.1 Tangent Generation (`meshopt_generateTangents`)
- **Preconditions**: `indices || index_count == vertex_count`, `index_count % 3 == 0`, `index_count < (3u << 30)`, strides in `[12, 256]` (UVs `[8, 256]`) and `% 4 == 0`.
- **Welding & Adjacency**: `buildVertexRemap<false>` welds vertices with identical `(pos, normal, uv)` (`-0.0f` canonicalized to `0` for pos/normal; `(t[0] ^ t[1]) & 0x7fffffff` for UV hash). `buildCornerAdjacency` packs `(face << 2) | corner`.
- **Face Tangents (`computeFaceTangents`)**:
  - `dp1 = pb - pa`, `dp2 = pc - pa`, `dt1 = tb - ta`, `dt2 = tc - ta`.
  - `r = dt2.y * dp1 - dt1.y * dp2` (MikkTSpace eq. 42).
  - `det = dt1.x * dt2.y - dt1.y * dt2.x`; `rw = (det == 0.f || degenerate_pos) ? 0.f : (det > 0.f ? 1.f : -1.f)`.
  - Normalizes `r * (rw / |r|)`.
- **Group Merging (`mergeTangentGroups`)**:
  - Union-find (`follow2`) around each welded vertex merges adjacent corners when UV orientations agree or either is degenerate (`(facesign[ti] | facesign[tj]) != 3`), using `facegroups` so degenerate faces inherit a single concrete sign without bridging `+1` and `-1` islands.
- **Accumulation (`accumulateTangents`)**:
  - Projects face tangent onto vertex normal: `s = t - n * dot(t, n)`.
  - Projects triangle edges onto tangent plane, computes incident angle via `optacos` (Hastings degree-2 approximation: $\sqrt{1 - |x|}(1.570337 - 0.2053972|x| + 0.05147786|x|^2)$, max error `~5e-4`).
  - Weight `w = angle / |s|` (multiplied by `dpl = sqrt(|dp1|^2 * |dp2|^2)` unless `meshopt_TangentCompatible` is set).
- **Finalization**: sets `.w = (facesign[fg] & 1) ? 1.f : -1.f` (degenerate isolated faces canonicalize to `-1`), normalizes `.xyz`, and falls back to `(1, 0, 0)` on zero-length tangents unless `meshopt_TangentZeroFallback` is set.

### 5.2 Experimental Normal Generation (`meshopt_generateNormals`)
- **Preconditions**: same index/position stride bounds, `crease_angle in [0, 3.1415927f]`, `smoothing >= 0`.
- **Welding & Grouping**: `buildVertexRemap<true>` welds by position only. `mergeNormalGroups` unions adjacent non-degenerate corners when `dot(fi, fj) > cosf(crease_angle)`. Unattached degenerate corners join the first adjacent non-degenerate group without bridging across hard edges.
- **Accumulation & Smoothing**:
  - `accumulateNormals` weights each face normal by `optacos(cosa) * dpl` (3D incident angle * edge-length product).
  - Normalizes group roots, then runs `passes = min(int(ceilf(smoothing)), 10)` of `smoothNormals` with `alpha = 0.5f * min(rem, 1.f)`:
    - Accumulates symmetric edge deltas `(nb - na) * w` where `w = max(dot(na, nb), 0)^2`, averages by edge count `s[3]`, adds `alpha * avg_delta`, and renormalizes.
  - Propagates group roots to all `index_count` corners.

---

## 6. Interactions with Quantization & Remapping

1. **Pre-simplification quantization vs. welding**:
   - `buildPositionRemap` (`simplifier.cpp`) and `buildVertexRemap` (`tangentspace.cpp`) hash exact float3 bit-patterns (`-0.0f` -> `+0.0f`). If vertex positions were quantized (e.g., via `meshopt_quantizeHalf` / `meshopt_quantizeFloat`) *before* simplification, distinct vertices that quantize to the same grid point are welded together, which can alter topology classification (`Kind_Manifold` vs `Kind_Seam`).
   - Conversely, `meshopt_simplifyWithUpdate` modifies `vertex_positions` and `vertex_attributes` in-place as `float`s; any prior quantization (half-float, UNORM/SNORM) is overwritten and must be re-applied afterward.
2. **Post-simplification vertex compaction**:
   - `meshopt_simplify`, `meshopt_simplifyWithAttributes`, `meshopt_simplifyWithUpdate`, `meshopt_simplifySloppy`, and `meshopt_simplifyPrune` return an index buffer referencing the *original* vertex buffer. Call `meshopt_optimizeVertexFetchRemap` / `meshopt_optimizeVertexFetch` to remove unreferenced vertices and compact the vertex buffer.
3. **Per-corner outputs (`remesh`, `generateTangents`, `generateNormals`)**:
   - `meshopt_remesh` emits an unindexed triangle soup (`3 * triangle_count` vertices).
   - `meshopt_generateTangents` (`index_count * 4` floats) and `meshopt_generateNormals` (`index_count * 3` floats) emit per-corner streams. To re-index into a compact mesh, deindex existing attributes and run `meshopt_generateVertexRemapMulti` + `meshopt_remapVertexBuffer` + `meshopt_remapIndexBuffer`.
4. **Provoking vertex sensitivity (`opacityMapRasterize`)**:
   - OMM "bird" subdivision order is sensitive to triangle corner order `(uv0, uv1, uv2)`. Running `meshopt_optimizeMeshletLevel` (`level >= 1`) or `meshopt_generateProvokingIndexBuffer` may rotate triangle corners and invalidate previously rasterized OMMs unless OMMs are measured/rasterized after final corner ordering (or triangles are rotated consistently).

---

## 7. Rust Numeric & Float Determinism Considerations

- **Negative zero (`-0.0f`)**: `PositionHasher` and `VertexHasherF` explicitly normalize `0x80000000` -> `0` so `-0.0f` and `+0.0f` hash identically. In Rust, use `f32::to_bits()` and `if bits == 0x8000_0000 { 0 } else { bits }` before hashing, while using `==` for equality.
- **Transcendental & rounding functions**:
  - `sqrtf`, `cosf`, `log2f`, `floorf`, `ceilf` in C `libm` can differ by 1 ULP from Rust `f32::sqrt`/`cos`/`log2`/`floor`/`ceil` across platforms (and `no_std` vs `std`).
  - `meshopt_opacityMapMeasure` (`log2f` + `int(levelf + 0.5f)`) and `meshopt_opacityMapRasterize` (`floorf`, `int(u * widthf - 127.5f)`) can shift a boundary texel or subdivision level by 1 on exact ties.
- **FMA contraction**: C++ compilers with `-ffp-contract=fast` (default in GCC/Clang at `-O2`) may fuse `a * b + c` into FMA in `quadricEval`, `quadricFromAttributes`, `quadricSolve`, `voxelSolve`, and `computeFaceTangents`, whereas Rust does not contract float ops unless `mul_add` is explicit. For bit-exact parity with C++, disable FMA contraction or match `mul_add` explicitly; otherwise expect small ULP differences in near-degenerate quadric solves and `hasTriangleFlips` boundary cases.
- **Counting sort (`sortEdgeCollapses`)**: relies on IEEE-754 non-negative `float` bit representation (`(error.to_bits() << 1) >> 20`). Ensure `error` is never `-0.0f` or `NaN` (`NaN` clamps to `sort_bins - 1 = 2559`).
- **Truncation vs rounding**: `int(x + 0.5f)` in C++ truncates toward zero (valid for non-negative `x`; `quantizeSubpixel` explicitly branches `v >= 0 ? 0.5f : -0.5f`). In Rust, `as i32` also truncates toward zero (saturating on overflow since Rust 1.45), whereas C++ float-to-int overflow is UB.
