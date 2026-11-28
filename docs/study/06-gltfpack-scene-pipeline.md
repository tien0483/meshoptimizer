# `gltfpack` CLI & End-to-End Scene Pipeline Specification

> **Scope & Provenance**: Study-only reverse-engineering specification derived from source inspection of `gltf/gltfpack.h`, `gltf/gltfpack.cpp`, `gltf/README.md`, `gltf/parsegltf.cpp`, `gltf/parseobj.cpp`, `gltf/parselib.cpp`, `gltf/json.cpp`, `gltf/fileio.cpp`, `gltf/node.cpp`, `gltf/mesh.cpp`, `gltf/material.cpp`, `gltf/animation.cpp`, `gltf/splats.cpp`, `gltf/image.cpp`, `gltf/encodebasis.cpp`, `gltf/encodewebp.cpp`, `gltf/stream.cpp`, and `gltf/write.cpp` (version `1.3` / `MESHOPTIMIZER_VERSION`).

---

## 1. Architecture Overview

`gltfpack` is a single-binary scene optimizer and packer built on top of `meshoptimizer` (`src/meshoptimizer.h`) and three single-header parsers (`gltf/parselib.cpp`):
- **`extern/cgltf.h`**: glTF 2.0 / GLB parsing, buffer loading, validation, base64/URI decoding, and world-transform evaluation.
- **`extern/fast_obj.h`**: Wavefront `.obj` + `.mtl` parsing.
- **`extern/micro_ply.h`**: Binary/ASCII `.ply` parsing for 3D Gaussian Splatting (3DGS).
- **Optional Texture Encoders**:
  - `WITH_BASISU` (`gltf/encodebasis.cpp`): Basis Universal (`basisu::basis_compressor`) producing KTX2 (`ETC1S` or `UASTC` + Zstandard).
  - `WITH_LIBWEBP` (`gltf/encodewebp.cpp`): `libwebp` (`WebPEncode`), optionally reusing BasisU's PNG/JPEG decoders when `WITH_LIBWEBP_BASIS` is defined.
- **Execution Targets** (`gltf/gltfpack.cpp`):
  - Native CLI (`main`).
  - WASI (`__wasi__` -> `pack()` entry point, `chdir("/gltfpack-$pwd")`, no BasisU/WebP).
  - LibFuzzer (`GLTFFUZZ` -> `LLVMFuzzerCustomMutator` + `LLVMFuzzerTestOneInput` calling `parseGlb` and `process`).

At startup in `main()` (`gltf/gltfpack.cpp:1373-1374`), `gltfpack` pins the meshoptimizer codec versions:
```cpp
meshopt_encodeVertexVersion(0);
meshopt_encodeIndexVersion(1);
```

---

## 2. Complete CLI Flag Reference & Interactions

Default `Settings` (`defaults()`, `gltf/gltfpack.cpp:1300-1326`):
- `quantize = true`
- `pos_bits = 14`, `tex_bits = 12`, `nrm_bits = 8`, `col_bits = 8`
- `pos_normalized = false`, `pos_float = false`, `tex_float = false`, `nrm_float = false`
- `trn_bits = 16`, `rot_bits = 12`, `scl_bits = 16`
- `anim_freq = 30`, `anim_const = false`
- `keep_nodes = false`, `keep_materials = false`, `keep_extras = false`, `keep_attributes = false`
- `mesh_dedup = true`, `mesh_merge = false`, `mesh_instancing = false`, `mesh_interleaved = false`, `mesh_tangents = false`, `mesh_normals = false`
- `normals_crease = 0.f`
- `simplify_ratio = 1.f`, `simplify_error = 1e-2f` (all simplify booleans `false`)
- `texture_ktx2 = false`, `texture_webp = false`, `texture_embed = false`, `texture_ref = false`, `texture_pow2 = false`, `texture_flipy = false`, `texture_jobs = 0`
- Per-class (`Generic`, `Color`, `Normal`, `Attrib`): `texture_mode = TextureMode_Raw`, `texture_scale = 1.f`, `texture_quality = 8`, `texture_limit = 0`
- `splats_dim = 2`
- `compress = false`, `compressmore = false`, `compresskhr = false`, `fallback = false`
- `verbose = 0`

### 2.1 Basics & Diagnostics

| Flag | Arguments | Effect / Clamping | Notes |
|---|---|---|---|
| `-i` | `<file>` | Sets `input` path | Must be `.gltf`, `.glb`, `.obj`, or `.ply` (case-insensitive via `getExtension`). Only first `-i` accepted. |
| `-o` | `<file>` | Sets `output` path | Must be `.gltf` or `.glb`. `.glb` forces `settings.texture_embed = true`. |
| `-r` | `<file>` | Sets `report` JSON path | Writes `generator`, `scene`, `render`, and `data` summary JSON (`printReport`). |
| `-v` | none | `verbose = 1` | If `argc == 2` (`gltfpack -v`), prints `gltfpack <version>` and exits `0`. Otherwise prints input/output mesh & buffer stats. |
| `-vv` | none | `verbose = 2` | Prints `-v` stats plus per-attribute (`printAttributeStats`) and per-image-class (`printImageStats`) byte/bit breakdowns. |
| `-h` | none | `help = true` | Prints full help to `stderr` and returns `1`. |
| `-test` | `<files...>` | `test = true` | Runs `gltfpack(path, NULL, NULL, settings)` on each trailing positional argument without writing output. |

### 2.2 Compression & Quantization Modes

| Flag | Arguments | Effect | Interactions & Constraints |
|---|---|---|---|
| `-c` | none | `compress = true` | Enables `EXT_meshopt_compression` (or `KHR_meshopt_compression` if `-ce khr` / `.ply`). |
| `-cc` | none | `compress = true`, `compressmore = true` | Enables octahedral normal/tangent filters, quaternion rotation filters, exponential filters, `meshopt_optimizeVertexCacheStrip`, and splat opacity pruning / int8 SH1-3. Incompatible with `-cf`. |
| `-cf` | none | `compress = true`, `fallback = true` | Writes uncompressed fallback buffer (`<out>.fallback.bin`) as glTF buffer `1` with `fallback: true`. Incompatible with `-cc`, `-vpf`, `-vtf`, `-vnf`, and `.ply`. |
| `-cz` | none | `compress = true`, `compressmore = true`, `compresskhr = true` | Same as `-cc -ce khr`; enables `KHR_meshopt_compression` and vertex compression level `3` (vs `2` for `-ce khr`, `0` for `EXT`). |
| `-ce` | `ext\|khr` | `compress = true`, `compresskhr = (arg == "khr")` | Selects `EXT_meshopt_compression` (`level = 0`) vs `KHR_meshopt_compression` (`level = 2`, or `3` if `compressmore`). |
| `-noq` | none | `quantize = false` | Disables vertex/splat quantization (`KHR_mesh_quantization` and `KHR_texture_transform` quantization omitted). Note: `COLOR_0` is still written as `uint8`/`uint16` via `encodeColor` unless `compresskhr && compressmore`. |

### 2.3 Vertex Precision & Attributes

| Flag | Arguments | Default | Range / Clamping | Effect |
|---|---|---|---|---|
| `-vp` | `N` | `14` | `[1, 16]` | Position quantization bits (integer/normalized or float mantissa bits with `-vpf`). |
| `-vt` | `N` | `12` | `[1, 16]` | Texture coordinate quantization bits (and splat `SCALE` bits). |
| `-vn` | `N` | `8` | `[1, 16]` | Normal quantization bits; tangents clamp `N` to `min(N, 8)`. Also drives splat `ROTATION` bits (`N + (compressmore ? 0 : 1)`, clamped `[4, 16]`). |
| `-vc` | `N` | `8` | `[1, 16]` | Vertex color quantization bits; also drives splat opacity & SH bits. |
| `-vpi` | none | active | — | Integer position attributes (`uint16` `normalized=false`, `byteStride=8`). Inserts dequantization `translation`/`scale` on mesh nodes. |
| `-vpn` | none | `false` | — | Normalized `uint16` position attributes (`normalized=true`, `node_scale` scaled by `65535`). |
| `-vpf` | none | `false` | — | Floating-point (`r_32f`) quantized positions via `meshopt_quantizeFloat` or `meshopt_encodeFilterExp`; avoids dequantization node transforms. |
| `-vtf` | none | `false` | — | Floating-point (`r_32f`) quantized UVs; avoids `KHR_texture_transform` quantization. |
| `-vnf` | none | `false` | — | Floating-point (`r_32f`) quantized normals. |
| `-vi` | none | `false` | — | Interleaves all non-morph-target vertex attributes of a primitive into a single `BufferView` with `filters = false`. |
| `-gt` | none | `false` | — | Generates tangent frames (`meshopt_generateTangents`) when material needs tangents (or `-kv`), replacing existing tangents. |
| `-gn` | `A` | `false` (`0.f`) | `[0.f, 180.f]` | Generates normals when absent (`meshopt_generateNormals`) with crease angle `A` degrees, unless `unlit` (overridden by `-kv`). Errors if `GLTFPACK_NO_EXPERIMENTAL` is defined. |
| `-kv` | none | `false` | — | Keeps source vertex attributes (`filterStreams` skipped); forces `-gt`/`-gn` even if material doesn't require them. |

### 2.4 Simplification

| Flag | Arguments | Default | Range / Clamping | Effect |
|---|---|---|---|---|
| `-si` | `R` | `1.f` | `[0.f, 1.f]` | Target triangle (or point) count ratio. Triggers `computeMeshQuality` when `< 1`. |
| `-se` | `E` | `0.01f` | `[0.f, 1.f]` | Maximum simplification error (divided by `mesh.quality` per primitive). |
| `-sv` | none | `false` | — | Uses `meshopt_simplifyWithUpdate` (updates vertex positions & attributes; sets UV weight `1.f`). Disabled if mesh has morph targets or `TEXCOORD_1`. |
| `-sp` | none | `false` | — | Adds `meshopt_SimplifyPermissive` and locks UV discontinuities / mirror-split vertices via `simplifyProtect`. |
| `-sa` | none | `false` | — | Aggressive fallback: if precise simplifier stops above `target_index_count`, runs `meshopt_simplifySloppy` with `target_error_aggressive = 0.1f`. |
| `-slb` | none | `false` | — | Adds `meshopt_SimplifyLockBorder` instead of `meshopt_SimplifyPrune`. |

### 2.5 Animations & Gaussian Splats

| Flag | Arguments | Default | Range / Clamping | Effect |
|---|---|---|---|---|
| `-at` | `N` | `16` | `[1, 24]` | Translation keyframe mantissa bits (`meshopt_encodeFilterExp` when `compressmore`). |
| `-ar` | `N` | `12` | `[4, 16]` | Rotation keyframe quaternion bits (`meshopt_encodeFilterQuat` when `compressmore && !has_tangents`). |
| `-as` | `N` | `16` | `[1, 24]` | Scale keyframe mantissa bits (`meshopt_encodeFilterExp` when `compressmore`). |
| `-af` | `N` | `30` | `[0, 100]` | Resampling frequency in Hz (`0` disables resampling). |
| `-ac` | none | `false` | — | Keeps constant animation tracks even when `track.dummy` is true (matches base node transform). |
| `-gsd` | `N` | `2` | `[0, 3]` | Maximum spherical harmonics degree retained for `.ply` Gaussian Splats. |

### 2.6 Scene & Material Control

| Flag | Arguments | Default | Effect |
|---|---|---|---|
| `-kn` | none | `false` | Keeps named nodes and their mesh attachments. Warns and disables `-mm` / `-mi` detaching on named nodes; also prevents `canMergeMeshNodes` on named nodes. |
| `-km` | none | `false` | Keeps named materials (even if unused) and disables merging of named materials. |
| `-ke` | none | `false` | Preserves `extras` on scenes, nodes, primitives, and materials (`asset.extras` and `mesh.targetNames` are always preserved). |
| `-mdd` | none | `dedup=true` | Disables `dedupMeshes` (prints temporary/avoid-production warning). |
| `-mm` | none | `false` | Merges multiple node instances of the same mesh into world space (`mergeMeshInstances`) when `canTransformMesh` holds. |
| `-mi` | none | `false` | Serializes multiple node instances of the same mesh using `EXT_mesh_gpu_instancing`. |

### 2.7 Textures

All texture flags accept an optional class mask `C` (comma-separated subset of `color`, `normal`, `attrib`; omitted = all `TextureKind__Count` classes including `Generic`).

| Flag | Arguments | Default | Range | Effect |
|---|---|---|---|---|
| `-tc` | `[C]` | `Raw` | — | Sets `texture_ktx2 = true` and `texture_mode = TextureMode_ETC1S`. |
| `-tu` | `[C]` | `Raw` | — | Sets `texture_ktx2 = true` and `texture_mode = TextureMode_UASTC`. |
| `-tw` | `[C]` | `Raw` | — | Sets `texture_webp = true` and `texture_mode = TextureMode_WebP`. |
| `-tq` | `[C] N` | `8` | `[1, 10]` | Sets `texture_quality` (sets `require_texc = true`). |
| `-ts` | `[C] R` | `1.f` | `[0.f, 1.f]` | Sets `texture_scale` (sets `require_texc = true`). |
| `-tl` | `[C] N` | `0` | any int | Sets `texture_limit` max dimension in pixels (`0` = unlimited; sets `require_texc = true`). |
| `-tp` | none | `false` | — | Resizes to nearest power-of-2 (`roundPow2` rounds down if `value > 128 && result * 3 / 4 > value`; sets `require_texc = true`). |
| `-tfy` | none | `false` | — | Sets `params.m_y_flip = true` during BasisU encoding (sets `require_texc = true`). |
| `-tj` | `N` | `0` | `[0, 128]` | Worker threads for BasisU/WebP (`0` = `std::thread::hardware_concurrency()`). |
| `-tr` | none | `false` | — | Keeps original external image URIs instead of copying/embedding. Incompatible with `-tc/-tu/-tw`. |

---

## 3. Supported glTF Extensions & Custom Attributes

`gltfpack` tracks 22 extensions in `process()` (`gltf/gltfpack.cpp:894-917`):

| Extension | `used` Condition | `required` |
|---|---|---|
| `KHR_mesh_quantization` | `settings.quantize && ext_quantization` | `true` |
| `EXT_meshopt_compression` / `KHR_meshopt_compression` | `settings.compress` | `!settings.fallback` |
| `KHR_texture_transform` | `(settings.quantize && !settings.tex_float && !json_textures.empty()) \|\| ext_texture_transform` | `false` |
| `KHR_materials_pbrSpecularGlossiness` | any kept material uses it | `false` |
| `KHR_materials_clearcoat` | any kept material uses it | `false` |
| `KHR_materials_transmission` | any kept material uses it | `false` |
| `KHR_materials_ior` | any kept material uses it | `false` |
| `KHR_materials_specular` | any kept material uses it | `false` |
| `KHR_materials_sheen` | any kept material uses it | `false` |
| `KHR_materials_volume` | any kept material uses it | `false` |
| `KHR_materials_emissive_strength` | any kept material uses it | `false` |
| `KHR_materials_iridescence` | any kept material uses it | `false` |
| `KHR_materials_anisotropy` | any kept material uses it | `false` |
| `KHR_materials_dispersion` | any kept material uses it | `false` |
| `KHR_materials_diffuse_transmission` | any kept material uses it | `false` |
| `KHR_materials_unlit` | any kept material uses it | `false` |
| `KHR_materials_variants` | `data->variants_count > 0` | `false` |
| `KHR_lights_punctual` | `data->lights_count > 0` | `false` |
| `KHR_texture_basisu` | `(!json_textures.empty() && settings.texture_ktx2) \|\| ext_texture_basisu` | `true` |
| `KHR_gaussian_splatting` | `ext_splatting` (`.ply` input) | `true` |
| `EXT_texture_webp` | `(!json_textures.empty() && settings.texture_webp) \|\| ext_texture_webp` | `true` |
| `EXT_mesh_gpu_instancing` | `ext_instancing` | `true` |

**Unsupported / Rejected**:
- `KHR_draco_mesh_compression` in `extensionsRequired` causes `parseGltf` to fail with `"file requires Draco mesh compression support"`.
- Other unknown `extensionsRequired` entries emit a warning and are stripped.
- `KHR_gaussian_splatting` is only generated from `.ply` inputs; it is not parsed from input glTF files.

**Custom Attributes & Extras**:
- Vertex attributes `_ID`, `_BATCHID`, and `_FEATURE_ID_*` (`isIdAttribute` in `gltf/parsegltf.cpp:151-156`) are preserved as scalar integer attributes (up to `kMaxStreams = 16` per primitive).
- Instance attribute `_COLOR_0` (`EXT_mesh_gpu_instancing`) is preserved as `VEC3`/`VEC4`.
- `extras` on scenes, nodes, primitives, and materials are preserved only with `-ke`; `asset.extras` and `mesh.extras.targetNames` are always preserved.

---

## 4. End-to-End Pipeline Trace

### Stage 1: Input Parsing (`gltfpack()` in `gltf/gltfpack.cpp:1059-1128`)
1. **glTF / GLB (`parseGltf` / `parseGlb` in `gltf/parsegltf.cpp`)**:
   - Calls `cgltf_parse_file` (or `cgltf_parse` for GLB), frees raw JSON file buffer early if not GLB, calls `cgltf_load_buffers` + `cgltf_validate` + `decompressMeshopt`.
   - `decompressMeshopt`: For every `bufferView` with `has_meshopt_compression`, decodes via `meshopt_decodeVertexBuffer` (`ATTRIBUTES`), `meshopt_decodeIndexBuffer` (`TRIANGLES`), or `meshopt_decodeIndexSequence` (`INDICES`), then applies `meshopt_decodeFilterOct` / `Quat` / `Exp` / `Color`.
   - `parseMeshesGltf`: Flattens primitives; rejects indexed points and position-less primitives. Converts `line_loop`/`line_strip` -> `lines` and `triangle_strip`/`triangle_fan` -> `triangles` (`fixupIndices`). If `indices.size() < vertex_count / 2`, deindexes on the fly (`sparse`) to avoid unpacking huge unused vertex buffers. Reads base and morph-target streams into `Attr` (`float f[4]`), padding `VEC3` `COLOR_0` alpha to `1.0f`.
   - `parseMeshNodesGltf`: Attaches nodes (or `EXT_mesh_gpu_instancing` instances) to `Mesh` entries, duplicating a `Mesh` if reused with different `skin`s, and clearing unreferenced meshes.
   - `parseAnimationsGltf`: Reads animation channels/samplers into `Animation` / `Track`.
   - `freeUnusedBuffers`: Frees all input buffers except those referenced by `inverse_bind_matrices` or embedded `image.buffer_view`.
2. **OBJ (`parseObj` in `gltf/parseobj.cpp`)**:
   - Calls `fast_obj_read`. Maps `map_Kd` textures (normalizing `\` -> `/`), `Kd`, `illum` (mask mode for 4/6/7/9), `map_d` / `d` (`alpha_mode = blend`).
   - Creates one `cgltf_node` per `fastObjGroup` in a single scene.
   - Groups consecutive faces by `(material, is_line)`, deduplicates `(p, t, n)` tuples via `meshopt_generateVertexRemap` over `fastObjIndex`, flips OBJ `v` texcoord (`1.f - v`), and triangulates polygons as triangle fans.
3. **3DGS PLY (`parseSplats` in `gltf/splats.cpp`)**:
   - Reads `.ply` via `ply_read`, requiring a single `vertex` element with `x, y, z`, `rot_0..3`, `scale_0..2`, `opacity`, `f_dc_0..2`, and `0/9/24/45` `f_rest_*` properties (SH degrees 0–3).
   - `convertSplats`: `expf(scale)`, sigmoid opacity `1/(1+expf(-op))`, COLMAP->glTF coordinate flip (`y *= -1, z *= -1` on position & rotation `y,z`), normalizes rotation quaternion, and flips signs of SH coefficients with odd Y/Z parity.
   - Forces `settings.pos_float = true` and `settings.compresskhr = true`.

### Stage 2: Animation Processing (`processAnimation` in `gltf/animation.cpp`)
1. Computes `[mint, maxt]` across all tracks; if `anim_freq > 0`, computes `frames = 1 + int((maxt - mint) * anim_freq + 0.8f)`.
2. Resamples each track (`resampleKeyframes`):
   - `LINEAR`: linear interpolation (for rotations, uses `interpolateLinear` approximated slerp with quaternion double-cover handling `ca > 0 ? ot : -ot` and normalization).
   - `STEP`: nearest preceding keyframe.
   - `CUBICSPLINE`: cubic Hermite (`interpolateHermite`) with tangent scaling by `range`; output interpolation becomes `LINEAR`.
3. Constant/dummy track pruning (for non-cubic-spline tracks):
   - Computes max deviation against first keyframe (`getDelta`) vs `getDeltaTolerance` (`0.0001f` translation, `0.1 deg` rotation, `0.001f` scale/weights; translation tolerance divided by parent `getWorldScale`).
   - If `deviation <= tolerance`, marks `track.constant = true`, truncates to 1 keyframe, and checks against node's base transform (`track.dummy`).

### Stage 3: Scene Graph, Material & Texture Analysis (`gltfpack.cpp:389-427`)
1. `markScenes` (`node.cpp`): Propagates root scene index (`-1` unused, `-2` multi-scene, `0+` single scene) down to all nodes.
2. `markAnimated` (`node.cpp`): Marks nodes (and all descendants) with non-dummy animation tracks.
3. `mergeMeshMaterials` (`material.cpp`): Deduplicates structurally identical materials (`areMaterialsEqual`), respecting `-km` (skips named materials) and `-ke` (`areExtrasEqual`).
4. `dedupMeshes` (`mesh.cpp`, unless `-mdd`): Computes 128-bit MurmurHash3 (`hashMesh`) over streams + indices + metadata. Merges `nodes`/`instances` of identical `(scene, material, skin)` meshes; marks cross-material/skin/scene matches with `geometry_duplicate = true` so their accessors can be reused during serialization.
5. `detachMesh` (`gltfpack.cpp:268-337`): Detaches static, non-skinned, non-morph, single-scene meshes into world space (either `EXT_mesh_gpu_instancing` if `nodes.size() > 1 && mesh_instancing`, or `mergeMeshInstances` if `canTransformMesh` and single-node or `mesh_merge`), unless `-kn` is set. Note: `canTransformMesh` returns `false` if `material->volume.thickness_factor > 0.f`.
6. Material & Image analysis (`material.cpp`):
   - Checks `hasVertexAlpha` / `hasInstanceAlpha` -> sets `mi.mesh_alpha`.
   - `analyzeMaterials`: Populates `mi.texture_set_mask`, `mi.needs_tangents`, `mi.unlit`, `mi.uses_texture_transform`, and `ImageInfo` (`TextureKind_Color` < `TextureKind_Normal` < `TextureKind_Attrib` < `TextureKind_Generic` priority, `normal_map`, `srgb`).
   - `mergeTextures`: Deduplicates identical `cgltf_texture`s.
   - `optimizeMaterials`: Downgrades `BLEND`/`MASK` materials to `OPAQUE` if neither `mesh_alpha`, factor alpha (`!= 1.f`), nor texture alpha (`hasAlpha` on PNG/KTX2/WebP) is present.

### Stage 4: Stream Filtering, Normals/Tangents & Mesh Merging (`gltfpack.cpp:429-459`)
1. For each mesh (merging material flags across `variants`):
   - `filterStreams` (unless `-kv`): Drops unused `TEXCOORD_*` sets, `NORMAL` if `unlit`, `TANGENT` if `!needs_tangents`, `JOINTS`/`WEIGHTS` if `!skin`, constant `{1,1,1,1}` `COLOR`, zero morph normal/tangent deltas, and constant point-cloud normals.
   - `generateNormals` (if `-gn` and `!unlit || -kv`): Calls `meshopt_generateNormals` + `splitVertices<3>`.
   - `generateTangents` (if `-gt` and `needs_tangents || -kv`): Calls `meshopt_generateTangents` + `splitVertices<4>`.
2. `mergeMeshes` (`mesh.cpp`): Merges compatible primitives (same `scene`, `skin`, `material`, `type`, `targets`, `variants`, `instances`, `extras`, stream layout, and `canMergeMeshNodes` — same parent, no own transforms, unnamed if `-kn`).
3. `filterEmptyMeshes`, `markNeededNodes` (keeps joints, non-dummy/kept-const animated nodes, mesh nodes, lights/cameras, and named nodes if `-kn`), `markNeededMaterials`.

### Stage 5: Mesh, Point Cloud & Splat Optimization (`gltfpack.cpp:460-476`)
1. If `simplify_ratio < 1`: `computeMeshQuality` computes `mesh.quality = scale / maxscale` using `meshopt_simplifyScale` * max node/instance transform scale.
2. Per-mesh processing:
   - **Gaussian Splats (`processSplatMesh` in `splats.cpp`)**:
     - Spatial sort via `meshopt_spatialSortRemap`.
     - If `quantize && compressmore` (`-cc`): prunes splats with `opacity < 2.f / (1 << col_bits)`.
     - Remaps all streams via `meshopt_remapVertexBuffer` and drops SH streams above `settings.splats_dim`.
   - **Point Clouds (`processMesh` -> `cgltf_primitive_type_points` in `mesh.cpp`)**:
     - `simplifyPointMesh`: Calls `meshopt_simplifyPoints` if `simplify_ratio < 1`.
     - `sortPointMesh`: Calls `meshopt_spatialSortRemap` + `meshopt_remapVertexBuffer` (skipped if custom ID attributes exist).
   - **Triangle Meshes (`processMesh` -> `cgltf_primitive_type_triangles` in `mesh.cpp`)**:
     - `filterBones`: Keeps top 4 bone influences with weight `> 0.5f / 255.f`, drops `JOINTS_1+`/`WEIGHTS_1+`.
     - `reindexMesh`: Calls `meshopt_generateVertexRemapCustom` using quantization-aware attribute tolerances (`reindexTolerance`), then `meshopt_remapIndexBuffer` + `meshopt_remapVertexBuffer`.
     - `filterTriangles`: Removes degenerate triangles (`a == b || a == c || b == c`).
     - `simplifyMesh` (if `simplify_ratio < 1`): Splits mirrored UV seams (`simplifyUvSplit`), builds 8-float attribute array (`normal`, `color*alpha`, `uv`), optionally locks UV seams (`simplifyProtect`), runs `meshopt_simplifyWithUpdate` (if `-sv` and no morphs/`TEXCOORD_1`) or `meshopt_simplifyWithAttributes`, falls back to `meshopt_simplifySloppy` if `-sa` and stuck, and remaps indices back through `uvremap`.
     - `optimizeMesh`: Runs `meshopt_optimizeVertexCacheStrip` (if `compressmore`) or `meshopt_optimizeVertexCache`, then `meshopt_optimizeVertexFetchRemap` + `meshopt_remapIndexBuffer` + `meshopt_remapVertexBuffer`.
3. `filterEmptyMeshes` and re-`hashMesh` for `geometry_duplicate` meshes.

### Stage 6: Quantization Preparation (`stream.cpp:131-280`)
- `prepareQuantizationPosition`: Computes global `Bounds` across all meshes (expanding by `fabsf` of morph target deltas). Computes `offset = b.min`, `scale = b.getExtent()`, and `node_scale = scale / ((1 << bits) - 1) * (normalized ? 65535.f : 1.f)`. Warns if relative error `> 5%`.
- `prepareQuantizationTexture`: Uses union-find across `material` + `variants` to compute shared UV `Bounds` per canonical material group (`QuantizationTexture` `offset`/`scale`), warning if relative UV error `> 10%`.

### Stage 7: Texture Encoding (`encodebasis.cpp`, `encodewebp.cpp`, `image.cpp`)
- `encodeImagesBasis` (`-tc`/`-tu`): For PNG/JPEG inputs, computes target dimensions via `adjustDimensions` (`scale`, `limit`, `roundPow2` or 4-pixel alignment), writes temp files, runs `basisu::basis_parallel_compress` (`ETC1S` or `UASTC` + Zstd level 9, mipmaps enabled, `m_perceptual = info.srgb`, `m_no_selector_rdo`/`m_no_endpoint_rdo = info.normal_map`), reads `.ktx2` back, and cleans temp files.
- `encodeImagesWebP` (`-tw`): Decodes PNG/JPEG in memory, rescales with `WebPPictureRescale`, encodes with `WebPEncode` (quality `50 + q*5` for normal maps, `20 + q*8` otherwise) across `texture_jobs` threads.

### Stage 8: Stream Encoding & Compression (`stream.cpp`, `write.cpp`, `gltfpack.cpp:26-77`)
- `getBufferView` groups data into `BufferView`s keyed by `(kind, filter, compression, stride, variant)` (`variant = -1` disables sharing, used for embedded images).
- **Vertex streams (`writeVertexStream`)**:
  - `POSITION`: Raw float (`-noq`), `meshopt_quantizeFloat`/`meshopt_encodeFilterExp` (`-vpf`), or `uint16` unorm (base) / `int8`/`int16` (morph targets).
  - `TEXCOORD`: Raw float, `meshopt_quantizeFloat`/`meshopt_encodeFilterExp` (`-vtf`), or `uint16` unorm.
  - `NORMAL`: Raw float, float exp (`-vnf`), `meshopt_encodeFilterOct` (`compressmore` & base mesh), or `encodeSnorm`.
  - `TANGENT`: Raw float, `meshopt_encodeFilterOct` (`compressmore` & base mesh, up to 8-bit), or `encodeSnorm`.
  - `COLOR`: `meshopt_encodeFilterColor` (`compresskhr && compressmore`) or `encodeColor` (bit-replicated unorm).
  - `WEIGHTS`: `uint8` unorm normalized to sum `255` (`renormalizeWeights`).
  - `JOINTS`: `uint8` if `maxj <= 255`, else `uint16`.
  - `CUSTOM` (`_ID` etc.): Raw `float` unless `compressmore && maxv < (1 << 23)`, which packs integer bits as `Filter_Exp`.
- **Splat streams (`writeSplatStream`)**:
  - `POSITION`, `SCALE`, `OPACITY`: `writeSplatStreamFloat` with `meshopt_encodeFilterExp` (`SharedComponent` for pos/scale, `Clamped` for opacity) when `compress` is set.
  - `ROTATION`: `meshopt_encodeFilterQuat` (`int16` normalized) when `compress` is set; under `-cc` at 8 bits, left-aligns components by 8 bits.
  - `SH0`: `writeSplatStreamExpSH` (`range = 1`) when `compress`.
  - `SH1..3`: Under `-cc`, `encodeSnorm` into `int8` (`r_8`, `normalized=true`, 5/4/4 bits); under `-c`, `writeSplatStreamExpSH` (`range = 0`, 6/5/5 bits).
- **Index streams (`writeIndexStream`)**: `uint16` if `max_index < 65535` (reserving primitive restart `65535`), else `uint32`.
- **Keyframes (`writeKeyframeStream`)**: `ROTATION` uses `meshopt_encodeFilterQuat` (if `compressmore && !has_tangents`) or 16-bit snorm; `WEIGHTS` uses `uint8` unorm (uncompressed); `TRANSLATION`/`SCALE` use `meshopt_encodeFilterExp` (`EncodeExpSharedVector`) if `compressmore`.
- **`finalizeBufferViews`**: Compresses non-`Compression_None` views using `meshopt_encodeVertexBufferLevel` (level `0` for `EXT`, `2` for `KHR`, `3` for `KHR + compressmore`), `meshopt_encodeIndexBuffer`, or `meshopt_encodeIndexSequence`, aligning each view in `bin` (and optional `fallback`) to 4 bytes.

### Stage 9: JSON & Output Serialization (`write.cpp`, `gltfpack.cpp:1185-1297`)
- Writes `samplers`, `images`, `textures`, `materials` (baking `QuantizationTexture` into `KHR_texture_transform` and dividing `volume.thicknessFactor` by `qp->node_scale`), `meshes` (reusing `primitive_cache` for `geometry_duplicate`), `nodes` (attaching `qp` dequantization `translation`/`scale` or creating child mesh nodes), `scenes`, `skins` (pre-multiplying `inverseBindMatrices` by `qp`), `animations`, `cameras`, `KHR_lights_punctual`, `KHR_materials_variants`, `extensionsUsed`/`extensionsRequired`, and `buffers[]` (at `bufferspec_pos`).
- Outputs either `.gltf` + `.bin` (+ `.fallback.bin` if `-cf`) or GLB v2 (`0x46546C67`, `JSON` chunk padded with `' '`, `BIN` chunk padded with `'\0'`, 4 GB limit).

---

## 5. Complete `src/meshoptimizer.h` API Mapping

Every call from `gltf/*.cpp` into `src/meshoptimizer.h`:

| `meshoptimizer.h` Symbol | Caller(s) | Purpose & Caller Expectations |
|---|---|---|
| `MESHOPTIMIZER_VERSION` | `gltfpack.cpp:getVersion` | Encoded as `major.minor` (`V/1000`, `(V%1000)/10`) in `asset.generator` and CLI version. |
| `meshopt_encodeVertexVersion(0)` | `gltfpack.cpp:main` | Pins vertex codec bitstream version to `0` for glTF compatibility. |
| `meshopt_encodeIndexVersion(1)` | `gltfpack.cpp:main` | Pins index codec bitstream version to `1` for glTF compatibility. |
| `meshopt_generateVertexRemap` | `parseobj.cpp:parseMeshObj` | Deduplicates `fastObjIndex` tuples on OBJ import. |
| `meshopt_generateVertexRemapCustom` | `mesh.cpp:reindexMesh` | Reindexes triangle meshes with per-attribute quantization-aware tolerance comparator. |
| `meshopt_generatePositionRemap` | `mesh.cpp:simplifyProtect` | Finds position-coincident vertices to detect UV seam discontinuities. |
| `meshopt_remapIndexBuffer` | `mesh.cpp:reindexMesh`, `simplifyMesh`, `optimizeMesh` | Remaps triangle indices after vertex deduplication, UV un-splitting, and fetch optimization. |
| `meshopt_remapVertexBuffer` | `mesh.cpp:reindexMesh`, `optimizeMesh`, `sortPointMesh`; `splats.cpp:processSplatMesh` | Remaps `Attr` (`sizeof(Attr) == 16`) streams in-place (`dst == src`). |
| `meshopt_generateNormals` | `mesh.cpp:generateNormals` | Generates per-corner normals with crease angle (radians) and `1.5f` weighting when `-gn` is set. |
| `meshopt_generateTangents` | `mesh.cpp:generateTangents` | Generates per-corner `VEC4` tangents when `-gt` is set. |
| `meshopt_simplifyScale` | `mesh.cpp:computeMeshQuality` | Computes mesh world-scale factor for error normalization across primitives. |
| `meshopt_simplifyWithAttributes` | `mesh.cpp:simplifyMesh` | Default triangle simplifier with 8-float attribute vector (`normal`, `color*alpha`, `uv`) and optional `meshopt_SimplifyVertex_Protect` locks. |
| `meshopt_simplifyWithUpdate` | `mesh.cpp:simplifyMesh` | Attribute-updating simplifier (`-sv`), disabled if morph targets or `TEXCOORD_1` exist. |
| `meshopt_simplifySloppy` | `mesh.cpp:simplifyMesh` | Fallback when `-sa` is set and precise simplifier stops above `target_index_count`. |
| `meshopt_SimplifyLockBorder`, `Prune`, `Permissive`, `Regularize` | `mesh.cpp:simplifyMesh` | `LockBorder` (`-slb`) else `Prune`; `Permissive` (`-sp`); `Regularize` if morphs or skin weights present. |
| `meshopt_simplifyPoints` | `mesh.cpp:simplifyPointMesh` | Point-cloud decimation (`-si < 1`) with optional `COLOR_0` weight `1.0f`. |
| `meshopt_spatialSortRemap` | `mesh.cpp:sortPointMesh`; `splats.cpp:processSplatMesh` | Morton-order spatial sorting of point clouds and Gaussian splats. |
| `meshopt_optimizeVertexCache` | `mesh.cpp:optimizeMesh` | Default post-transform vertex cache optimization (`!compressmore`). |
| `meshopt_optimizeVertexCacheStrip` | `mesh.cpp:optimizeMesh` | Strip-friendly cache optimization when `compressmore` (`-cc`/`-cz`) is set. |
| `meshopt_optimizeVertexFetchRemap` | `mesh.cpp:optimizeMesh` | Reorders vertices in index-appearance order and prunes unreferenced vertices. |
| `meshopt_quantizeFloat` | `stream.cpp:getPositionBounds`, `writeVertexStreamFloat`; `splats.cpp:writeSplatStreamFloat` | Mantissa truncation for `-vpf`/`-vtf`/`-vnf` and uncompressed splat floats. |
| `meshopt_quantizeUnorm` | `stream.cpp:getPositionBounds`, `quantizeColor`, `writeVertexStream` (`POSITION`/`TEXCOORD`/`WEIGHTS`), `writeKeyframeStream` (`weights`) | Fixed-point unsigned quantization `[1..16]` bits. |
| `meshopt_quantizeSnorm` | `stream.cpp:encodeSnorm`; `splats.cpp:encodeSnorm` | Fixed-point signed quantization `[1..16]` bits. |
| `meshopt_encodeFilterOct` | `stream.cpp:writeVertexStream` (`NORMAL`/`TANGENT`) | Octahedral encoding into 4/8-byte aligned vectors (`compressmore`, base mesh). |
| `meshopt_encodeFilterQuat` | `stream.cpp:writeKeyframeStream`; `splats.cpp:writeSplatStream` | 4-component quaternion encoding into 8-byte `int16` (`ROTATION`). |
| `meshopt_encodeFilterExp` + `meshopt_EncodeExpMode` | `stream.cpp:writeVertexStreamFloat`, `writeKeyframeStream`; `splats.cpp:writeSplatStreamFloat`, `writeSplatStreamExpSH` | Exponential float encoding (`Separate`, `SharedComponent`, `SharedVector`, `Clamped`). |
| `meshopt_encodeFilterColor` | `stream.cpp:writeVertexStream` (`COLOR`) | YCoCg-like color filter when `compresskhr && compressmore`. |
| `meshopt_encodeVertexBufferBound` / `meshopt_encodeVertexBufferLevel` | `stream.cpp:compressVertexStream` | Compresses `BufferView::Compression_Attribute` with level `0`, `2`, or `3` (and `level > 0` parallel/extra mode). |
| `meshopt_encodeIndexBufferBound` / `meshopt_encodeIndexBuffer` | `stream.cpp:compressIndexStream` | Compresses `BufferView::Compression_Index` (triangles, 16-bit or 32-bit). |
| `meshopt_encodeIndexSequenceBound` / `meshopt_encodeIndexSequence` | `stream.cpp:compressIndexSequence` | Compresses `BufferView::Compression_IndexSequence` (lines, 16-bit or 32-bit). |
| `meshopt_decodeVertexBuffer` / `decodeIndexBuffer` / `decodeIndexSequence` | `parsegltf.cpp:decompressMeshopt` | Decompresses `EXT/KHR_meshopt_compression` bufferViews on input. |
| `meshopt_decodeFilterOct` / `Quat` / `Exp` / `Color` | `parsegltf.cpp:decompressMeshopt` | Reverses `meshopt` filters on compressed input bufferViews. |
