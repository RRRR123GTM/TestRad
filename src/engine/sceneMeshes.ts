import { MeshBvhData } from './bvh';
import { Vec3 } from './camera';
import { transformBoneCapsulesToWorld, WorldCapsule } from './skinning';
import { RoomWallsState } from './uniforms';

export type MeshKind = 'obj' | 'gltf' | 'skinned' | 'sphere' | 'box' | 'wall';
export type RoomWallId =
  | 'xMin'
  | 'xMax'
  | 'yMin'
  | 'yMax'
  | 'zMin'
  | 'zMax'
  | 'interiorZ';
export type WallOpeningType = 'solid' | 'door' | 'window';

export interface SceneMesh {
  id: string;
  name: string;
  kind: MeshKind;
  pos: Vec3;
  scale: number;
  dims?: Vec3; // Full width/height/thickness multiplier for 'wall' (default [1, 1, 1])
  opening?: WallOpeningType;
  rotY: number;
  color: string; // Hex #rrggbb
  emissive: boolean;
  emissiveIntensity: number;
  mirror: boolean;
  excludeFromRadiance: boolean;
  visible: boolean;
  triangleCount: number;
  bvhData?: MeshBvhData;
  // PBR parameters
  metallic: number;
  roughness: number;
  clearcoat: number;
  ior: number;
  albedoTexId: number;   // -1 = none
  mrTexId: number;       // -1 = none (glTF: G=roughness, B=metallic)
  normalTexId: number;   // -1 = none
  emissiveTexId: number; // -1 = none
  // Skeletal animation state
  animPlaying?: boolean;
  animClipIndex?: number;
  animSpeed?: number;
  animLocalTime?: number;
  // Capsule shadows for skinned meshes
  capsuleShadows?: boolean;
  capsuleShadowSoftness?: number;
}

export const FLAG_EMISSIVE = 1;
export const FLAG_MIRROR = 2;
export const FLAG_EXCLUDE_RADIANCE = 4;
export const FLAG_VISIBLE = 8;
export const FLAG_CAPSULE_SHADOW = 16;
export const FLAG_WALL_DOOR = 32;
export const FLAG_WALL_WINDOW = 64;
export const FLAG_PROXY_BOX = 128;

export const MAX_CAPSULES = 256;
export const CAPSULE_BUFFER_BYTES = 12544; // 16 header + 256*48 capsules + 15*16 pad (49 * 256B)

export const MESH_GPU_BYTES = 128; // 32 x 32-bit words
export const BVH_NODE_BYTES = 32;  // 8 x 32-bit words
export const TRI_GPU_BYTES = 96;   // 24 x 32-bit words

export function hasTriangleBvh(m: SceneMesh): boolean {
  return (m.kind === 'obj' || m.kind === 'gltf' || m.kind === 'skinned') && Boolean(m.bvhData);
}

export function createDefaultSceneMeshes(): SceneMesh[] {
  return [
    {
      id: 'builtin-sphere',
      name: 'Mirror Sphere',
      kind: 'sphere',
      pos: [0.15, 0.1005, 0.3],
      scale: 0.1,
      rotY: 0,
      color: '#ffffff',
      emissive: false,
      emissiveIntensity: 4.0,
      mirror: true,
      excludeFromRadiance: false,
      visible: true,
      triangleCount: 0,
      metallic: 1.0,
      roughness: 0.04,
      clearcoat: 0.0,
      ior: 1.5,
      albedoTexId: -1,
      mrTexId: -1,
      normalTexId: -1,
      emissiveTexId: -1,
    },
    {
      id: 'builtin-box',
      name: 'Mirror Box',
      kind: 'box',
      pos: [0.86, 0.14, 0.86],
      scale: 0.08,
      rotY: 0,
      color: '#ffffff',
      emissive: false,
      emissiveIntensity: 4.0,
      mirror: true,
      excludeFromRadiance: false,
      visible: true,
      triangleCount: 0,
      metallic: 1.0,
      roughness: 0.04,
      clearcoat: 0.0,
      ior: 1.5,
      albedoTexId: -1,
      mrTexId: -1,
      normalTexId: -1,
      emissiveTexId: -1,
    },
  ];
}

export function hexToLinearRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  if (clean.length !== 6) return [1, 1, 1];
  const r = parseInt(clean.slice(0, 2), 16) / 255;
  const g = parseInt(clean.slice(2, 4), 16) / 255;
  const b = parseInt(clean.slice(4, 6), 16) / 255;
  return [Math.pow(r, 2.2), Math.pow(g, 2.2), Math.pow(b, 2.2)];
}

export function getBoxHalfExtents(mesh: SceneMesh): Vec3 {
  const s = Math.max(mesh.scale, 1e-4);
  if (mesh.kind === 'wall') {
    const d = mesh.dims ?? [1.0, 0.7, 0.1];
    return [
      Math.max(0.005, d[0] * 0.5 * s),
      Math.max(0.005, d[1] * 0.5 * s),
      Math.max(0.005, d[2] * 0.5 * s),
    ];
  }
  return [s, s, s];
}

export function computeWorldAabb(mesh: SceneMesh): { min: Vec3; max: Vec3 } {
  const [px, py, pz] = mesh.pos;
  const s = Math.max(mesh.scale, 1e-4);

  if (mesh.kind === 'sphere') {
    return {
      min: [px - s - 1e-4, py - s - 1e-4, pz - s - 1e-4],
      max: [px + s + 1e-4, py + s + 1e-4, pz + s + 1e-4],
    };
  }

  let lmin: Vec3;
  let lmax: Vec3;
  if (mesh.kind === 'box' || mesh.kind === 'wall') {
    const he = getBoxHalfExtents(mesh);
    lmin = [-he[0] / s, -he[1] / s, -he[2] / s];
    lmax = [he[0] / s, he[1] / s, he[2] / s];
  } else if (mesh.bvhData) {
    lmin = mesh.bvhData.localMin;
    lmax = mesh.bvhData.localMax;
  } else {
    lmin = [-0.5, -0.5, -0.5];
    lmax = [0.5, 0.5, 0.5];
  }

  const cosR = Math.cos(mesh.rotY);
  const sinR = Math.sin(mesh.rotY);

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (let ix = 0; ix < 2; ix++) {
    const lx = (ix === 0 ? lmin[0] : lmax[0]) * s;
    for (let iy = 0; iy < 2; iy++) {
      const ly = (iy === 0 ? lmin[1] : lmax[1]) * s;
      for (let iz = 0; iz < 2; iz++) {
        const lz = (iz === 0 ? lmin[2] : lmax[2]) * s;
        // Rotate around Y by +rotY
        const wx = px + lx * cosR + lz * sinR;
        const wy = py + ly;
        const wz = pz - lx * sinR + lz * cosR;
        if (wx < minX) minX = wx;
        if (wy < minY) minY = wy;
        if (wz < minZ) minZ = wz;
        if (wx > maxX) maxX = wx;
        if (wy > maxY) maxY = wy;
        if (wz > maxZ) maxZ = wz;
      }
    }
  }

  return {
    min: [minX - 1e-4, minY - 1e-4, minZ - 1e-4],
    max: [maxX + 1e-4, maxY + 1e-4, maxZ + 1e-4],
  };
}

export const WALL_ATLAS_TILE_SIZE = 128;
export const WALL_ATLAS_COLS = 16;
export const WALL_ATLAS_ROWS = 12;
export const WALL_ATLAS_W = WALL_ATLAS_TILE_SIZE * WALL_ATLAS_COLS; // 2048
export const WALL_ATLAS_H = WALL_ATLAS_TILE_SIZE * WALL_ATLAS_ROWS; // 1536
export const MAX_WALL_ATLAS_SLOTS = 192;
export const MAX_WALL_ATLAS_BOXES = 32; // 32 * 6 = 192 tiles

export interface WallSurfacePlan {
  wallFacesBuf: ArrayBuffer;
  wallFaceCount: number;
  wallTileBaseByIndex: number[];
}

export function buildWallSurfacePlan(meshes: SceneMesh[]): WallSurfacePlan {
  const candidates: { idx: number; isWall: boolean; area: number }[] = [];
  for (let i = 0; i < meshes.length; i++) {
    const m = meshes[i];
    if (!m.visible) continue;
    if (m.kind !== 'box' && m.kind !== 'wall') continue;
    if (m.emissive || m.mirror) continue;
    const he = getBoxHalfExtents(m);
    const area = he[0] * he[1] + he[1] * he[2] + he[2] * he[0];
    candidates.push({ idx: i, isWall: m.kind === 'wall', area });
  }

  let selected: number[];
  if (candidates.length <= MAX_WALL_ATLAS_BOXES) {
    selected = candidates.map((c) => c.idx);
  } else {
    candidates.sort((a, b) => {
      if (a.isWall !== b.isWall) return a.isWall ? -1 : 1;
      return b.area - a.area;
    });
    selected = candidates.slice(0, MAX_WALL_ATLAS_BOXES).map((c) => c.idx);
    selected.sort((a, b) => a - b);
  }

  const wallTileBaseByIndex = new Array<number>(meshes.length).fill(0);
  const wallFacesBuf = new ArrayBuffer(MAX_WALL_ATLAS_SLOTS * 4);
  const facesU32 = new Uint32Array(wallFacesBuf);

  let faceCursor = 0;
  for (const meshIdx of selected) {
    wallTileBaseByIndex[meshIdx] = faceCursor + 1;
    for (let f = 0; f < 6; f++) {
      facesU32[faceCursor + f] = ((meshIdx & 0x1fffffff) << 3) | (f & 7);
    }
    faceCursor += 6;
  }

  return {
    wallFacesBuf,
    wallFaceCount: faceCursor,
    wallTileBaseByIndex,
  };
}

export const PROXY_TILE_SIZE = 64;
export const PROXY_ATLAS_COLS = 24;
export const PROXY_ATLAS_ROWS = 16;
export const PROXY_ATLAS_W = PROXY_TILE_SIZE * PROXY_ATLAS_COLS; // 1536
export const PROXY_ATLAS_H = PROXY_TILE_SIZE * PROXY_ATLAS_ROWS; // 1024
export const MAX_PROXY_SLOTS = 384;
export const MAX_PROXY_BOXES = 64; // 64 * 6 = 384 tiles

export interface ProxyBoxPlan {
  proxyFacesBuf: ArrayBuffer;
  proxyFaceCount: number;
  proxyTileBaseByIndex: number[];
}

export function buildProxyBoxPlan(meshes: SceneMesh[]): ProxyBoxPlan {
  const candidates: { idx: number; area: number }[] = [];
  for (let i = 0; i < meshes.length; i++) {
    const m = meshes[i];
    if (!m.visible) continue;
    if (m.emissive || m.mirror) continue;
    if (m.kind === 'skinned' || m.kind === 'wall' || m.kind === 'box') continue;
    if ((m.kind === 'obj' || m.kind === 'gltf') && !m.bvhData) continue;
    if (m.kind !== 'obj' && m.kind !== 'gltf' && m.kind !== 'sphere') continue;

    const aabb = computeWorldAabb(m);
    const sx = Math.max(1e-4, aabb.max[0] - aabb.min[0]);
    const sy = Math.max(1e-4, aabb.max[1] - aabb.min[1]);
    const sz = Math.max(1e-4, aabb.max[2] - aabb.min[2]);
    const area = sx * sy + sy * sz + sz * sx;
    candidates.push({ idx: i, area });
  }

  let selected: number[];
  if (candidates.length <= MAX_PROXY_BOXES) {
    selected = candidates.map((c) => c.idx);
  } else {
    candidates.sort((a, b) => b.area - a.area);
    selected = candidates.slice(0, MAX_PROXY_BOXES).map((c) => c.idx);
    selected.sort((a, b) => a - b);
  }

  const proxyTileBaseByIndex = new Array<number>(meshes.length).fill(0);
  const proxyFacesBuf = new ArrayBuffer(MAX_PROXY_SLOTS * 4);
  const facesU32 = new Uint32Array(proxyFacesBuf);

  let faceCursor = 0;
  for (const meshIdx of selected) {
    proxyTileBaseByIndex[meshIdx] = faceCursor + 1;
    for (let f = 0; f < 6; f++) {
      facesU32[faceCursor + f] = ((meshIdx & 0x1fffffff) << 3) | (f & 7);
    }
    faceCursor += 6;
  }

  return {
    proxyFacesBuf,
    proxyFaceCount: faceCursor,
    proxyTileBaseByIndex,
  };
}

export interface PackedGeometryBuffers {
  meshesBuf: ArrayBuffer;
  bvhNodesBuf: ArrayBuffer;
  trisBuf: ArrayBuffer;
  meshCount: number;
  geometryVersionKey: string;
}

export function packMeshesMetadataOnly(
  meshes: SceneMesh[],
  bvhRootMap: Map<string, { bvhRoot: number; triOffset: number }>,
  wallTileBaseByIndex?: number[],
  proxyTileBaseByIndex?: number[],
): ArrayBuffer {
  const count = Math.max(1, meshes.length);
  const buf = new ArrayBuffer(count * MESH_GPU_BYTES);
  const f = new Float32Array(buf);
  const u = new Uint32Array(buf);
  const i32 = new Int32Array(buf);

  for (let i = 0; i < meshes.length; i++) {
    const m = meshes[i];
    const base = i * 32;
    const aabb = computeWorldAabb(m);
    const [r, g, b] = hexToLinearRgb(m.color);
    const offsets = bvhRootMap.get(m.id) ?? { bvhRoot: 0, triOffset: 0 };

    const wallBase = wallTileBaseByIndex ? (wallTileBaseByIndex[i] ?? 0) : 0;
    const proxyBase = proxyTileBaseByIndex ? (proxyTileBaseByIndex[i] ?? 0) : 0;

    let flags = 0;
    if (m.emissive) flags |= FLAG_EMISSIVE;
    if (m.mirror && !m.emissive) flags |= FLAG_MIRROR;
    if (m.excludeFromRadiance) flags |= FLAG_EXCLUDE_RADIANCE;
    if (m.visible) flags |= FLAG_VISIBLE;
    if (m.capsuleShadows && m.bvhData?.skinnedSource?.capsules?.length) {
      flags |= FLAG_CAPSULE_SHADOW;
    }
    if (m.kind === 'wall' || m.kind === 'box') {
      if (m.opening === 'door') flags |= FLAG_WALL_DOOR;
      else if (m.opening === 'window') flags |= FLAG_WALL_WINDOW;
    }
    if (proxyBase > 0 && wallBase === 0) {
      flags |= FLAG_PROXY_BOX;
    }

    const meshType = hasTriangleBvh(m) ? 0 : m.kind === 'sphere' ? 1 : 2;
    const scale = Math.max(m.scale, 1e-4);
    const he = getBoxHalfExtents(m);

    f[base + 0] = m.pos[0];
    f[base + 1] = m.pos[1];
    f[base + 2] = m.pos[2];
    f[base + 3] = scale;

    f[base + 4] = aabb.min[0];
    f[base + 5] = aabb.min[1];
    f[base + 6] = aabb.min[2];
    u[base + 7] = offsets.bvhRoot;

    f[base + 8] = aabb.max[0];
    f[base + 9] = aabb.max[1];
    f[base + 10] = aabb.max[2];
    u[base + 11] = meshType;

    f[base + 12] = r;
    f[base + 13] = g;
    f[base + 14] = b;
    u[base + 15] = flags;

    f[base + 16] = m.emissiveIntensity;
    f[base + 17] = m.rotY;
    f[base + 18] = 1.0 / scale;
    u[base + 19] = offsets.triOffset;

    f[base + 20] = he[0];
    f[base + 21] = he[1];
    f[base + 22] = he[2];
    f[base + 23] = Math.max(0, Math.min(1, m.metallic));

    f[base + 24] = Math.max(0.04, Math.min(1, m.roughness));
    f[base + 25] = Math.max(0, Math.min(1, m.clearcoat));
    f[base + 26] = Math.max(1.0, m.ior);
    f[base + 27] = wallBase > 0 ? wallBase : proxyBase;

    i32[base + 28] = m.albedoTexId | 0;
    i32[base + 29] = m.mrTexId | 0;
    i32[base + 30] = m.normalTexId | 0;
    i32[base + 31] = m.emissiveTexId | 0;
  }

  return buf;
}

export function packCapsulesBuffer(meshes: SceneMesh[]): ArrayBuffer {
  const buf = new ArrayBuffer(CAPSULE_BUFFER_BYTES);
  const u = new Uint32Array(buf);
  const f = new Float32Array(buf);

  const tmpWorldCaps: WorldCapsule[] = [];
  let totalCount = 0;

  for (let i = 0; i < meshes.length && totalCount < MAX_CAPSULES; i++) {
    const m = meshes[i];
    if (!m.visible || !m.capsuleShadows) continue;
    const skin = m.bvhData?.skinnedSource;
    if (!skin?.capsules || skin.capsules.length === 0) continue;

    tmpWorldCaps.length = 0;
    const written = transformBoneCapsulesToWorld(
      skin,
      m.bvhData?.poseJointMeshMatrices,
      m.pos,
      m.scale,
      m.rotY,
      tmpWorldCaps,
      MAX_CAPSULES - totalCount,
    );

    const softness = Math.max(0.15, Math.min(3.0, m.capsuleShadowSoftness ?? 1.0));
    for (let k = 0; k < written; k++) {
      const cap = tmpWorldCaps[k];
      const base = 4 + (totalCount + k) * 12;
      f[base + 0] = cap.a[0];
      f[base + 1] = cap.a[1];
      f[base + 2] = cap.a[2];
      f[base + 3] = cap.radius;

      f[base + 4] = cap.b[0];
      f[base + 5] = cap.b[1];
      f[base + 6] = cap.b[2];
      f[base + 7] = softness;

      f[base + 8] = i;
      f[base + 9] = 1.0;
      f[base + 10] = 0.0;
      f[base + 11] = 0.0;
    }
    totalCount += written;
  }

  u[0] = totalCount >>> 0;
  return buf;
}

const TLAS_SAH_BINS = 8;

export function buildSceneTlas(meshes: SceneMesh[]): {
  nodesBuf: ArrayBuffer;
  nodeCount: number;
} {
  const visIndices: number[] = [];
  for (let i = 0; i < meshes.length; i++) {
    if (meshes[i].visible) {
      visIndices.push(i);
    }
  }

  const N = visIndices.length;
  if (N === 0) {
    return { nodesBuf: new ArrayBuffer(BVH_NODE_BYTES), nodeCount: 0 };
  }

  const meshIds = new Uint32Array(N);
  const minX = new Float32Array(N);
  const minY = new Float32Array(N);
  const minZ = new Float32Array(N);
  const maxX = new Float32Array(N);
  const maxY = new Float32Array(N);
  const maxZ = new Float32Array(N);
  const centX = new Float32Array(N);
  const centY = new Float32Array(N);
  const centZ = new Float32Array(N);
  const order = new Uint32Array(N);

  for (let i = 0; i < N; i++) {
    const mi = visIndices[i];
    const aabb = computeWorldAabb(meshes[mi]);
    meshIds[i] = mi;
    order[i] = i;
    minX[i] = aabb.min[0];
    minY[i] = aabb.min[1];
    minZ[i] = aabb.min[2];
    maxX[i] = aabb.max[0];
    maxY[i] = aabb.max[1];
    maxZ[i] = aabb.max[2];
    centX[i] = (aabb.min[0] + aabb.max[0]) * 0.5;
    centY[i] = (aabb.min[1] + aabb.max[1]) * 0.5;
    centZ[i] = (aabb.min[2] + aabb.max[2]) * 0.5;
  }

  const maxNodes = Math.max(1, N * 2 - 1);
  const nodesBuf = new ArrayBuffer(maxNodes * BVH_NODE_BYTES);
  const fView = new Float32Array(nodesBuf);
  const uView = new Uint32Array(nodesBuf);

  let nodesUsed = 1;

  const areaBox = (
    mnX: number, mnY: number, mnZ: number,
    mxX: number, mxY: number, mxZ: number,
  ): number => {
    const ex = Math.max(0, mxX - mnX);
    const ey = Math.max(0, mxY - mnY);
    const ez = Math.max(0, mxZ - mnZ);
    return 2 * (ex * ey + ey * ez + ez * ex);
  };

  const binCounts = new Int32Array(TLAS_SAH_BINS);
  const binMinX = new Float32Array(TLAS_SAH_BINS);
  const binMinY = new Float32Array(TLAS_SAH_BINS);
  const binMinZ = new Float32Array(TLAS_SAH_BINS);
  const binMaxX = new Float32Array(TLAS_SAH_BINS);
  const binMaxY = new Float32Array(TLAS_SAH_BINS);
  const binMaxZ = new Float32Array(TLAS_SAH_BINS);
  const rightArea = new Float32Array(TLAS_SAH_BINS - 1);
  const rightCount = new Int32Array(TLAS_SAH_BINS - 1);

  const subdivide = (nodeIdx: number, first: number, count: number) => {
    let bMinX = Infinity, bMinY = Infinity, bMinZ = Infinity;
    let bMaxX = -Infinity, bMaxY = -Infinity, bMaxZ = -Infinity;
    let cMinX = Infinity, cMinY = Infinity, cMinZ = Infinity;
    let cMaxX = -Infinity, cMaxY = -Infinity, cMaxZ = -Infinity;

    for (let i = 0; i < count; i++) {
      const idx = order[first + i];
      if (minX[idx] < bMinX) bMinX = minX[idx];
      if (minY[idx] < bMinY) bMinY = minY[idx];
      if (minZ[idx] < bMinZ) bMinZ = minZ[idx];
      if (maxX[idx] > bMaxX) bMaxX = maxX[idx];
      if (maxY[idx] > bMaxY) bMaxY = maxY[idx];
      if (maxZ[idx] > bMaxZ) bMaxZ = maxZ[idx];

      const cx = centX[idx], cy = centY[idx], cz = centZ[idx];
      if (cx < cMinX) cMinX = cx;
      if (cy < cMinY) cMinY = cy;
      if (cz < cMinZ) cMinZ = cz;
      if (cx > cMaxX) cMaxX = cx;
      if (cy > cMaxY) cMaxY = cy;
      if (cz > cMaxZ) cMaxZ = cz;
    }

    const nBase = nodeIdx * 8;
    fView[nBase + 0] = bMinX;
    fView[nBase + 1] = bMinY;
    fView[nBase + 2] = bMinZ;
    fView[nBase + 4] = bMaxX;
    fView[nBase + 5] = bMaxY;
    fView[nBase + 6] = bMaxZ;

    if (count === 1) {
      uView[nBase + 3] = meshIds[order[first]];
      uView[nBase + 7] = 1;
      return;
    }

    let bestAxis = -1;
    let bestSplitPos = 0;
    let bestCost = Infinity;
    const cMin = [cMinX, cMinY, cMinZ];
    const cMax = [cMaxX, cMaxY, cMaxZ];
    const centArrs = [centX, centY, centZ];

    for (let axis = 0; axis < 3; axis++) {
      const span = cMax[axis] - cMin[axis];
      if (span < 1e-6) continue;

      binCounts.fill(0);
      binMinX.fill(Infinity); binMinY.fill(Infinity); binMinZ.fill(Infinity);
      binMaxX.fill(-Infinity); binMaxY.fill(-Infinity); binMaxZ.fill(-Infinity);

      const scale = TLAS_SAH_BINS / span;
      const cArr = centArrs[axis];
      for (let i = 0; i < count; i++) {
        const idx = order[first + i];
        const b = Math.min(
          TLAS_SAH_BINS - 1,
          Math.max(0, Math.floor((cArr[idx] - cMin[axis]) * scale)),
        );
        binCounts[b]++;
        if (minX[idx] < binMinX[b]) binMinX[b] = minX[idx];
        if (minY[idx] < binMinY[b]) binMinY[b] = minY[idx];
        if (minZ[idx] < binMinZ[b]) binMinZ[b] = minZ[idx];
        if (maxX[idx] > binMaxX[b]) binMaxX[b] = maxX[idx];
        if (maxY[idx] > binMaxY[b]) binMaxY[b] = maxY[idx];
        if (maxZ[idx] > binMaxZ[b]) binMaxZ[b] = maxZ[idx];
      }

      let rMinX = Infinity, rMinY = Infinity, rMinZ = Infinity;
      let rMaxX = -Infinity, rMaxY = -Infinity, rMaxZ = -Infinity;
      let rSum = 0;
      for (let b = TLAS_SAH_BINS - 1; b > 0; b--) {
        if (binCounts[b] > 0) {
          rSum += binCounts[b];
          if (binMinX[b] < rMinX) rMinX = binMinX[b];
          if (binMinY[b] < rMinY) rMinY = binMinY[b];
          if (binMinZ[b] < rMinZ) rMinZ = binMinZ[b];
          if (binMaxX[b] > rMaxX) rMaxX = binMaxX[b];
          if (binMaxY[b] > rMaxY) rMaxY = binMaxY[b];
          if (binMaxZ[b] > rMaxZ) rMaxZ = binMaxZ[b];
        }
        rightCount[b - 1] = rSum;
        rightArea[b - 1] = rSum > 0 ? areaBox(rMinX, rMinY, rMinZ, rMaxX, rMaxY, rMaxZ) : 0;
      }

      let lMinX = Infinity, lMinY = Infinity, lMinZ = Infinity;
      let lMaxX = -Infinity, lMaxY = -Infinity, lMaxZ = -Infinity;
      let lSum = 0;
      for (let b = 0; b < TLAS_SAH_BINS - 1; b++) {
        if (binCounts[b] > 0) {
          lSum += binCounts[b];
          if (binMinX[b] < lMinX) lMinX = binMinX[b];
          if (binMinY[b] < lMinY) lMinY = binMinY[b];
          if (binMinZ[b] < lMinZ) lMinZ = binMinZ[b];
          if (binMaxX[b] > lMaxX) lMaxX = binMaxX[b];
          if (binMaxY[b] > lMaxY) lMaxY = binMaxY[b];
          if (binMaxZ[b] > lMaxZ) lMaxZ = binMaxZ[b];
        }
        const rCnt = rightCount[b];
        if (lSum === 0 || rCnt === 0) continue;
        const lArea = areaBox(lMinX, lMinY, lMinZ, lMaxX, lMaxY, lMaxZ);
        const cost = lSum * lArea + rCnt * rightArea[b];
        if (cost < bestCost) {
          bestCost = cost;
          bestAxis = axis;
          bestSplitPos = cMin[axis] + ((b + 1) * span) / TLAS_SAH_BINS;
        }
      }
    }

    let leftCount = count >> 1;
    if (bestAxis !== -1) {
      const cArr = centArrs[bestAxis];
      let i = first;
      let j = first + count - 1;
      while (i <= j) {
        if (cArr[order[i]] < bestSplitPos) {
          i++;
        } else {
          const tmp = order[i];
          order[i] = order[j];
          order[j] = tmp;
          j--;
        }
      }
      const splitCount = i - first;
      if (splitCount > 0 && splitCount < count) {
        leftCount = splitCount;
      }
    }

    const leftChild = nodesUsed;
    const rightChild = nodesUsed + 1;
    nodesUsed += 2;

    uView[nBase + 3] = leftChild;
    uView[nBase + 7] = 0;

    subdivide(leftChild, first, leftCount);
    subdivide(rightChild, first + leftCount, count - leftCount);
  };

  subdivide(0, 0, N);
  return {
    nodesBuf: nodesUsed === maxNodes ? nodesBuf : nodesBuf.slice(0, nodesUsed * BVH_NODE_BYTES),
    nodeCount: nodesUsed,
  };
}

export function packFullSceneGeometry(
  meshes: SceneMesh[],
  wallTileBaseByIndex?: number[],
  proxyTileBaseByIndex?: number[],
): {
  packed: PackedGeometryBuffers;
  bvhRootMap: Map<string, { bvhRoot: number; triOffset: number }>;
} {
  let totalNodes = 0;
  let totalTris = 0;
  for (const m of meshes) {
    if (hasTriangleBvh(m) && m.bvhData) {
      totalNodes += m.bvhData.nodeCount;
      totalTris += m.bvhData.triCount;
    }
  }

  const allocNodes = Math.max(1, totalNodes);
  const allocTris = Math.max(1, totalTris);
  const bvhNodesBuf = new ArrayBuffer(allocNodes * BVH_NODE_BYTES);
  const trisBuf = new ArrayBuffer(allocTris * TRI_GPU_BYTES);

  const dstNodeF = new Float32Array(bvhNodesBuf);
  const dstNodeU = new Uint32Array(bvhNodesBuf);
  const dstTriF = new Float32Array(trisBuf);

  const bvhRootMap = new Map<string, { bvhRoot: number; triOffset: number }>();
  let nodeCursor = 0;
  let triCursor = 0;
  const keyParts: string[] = [];

  for (const m of meshes) {
    if (hasTriangleBvh(m) && m.bvhData) {
      const bvh = m.bvhData;
      bvhRootMap.set(m.id, { bvhRoot: nodeCursor, triOffset: triCursor });
      keyParts.push(`${m.id}:${bvh.nodeCount}:${bvh.triCount}`);

      const srcNodeF = new Float32Array(bvh.nodesBuffer);
      const srcNodeU = new Uint32Array(bvh.nodesBuffer);

      for (let n = 0; n < bvh.nodeCount; n++) {
        const sb = n * 8;
        const db = (nodeCursor + n) * 8;
        dstNodeF[db + 0] = srcNodeF[sb + 0];
        dstNodeF[db + 1] = srcNodeF[sb + 1];
        dstNodeF[db + 2] = srcNodeF[sb + 2];
        dstNodeF[db + 4] = srcNodeF[sb + 4];
        dstNodeF[db + 5] = srcNodeF[sb + 5];
        dstNodeF[db + 6] = srcNodeF[sb + 6];

        const triCount = srcNodeU[sb + 7];
        dstNodeU[db + 7] = triCount;
        if (triCount > 0) {
          dstNodeU[db + 3] = srcNodeU[sb + 3] + triCursor;
        } else {
          dstNodeU[db + 3] = srcNodeU[sb + 3] + nodeCursor;
        }
      }

      dstTriF.set(bvh.trisFloat32, triCursor * 24);
      nodeCursor += bvh.nodeCount;
      triCursor += bvh.triCount;
    }
  }

  const meshesBuf = packMeshesMetadataOnly(
    meshes,
    bvhRootMap,
    wallTileBaseByIndex,
    proxyTileBaseByIndex,
  );
  return {
    packed: {
      meshesBuf,
      bvhNodesBuf,
      trisBuf,
      meshCount: meshes.length,
      geometryVersionKey: keyParts.join('|'),
    },
    bvhRootMap,
  };
}

// Pack a single mesh's BVH nodes with global offsets into a reusable target ArrayBuffer
export function writeOffsetBvhNodes(
  bvh: MeshBvhData,
  bvhRoot: number,
  triOffset: number,
  outBuf: ArrayBuffer,
): void {
  const srcF = new Float32Array(bvh.nodesBuffer);
  const srcU = new Uint32Array(bvh.nodesBuffer);
  const dstF = new Float32Array(outBuf);
  const dstU = new Uint32Array(outBuf);

  for (let n = 0; n < bvh.nodeCount; n++) {
    const sb = n * 8;
    dstF[sb + 0] = srcF[sb + 0];
    dstF[sb + 1] = srcF[sb + 1];
    dstF[sb + 2] = srcF[sb + 2];
    dstF[sb + 4] = srcF[sb + 4];
    dstF[sb + 5] = srcF[sb + 5];
    dstF[sb + 6] = srcF[sb + 6];

    const triCount = srcU[sb + 7];
    dstU[sb + 7] = triCount;
    dstU[sb + 3] = triCount > 0 ? srcU[sb + 3] + triOffset : srcU[sb + 3] + bvhRoot;
  }
}

// --- CPU Raycasting for Cursor Picking ---

function intersectAabbFast(
  ox: number, oy: number, oz: number,
  ix: number, iy: number, iz: number,
  minX: number, minY: number, minZ: number,
  maxX: number, maxY: number, maxZ: number,
  maxT: number,
): number {
  const t1x = (minX - ox) * ix;
  const t2x = (maxX - ox) * ix;
  const t1y = (minY - oy) * iy;
  const t2y = (maxY - oy) * iy;
  const t1z = (minZ - oz) * iz;
  const t2z = (maxZ - oz) * iz;

  const tmin = Math.max(Math.min(t1x, t2x), Math.min(t1y, t2y), Math.min(t1z, t2z), 0);
  const tmax = Math.min(Math.max(t1x, t2x), Math.max(t1y, t2y), Math.max(t1z, t2z), maxT);
  return tmax >= tmin ? tmin : Infinity;
}

function intersectMeshBvhCpu(
  bvh: MeshBvhData,
  ox: number, oy: number, oz: number,
  dx: number, dy: number, dz: number,
  maxT: number,
): number {
  const ix = 1 / (Math.abs(dx) > 1e-8 ? dx : 1e-8);
  const iy = 1 / (Math.abs(dy) > 1e-8 ? dy : 1e-8);
  const iz = 1 / (Math.abs(dz) > 1e-8 ? dz : 1e-8);

  const fNodes = new Float32Array(bvh.nodesBuffer);
  const uNodes = new Uint32Array(bvh.nodesBuffer);
  const tris = bvh.trisFloat32;

  let bestT = maxT;
  const stack = new Int32Array(64);
  let sp = 0;

  if (
    intersectAabbFast(
      ox, oy, oz, ix, iy, iz,
      fNodes[0], fNodes[1], fNodes[2],
      fNodes[4], fNodes[5], fNodes[6],
      bestT,
    ) < Infinity
  ) {
    stack[sp++] = 0;
  }

  while (sp > 0) {
    const ni = stack[--sp];
    const nb = ni * 8;
    const triCount = uNodes[nb + 7];
    const leftOrFirst = uNodes[nb + 3];

    if (triCount > 0) {
      for (let k = 0; k < triCount; k++) {
        const tb = (leftOrFirst + k) * 24;
        const e1x = tris[tb + 4], e1y = tris[tb + 5], e1z = tris[tb + 6];
        const e2x = tris[tb + 8], e2y = tris[tb + 9], e2z = tris[tb + 10];

        const pvx = dy * e2z - dz * e2y;
        const pvy = dz * e2x - dx * e2z;
        const pvz = dx * e2y - dy * e2x;
        const det = e1x * pvx + e1y * pvy + e1z * pvz;
        if (Math.abs(det) < 1e-7) continue;

        const invDet = 1 / det;
        const tvx = ox - tris[tb + 0];
        const tvy = oy - tris[tb + 1];
        const tvz = oz - tris[tb + 2];
        const u = (tvx * pvx + tvy * pvy + tvz * pvz) * invDet;
        if (u < 0 || u > 1) continue;

        const qvx = tvy * e1z - tvz * e1y;
        const qvy = tvz * e1x - tvx * e1z;
        const qvz = tvx * e1y - tvy * e1x;
        const v = (dx * qvx + dy * qvy + dz * qvz) * invDet;
        if (v < 0 || u + v > 1) continue;

        const t = (e2x * qvx + e2y * qvy + e2z * qvz) * invDet;
        if (t > 1e-5 && t < bestT) {
          bestT = t;
        }
      }
    } else {
      const lc = leftOrFirst;
      const rc = lc + 1;
      const lb = lc * 8;
      const rb = rc * 8;
      const tl = intersectAabbFast(
        ox, oy, oz, ix, iy, iz,
        fNodes[lb], fNodes[lb + 1], fNodes[lb + 2],
        fNodes[lb + 4], fNodes[lb + 5], fNodes[lb + 6],
        bestT,
      );
      const tr = intersectAabbFast(
        ox, oy, oz, ix, iy, iz,
        fNodes[rb], fNodes[rb + 1], fNodes[rb + 2],
        fNodes[rb + 4], fNodes[rb + 5], fNodes[rb + 6],
        bestT,
      );
      if (tl < Infinity && tr < Infinity) {
        if (tl < tr) {
          stack[sp++] = rc;
          stack[sp++] = lc;
        } else {
          stack[sp++] = lc;
          stack[sp++] = rc;
        }
      } else if (tl < Infinity) {
        stack[sp++] = lc;
      } else if (tr < Infinity) {
        stack[sp++] = rc;
      }
    }
  }

  return bestT;
}

export interface CpuPickResult {
  meshIndex: number;
  meshId: string;
  t: number;
  hitPos: Vec3;
}

export function raycastMeshes(
  meshes: SceneMesh[],
  rayOrigin: Vec3,
  rayDir: Vec3,
): CpuPickResult | null {
  let bestT = 1e6;
  let bestIdx = -1;

  for (let i = 0; i < meshes.length; i++) {
    const m = meshes[i];
    if (!m.visible) continue;

    const invS = 1.0 / Math.max(m.scale, 1e-4);
    const rx = rayOrigin[0] - m.pos[0];
    const ry = rayOrigin[1] - m.pos[1];
    const rz = rayOrigin[2] - m.pos[2];

    if (m.kind === 'sphere') {
      const a = rx * rx + ry * ry + rz * rz - m.scale * m.scale;
      const b = 2 * (rx * rayDir[0] + ry * rayDir[1] + rz * rayDir[2]);
      const disc = b * b * 0.25 - a;
      if (b < 0 && disc > 0) {
        const t = -b * 0.5 - Math.sqrt(disc);
        if (t > 0 && t < bestT) {
          bestT = t;
          bestIdx = i;
        }
      }
      continue;
    }

    // Rotate ray by -rotY into mesh local frame
    const cosR = Math.cos(-m.rotY);
    const sinR = Math.sin(-m.rotY);

    const lx = (rx * cosR + rz * sinR) * invS;
    const ly = ry * invS;
    const lz = (-rx * sinR + rz * cosR) * invS;

    const ldx = (rayDir[0] * cosR + rayDir[2] * sinR) * invS;
    const ldy = rayDir[1] * invS;
    const ldz = (-rayDir[0] * sinR + rayDir[2] * cosR) * invS;

    if (m.kind === 'box' || m.kind === 'wall') {
      const he = getBoxHalfExtents(m);
      const uRx = rx * cosR + rz * sinR;
      const uRy = ry;
      const uRz = -rx * sinR + rz * cosR;
      const uDx = rayDir[0] * cosR + rayDir[2] * sinR;
      const uDy = rayDir[1];
      const uDz = -rayDir[0] * sinR + rayDir[2] * cosR;
      const ix = 1 / (Math.abs(uDx) > 1e-8 ? uDx : (uDx >= 0 ? 1e-8 : -1e-8));
      const iy = 1 / (Math.abs(uDy) > 1e-8 ? uDy : (uDy >= 0 ? 1e-8 : -1e-8));
      const iz = 1 / (Math.abs(uDz) > 1e-8 ? uDz : (uDz >= 0 ? 1e-8 : -1e-8));

      const t1x = (-he[0] - uRx) * ix, t2x = (he[0] - uRx) * ix;
      const t1y = (-he[1] - uRy) * iy, t2y = (he[1] - uRy) * iy;
      const t1z = (-he[2] - uRz) * iz, t2z = (he[2] - uRz) * iz;
      const tNear = Math.max(Math.min(t1x, t2x), Math.min(t1y, t2y), Math.min(t1z, t2z));
      const tFar = Math.min(Math.max(t1x, t2x), Math.max(t1y, t2y), Math.max(t1z, t2z));
      if (tFar <= Math.max(tNear, 0) || tFar <= 1e-4) continue;

      let hitT = Infinity;
      const openMode = m.opening === 'door' ? 1 : m.opening === 'window' ? 2 : 0;
      const len = 2 * he[0];
      const H = 2 * he[1];
      const T = 2 * he[2];
      let hasOpening = openMode !== 0 && len >= T * 2.4 && H >= 0.08;
      let ox = 0, oy0 = 0, oy1 = 0;
      if (hasOpening) {
        const rawHalfW = openMode === 1
          ? Math.min(he[0] * 0.54, Math.max(he[0] * 0.20, he[1] * 0.48))
          : Math.min(he[0] * 0.56, Math.max(he[0] * 0.24, he[1] * 0.62));
        const marginX = Math.max(0.02 * he[1], he[2] * 0.55);
        ox = Math.min(rawHalfW, he[0] - marginX);
        if (ox <= 0.02 * he[0]) {
          hasOpening = false;
        } else if (openMode === 1) {
          const doorH = Math.min(H * 0.80, Math.max(H * 0.55, H - T * 1.4));
          oy0 = -he[1] - Math.max(0.001, he[1] * 0.01);
          oy1 = -he[1] + doorH;
        } else {
          oy0 = -he[1] + H * 0.34;
          oy1 = -he[1] + H * 0.78;
        }
      }

      if (!hasOpening) {
        if (tNear > 1e-4) hitT = tNear;
      } else {
        const hzPad = he[2] + Math.max(0.02, he[2] * 0.25);
        const h1x = (-ox - uRx) * ix, h2x = (ox - uRx) * ix;
        const h1y = (oy0 - uRy) * iy, h2y = (oy1 - uRy) * iy;
        const h1z = (-hzPad - uRz) * iz, h2z = (hzPad - uRz) * iz;
        const hNear = Math.max(Math.min(h1x, h2x), Math.min(h1y, h2y), Math.min(h1z, h2z));
        const hFar = Math.min(Math.max(h1x, h2x), Math.max(h1y, h2y), Math.max(h1z, h2z));
        if (hNear >= hFar || hFar <= tNear || hNear >= tFar) {
          if (tNear > 1e-4) hitT = tNear;
        } else if (tNear < hNear && tNear > 1e-4) {
          hitT = tNear;
        } else if (!(tNear < hNear && hNear > 1e-4) && hFar < tFar && hFar > 1e-4) {
          hitT = hFar;
        }
      }

      if (hitT > 1e-4 && hitT < bestT) {
        bestT = hitT;
        bestIdx = i;
      }
    } else if (hasTriangleBvh(m) && m.bvhData) {
      const t = intersectMeshBvhCpu(m.bvhData, lx, ly, lz, ldx, ldy, ldz, bestT);
      if (t > 0 && t < bestT) {
        bestT = t;
        bestIdx = i;
      }
    }
  }

  if (bestIdx === -1) return null;
  return {
    meshIndex: bestIdx,
    meshId: meshes[bestIdx].id,
    t: bestT,
    hitPos: [
      rayOrigin[0] + rayDir[0] * bestT,
      rayOrigin[1] + rayDir[1] * bestT,
      rayOrigin[2] + rayDir[2] * bestT,
    ],
  };
}

export interface RoomWallPickResult {
  wallId: RoomWallId;
  t: number;
  hitPos: Vec3;
}

export function raycastRoomWalls(
  walls: RoomWallsState,
  roomScale: number,
  rayOrigin: Vec3,
  rayDir: Vec3,
  studioMask = 0,
): RoomWallPickResult | null {
  const S = Math.max(0.25, roomScale);
  const x0 = walls.xMin * S;
  const x1 = walls.xMax * S;
  const y0 = walls.yMin * S;
  const y1 = walls.yMax * S;
  const z0 = walls.zMin * S;
  const z1 = walls.zMax * S;
  const wsX = x1 - x0;
  const wsY = y1 - y0;
  const iz = walls.interiorZ * S;
  const thick = 0.03 * S;

  let bestT = 1e6;
  let bestWall: RoomWallId | null = null;

  const tryPlane = (
    wallId: RoomWallId,
    axis: 0 | 1 | 2,
    planeVal: number,
    minA: number, maxA: number,
    minB: number, maxB: number,
    skipHoles = false,
  ) => {
    const d = rayDir[axis];
    if (Math.abs(d) < 1e-6) return;
    const t = (planeVal - rayOrigin[axis]) / d;
    if (t <= 0.01 || t >= bestT) return;
    const hx = rayOrigin[0] + rayDir[0] * t;
    const hy = rayOrigin[1] + rayDir[1] * t;
    const hz = rayOrigin[2] + rayDir[2] * t;
    const a = axis === 0 ? hy : hx;
    const b = axis === 2 ? hy : hz;
    if (a < minA || a > maxA || b < minB || b > maxB) return;

    if (skipHoles) {
      const rScale = Math.min(1.0, Math.min(wsX / S, (wsY / S) * 2.0));
      const c1x = x0 + 0.5 * wsX;
      const c1y = y0;
      const r1 = 0.25 * rScale * S;
      if (Math.hypot(hx - c1x, hy - c1y) < r1) return;

      const c2x = x0 + 0.87 * wsX;
      const c2y = y0 + 0.5 * wsY;
      const r2 = 0.12 * rScale * S;
      if (Math.hypot(hx - c2x, hy - c2y) < r2) return;
    }

    bestT = t;
    bestWall = wallId;
  };

  if ((studioMask & 4) === 0) tryPlane('xMin', 0, x0, y0, y1, z0, z1);
  if ((studioMask & 8) === 0) tryPlane('xMax', 0, x1, y0, y1, z0, z1);
  if ((studioMask & 1) === 0) tryPlane('yMin', 1, y0, x0, x1, z0, z1);
  if ((studioMask & 2) === 0) tryPlane('yMax', 1, y1, x0, x1, z0, z1);
  if ((studioMask & 16) === 0) tryPlane('zMin', 2, z0, x0, x1, y0, y1);
  if ((studioMask & 32) === 0) tryPlane('zMax', 2, z1, x0, x1, y0, y1);
  if ((studioMask & 64) === 0) {
    tryPlane('interiorZ', 2, iz - thick, x0, x1, y0, y1, true);
    tryPlane('interiorZ', 2, iz + thick, x0, x1, y0, y1, true);
  }

  if (!bestWall) return null;
  return {
    wallId: bestWall,
    t: bestT,
    hitPos: [
      rayOrigin[0] + rayDir[0] * bestT,
      rayOrigin[1] + rayDir[1] * bestT,
      rayOrigin[2] + rayDir[2] * bestT,
    ],
  };
}
