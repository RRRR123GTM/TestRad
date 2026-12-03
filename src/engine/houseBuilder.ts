import { buildMeshBvh } from './bvh';
import { Vec3 } from './camera';
import { SceneLight } from './lights';
import { ParsedObjMesh } from './objParser';
import { SceneMesh, WallOpeningType } from './sceneMeshes';
import { RadianceVolumeState } from './uniforms';

export type { WallOpeningType };
export type HousePresetId = 'pentagon' | 'lshape' | 'courtyard';

export interface WallSegmentOptions {
  floorY: number;
  height: number;
  thickness: number;
  color: string;
  roughness?: number;
  metallic?: number;
  opening?: WallOpeningType;
  miterExtend?: boolean;
}

export interface HousePresetResult {
  name: string;
  meshes: SceneMesh[];
  lights: SceneLight[];
  cameraPos: Vec3;
  cameraTarget: Vec3;
  radianceVolume: RadianceVolumeState;
}

export interface FloorWallFootprint {
  id: string;
  p0: [number, number];
  p1: [number, number];
  thickness: number;
  height: number;
  color: string;
  isSlab: boolean;
  opening?: WallOpeningType;
}

function makeWallPart(
  id: string,
  name: string,
  pos: Vec3,
  dims: Vec3,
  rotY: number,
  color: string,
  roughness = 0.78,
  metallic = 0.0,
  opening: WallOpeningType = 'solid',
): SceneMesh {
  return {
    id,
    name,
    kind: 'wall',
    pos,
    scale: 1.0,
    dims,
    opening,
    rotY,
    color,
    emissive: false,
    emissiveIntensity: 3.0,
    mirror: false,
    excludeFromRadiance: false,
    visible: true,
    triangleCount: 0,
    metallic,
    roughness,
    clearcoat: 0.0,
    ior: 1.5,
    albedoTexId: -1,
    mrTexId: -1,
    normalTexId: -1,
    emissiveTexId: -1,
  };
}

function makeTriMeshPart(
  id: string,
  name: string,
  pos: Vec3,
  rotY: number,
  color: string,
  roughness: number,
  metallic: number,
  triVerts: number[],
  triNorms: number[],
  triUvs: number[],
): SceneMesh {
  const triCount = Math.floor(triVerts.length / 9);
  const triangles = new Float32Array(triCount * 18);
  const uvs = new Float32Array(triCount * 6);
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (let i = 0; i < triCount; i++) {
    const vb = i * 9;
    const tb = i * 18;
    for (let k = 0; k < 9; k++) {
      triangles[tb + k] = triVerts[vb + k];
      triangles[tb + 9 + k] = triNorms[vb + k];
    }
    for (let v = 0; v < 3; v++) {
      const x = triVerts[vb + v * 3];
      const y = triVerts[vb + v * 3 + 1];
      const z = triVerts[vb + v * 3 + 2];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }
    const ub = i * 6;
    for (let k = 0; k < 6; k++) {
      uvs[ub + k] = triUvs[ub + k] ?? 0;
    }
  }

  const parsed: ParsedObjMesh = {
    name,
    triangles,
    uvs,
    triangleCount: triCount,
    vertexCount: triCount * 3,
    localMin: [minX, minY, minZ],
    localMax: [maxX, maxY, maxZ],
  };
  const bvhData = buildMeshBvh(parsed);
  return {
    id,
    name,
    kind: 'obj',
    pos,
    scale: 1.0,
    rotY,
    color,
    emissive: false,
    emissiveIntensity: 3.0,
    mirror: false,
    excludeFromRadiance: false,
    visible: true,
    triangleCount: triCount,
    bvhData,
    metallic,
    roughness,
    clearcoat: 0.0,
    ior: 1.5,
    albedoTexId: -1,
    mrTexId: -1,
    normalTexId: -1,
    emissiveTexId: -1,
  };
}

function orientPolygonXZ(pts: [number, number][]): [number, number][] {
  let area2 = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    area2 += a[0] * b[1] - a[1] * b[0];
  }
  const copy: [number, number][] = pts.map(([x, z]) => [x, z]);
  // In Y-up right-handed coordinates, area2 < 0 gives CCW winding viewed from +Y.
  if (area2 > 0) copy.reverse();
  return copy;
}

function expandPolygonXZ(pts: [number, number][], expand: number): [number, number][] {
  if (Math.abs(expand) < 1e-6 || pts.length < 3) return pts;
  const n = pts.length;
  const edgeNorms: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % n];
    const dx = b[0] - a[0];
    const dz = b[1] - a[1];
    const len = Math.max(1e-6, Math.hypot(dx, dz));
    edgeNorms.push([-dz / len, dx / len]);
  }
  const out: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    const nPrev = edgeNorms[(i - 1 + n) % n];
    const nNext = edgeNorms[i];
    const mx = nPrev[0] + nNext[0];
    const mz = nPrev[1] + nNext[1];
    const mLen = Math.hypot(mx, mz);
    if (mLen < 1e-5) {
      out.push([pts[i][0] + nNext[0] * expand, pts[i][1] + nNext[1] * expand]);
    } else {
      const ux = mx / mLen;
      const uz = mz / mLen;
      const cosHalf = Math.max(0.45, ux * nPrev[0] + uz * nPrev[1]);
      const dist = expand / cosHalf;
      out.push([pts[i][0] + ux * dist, pts[i][1] + uz * dist]);
    }
  }
  return out;
}

function cross2XZ(a: [number, number], b: [number, number], c: [number, number]): number {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

function earClipXZ(poly: [number, number][]): [number, number, number][] {
  const n = poly.length;
  if (n < 3) return [];
  const indices: number[] = [];
  for (let i = 0; i < n; i++) indices.push(i);
  const tris: [number, number, number][] = [];
  let guard = n * n + 16;

  while (indices.length > 3 && guard-- > 0) {
    let clipped = false;
    const m = indices.length;
    for (let k = 0; k < m; k++) {
      const i0 = indices[(k - 1 + m) % m];
      const i1 = indices[k];
      const i2 = indices[(k + 1) % m];
      const a = poly[i0];
      const b = poly[i1];
      const c = poly[i2];
      // Convex vertex in area2 < 0 orientation has cross2 < 0
      if (cross2XZ(a, b, c) >= -1e-7) continue;

      let containsAny = false;
      for (let j = 0; j < m; j++) {
        const idx = indices[j];
        if (idx === i0 || idx === i1 || idx === i2) continue;
        const p = poly[idx];
        if (cross2XZ(a, b, p) <= 1e-7 && cross2XZ(b, c, p) <= 1e-7 && cross2XZ(c, a, p) <= 1e-7) {
          containsAny = true;
          break;
        }
      }
      if (!containsAny) {
        tris.push([i0, i1, i2]);
        indices.splice(k, 1);
        clipped = true;
        break;
      }
    }
    if (!clipped) break;
  }

  if (indices.length === 3) {
    tris.push([indices[0], indices[1], indices[2]]);
  }
  return tris;
}

function buildPolygonPrismMesh(
  id: string,
  name: string,
  rawPolyXZ: [number, number][],
  yBottom: number,
  yTop: number,
  color: string,
  roughness: number,
  metallic = 0.0,
  outwardExpand = 0.0,
): SceneMesh {
  const oriented = orientPolygonXZ(rawPolyXZ);
  const poly = expandPolygonXZ(oriented, outwardExpand);
  const tris = earClipXZ(poly);

  let minX = Infinity, maxX = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (const [x, z] of poly) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  const cx = (minX + maxX) * 0.5;
  const cy = (yBottom + yTop) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const yb = yBottom - cy;
  const yt = yTop - cy;

  const triVerts: number[] = [];
  const triNorms: number[] = [];
  const triUvs: number[] = [];

  const pushTri = (
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cxp: number, cyp: number, czp: number,
    nx: number, ny: number, nz: number,
    u0: number, v0: number, u1: number, v1: number, u2: number, v2: number,
  ) => {
    triVerts.push(ax, ay, az, bx, by, bz, cxp, cyp, czp);
    triNorms.push(nx, ny, nz, nx, ny, nz, nx, ny, nz);
    triUvs.push(u0, v0, u1, v1, u2, v2);
  };

  // Top & Bottom caps
  for (const [i0, i1, i2] of tris) {
    const p0 = poly[i0];
    const p1 = poly[i1];
    const p2 = poly[i2];
    const x0 = p0[0] - cx, z0 = p0[1] - cz;
    const x1 = p1[0] - cx, z1 = p1[1] - cz;
    const x2 = p2[0] - cx, z2 = p2[1] - cz;

    pushTri(x0, yt, z0, x1, yt, z1, x2, yt, z2, 0, 1, 0, p0[0] * 0.5, p0[1] * 0.5, p1[0] * 0.5, p1[1] * 0.5, p2[0] * 0.5, p2[1] * 0.5);
    pushTri(x0, yb, z0, x2, yb, z2, x1, yb, z1, 0, -1, 0, p0[0] * 0.5, p0[1] * 0.5, p2[0] * 0.5, p2[1] * 0.5, p1[0] * 0.5, p1[1] * 0.5);
  }

  // Perimeter sides
  const n = poly.length;
  for (let i = 0; i < n; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % n];
    const dx = b[0] - a[0];
    const dz = b[1] - a[1];
    const len = Math.max(1e-6, Math.hypot(dx, dz));
    const nx = -dz / len;
    const nz = dx / len;
    const ax = a[0] - cx, az = a[1] - cz;
    const bx = b[0] - cx, bz = b[1] - cz;

    pushTri(ax, yb, az, bx, yb, bz, bx, yt, bz, nx, 0, nz, 0, 0, len, 0, len, 1);
    pushTri(ax, yb, az, bx, yt, bz, ax, yt, az, nx, 0, nz, 0, 0, len, 1, 0, 1);
  }

  return makeTriMeshPart(id, name, [cx, cy, cz], 0, color, roughness, metallic, triVerts, triNorms, triUvs);
}

function pushBoxTris(
  triVerts: number[],
  triNorms: number[],
  triUvs: number[],
  cx: number,
  cy: number,
  cz: number,
  sx: number,
  sy: number,
  sz: number,
): void {
  const hx = sx * 0.5;
  const hy = sy * 0.5;
  const hz = sz * 0.5;
  const x0 = cx - hx, x1 = cx + hx;
  const y0 = cy - hy, y1 = cy + hy;
  const z0 = cz - hz, z1 = cz + hz;

  const quad = (
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cxp: number, cyp: number, czp: number,
    dxp: number, dyp: number, dzp: number,
    nx: number, ny: number, nz: number,
  ) => {
    triVerts.push(ax, ay, az, bx, by, bz, cxp, cyp, czp);
    triVerts.push(ax, ay, az, cxp, cyp, czp, dxp, dyp, dzp);
    for (let i = 0; i < 6; i++) triNorms.push(nx, ny, nz);
    triUvs.push(0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1);
  };

  quad(x1, y0, z1, x1, y0, z0, x1, y1, z0, x1, y1, z1, 1, 0, 0);
  quad(x0, y0, z0, x0, y0, z1, x0, y1, z1, x0, y1, z0, -1, 0, 0);
  quad(x0, y1, z1, x1, y1, z1, x1, y1, z0, x0, y1, z0, 0, 1, 0);
  quad(x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1, 0, -1, 0);
  quad(x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1, 0, 0, 1);
  quad(x1, y0, z0, x0, y0, z0, x0, y1, z0, x1, y1, z0, 0, 0, -1);
}

function buildGroundedTableMesh(
  id: string,
  name: string,
  posXZ: [number, number],
  floorTopY: number,
  width: number,
  height: number,
  depth: number,
  rotY: number,
  color: string,
): SceneMesh {
  const triVerts: number[] = [];
  const triNorms: number[] = [];
  const triUvs: number[] = [];

  const topThick = Math.max(0.014, height * 0.17);
  const legH = Math.max(0.02, height - topThick);
  const legW = Math.max(0.012, Math.min(width, depth) * 0.085);
  const halfH = height * 0.5;

  // Tabletop centered at local Y = halfH - topThick * 0.5
  pushBoxTris(triVerts, triNorms, triUvs, 0, halfH - topThick * 0.5, 0, width, topThick, depth);

  // 4 grounded legs resting cleanly on y = -halfH (which maps to floorTopY)
  const lx = width * 0.5 - legW * 1.1;
  const lz = depth * 0.5 - legW * 1.1;
  const legY = -halfH + legH * 0.5;
  pushBoxTris(triVerts, triNorms, triUvs, -lx, legY, -lz, legW, legH, legW);
  pushBoxTris(triVerts, triNorms, triUvs, +lx, legY, -lz, legW, legH, legW);
  pushBoxTris(triVerts, triNorms, triUvs, +lx, legY, +lz, legW, legH, legW);
  pushBoxTris(triVerts, triNorms, triUvs, -lx, legY, +lz, legW, legH, legW);

  return makeTriMeshPart(
    id,
    name,
    [posXZ[0], floorTopY + halfH, posXZ[1]],
    rotY,
    color,
    0.40,
    0.04,
    triVerts,
    triNorms,
    triUvs,
  );
}

function buildCornerPosts(
  pts: [number, number][],
  floorY: number,
  height: number,
  thickness: number,
  color: string,
  idPrefix: string,
): SceneMesh[] {
  const out: SceneMesh[] = [];
  const n = pts.length;
  for (let i = 0; i < n; i++) {
    const pPrev = pts[(i - 1 + n) % n];
    const pCurr = pts[i];
    const pNext = pts[(i + 1) % n];
    const dx1 = pCurr[0] - pPrev[0], dz1 = pCurr[1] - pPrev[1];
    const dx2 = pNext[0] - pCurr[0], dz2 = pNext[1] - pCurr[1];
    const l1 = Math.max(1e-5, Math.hypot(dx1, dz1));
    const l2 = Math.max(1e-5, Math.hypot(dx2, dz2));
    const bx = dx1 / l1 + dx2 / l2;
    const bz = dz1 / l1 + dz2 / l2;
    const rotY = Math.hypot(bx, bz) > 1e-4 ? Math.atan2(-bz, bx) : Math.atan2(-dz2, dx2);
    out.push(
      makeWallPart(
        `${idPrefix}-c${i + 1}`,
        `Corner Trim ${i + 1}`,
        [pCurr[0], floorY + height * 0.5, pCurr[1]],
        [thickness * 1.04, height + 0.0005, thickness * 1.04],
        rotY,
        color,
        0.74,
        0.0,
      ),
    );
  }
  return out;
}

export function buildWallSegmentMeshes(
  p0: [number, number],
  p1: [number, number],
  opts: WallSegmentOptions,
  idPrefix: string,
  labelBase = 'Wall',
): SceneMesh[] {
  const dx = p1[0] - p0[0];
  const dz = p1[1] - p0[1];
  const len = Math.hypot(dx, dz);
  if (len < 0.04) return [];

  const H = Math.max(0.15, opts.height);
  const T = Math.max(0.02, opts.thickness);
  const rough = opts.roughness ?? 0.78;
  const metal = opts.metallic ?? 0.0;
  const rotY = Math.atan2(-dz, dx);
  const midX = (p0[0] + p1[0]) * 0.5;
  const midZ = (p0[1] + p1[1]) * 0.5;
  const ext = opts.miterExtend === false ? 0.0 : T * 0.45;
  const rawOpening: WallOpeningType = opts.opening ?? 'solid';
  const opening: WallOpeningType =
    rawOpening === 'solid' || len < T * 2.4 ? 'solid' : rawOpening;

  return [
    makeWallPart(
      `${idPrefix}-w`,
      labelBase,
      [midX, opts.floorY + H * 0.5, midZ],
      [len + ext, H, T],
      rotY,
      opts.color,
      rough,
      metal,
      opening,
    ),
  ];
}

export function carveWallOpening(
  wall: SceneMesh,
  opening: WallOpeningType,
  _idPrefix?: string,
): SceneMesh[] {
  return [
    {
      ...wall,
      opening,
    },
  ];
}

export function isWallSlab(m: SceneMesh): boolean {
  if (m.kind !== 'wall') return false;
  if (m.id.startsWith('house-corner-') || m.id === 'house-rug' || m.id === 'house-pillar') {
    return true;
  }
  const d = m.dims ?? [1, 0.7, 0.1];
  const lower = m.name.toLowerCase();
  return (
    d[2] > d[1] * 1.15 ||
    m.id === 'house-ground' ||
    lower.includes('ground') ||
    lower.includes('roof') ||
    lower.includes('floor') ||
    lower.includes('ceiling') ||
    lower.includes('rug') ||
    lower.includes('patio')
  );
}

export function extractWallFootprints(meshes: SceneMesh[]): FloorWallFootprint[] {
  const out: FloorWallFootprint[] = [];
  for (const m of meshes) {
    if (!m.visible || m.kind !== 'wall') continue;
    if (
      m.id === 'house-ground' ||
      m.id.startsWith('house-corner-') ||
      m.id === 'house-rug' ||
      m.name.toLowerCase().includes('ground')
    ) {
      continue;
    }
    const s = Math.max(m.scale, 1e-4);
    const d = m.dims ?? [1.0, 0.7, 0.1];
    const len = d[0] * s;
    const h = d[1] * s;
    const thick = d[2] * s;
    const tx = Math.cos(m.rotY);
    const tz = -Math.sin(m.rotY);
    out.push({
      id: m.id,
      p0: [m.pos[0] - tx * len * 0.5, m.pos[2] - tz * len * 0.5],
      p1: [m.pos[0] + tx * len * 0.5, m.pos[2] + tz * len * 0.5],
      thickness: thick,
      height: h,
      color: m.color,
      isSlab: isWallSlab(m),
      opening: m.opening ?? 'solid',
    });
  }
  return out;
}

export function extractWallEndpointsXZ(meshes: SceneMesh[]): [number, number][] {
  const pts: [number, number][] = [];
  for (const m of meshes) {
    if (!m.visible || m.kind !== 'wall' || isWallSlab(m)) continue;
    const s = Math.max(m.scale, 1e-4);
    const d = m.dims ?? [1.0, 0.7, 0.1];
    if (d[1] * s < 0.25) continue;
    const halfLen = d[0] * s * 0.5;
    const tx = Math.cos(m.rotY);
    const tz = -Math.sin(m.rotY);
    pts.push([m.pos[0] - tx * halfLen, m.pos[2] - tz * halfLen]);
    pts.push([m.pos[0] + tx * halfLen, m.pos[2] + tz * halfLen]);
  }
  return pts;
}

export function snapFloorPoint(
  raw: [number, number],
  meshes: SceneMesh[],
  extraPts: [number, number][],
  gridStep: number,
  endpointSnapRadius: number,
): { point: [number, number]; snappedEndpoint: boolean } {
  let bestDist = endpointSnapRadius;
  let bestPt: [number, number] | null = null;
  const candidates = [...extractWallEndpointsXZ(meshes), ...extraPts];
  for (const c of candidates) {
    const d = Math.hypot(c[0] - raw[0], c[1] - raw[1]);
    if (d < bestDist) {
      bestDist = d;
      bestPt = [c[0], c[1]];
    }
  }
  if (bestPt) {
    return { point: bestPt, snappedEndpoint: true };
  }
  if (gridStep > 1e-4) {
    return {
      point: [
        Math.round(raw[0] / gridStep) * gridStep,
        Math.round(raw[1] / gridStep) * gridStep,
      ],
      snappedEndpoint: false,
    };
  }
  return { point: [raw[0], raw[1]], snappedEndpoint: false };
}

export function computeHouseRadianceBounds(
  meshes: SceneMesh[],
  S: number,
): RadianceVolumeState {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (const m of meshes) {
    if (!m.visible) continue;
    if (m.id === 'house-ground' || m.name.toLowerCase().includes('ground')) continue;
    const s = Math.max(m.scale, 1e-4);
    const cosR = Math.abs(Math.cos(m.rotY));
    const sinR = Math.abs(Math.sin(m.rotY));
    let hx = s, hy = s, hz = s;
    let cx = m.pos[0], cy = m.pos[1], cz = m.pos[2];

    if (m.kind === 'wall') {
      const d = m.dims ?? [1, 0.7, 0.1];
      const lx = d[0] * 0.5 * s;
      const ly = d[1] * 0.5 * s;
      const lz = d[2] * 0.5 * s;
      hx = lx * cosR + lz * sinR;
      hy = ly;
      hz = lx * sinR + lz * cosR;
    } else if (m.bvhData) {
      const lcx = (m.bvhData.localMin[0] + m.bvhData.localMax[0]) * 0.5 * s;
      const lcy = (m.bvhData.localMin[1] + m.bvhData.localMax[1]) * 0.5 * s;
      const lcz = (m.bvhData.localMin[2] + m.bvhData.localMax[2]) * 0.5 * s;
      const rCos = Math.cos(m.rotY);
      const rSin = Math.sin(m.rotY);
      cx += lcx * rCos - lcz * rSin;
      cy += lcy;
      cz += lcx * rSin + lcz * rCos;

      const lx = (m.bvhData.localMax[0] - m.bvhData.localMin[0]) * 0.5 * s;
      const ly = (m.bvhData.localMax[1] - m.bvhData.localMin[1]) * 0.5 * s;
      const lz = (m.bvhData.localMax[2] - m.bvhData.localMin[2]) * 0.5 * s;
      hx = lx * cosR + lz * sinR;
      hy = ly;
      hz = lx * sinR + lz * cosR;
    }
    minX = Math.min(minX, cx - hx);
    minY = Math.min(minY, cy - hy);
    minZ = Math.min(minZ, cz - hz);
    maxX = Math.max(maxX, cx + hx);
    maxY = Math.max(maxY, cy + hy);
    maxZ = Math.max(maxZ, cz + hz);
  }

  if (!Number.isFinite(minX)) {
    return {
      origin: [0, 0.45 * S, 0],
      size: [2.8 * S, 1.3 * S, 2.8 * S],
    };
  }

  const padXZ = 0.36 * S;
  const padTop = 0.24 * S;
  const padBot = 0.04 * S;
  minX -= padXZ;
  maxX += padXZ;
  minZ -= padXZ;
  maxZ += padXZ;
  minY -= padBot;
  maxY += padTop;

  return {
    origin: [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5],
    size: [
      Math.max(1.0 * S, maxX - minX),
      Math.max(0.8 * S, maxY - minY),
      Math.max(1.0 * S, maxZ - minZ),
    ],
  };
}

export function createGroundYardMesh(S: number, center: [number, number] = [0, 0]): SceneMesh {
  return makeWallPart(
    'house-ground',
    'Ground Yard',
    [center[0], -0.025 * S, center[1]],
    [14.0 * S, 0.05 * S, 14.0 * S],
    0,
    '#5c664e',
    0.92,
    0.0,
  );
}

export function buildHousePreset(preset: HousePresetId, S: number): HousePresetResult {
  const H = 0.86 * S;
  const T = 0.065 * S;
  const floorTop = 0.018 * S;
  const meshes: SceneMesh[] = [createGroundYardMesh(S, [0, 0.15 * S])];
  const lights: SceneLight[] = [];
  let camPos: Vec3 = [1.45 * S, 0.44 * S, 1.98 * S];
  let camTarget: Vec3 = [0.08 * S, 0.34 * S, 0.24 * S];
  let name = '5-Wall House';

  if (preset === 'pentagon') {
    name = '5-Wall House';
    const pts: [number, number][] = [
      [-0.72 * S, -0.58 * S],
      [+0.72 * S, -0.58 * S],
      [+1.18 * S, +0.36 * S],
      [+0.00 * S, +1.24 * S],
      [-1.14 * S, +0.40 * S],
    ];

    const wOpts = (color: string, opening: WallOpeningType): WallSegmentOptions => ({
      floorY: 0,
      height: H,
      thickness: T,
      color,
      roughness: 0.78,
      opening,
      miterExtend: false,
    });

    meshes.push(
      ...buildWallSegmentMeshes(pts[0], pts[1], wOpts('#e7e0d2', 'window'), 'house-p1', 'Back Window Wall'),
      ...buildWallSegmentMeshes(pts[1], pts[2], wOpts('#c96f53', 'solid'), 'house-p2', 'East Terracotta Wall'),
      ...buildWallSegmentMeshes(pts[2], pts[3], wOpts('#e7e0d2', 'door'), 'house-p3', 'Front Entry Wall'),
      ...buildWallSegmentMeshes(pts[3], pts[4], wOpts('#e7e0d2', 'window'), 'house-p4', 'Front Window Wall'),
      ...buildWallSegmentMeshes(pts[4], pts[0], wOpts('#7d988a', 'solid'), 'house-p5', 'West Sage Wall'),
      ...buildCornerPosts(pts, 0, H, T, '#dfd8cc', 'house-corner-p'),
    );

    // Exact water-tight pentagon slabs: oak floor + warm matte ceiling plaster + overhanging slate roof
    meshes.push(
      buildPolygonPrismMesh('house-floor', 'House Hardwood Floor', pts, 0.0, floorTop, '#a87f56', 0.48, 0.0, T * 0.46),
      buildPolygonPrismMesh('house-ceiling', 'House Plaster Ceiling', pts, H - 0.016 * S, H, '#ebe4d8', 0.86, 0.0, T * 0.46),
      buildPolygonPrismMesh('house-roof', 'House Slate Roof', pts, H + 0.001 * S, H + 0.052 * S, '#454a54', 0.72, 0.0, T * 1.8),
    );

    // Grounded interior decor: woven area rug, 4-legged coffee table, pedestal + orb
    meshes.push(
      makeWallPart('house-rug', 'Woven Area Rug', [0.0 * S, floorTop + 0.002 * S, 0.14 * S], [0.84 * S, 0.004 * S, 0.62 * S], 0.22, '#cfc6b6', 0.90),
      buildGroundedTableMesh('house-table', 'Coffee Table', [0.02 * S, 0.12 * S], floorTop + 0.004 * S, 0.46 * S, 0.155 * S, 0.30 * S, 0.22, '#d8cab8'),
      makeWallPart('house-pillar', 'Accent Pedestal', [-0.45 * S, floorTop + 0.15 * S, -0.18 * S], [0.16 * S, 0.30 * S, 0.16 * S], 0.35, '#d6b26e', 0.34, 0.25),
      {
        id: 'house-orb',
        name: 'Sculpture Orb',
        kind: 'sphere',
        pos: [-0.45 * S, floorTop + 0.30 * S + 0.055 * S, -0.18 * S],
        scale: 0.055 * S,
        rotY: 0,
        color: '#ece4d5',
        emissive: false,
        emissiveIntensity: 3.0,
        mirror: false,
        excludeFromRadiance: false,
        visible: true,
        triangleCount: 0,
        metallic: 0.15,
        roughness: 0.20,
        clearcoat: 0.55,
        ior: 1.5,
        albedoTexId: -1,
        mrTexId: -1,
        normalTexId: -1,
        emissiveTexId: -1,
      },
    );

    lights.push(
      {
        id: 'house-light-main',
        name: 'Living Ceiling Lamp',
        type: 'point',
        pos: [0.0, H - 0.11 * S, 0.15 * S],
        yaw: 0,
        pitch: -1.5,
        color: '#ffd194',
        intensity: 8.5,
        innerAngleDeg: 25,
        outerAngleDeg: 45,
        range: 3.4 * S,
        width: 0.3,
        height: 0.3,
        radius: 0.14,
        tubeRadius: 0.032 * S,
        twoSided: false,
        showFixture: true,
        castShadows: true,
        enabled: true,
      },
      {
        id: 'house-light-fill',
        name: 'Porch Accent Spot',
        type: 'spot',
        pos: [0.72 * S, H - 0.08 * S, 0.96 * S],
        yaw: -0.6,
        pitch: -1.1,
        color: '#ffe8c2',
        intensity: 6.0,
        innerAngleDeg: 22,
        outerAngleDeg: 48,
        range: 3.2 * S,
        width: 0.3,
        height: 0.3,
        radius: 0.14,
        tubeRadius: 0.025,
        twoSided: false,
        showFixture: true,
        castShadows: true,
        enabled: true,
      },
    );

    camPos = [1.45 * S, 0.44 * S, 1.98 * S];
    camTarget = [0.08 * S, 0.34 * S, 0.24 * S];
  } else if (preset === 'lshape') {
    name = 'L-Shape House';
    const pts: [number, number][] = [
      [-1.15 * S, -0.82 * S],
      [+1.15 * S, -0.82 * S],
      [+1.15 * S, +0.08 * S],
      [+0.15 * S, +0.08 * S],
      [+0.15 * S, +1.05 * S],
      [-1.15 * S, +1.05 * S],
    ];

    const wOpts = (color: string, opening: WallOpeningType): WallSegmentOptions => ({
      floorY: 0,
      height: H,
      thickness: T,
      color,
      roughness: 0.78,
      opening,
      miterExtend: false,
    });

    meshes.push(
      ...buildWallSegmentMeshes(pts[0], pts[1], wOpts('#e8e3d9', 'window'), 'house-l1', 'North Window Wall'),
      ...buildWallSegmentMeshes(pts[1], pts[2], wOpts('#c26b4f', 'window'), 'house-l2', 'East Wing Wall'),
      ...buildWallSegmentMeshes(pts[2], pts[3], wOpts('#e8e3d9', 'door'), 'house-l3', 'Patio Door Wall'),
      ...buildWallSegmentMeshes(pts[3], pts[4], wOpts('#6c8496', 'window'), 'house-l4', 'Courtyard Window'),
      ...buildWallSegmentMeshes(pts[4], pts[5], wOpts('#e8e3d9', 'door'), 'house-l5', 'South Entry Wall'),
      ...buildWallSegmentMeshes(pts[5], pts[0], wOpts('#7e9482', 'solid'), 'house-l6', 'West Garden Wall'),
      ...buildWallSegmentMeshes([0.15 * S, -0.82 * S], [0.15 * S, 0.08 * S], wOpts('#ded7ca', 'door'), 'house-l-part', 'Interior Archway'),
      ...buildCornerPosts(pts, 0, H, T, '#dfd8cc', 'house-corner-l'),
    );

    meshes.push(
      buildPolygonPrismMesh('house-floor', 'House Hardwood Floor', pts, 0.0, floorTop, '#a47c54', 0.46, 0.0, T * 0.46),
      buildPolygonPrismMesh('house-ceiling', 'House Plaster Ceiling', pts, H - 0.016 * S, H, '#ebe4d8', 0.86, 0.0, T * 0.46),
      buildPolygonPrismMesh('house-roof', 'House Slate Roof', pts, H + 0.001 * S, H + 0.052 * S, '#3e4249', 0.75, 0.0, T * 1.8),
      makeWallPart('house-rug', 'Lounge Area Rug', [-0.52 * S, floorTop + 0.002 * S, 0.48 * S], [0.78 * S, 0.004 * S, 0.62 * S], 0, '#d2c9b8', 0.90),
      buildGroundedTableMesh('house-table', 'Lounge Coffee Table', [-0.52 * S, 0.48 * S], floorTop + 0.004 * S, 0.44 * S, 0.15 * S, 0.28 * S, 0, '#d9ccb9'),
    );

    lights.push(
      {
        id: 'house-l-light1',
        name: 'East Study Lamp',
        type: 'point',
        pos: [0.68 * S, H - 0.11 * S, -0.36 * S],
        yaw: 0,
        pitch: -1.5,
        color: '#ffd090',
        intensity: 7.5,
        innerAngleDeg: 25,
        outerAngleDeg: 45,
        range: 3.0 * S,
        width: 0.3,
        height: 0.3,
        radius: 0.14,
        tubeRadius: 0.03 * S,
        twoSided: false,
        showFixture: true,
        castShadows: true,
        enabled: true,
      },
      {
        id: 'house-l-light2',
        name: 'Living Softbox',
        type: 'rect',
        pos: [-0.52 * S, H - 0.05 * S, 0.42 * S],
        yaw: 0,
        pitch: -1.55,
        color: '#ffe4be',
        intensity: 8.0,
        innerAngleDeg: 25,
        outerAngleDeg: 50,
        range: 3.4 * S,
        width: 0.44 * S,
        height: 0.30 * S,
        radius: 0.14,
        tubeRadius: 0.025,
        twoSided: false,
        showFixture: true,
        castShadows: true,
        enabled: true,
      },
    );

    camPos = [1.55 * S, 0.52 * S, 1.85 * S];
    camTarget = [-0.15 * S, 0.36 * S, 0.15 * S];
  } else {
    name = 'U-Villa Courtyard';
    const wOpts = (color: string, opening: WallOpeningType): WallSegmentOptions => ({
      floorY: 0,
      height: H,
      thickness: T,
      color,
      roughness: 0.78,
      opening,
      miterExtend: false,
    });
    const pts: [number, number][] = [
      [-1.30 * S, -0.95 * S],
      [+1.30 * S, -0.95 * S],
      [+1.30 * S, +0.95 * S],
      [+0.52 * S, +0.95 * S],
      [+0.52 * S, +0.02 * S],
      [-0.52 * S, +0.02 * S],
      [-0.52 * S, +0.95 * S],
      [-1.30 * S, +0.95 * S],
    ];
    const openings: WallOpeningType[] = ['window', 'solid', 'solid', 'door', 'window', 'door', 'solid', 'solid'];
    const colors = ['#ebe3d5', '#c87355', '#ebe3d5', '#ebe3d5', '#8fa59a', '#ebe3d5', '#ebe3d5', '#d5a86b'];
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % pts.length];
      meshes.push(...buildWallSegmentMeshes(a, b, wOpts(colors[i], openings[i]), `house-u${i + 1}`, `Villa Wall ${i + 1}`));
    }
    meshes.push(
      ...buildCornerPosts(pts, 0, H, T, '#dfd8cc', 'house-corner-u'),
      buildPolygonPrismMesh('house-floor', 'Villa Oak Floor', pts, 0.0, floorTop, '#a67d54', 0.48, 0.0, T * 0.46),
      buildPolygonPrismMesh('house-ceiling', 'Villa Plaster Ceiling', pts, H - 0.016 * S, H, '#ebe4d8', 0.86, 0.0, T * 0.46),
      buildPolygonPrismMesh('house-roof', 'Villa Slate Roof', pts, H + 0.001 * S, H + 0.052 * S, '#444850', 0.72, 0.0, T * 1.75),
      makeWallPart('house-patio', 'Courtyard Stone Patio', [0, 0.006 * S, 0.52 * S], [0.96 * S, 0.012 * S, 0.90 * S], 0, '#bfb8ac', 0.85),
      buildGroundedTableMesh('house-table', 'Courtyard Table', [0.0, 0.48 * S], 0.012 * S, 0.42 * S, 0.145 * S, 0.28 * S, 0, '#d8cab8'),
    );

    lights.push(
      {
        id: 'house-u-light1',
        name: 'Gallery Ceiling Light',
        type: 'point',
        pos: [0.0, H - 0.11 * S, -0.46 * S],
        yaw: 0,
        pitch: -1.5,
        color: '#ffd296',
        intensity: 8.0,
        innerAngleDeg: 25,
        outerAngleDeg: 45,
        range: 3.4 * S,
        width: 0.3,
        height: 0.3,
        radius: 0.14,
        tubeRadius: 0.03 * S,
        twoSided: false,
        showFixture: true,
        castShadows: true,
        enabled: true,
      },
      {
        id: 'house-u-light2',
        name: 'East Wing Lamp',
        type: 'point',
        pos: [0.90 * S, H - 0.11 * S, 0.48 * S],
        yaw: 0,
        pitch: -1.5,
        color: '#ffcf8e',
        intensity: 6.5,
        innerAngleDeg: 25,
        outerAngleDeg: 45,
        range: 2.8 * S,
        width: 0.3,
        height: 0.3,
        radius: 0.14,
        tubeRadius: 0.028 * S,
        twoSided: false,
        showFixture: true,
        castShadows: true,
        enabled: true,
      },
    );
    camPos = [0.0, 0.62 * S, 2.25 * S];
    camTarget = [0.0, 0.35 * S, 0.10 * S];
  }

  const radianceVolume = computeHouseRadianceBounds(meshes, S);
  return {
    name,
    meshes,
    lights,
    cameraPos: camPos,
    cameraTarget: camTarget,
    radianceVolume,
  };
}
