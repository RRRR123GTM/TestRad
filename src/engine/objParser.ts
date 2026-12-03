export interface ParsedObjMesh {
  name: string;
  /** Packed local-space triangles: [v0x,v0y,v0z, v1x,v1y,v1z, v2x,v2y,v2z, n0x,n0y,n0z, n1x,n1y,n1z, n2x,n2y,n2z] */
  triangles: Float32Array;
  /** Optional packed UVs (6 floats per triangle: u0,v0, u1,v1, u2,v2) */
  uvs?: Float32Array;
  /** Optional vertex index map (3 indices per triangle into unique vertex arrays) */
  triVertIndices?: Uint32Array;
  triangleCount: number;
  vertexCount: number;
  localMin: [number, number, number];
  localMax: [number, number, number];
}

function normalize3(x: number, y: number, z: number): [number, number, number] {
  const len = Math.hypot(x, y, z);
  if (len < 1e-8) return [0, 1, 0];
  return [x / len, y / len, z / len];
}

function resolveIndex(rawIdx: number, count: number): number {
  if (rawIdx > 0) return rawIdx - 1;
  if (rawIdx < 0) return count + rawIdx;
  return -1;
}

export function parseObj(source: string, fileName: string): ParsedObjMesh {
  const positions: number[] = [];
  const texcoords: number[] = [];
  const normals: number[] = [];

  interface FaceCorner {
    v: number;
    vt: number;
    vn: number;
  }
  const faces: FaceCorner[][] = [];

  const lines = source.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line || line.startsWith('#')) continue;

    const parts = line.split(/\s+/);
    const cmd = parts[0];

    if (cmd === 'v' && parts.length >= 4) {
      const x = Number.parseFloat(parts[1]);
      const y = Number.parseFloat(parts[2]);
      const z = Number.parseFloat(parts[3]);
      if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
        positions.push(x, y, z);
      }
    } else if (cmd === 'vt' && parts.length >= 3) {
      const u = Number.parseFloat(parts[1]);
      const v = Number.parseFloat(parts[2]);
      if (Number.isFinite(u) && Number.isFinite(v)) {
        texcoords.push(u, 1.0 - v);
      }
    } else if (cmd === 'vn' && parts.length >= 4) {
      const nx = Number.parseFloat(parts[1]);
      const ny = Number.parseFloat(parts[2]);
      const nz = Number.parseFloat(parts[3]);
      if (Number.isFinite(nx) && Number.isFinite(ny) && Number.isFinite(nz)) {
        const [ux, uy, uz] = normalize3(nx, ny, nz);
        normals.push(ux, uy, uz);
      }
    } else if (cmd === 'f' && parts.length >= 4) {
      const vCount = positions.length / 3;
      const vtCount = texcoords.length / 2;
      const vnCount = normals.length / 3;
      const corners: FaceCorner[] = [];

      for (let j = 1; j < parts.length; j++) {
        const token = parts[j];
        if (!token) continue;
        const comps = token.split('/');
        const vRaw = Number.parseInt(comps[0], 10);
        if (!Number.isFinite(vRaw)) continue;
        const v = resolveIndex(vRaw, vCount);
        if (v < 0 || v >= vCount) continue;

        let vt = -1;
        if (comps.length >= 2 && comps[1].length > 0) {
          const vtRaw = Number.parseInt(comps[1], 10);
          if (Number.isFinite(vtRaw)) {
            const resolvedVt = resolveIndex(vtRaw, vtCount);
            if (resolvedVt >= 0 && resolvedVt < vtCount) vt = resolvedVt;
          }
        }

        let vn = -1;
        if (comps.length >= 3 && comps[2].length > 0) {
          const vnRaw = Number.parseInt(comps[2], 10);
          if (Number.isFinite(vnRaw)) {
            const resolved = resolveIndex(vnRaw, vnCount);
            if (resolved >= 0 && resolved < vnCount) vn = resolved;
          }
        }
        corners.push({ v, vt, vn });
      }

      if (corners.length >= 3) {
        faces.push(corners);
      }
    }
  }

  const vCount = positions.length / 3;
  if (vCount === 0 || faces.length === 0) {
    throw new Error(`OBJ file "${fileName}" contains no valid vertices or faces.`);
  }

  // Compute raw bounding box to center and normalize to unit max extent.
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < vCount; i++) {
    const x = positions[i * 3];
    const y = positions[i * 3 + 1];
    const z = positions[i * 3 + 2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }

  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const extent = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-6);
  const normScale = 1.0 / extent;

  const normPositions = new Float32Array(vCount * 3);
  for (let i = 0; i < vCount; i++) {
    normPositions[i * 3] = (positions[i * 3] - cx) * normScale;
    normPositions[i * 3 + 1] = (positions[i * 3 + 1] - cy) * normScale;
    normPositions[i * 3 + 2] = (positions[i * 3 + 2] - cz) * normScale;
  }

  const localMin: [number, number, number] = [
    (minX - cx) * normScale,
    (minY - cy) * normScale,
    (minZ - cz) * normScale,
  ];
  const localMax: [number, number, number] = [
    (maxX - cx) * normScale,
    (maxY - cy) * normScale,
    (maxZ - cz) * normScale,
  ];

  // Triangulate polygons (fan) and compute fallback flat/smooth normals if missing.
  let triCount = 0;
  for (let f = 0; f < faces.length; f++) {
    triCount += faces[f].length - 2;
  }

  const triangles = new Float32Array(triCount * 18);
  const uvs = texcoords.length > 0 ? new Float32Array(triCount * 6) : undefined;
  const smoothAccum = new Float32Array(vCount * 3);
  const hasAnyExplicitNormals = normals.length > 0;
  let allFacesHaveNormals = hasAnyExplicitNormals;

  if (hasAnyExplicitNormals) {
    for (let f = 0; f < faces.length; f++) {
      for (let c = 0; c < faces[f].length; c++) {
        if (faces[f][c].vn < 0) {
          allFacesHaveNormals = false;
          break;
        }
      }
      if (!allFacesHaveNormals) break;
    }
  }

  // First pass: accumulate area-weighted vertex normals if any normals are missing.
  if (!allFacesHaveNormals) {
    for (let f = 0; f < faces.length; f++) {
      const face = faces[f];
      const i0 = face[0].v;
      for (let k = 1; k + 1 < face.length; k++) {
        const i1 = face[k].v;
        const i2 = face[k + 1].v;

        const ax = normPositions[i0 * 3], ay = normPositions[i0 * 3 + 1], az = normPositions[i0 * 3 + 2];
        const bx = normPositions[i1 * 3], by = normPositions[i1 * 3 + 1], bz = normPositions[i1 * 3 + 2];
        const cxp = normPositions[i2 * 3], cyp = normPositions[i2 * 3 + 1], czp = normPositions[i2 * 3 + 2];

        const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        const e2x = cxp - ax, e2y = cyp - ay, e2z = czp - az;
        const fnx = e1y * e2z - e1z * e2y;
        const fny = e1z * e2x - e1x * e2z;
        const fnz = e1x * e2y - e1y * e2x;

        smoothAccum[i0 * 3] += fnx; smoothAccum[i0 * 3 + 1] += fny; smoothAccum[i0 * 3 + 2] += fnz;
        smoothAccum[i1 * 3] += fnx; smoothAccum[i1 * 3 + 1] += fny; smoothAccum[i1 * 3 + 2] += fnz;
        smoothAccum[i2 * 3] += fnx; smoothAccum[i2 * 3 + 1] += fny; smoothAccum[i2 * 3 + 2] += fnz;
      }
    }
  }

  let tIdx = 0;
  for (let f = 0; f < faces.length; f++) {
    const face = faces[f];
    const c0 = face[0];
    for (let k = 1; k + 1 < face.length; k++) {
      const c1 = face[k];
      const c2 = face[k + 1];

      const v0x = normPositions[c0.v * 3], v0y = normPositions[c0.v * 3 + 1], v0z = normPositions[c0.v * 3 + 2];
      const v1x = normPositions[c1.v * 3], v1y = normPositions[c1.v * 3 + 1], v1z = normPositions[c1.v * 3 + 2];
      const v2x = normPositions[c2.v * 3], v2y = normPositions[c2.v * 3 + 1], v2z = normPositions[c2.v * 3 + 2];

      const e1x = v1x - v0x, e1y = v1y - v0y, e1z = v1z - v0z;
      const e2x = v2x - v0x, e2y = v2y - v0y, e2z = v2z - v0z;
      const [fnx, fny, fnz] = normalize3(
        e1y * e2z - e1z * e2y,
        e1z * e2x - e1x * e2z,
        e1x * e2y - e1y * e2x,
      );

      const getCornerNormal = (c: FaceCorner): [number, number, number] => {
        if (c.vn >= 0) {
          return [normals[c.vn * 3], normals[c.vn * 3 + 1], normals[c.vn * 3 + 2]];
        }
        const sx = smoothAccum[c.v * 3];
        const sy = smoothAccum[c.v * 3 + 1];
        const sz = smoothAccum[c.v * 3 + 2];
        const [unx, uny, unz] = normalize3(sx, sy, sz);
        // Use flat normal if smooth normal diverges sharply (> ~55 deg), keeping cube edges crisp.
        const dot = unx * fnx + uny * fny + unz * fnz;
        if (dot < 0.55) {
          return [fnx, fny, fnz];
        }
        return [unx, uny, unz];
      };

      const [n0x, n0y, n0z] = getCornerNormal(c0);
      const [n1x, n1y, n1z] = getCornerNormal(c1);
      const [n2x, n2y, n2z] = getCornerNormal(c2);

      const base = tIdx * 18;
      triangles[base] = v0x; triangles[base + 1] = v0y; triangles[base + 2] = v0z;
      triangles[base + 3] = v1x; triangles[base + 4] = v1y; triangles[base + 5] = v1z;
      triangles[base + 6] = v2x; triangles[base + 7] = v2y; triangles[base + 8] = v2z;
      triangles[base + 9] = n0x; triangles[base + 10] = n0y; triangles[base + 11] = n0z;
      triangles[base + 12] = n1x; triangles[base + 13] = n1y; triangles[base + 14] = n1z;
      triangles[base + 15] = n2x; triangles[base + 16] = n2y; triangles[base + 17] = n2z;

      if (uvs) {
        const ub = tIdx * 6;
        uvs[ub + 0] = c0.vt >= 0 ? texcoords[c0.vt * 2] : 0;
        uvs[ub + 1] = c0.vt >= 0 ? texcoords[c0.vt * 2 + 1] : 0;
        uvs[ub + 2] = c1.vt >= 0 ? texcoords[c1.vt * 2] : 0;
        uvs[ub + 3] = c1.vt >= 0 ? texcoords[c1.vt * 2 + 1] : 0;
        uvs[ub + 4] = c2.vt >= 0 ? texcoords[c2.vt * 2] : 0;
        uvs[ub + 5] = c2.vt >= 0 ? texcoords[c2.vt * 2 + 1] : 0;
      }
      tIdx++;
    }
  }

  const cleanName = fileName.replace(/\.obj$/i, '') || 'Mesh';
  return {
    name: cleanName,
    triangles,
    uvs,
    triangleCount: triCount,
    vertexCount: vCount,
    localMin,
    localMax,
  };
}
