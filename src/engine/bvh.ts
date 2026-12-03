import { ParsedObjMesh } from './objParser';
import { SkinnedMeshSource } from './skinning';

/**
 * Compact 32-byte BVH node (Bikker layout):
 *   vec3f bmin + u32 leftOrFirst
 *   vec3f bmax + u32 triCount
 * If triCount > 0: leaf covering [leftOrFirst, leftOrFirst + triCount) in orderedTriangles.
 * If triCount == 0: internal node with left child = leftOrFirst, right child = leftOrFirst + 1.
 */
export interface MeshBvhData {
  /** Number of BVH nodes */
  nodeCount: number;
  /** Raw 8-word (32-byte) node array (local offsets starting at 0) */
  nodesBuffer: ArrayBuffer;
  /** Number of triangles */
  triCount: number;
  /** Reordered TriGpu buffer (24 floats = 96 bytes per triangle: v0, e1, e2, n0, n1, n2 + UV0/1/2 packed in .w slots) */
  trisFloat32: Float32Array;
  localMin: [number, number, number];
  localMax: [number, number, number];
  /** Optional skeletal skinning & real-time refit buffers */
  skinnedSource?: SkinnedMeshSource;
  reorderedTriVertIndices?: Uint32Array;
  deformedPositions?: Float32Array;
  deformedNormals?: Float32Array;
  poseJointMeshMatrices?: Float32Array;
}

const SAH_BINS = 8;

export function buildMeshBvh(
  parsed: ParsedObjMesh,
  skinnedSource?: SkinnedMeshSource,
): MeshBvhData {
  const N = parsed.triangleCount;
  const src = parsed.triangles;
  const uvs = parsed.uvs;

  const triIndices = new Uint32Array(N);
  const centroids = new Float32Array(N * 3);
  const triMin = new Float32Array(N * 3);
  const triMax = new Float32Array(N * 3);

  for (let i = 0; i < N; i++) {
    triIndices[i] = i;
    const b = i * 18;
    const x0 = src[b], y0 = src[b + 1], z0 = src[b + 2];
    const x1 = src[b + 3], y1 = src[b + 4], z1 = src[b + 5];
    const x2 = src[b + 6], y2 = src[b + 7], z2 = src[b + 8];

    triMin[i * 3] = Math.min(x0, x1, x2);
    triMin[i * 3 + 1] = Math.min(y0, y1, y2);
    triMin[i * 3 + 2] = Math.min(z0, z1, z2);

    triMax[i * 3] = Math.max(x0, x1, x2);
    triMax[i * 3 + 1] = Math.max(y0, y1, y2);
    triMax[i * 3 + 2] = Math.max(z0, z1, z2);

    centroids[i * 3] = (x0 + x1 + x2) / 3;
    centroids[i * 3 + 1] = (y0 + y1 + y2) / 3;
    centroids[i * 3 + 2] = (z0 + z1 + z2) / 3;
  }

  const maxNodes = Math.max(1, N * 2);
  const nodesBuf = new ArrayBuffer(maxNodes * 32);
  const fView = new Float32Array(nodesBuf);
  const uView = new Uint32Array(nodesBuf);

  let nodesUsed = 1; // Node 0 is root

  const updateBounds = (nodeIdx: number, first: number, count: number) => {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < count; i++) {
      const ti = triIndices[first + i] * 3;
      if (triMin[ti] < minX) minX = triMin[ti];
      if (triMin[ti + 1] < minY) minY = triMin[ti + 1];
      if (triMin[ti + 2] < minZ) minZ = triMin[ti + 2];
      if (triMax[ti] > maxX) maxX = triMax[ti];
      if (triMax[ti + 1] > maxY) maxY = triMax[ti + 1];
      if (triMax[ti + 2] > maxZ) maxZ = triMax[ti + 2];
    }
    const base = nodeIdx * 8;
    // Slight epsilon padding avoids degenerate zero-thickness AABBs on planar meshes.
    fView[base] = minX - 1e-5;
    fView[base + 1] = minY - 1e-5;
    fView[base + 2] = minZ - 1e-5;
    fView[base + 4] = maxX + 1e-5;
    fView[base + 5] = maxY + 1e-5;
    fView[base + 6] = maxZ + 1e-5;
  };

  const binCounts = new Int32Array(SAH_BINS);
  const binMinX = new Float32Array(SAH_BINS);
  const binMinY = new Float32Array(SAH_BINS);
  const binMinZ = new Float32Array(SAH_BINS);
  const binMaxX = new Float32Array(SAH_BINS);
  const binMaxY = new Float32Array(SAH_BINS);
  const binMaxZ = new Float32Array(SAH_BINS);

  const rightArea = new Float32Array(SAH_BINS - 1);
  const rightCount = new Int32Array(SAH_BINS - 1);

  const areaBox = (
    mnX: number, mnY: number, mnZ: number,
    mxX: number, mxY: number, mxZ: number,
  ): number => {
    const ex = Math.max(0, mxX - mnX);
    const ey = Math.max(0, mxY - mnY);
    const ez = Math.max(0, mxZ - mnZ);
    return 2 * (ex * ey + ey * ez + ez * ex);
  };

  const subdivide = (nodeIdx: number, first: number, count: number) => {
    updateBounds(nodeIdx, first, count);
    const nBase = nodeIdx * 8;

    if (count <= 2) {
      uView[nBase + 3] = first;
      uView[nBase + 7] = count;
      return;
    }

    // Compute centroid bounds for binned SAH.
    let cMinX = Infinity, cMinY = Infinity, cMinZ = Infinity;
    let cMaxX = -Infinity, cMaxY = -Infinity, cMaxZ = -Infinity;
    for (let i = 0; i < count; i++) {
      const ci = triIndices[first + i] * 3;
      const cx = centroids[ci], cy = centroids[ci + 1], cz = centroids[ci + 2];
      if (cx < cMinX) cMinX = cx;
      if (cy < cMinY) cMinY = cy;
      if (cz < cMinZ) cMinZ = cz;
      if (cx > cMaxX) cMaxX = cx;
      if (cy > cMaxY) cMaxY = cy;
      if (cz > cMaxZ) cMaxZ = cz;
    }

    const parentArea = areaBox(
      fView[nBase], fView[nBase + 1], fView[nBase + 2],
      fView[nBase + 4], fView[nBase + 5], fView[nBase + 6],
    );
    const parentCost = count * parentArea;

    let bestAxis = -1;
    let bestSplitPos = 0;
    let bestCost = Infinity;

    const cMin = [cMinX, cMinY, cMinZ];
    const cMax = [cMaxX, cMaxY, cMaxZ];

    for (let axis = 0; axis < 3; axis++) {
      const span = cMax[axis] - cMin[axis];
      if (span < 1e-6) continue;

      binCounts.fill(0);
      binMinX.fill(Infinity); binMinY.fill(Infinity); binMinZ.fill(Infinity);
      binMaxX.fill(-Infinity); binMaxY.fill(-Infinity); binMaxZ.fill(-Infinity);

      const scale = SAH_BINS / span;
      for (let i = 0; i < count; i++) {
        const ti = triIndices[first + i];
        const b = Math.min(
          SAH_BINS - 1,
          Math.max(0, Math.floor((centroids[ti * 3 + axis] - cMin[axis]) * scale)),
        );
        binCounts[b]++;
        const t3 = ti * 3;
        if (triMin[t3] < binMinX[b]) binMinX[b] = triMin[t3];
        if (triMin[t3 + 1] < binMinY[b]) binMinY[b] = triMin[t3 + 1];
        if (triMin[t3 + 2] < binMinZ[b]) binMinZ[b] = triMin[t3 + 2];
        if (triMax[t3] > binMaxX[b]) binMaxX[b] = triMax[t3];
        if (triMax[t3 + 1] > binMaxY[b]) binMaxY[b] = triMax[t3 + 1];
        if (triMax[t3 + 2] > binMaxZ[b]) binMaxZ[b] = triMax[t3 + 2];
      }

      // Sweep right-to-left
      let rMinX = Infinity, rMinY = Infinity, rMinZ = Infinity;
      let rMaxX = -Infinity, rMaxY = -Infinity, rMaxZ = -Infinity;
      let rSum = 0;
      for (let b = SAH_BINS - 1; b > 0; b--) {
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

      // Sweep left-to-right
      let lMinX = Infinity, lMinY = Infinity, lMinZ = Infinity;
      let lMaxX = -Infinity, lMaxY = -Infinity, lMaxZ = -Infinity;
      let lSum = 0;
      for (let b = 0; b < SAH_BINS - 1; b++) {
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
          bestSplitPos = cMin[axis] + ((b + 1) * span) / SAH_BINS;
        }
      }
    }

    if (bestAxis === -1 || (count <= 4 && bestCost >= parentCost)) {
      uView[nBase + 3] = first;
      uView[nBase + 7] = count;
      return;
    }

    // In-place partition
    let i = first;
    let j = first + count - 1;
    while (i <= j) {
      if (centroids[triIndices[i] * 3 + bestAxis] < bestSplitPos) {
        i++;
      } else {
        const tmp = triIndices[i];
        triIndices[i] = triIndices[j];
        triIndices[j] = tmp;
        j--;
      }
    }

    let leftCount = i - first;
    if (leftCount === 0 || leftCount === count) {
      // Fallback median split
      leftCount = count >> 1;
    }

    const leftChild = nodesUsed;
    const rightChild = nodesUsed + 1;
    nodesUsed += 2;

    uView[nBase + 3] = leftChild;
    uView[nBase + 7] = 0; // internal node

    subdivide(leftChild, first, leftCount);
    subdivide(rightChild, first + leftCount, count - leftCount);
  };

  subdivide(0, 0, N);

  // Pack reordered triangles for fast Möller-Trumbore intersection + UVs in .w slots.
  const trisFloat32 = new Float32Array(N * 24);
  const reorderedTriVertIndices =
    skinnedSource && parsed.triVertIndices ? new Uint32Array(N * 3) : undefined;

  for (let i = 0; i < N; i++) {
    const ti = triIndices[i];
    const sb = ti * 18;
    const db = i * 24;

    if (reorderedTriVertIndices && parsed.triVertIndices) {
      reorderedTriVertIndices[i * 3 + 0] = parsed.triVertIndices[ti * 3 + 0];
      reorderedTriVertIndices[i * 3 + 1] = parsed.triVertIndices[ti * 3 + 1];
      reorderedTriVertIndices[i * 3 + 2] = parsed.triVertIndices[ti * 3 + 2];
    }

    const v0x = src[sb], v0y = src[sb + 1], v0z = src[sb + 2];
    const v1x = src[sb + 3], v1y = src[sb + 4], v1z = src[sb + 5];
    const v2x = src[sb + 6], v2y = src[sb + 7], v2z = src[sb + 8];

    const u0 = uvs ? uvs[ti * 6 + 0] : 0;
    const v0t = uvs ? uvs[ti * 6 + 1] : 0;
    const u1 = uvs ? uvs[ti * 6 + 2] : 0;
    const v1t = uvs ? uvs[ti * 6 + 3] : 0;
    const u2 = uvs ? uvs[ti * 6 + 4] : 0;
    const v2t = uvs ? uvs[ti * 6 + 5] : 0;

    // v0 + uv0.x
    trisFloat32[db] = v0x;
    trisFloat32[db + 1] = v0y;
    trisFloat32[db + 2] = v0z;
    trisFloat32[db + 3] = u0;

    // e1 = v1 - v0 + uv0.y
    trisFloat32[db + 4] = v1x - v0x;
    trisFloat32[db + 5] = v1y - v0y;
    trisFloat32[db + 6] = v1z - v0z;
    trisFloat32[db + 7] = v0t;

    // e2 = v2 - v0 + uv1.x
    trisFloat32[db + 8] = v2x - v0x;
    trisFloat32[db + 9] = v2y - v0y;
    trisFloat32[db + 10] = v2z - v0z;
    trisFloat32[db + 11] = u1;

    // n0 + uv1.y
    trisFloat32[db + 12] = src[sb + 9];
    trisFloat32[db + 13] = src[sb + 10];
    trisFloat32[db + 14] = src[sb + 11];
    trisFloat32[db + 15] = v1t;

    // n1 + uv2.x
    trisFloat32[db + 16] = src[sb + 12];
    trisFloat32[db + 17] = src[sb + 13];
    trisFloat32[db + 18] = src[sb + 14];
    trisFloat32[db + 19] = u2;

    // n2 + uv2.y
    trisFloat32[db + 20] = src[sb + 15];
    trisFloat32[db + 21] = src[sb + 16];
    trisFloat32[db + 22] = src[sb + 17];
    trisFloat32[db + 23] = v2t;
  }

  return {
    nodeCount: nodesUsed,
    nodesBuffer: nodesBuf.slice(0, nodesUsed * 32),
    triCount: N,
    trisFloat32,
    localMin: [...parsed.localMin],
    localMax: [...parsed.localMax],
    skinnedSource,
    reorderedTriVertIndices,
    deformedPositions: skinnedSource ? new Float32Array(skinnedSource.vertexCount * 3) : undefined,
    deformedNormals: skinnedSource ? new Float32Array(skinnedSource.vertexCount * 3) : undefined,
  };
}

export function refitSkinnedMeshBvh(bvh: MeshBvhData, skinMatrices: Float32Array): void {
  const skin = bvh.skinnedSource;
  const triVerts = bvh.reorderedTriVertIndices;
  const defPos = bvh.deformedPositions;
  const defNorm = bvh.deformedNormals;
  if (!skin || !triVerts || !defPos || !defNorm) return;

  const vCount = skin.vertexCount;
  const srcPos = skin.positions;
  const srcNorm = skin.normals;
  const joints = skin.joints;
  const weights = skin.weights;
  const ns = skin.normScale;
  const ox = skin.normOffset[0];
  const oy = skin.normOffset[1];
  const oz = skin.normOffset[2];
  const jointLimit = Math.floor(skinMatrices.length / 16);

  // 1. Linear Blend Skinning per unique vertex
  for (let i = 0; i < vCount; i++) {
    const p3 = i * 3;
    const j4 = i * 4;
    const vx = srcPos[p3];
    const vy = srcPos[p3 + 1];
    const vz = srcPos[p3 + 2];
    const nx = srcNorm[p3];
    const ny = srcNorm[p3 + 1];
    const nz = srcNorm[p3 + 2];

    let sx = 0, sy = 0, sz = 0;
    let snx = 0, sny = 0, snz = 0;

    for (let k = 0; k < 4; k++) {
      const w = weights[j4 + k];
      if (w <= 1e-6) continue;
      const jIdx = joints[j4 + k];
      if (jIdx >= jointLimit) continue;
      const m = jIdx * 16;

      sx += w * (skinMatrices[m + 0] * vx + skinMatrices[m + 4] * vy + skinMatrices[m + 8] * vz + skinMatrices[m + 12]);
      sy += w * (skinMatrices[m + 1] * vx + skinMatrices[m + 5] * vy + skinMatrices[m + 9] * vz + skinMatrices[m + 13]);
      sz += w * (skinMatrices[m + 2] * vx + skinMatrices[m + 6] * vy + skinMatrices[m + 10] * vz + skinMatrices[m + 14]);

      snx += w * (skinMatrices[m + 0] * nx + skinMatrices[m + 4] * ny + skinMatrices[m + 8] * nz);
      sny += w * (skinMatrices[m + 1] * nx + skinMatrices[m + 5] * ny + skinMatrices[m + 9] * nz);
      snz += w * (skinMatrices[m + 2] * nx + skinMatrices[m + 6] * ny + skinMatrices[m + 10] * nz);
    }

    defPos[p3] = sx * ns + ox;
    defPos[p3 + 1] = sy * ns + oy;
    defPos[p3 + 2] = sz * ns + oz;

    const nLen = Math.hypot(snx, sny, snz);
    if (nLen > 1e-6) {
      defNorm[p3] = snx / nLen;
      defNorm[p3 + 1] = sny / nLen;
      defNorm[p3 + 2] = snz / nLen;
    } else {
      defNorm[p3] = 0;
      defNorm[p3 + 1] = 1;
      defNorm[p3 + 2] = 0;
    }
  }

  // 2. Update reordered TriGpu buffer (preserve .w UV slots)
  const tris = bvh.trisFloat32;
  const N = bvh.triCount;
  for (let i = 0; i < N; i++) {
    const i0 = triVerts[i * 3] * 3;
    const i1 = triVerts[i * 3 + 1] * 3;
    const i2 = triVerts[i * 3 + 2] * 3;
    const db = i * 24;

    const v0x = defPos[i0], v0y = defPos[i0 + 1], v0z = defPos[i0 + 2];
    const v1x = defPos[i1], v1y = defPos[i1 + 1], v1z = defPos[i1 + 2];
    const v2x = defPos[i2], v2y = defPos[i2 + 1], v2z = defPos[i2 + 2];

    tris[db] = v0x;
    tris[db + 1] = v0y;
    tris[db + 2] = v0z;

    tris[db + 4] = v1x - v0x;
    tris[db + 5] = v1y - v0y;
    tris[db + 6] = v1z - v0z;

    tris[db + 8] = v2x - v0x;
    tris[db + 9] = v2y - v0y;
    tris[db + 10] = v2z - v0z;

    tris[db + 12] = defNorm[i0];
    tris[db + 13] = defNorm[i0 + 1];
    tris[db + 14] = defNorm[i0 + 2];

    tris[db + 16] = defNorm[i1];
    tris[db + 17] = defNorm[i1 + 1];
    tris[db + 18] = defNorm[i1 + 2];

    tris[db + 20] = defNorm[i2];
    tris[db + 21] = defNorm[i2 + 1];
    tris[db + 22] = defNorm[i2 + 2];
  }

  // 3. Bottom-up O(nodes) in-place BVH refit
  const fNodes = new Float32Array(bvh.nodesBuffer);
  const uNodes = new Uint32Array(bvh.nodesBuffer);

  for (let n = bvh.nodeCount - 1; n >= 0; n--) {
    const nb = n * 8;
    const triCount = uNodes[nb + 7];
    const leftOrFirst = uNodes[nb + 3];

    if (triCount > 0) {
      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      for (let k = 0; k < triCount; k++) {
        const tb = (leftOrFirst + k) * 24;
        const v0x = tris[tb], v0y = tris[tb + 1], v0z = tris[tb + 2];
        const v1x = v0x + tris[tb + 4], v1y = v0y + tris[tb + 5], v1z = v0z + tris[tb + 6];
        const v2x = v0x + tris[tb + 8], v2y = v0y + tris[tb + 9], v2z = v0z + tris[tb + 10];

        minX = Math.min(minX, v0x, v1x, v2x);
        minY = Math.min(minY, v0y, v1y, v2y);
        minZ = Math.min(minZ, v0z, v1z, v2z);
        maxX = Math.max(maxX, v0x, v1x, v2x);
        maxY = Math.max(maxY, v0y, v1y, v2y);
        maxZ = Math.max(maxZ, v0z, v1z, v2z);
      }
      fNodes[nb + 0] = minX - 1e-4;
      fNodes[nb + 1] = minY - 1e-4;
      fNodes[nb + 2] = minZ - 1e-4;
      fNodes[nb + 4] = maxX + 1e-4;
      fNodes[nb + 5] = maxY + 1e-4;
      fNodes[nb + 6] = maxZ + 1e-4;
    } else {
      const lb = leftOrFirst * 8;
      const rb = (leftOrFirst + 1) * 8;
      fNodes[nb + 0] = Math.min(fNodes[lb + 0], fNodes[rb + 0]);
      fNodes[nb + 1] = Math.min(fNodes[lb + 1], fNodes[rb + 1]);
      fNodes[nb + 2] = Math.min(fNodes[lb + 2], fNodes[rb + 2]);
      fNodes[nb + 4] = Math.max(fNodes[lb + 4], fNodes[rb + 4]);
      fNodes[nb + 5] = Math.max(fNodes[lb + 5], fNodes[rb + 5]);
      fNodes[nb + 6] = Math.max(fNodes[lb + 6], fNodes[rb + 6]);
    }
  }

  bvh.localMin[0] = fNodes[0];
  bvh.localMin[1] = fNodes[1];
  bvh.localMin[2] = fNodes[2];
  bvh.localMax[0] = fNodes[4];
  bvh.localMax[1] = fNodes[5];
  bvh.localMax[2] = fNodes[6];
}
