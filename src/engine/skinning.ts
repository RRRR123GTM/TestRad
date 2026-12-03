export interface SkinNodeTransform {
  name: string;
  parent: number; // -1 if root
  translation: [number, number, number];
  rotation: [number, number, number, number]; // xyzw quaternion
  scale: [number, number, number];
  fixedMatrix?: Float32Array; // If node used raw 4x4 matrix instead of TRS
}

export interface SkinSampler {
  inputTimes: Float32Array;
  outputValues: Float32Array;
  interpolation: 'LINEAR' | 'STEP' | 'CUBICSPLINE';
  numComponents: number; // 3 for vec3, 4 for quat
}

export interface SkinChannel {
  targetNode: number;
  path: 'translation' | 'rotation' | 'scale';
  samplerIndex: number;
}

export interface SkinAnimationClip {
  name: string;
  duration: number;
  samplers: SkinSampler[];
  channels: SkinChannel[];
}

export interface BoneCapsule {
  jointIndex: number;
  /** Capsule endpoints in joint bone-local space (raw mesh units before normScale/normOffset) */
  localA: [number, number, number];
  localB: [number, number, number];
  /** Capsule radius in joint bone-local space */
  radius: number;
}

export interface SkinnedMeshSource {
  vertexCount: number;
  /** Bind-pose vertex positions in raw mesh space */
  positions: Float32Array;
  /** Bind-pose vertex normals in raw mesh space */
  normals: Float32Array;
  /** 4 joint indices per vertex */
  joints: Uint16Array;
  /** 4 normalized joint weights per vertex */
  weights: Float32Array;
  /** Uniform normalization scale applied after skinning to fit unit local extent */
  normScale: number;
  /** Normalization translation applied after scaling */
  normOffset: [number, number, number];
  /** Node hierarchy */
  nodes: SkinNodeTransform[];
  /** Node indices corresponding to joints[0..J-1] */
  jointNodeIndices: number[];
  /** Index of the node owning the skinned mesh (or -1) */
  meshNodeIndex: number;
  /** Inverse bind matrices (jointCount * 16 column-major floats) */
  inverseBindMatrices: Float32Array;
  /** Keyframed animation clips */
  animations: SkinAnimationClip[];
  /** Automatically extracted per-bone capsules for soft analytical shadows */
  capsules?: BoneCapsule[];
}

export function mat4Identity(out: Float32Array, offset = 0): void {
  out[offset + 0] = 1; out[offset + 1] = 0; out[offset + 2] = 0; out[offset + 3] = 0;
  out[offset + 4] = 0; out[offset + 5] = 1; out[offset + 6] = 0; out[offset + 7] = 0;
  out[offset + 8] = 0; out[offset + 9] = 0; out[offset + 10] = 1; out[offset + 11] = 0;
  out[offset + 12] = 0; out[offset + 13] = 0; out[offset + 14] = 0; out[offset + 15] = 1;
}

export function mat4Multiply(
  out: Float32Array, outOff: number,
  a: Float32Array, aOff: number,
  b: Float32Array, bOff: number,
): void {
  const a00 = a[aOff + 0], a01 = a[aOff + 1], a02 = a[aOff + 2], a03 = a[aOff + 3];
  const a10 = a[aOff + 4], a11 = a[aOff + 5], a12 = a[aOff + 6], a13 = a[aOff + 7];
  const a20 = a[aOff + 8], a21 = a[aOff + 9], a22 = a[aOff + 10], a23 = a[aOff + 11];
  const a30 = a[aOff + 12], a31 = a[aOff + 13], a32 = a[aOff + 14], a33 = a[aOff + 15];

  for (let col = 0; col < 4; col++) {
    const bo = bOff + col * 4;
    const b0 = b[bo], b1 = b[bo + 1], b2 = b[bo + 2], b3 = b[bo + 3];
    const oo = outOff + col * 4;
    out[oo + 0] = a00 * b0 + a10 * b1 + a20 * b2 + a30 * b3;
    out[oo + 1] = a01 * b0 + a11 * b1 + a21 * b2 + a31 * b3;
    out[oo + 2] = a02 * b0 + a12 * b1 + a22 * b2 + a32 * b3;
    out[oo + 3] = a03 * b0 + a13 * b1 + a23 * b2 + a33 * b3;
  }
}

export function mat4FromTRS(
  out: Float32Array,
  offset: number,
  t: [number, number, number],
  q: [number, number, number, number],
  s: [number, number, number],
): void {
  const x = q[0], y = q[1], z = q[2], w = q[3];
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2;
  const yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;

  const sx = s[0], sy = s[1], sz = s[2];

  out[offset + 0] = (1 - (yy + zz)) * sx;
  out[offset + 1] = (xy + wz) * sx;
  out[offset + 2] = (xz - wy) * sx;
  out[offset + 3] = 0;

  out[offset + 4] = (xy - wz) * sy;
  out[offset + 5] = (1 - (xx + zz)) * sy;
  out[offset + 6] = (yz + wx) * sy;
  out[offset + 7] = 0;

  out[offset + 8] = (xz + wy) * sz;
  out[offset + 9] = (yz - wx) * sz;
  out[offset + 10] = (1 - (xx + yy)) * sz;
  out[offset + 11] = 0;

  out[offset + 12] = t[0];
  out[offset + 13] = t[1];
  out[offset + 14] = t[2];
  out[offset + 15] = 1;
}

export function mat4Invert(out: Float32Array, outOff: number, m: Float32Array, mOff: number): boolean {
  const m00 = m[mOff + 0], m01 = m[mOff + 1], m02 = m[mOff + 2], m03 = m[mOff + 3];
  const m10 = m[mOff + 4], m11 = m[mOff + 5], m12 = m[mOff + 6], m13 = m[mOff + 7];
  const m20 = m[mOff + 8], m21 = m[mOff + 9], m22 = m[mOff + 10], m23 = m[mOff + 11];
  const m30 = m[mOff + 12], m31 = m[mOff + 13], m32 = m[mOff + 14], m33 = m[mOff + 15];

  const b00 = m00 * m11 - m01 * m10;
  const b01 = m00 * m12 - m02 * m10;
  const b02 = m00 * m13 - m03 * m10;
  const b03 = m01 * m12 - m02 * m11;
  const b04 = m01 * m13 - m03 * m11;
  const b05 = m02 * m13 - m03 * m12;
  const b06 = m20 * m31 - m21 * m30;
  const b07 = m20 * m32 - m22 * m30;
  const b08 = m20 * m33 - m23 * m30;
  const b09 = m21 * m32 - m22 * m31;
  const b10 = m21 * m33 - m23 * m31;
  const b11 = m22 * m33 - m23 * m32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-10) {
    mat4Identity(out, outOff);
    return false;
  }
  det = 1.0 / det;

  out[outOff + 0] = (m11 * b11 - m12 * b10 + m13 * b09) * det;
  out[outOff + 1] = (m02 * b10 - m01 * b11 - m03 * b09) * det;
  out[outOff + 2] = (m31 * b05 - m32 * b04 + m33 * b03) * det;
  out[outOff + 3] = (m22 * b04 - m21 * b05 - m23 * b03) * det;
  out[outOff + 4] = (m12 * b08 - m10 * b11 - m13 * b07) * det;
  out[outOff + 5] = (m00 * b11 - m02 * b08 + m03 * b07) * det;
  out[outOff + 6] = (m32 * b02 - m30 * b05 - m33 * b01) * det;
  out[outOff + 7] = (m20 * b05 - m22 * b02 + m23 * b01) * det;
  out[outOff + 8] = (m10 * b10 - m11 * b08 + m13 * b06) * det;
  out[outOff + 9] = (m01 * b08 - m00 * b10 - m03 * b06) * det;
  out[outOff + 10] = (m30 * b04 - m31 * b02 + m33 * b00) * det;
  out[outOff + 11] = (m21 * b02 - m20 * b04 - m23 * b00) * det;
  out[outOff + 12] = (m11 * b07 - m10 * b09 - m12 * b06) * det;
  out[outOff + 13] = (m00 * b09 - m01 * b07 + m02 * b06) * det;
  out[outOff + 14] = (m31 * b01 - m30 * b03 - m32 * b00) * det;
  out[outOff + 15] = (m20 * b03 - m21 * b01 + m22 * b00) * det;
  return true;
}

function quatSlerp(
  ax: number, ay: number, az: number, aw: number,
  bx: number, by: number, bz: number, bw: number,
  t: number,
): [number, number, number, number] {
  let dot = ax * bx + ay * by + az * bz + aw * bw;
  if (dot < 0) {
    dot = -dot;
    bx = -bx; by = -by; bz = -bz; bw = -bw;
  }
  let s0: number;
  let s1: number;
  if (1.0 - dot > 1e-5) {
    const omega = Math.acos(Math.min(1, dot));
    const sinO = Math.sin(omega);
    s0 = Math.sin((1 - t) * omega) / sinO;
    s1 = Math.sin(t * omega) / sinO;
  } else {
    s0 = 1 - t;
    s1 = t;
  }
  const rx = s0 * ax + s1 * bx;
  const ry = s0 * ay + s1 * by;
  const rz = s0 * az + s1 * bz;
  const rw = s0 * aw + s1 * bw;
  const len = Math.hypot(rx, ry, rz, rw) || 1;
  return [rx / len, ry / len, rz / len, rw / len];
}

function sampleSampler(sampler: SkinSampler, time: number, out: number[]): void {
  const times = sampler.inputTimes;
  const vals = sampler.outputValues;
  const n = times.length;
  const nc = sampler.numComponents;

  if (n === 0) return;

  const stride = sampler.interpolation === 'CUBICSPLINE' ? nc * 3 : nc;
  const valueOffset = sampler.interpolation === 'CUBICSPLINE' ? nc : 0;

  if (n === 1 || time <= times[0]) {
    for (let k = 0; k < nc; k++) out[k] = vals[valueOffset + k];
    return;
  }
  if (time >= times[n - 1]) {
    const base = (n - 1) * stride + valueOffset;
    for (let k = 0; k < nc; k++) out[k] = vals[base + k];
    return;
  }

  // Binary search keyframe interval
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (times[mid] <= time) lo = mid;
    else hi = mid;
  }

  const t0 = times[lo];
  const t1 = times[hi];
  const dt = t1 - t0;
  const u = dt > 1e-7 ? (time - t0) / dt : 0;

  if (sampler.interpolation === 'STEP') {
    const base = lo * stride + valueOffset;
    for (let k = 0; k < nc; k++) out[k] = vals[base + k];
    return;
  }

  if (sampler.interpolation === 'CUBICSPLINE') {
    const u2 = u * u;
    const u3 = u2 * u;
    const h00 = 2 * u3 - 3 * u2 + 1;
    const h10 = u3 - 2 * u2 + u;
    const h01 = -2 * u3 + 3 * u2;
    const h11 = u3 - u2;
    const b0 = lo * stride;
    const b1 = hi * stride;
    for (let k = 0; k < nc; k++) {
      const pk = vals[b0 + nc + k];
      const bk = vals[b0 + nc * 2 + k] * dt;
      const pk1 = vals[b1 + nc + k];
      const ak1 = vals[b1 + k] * dt;
      out[k] = h00 * pk + h10 * bk + h01 * pk1 + h11 * ak1;
    }
    if (nc === 4) {
      const len = Math.hypot(out[0], out[1], out[2], out[3]) || 1;
      out[0] /= len; out[1] /= len; out[2] /= len; out[3] /= len;
    }
    return;
  }

  const b0 = lo * nc;
  const b1 = hi * nc;
  if (nc === 4) {
    const q = quatSlerp(
      vals[b0], vals[b0 + 1], vals[b0 + 2], vals[b0 + 3],
      vals[b1], vals[b1 + 1], vals[b1 + 2], vals[b1 + 3],
      u,
    );
    out[0] = q[0]; out[1] = q[1]; out[2] = q[2]; out[3] = q[3];
  } else {
    for (let k = 0; k < nc; k++) {
      out[k] = vals[b0 + k] + (vals[b1 + k] - vals[b0 + k]) * u;
    }
  }
}

export interface EvaluatedSkinPose {
  skinMatrices: Float32Array;
  jointMeshMatrices: Float32Array;
}

export function evaluateSkinPose(
  skin: SkinnedMeshSource,
  clipIndex: number,
  localTime: number,
): EvaluatedSkinPose {
  const nodeCount = skin.nodes.length;
  const jointCount = skin.jointNodeIndices.length;

  const localT: [number, number, number][] = skin.nodes.map((n) => [...n.translation]);
  const localR: [number, number, number, number][] = skin.nodes.map((n) => [...n.rotation]);
  const localS: [number, number, number][] = skin.nodes.map((n) => [...n.scale]);
  const animatedNode = new Uint8Array(nodeCount);

  const clip = skin.animations[clipIndex] ?? skin.animations[0];
  if (clip && clip.duration > 0) {
    const t = ((localTime % clip.duration) + clip.duration) % clip.duration;
    const tmp = [0, 0, 0, 1];
    for (let c = 0; c < clip.channels.length; c++) {
      const ch = clip.channels[c];
      const sampler = clip.samplers[ch.samplerIndex];
      if (!sampler || ch.targetNode < 0 || ch.targetNode >= nodeCount) continue;
      sampleSampler(sampler, t, tmp);
      animatedNode[ch.targetNode] = 1;
      if (ch.path === 'translation') {
        localT[ch.targetNode] = [tmp[0], tmp[1], tmp[2]];
      } else if (ch.path === 'rotation') {
        localR[ch.targetNode] = [tmp[0], tmp[1], tmp[2], tmp[3]];
      } else if (ch.path === 'scale') {
        localS[ch.targetNode] = [tmp[0], tmp[1], tmp[2]];
      }
    }
  }

  const localMats = new Float32Array(nodeCount * 16);
  const globalMats = new Float32Array(nodeCount * 16);
  const computed = new Uint8Array(nodeCount);

  for (let i = 0; i < nodeCount; i++) {
    const node = skin.nodes[i];
    if (node.fixedMatrix && !animatedNode[i]) {
      localMats.set(node.fixedMatrix, i * 16);
    } else {
      mat4FromTRS(localMats, i * 16, localT[i], localR[i], localS[i]);
    }
  }

  const ensureGlobal = (idx: number) => {
    if (computed[idx]) return;
    computed[idx] = 1;
    const p = skin.nodes[idx].parent;
    if (p >= 0 && p < nodeCount) {
      ensureGlobal(p);
      mat4Multiply(globalMats, idx * 16, globalMats, p * 16, localMats, idx * 16);
    } else {
      globalMats.set(localMats.subarray(idx * 16, idx * 16 + 16), idx * 16);
    }
  };

  for (let i = 0; i < nodeCount; i++) {
    ensureGlobal(i);
  }

  const invMeshWorld = new Float32Array(16);
  if (skin.meshNodeIndex >= 0 && skin.meshNodeIndex < nodeCount) {
    mat4Invert(invMeshWorld, 0, globalMats, skin.meshNodeIndex * 16);
  } else {
    mat4Identity(invMeshWorld, 0);
  }

  const skinMatrices = new Float32Array(Math.max(1, jointCount) * 16);
  const jointMeshMatrices = new Float32Array(Math.max(1, jointCount) * 16);
  for (let j = 0; j < jointCount; j++) {
    const jNode = skin.jointNodeIndices[j];
    const jOff = j * 16;
    if (jNode >= 0 && jNode < nodeCount) {
      mat4Multiply(jointMeshMatrices, jOff, invMeshWorld, 0, globalMats, jNode * 16);
      mat4Multiply(skinMatrices, jOff, jointMeshMatrices, jOff, skin.inverseBindMatrices, jOff);
    } else {
      mat4Identity(jointMeshMatrices, jOff);
      mat4Identity(skinMatrices, jOff);
    }
  }

  return { skinMatrices, jointMeshMatrices };
}

export function evaluateSkinMatrices(
  skin: SkinnedMeshSource,
  clipIndex: number,
  localTime: number,
): Float32Array {
  return evaluateSkinPose(skin, clipIndex, localTime).skinMatrices;
}

function sortedPercentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.max(0, Math.min(sorted.length - 1, p * (sorted.length - 1)));
  const lo = Math.floor(idx);
  const hi = Math.min(sorted.length - 1, lo + 1);
  const frac = idx - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

function dominantAxis3x3(
  cxx: number, cxy: number, cxz: number,
  cyy: number, cyz: number, czz: number,
): [number, number, number] {
  // Pick initial guess along largest diagonal variance
  let vx = 1, vy = 0, vz = 0;
  if (cyy >= cxx && cyy >= czz) {
    vx = 0; vy = 1; vz = 0;
  } else if (czz >= cxx && czz >= cyy) {
    vx = 0; vy = 0; vz = 1;
  }
  for (let iter = 0; iter < 14; iter++) {
    const nx = cxx * vx + cxy * vy + cxz * vz;
    const ny = cxy * vx + cyy * vy + cyz * vz;
    const nz = cxz * vx + cyz * vy + czz * vz;
    const len = Math.hypot(nx, ny, nz);
    if (len < 1e-12) break;
    vx = nx / len;
    vy = ny / len;
    vz = nz / len;
  }
  const norm = Math.hypot(vx, vy, vz);
  return norm > 1e-8 ? [vx / norm, vy / norm, vz / norm] : [0, 1, 0];
}

/**
 * Automatically extracts skeletal bone capsules in joint-local space from bind geometry
 * and inverse bind matrices. Works without any hardcoded bone naming conventions.
 */
export function extractBoneCapsules(
  skin: SkinnedMeshSource,
  maxCapsulesPerRig = 48,
): BoneCapsule[] {
  const jointCount = skin.jointNodeIndices.length;
  const vCount = skin.vertexCount;
  if (jointCount === 0 || vCount === 0) return [];

  const nodeToJoint = new Map<number, number>();
  for (let j = 0; j < jointCount; j++) {
    nodeToJoint.set(skin.jointNodeIndices[j], j);
  }

  const childJoints: number[][] = Array.from({ length: jointCount }, () => []);
  const nodeCount = skin.nodes.length;
  for (let j = 0; j < jointCount; j++) {
    let p = skin.jointNodeIndices[j] >= 0 && skin.jointNodeIndices[j] < nodeCount
      ? skin.nodes[skin.jointNodeIndices[j]].parent
      : -1;
    while (p >= 0 && p < nodeCount) {
      const pj = nodeToJoint.get(p);
      if (pj !== undefined) {
        childJoints[pj].push(j);
        break;
      }
      p = skin.nodes[p].parent;
    }
  }

  const invIbm = new Float32Array(jointCount * 16);
  for (let j = 0; j < jointCount; j++) {
    mat4Invert(invIbm, j * 16, skin.inverseBindMatrices, j * 16);
  }

  const vertBuckets: Array<Array<{ vi: number; w: number }>> = Array.from({ length: jointCount }, () => []);
  const fallbackBuckets: Array<Array<{ vi: number; w: number }>> = Array.from({ length: jointCount }, () => []);
  for (let i = 0; i < vCount; i++) {
    const j4 = i * 4;
    for (let k = 0; k < 4; k++) {
      const w = skin.weights[j4 + k];
      if (w < 0.08) continue;
      const jIdx = skin.joints[j4 + k];
      if (jIdx >= jointCount) continue;
      fallbackBuckets[jIdx].push({ vi: i, w });
      if (w >= 0.25) vertBuckets[jIdx].push({ vi: i, w });
    }
  }

  const extracted: Array<{ cap: BoneCapsule; volume: number }> = [];
  const ibm = skin.inverseBindMatrices;

  for (let j = 0; j < jointCount; j++) {
    const bucket = vertBuckets[j].length >= 4 ? vertBuckets[j] : fallbackBuckets[j];
    if (bucket.length < 3) continue;

    const m = j * 16;
    const m0 = ibm[m + 0], m1 = ibm[m + 1], m2 = ibm[m + 2];
    const m4 = ibm[m + 4], m5 = ibm[m + 5], m6 = ibm[m + 6];
    const m8 = ibm[m + 8], m9 = ibm[m + 9], m10 = ibm[m + 10];
    const m12 = ibm[m + 12], m13 = ibm[m + 13], m14 = ibm[m + 14];

    const pts: Array<{ x: number; y: number; z: number; w: number }> = new Array(bucket.length);
    let wSum = 0;
    let mx = 0, my = 0, mz = 0;

    for (let k = 0; k < bucket.length; k++) {
      const { vi, w } = bucket[k];
      const vx = skin.positions[vi * 3 + 0];
      const vy = skin.positions[vi * 3 + 1];
      const vz = skin.positions[vi * 3 + 2];
      const lx = m0 * vx + m4 * vy + m8 * vz + m12;
      const ly = m1 * vx + m5 * vy + m9 * vz + m13;
      const lz = m2 * vx + m6 * vy + m10 * vz + m14;
      pts[k] = { x: lx, y: ly, z: lz, w };
      wSum += w;
      mx += lx * w;
      my += ly * w;
      mz += lz * w;
    }
    if (wSum <= 1e-6) continue;
    mx /= wSum;
    my /= wSum;
    mz /= wSum;

    // Inspect child joint pivots in Joint j's local space
    const nonTrivialChildren: Array<{ x: number; y: number; z: number; dist: number }> = [];
    for (const c of childJoints[j]) {
      const cm = c * 16;
      const cxMesh = invIbm[cm + 12];
      const cyMesh = invIbm[cm + 13];
      const czMesh = invIbm[cm + 14];
      const cx = m0 * cxMesh + m4 * cyMesh + m8 * czMesh + m12;
      const cy = m1 * cxMesh + m5 * cyMesh + m9 * czMesh + m13;
      const cz = m2 * cxMesh + m6 * cyMesh + m10 * czMesh + m14;
      const dist = Math.hypot(cx, cy, cz);
      if (dist > 1e-4) {
        nonTrivialChildren.push({ x: cx, y: cy, z: cz, dist });
      }
    }

    let ox = mx, oy = my, oz = mz;
    let dx = 0, dy = 1, dz = 0;
    let useBoneSpan = false;
    let boneLen = 0;

    if (nonTrivialChildren.length === 1) {
      const ch = nonTrivialChildren[0];
      ox = 0; oy = 0; oz = 0;
      dx = ch.x / ch.dist;
      dy = ch.y / ch.dist;
      dz = ch.z / ch.dist;
      boneLen = ch.dist;
      useBoneSpan = true;
    } else {
      let cxx = 0, cxy = 0, cxz = 0, cyy = 0, cyz = 0, czz = 0;
      for (let k = 0; k < pts.length; k++) {
        const p = pts[k];
        const px = p.x - mx, py = p.y - my, pz = p.z - mz;
        cxx += p.w * px * px;
        cxy += p.w * px * py;
        cxz += p.w * px * pz;
        cyy += p.w * py * py;
        cyz += p.w * py * pz;
        czz += p.w * pz * pz;
      }
      [dx, dy, dz] = dominantAxis3x3(cxx, cxy, cxz, cyy, cyz, czz);
    }

    const projList: number[] = [];
    const perpList: number[] = [];
    for (let k = 0; k < pts.length; k++) {
      const rx = pts[k].x - ox;
      const ry = pts[k].y - oy;
      const rz = pts[k].z - oz;
      const s = rx * dx + ry * dy + rz * dz;
      if (useBoneSpan && (s < -0.3 * boneLen || s > 1.3 * boneLen)) {
        continue;
      }
      const px = rx - dx * s;
      const py = ry - dy * s;
      const pz = rz - dz * s;
      projList.push(s);
      perpList.push(Math.hypot(px, py, pz));
    }

    if (projList.length < 3) {
      projList.length = 0;
      perpList.length = 0;
      for (let k = 0; k < pts.length; k++) {
        const rx = pts[k].x - ox;
        const ry = pts[k].y - oy;
        const rz = pts[k].z - oz;
        const s = rx * dx + ry * dy + rz * dz;
        const px = rx - dx * s;
        const py = ry - dy * s;
        const pz = rz - dz * s;
        projList.push(s);
        perpList.push(Math.hypot(px, py, pz));
      }
    }

    projList.sort((a, b) => a - b);
    perpList.sort((a, b) => a - b);

    const tMin = sortedPercentile(projList, 0.04);
    const tMax = sortedPercentile(projList, 0.96);
    const rawRadius = sortedPercentile(perpList, 0.72) * 0.94;
    const radius = Math.max(1e-4, rawRadius);
    const segLen = Math.max(0, tMax - tMin);
    const inset = segLen > 1e-5 ? Math.min(0.42 * radius, 0.34 * segLen) : 0;
    let aT = tMin + inset;
    let bT = tMax - inset;
    if (bT < aT) {
      const mid = (tMin + tMax) * 0.5;
      aT = mid;
      bT = mid;
    }

    const cap: BoneCapsule = {
      jointIndex: j,
      localA: [ox + dx * aT, oy + dy * aT, oz + dz * aT],
      localB: [ox + dx * bT, oy + dy * bT, oz + dz * bT],
      radius,
    };
    const coreLen = Math.max(0, bT - aT);
    const volume = radius * radius * (coreLen + (4.0 / 3.0) * radius);
    extracted.push({ cap, volume });
  }

  extracted.sort((a, b) => b.volume - a.volume);
  const count = Math.min(maxCapsulesPerRig, extracted.length);
  const result: BoneCapsule[] = new Array(count);
  for (let i = 0; i < count; i++) result[i] = extracted[i].cap;
  return result;
}

export interface WorldCapsule {
  a: [number, number, number];
  b: [number, number, number];
  radius: number;
}

export function transformBoneCapsulesToWorld(
  skin: SkinnedMeshSource,
  jointMeshMatrices: Float32Array | undefined,
  meshPos: [number, number, number],
  meshScale: number,
  meshRotY: number,
  outCapsules: WorldCapsule[],
  maxOut: number,
): number {
  const srcCaps = skin.capsules;
  if (!srcCaps || srcCaps.length === 0) return 0;

  const s = Math.max(meshScale, 1e-4);
  const cosR = Math.cos(meshRotY);
  const sinR = Math.sin(meshRotY);
  const ns = skin.normScale;
  const ox = skin.normOffset[0];
  const oy = skin.normOffset[1];
  const oz = skin.normOffset[2];
  const jointLimit = jointMeshMatrices ? Math.floor(jointMeshMatrices.length / 16) : 0;

  let invBindMat: Float32Array | null = null;
  let written = 0;

  for (let i = 0; i < srcCaps.length && written < maxOut; i++) {
    const cap = srcCaps[i];
    let mats: Float32Array;
    let mOff: number;

    if (jointMeshMatrices && cap.jointIndex < jointLimit) {
      mats = jointMeshMatrices;
      mOff = cap.jointIndex * 16;
    } else {
      if (!invBindMat) invBindMat = new Float32Array(16);
      if (cap.jointIndex * 16 + 16 <= skin.inverseBindMatrices.length) {
        mat4Invert(invBindMat, 0, skin.inverseBindMatrices, cap.jointIndex * 16);
      } else {
        mat4Identity(invBindMat, 0);
      }
      mats = invBindMat;
      mOff = 0;
    }

    const m0 = mats[mOff + 0], m1 = mats[mOff + 1], m2 = mats[mOff + 2];
    const m4 = mats[mOff + 4], m5 = mats[mOff + 5], m6 = mats[mOff + 6];
    const m8 = mats[mOff + 8], m9 = mats[mOff + 9], m10 = mats[mOff + 10];
    const m12 = mats[mOff + 12], m13 = mats[mOff + 13], m14 = mats[mOff + 14];

    const c0 = Math.hypot(m0, m1, m2);
    const c1 = Math.hypot(m4, m5, m6);
    const c2 = Math.hypot(m8, m9, m10);
    const jScale = (c0 + c1 + c2) / 3.0;

    const toWorld = (p: [number, number, number]): [number, number, number] => {
      const rx = m0 * p[0] + m4 * p[1] + m8 * p[2] + m12;
      const ry = m1 * p[0] + m5 * p[1] + m9 * p[2] + m13;
      const rz = m2 * p[0] + m6 * p[1] + m10 * p[2] + m14;

      const lx = (rx * ns + ox) * s;
      const ly = (ry * ns + oy) * s;
      const lz = (rz * ns + oz) * s;

      return [
        meshPos[0] + lx * cosR + lz * sinR,
        meshPos[1] + ly,
        meshPos[2] - lx * sinR + lz * cosR,
      ];
    };

    const worldRadius = Math.max(1e-4, cap.radius * jScale * ns * s);
    outCapsules.push({
      a: toWorld(cap.localA),
      b: toWorld(cap.localB),
      radius: worldRadius,
    });
    written++;
  }

  return written;
}

