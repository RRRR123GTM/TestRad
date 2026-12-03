import { ParsedObjMesh } from './objParser';
import {
  extractBoneCapsules,
  mat4FromTRS,
  mat4Identity,
  mat4Invert,
  mat4Multiply,
  SkinAnimationClip,
  SkinnedMeshSource,
  SkinNodeTransform,
} from './skinning';

export interface ProceduralSkinnedRig {
  name: string;
  mesh: ParsedObjMesh;
  skinData: SkinnedMeshSource;
  baseColorHex: string;
  metallic: number;
  roughness: number;
  clearcoat: number;
}

const JOINT_DEFS: {
  name: string;
  parent: number;
  t: [number, number, number];
}[] = [
  { name: 'Pelvis', parent: -1, t: [0, 0.92, 0] },       // 0
  { name: 'Spine', parent: 0, t: [0, 0.18, 0] },         // 1
  { name: 'Chest', parent: 1, t: [0, 0.24, 0] },         // 2
  { name: 'Head', parent: 2, t: [0, 0.28, 0] },          // 3
  { name: 'L_UpperArm', parent: 2, t: [-0.24, 0.18, 0] },// 4
  { name: 'L_Forearm', parent: 4, t: [0, -0.27, 0] },    // 5
  { name: 'R_UpperArm', parent: 2, t: [0.24, 0.18, 0] }, // 6
  { name: 'R_Forearm', parent: 6, t: [0, -0.27, 0] },    // 7
  { name: 'L_Thigh', parent: 0, t: [-0.11, -0.04, 0] },  // 8
  { name: 'L_Shin', parent: 8, t: [0, -0.44, 0] },       // 9
  { name: 'R_Thigh', parent: 0, t: [0.11, -0.04, 0] },   // 10
  { name: 'R_Shin', parent: 10, t: [0, -0.44, 0] },      // 11
];

function quatFromEulerXYZ(rx: number, ry: number, rz: number): [number, number, number, number] {
  const cx = Math.cos(rx * 0.5), sx = Math.sin(rx * 0.5);
  const cy = Math.cos(ry * 0.5), sy = Math.sin(ry * 0.5);
  const cz = Math.cos(rz * 0.5), sz = Math.sin(rz * 0.5);
  return [
    sx * cy * cz + cx * sy * sz,
    cx * sy * cz - sx * cy * sz,
    cx * cy * sz + sx * sy * cz,
    cx * cy * cz - sx * sy * sz,
  ];
}

function normalize3(x: number, y: number, z: number): [number, number, number] {
  const len = Math.hypot(x, y, z);
  if (len < 1e-8) return [0, 1, 0];
  return [x / len, y / len, z / len];
}

export function createProceduralSkinnedRig(): ProceduralSkinnedRig {
  const nodes: SkinNodeTransform[] = JOINT_DEFS.map((j) => ({
    name: j.name,
    parent: j.parent,
    translation: [...j.t],
    rotation: [0, 0, 0, 1],
    scale: [1, 1, 1],
  }));

  const jCount = nodes.length;
  const globalMats = new Float32Array(jCount * 16);
  const localMat = new Float32Array(16);
  for (let i = 0; i < jCount; i++) {
    mat4FromTRS(localMat, 0, nodes[i].translation, nodes[i].rotation, nodes[i].scale);
    if (nodes[i].parent >= 0) {
      mat4Multiply(globalMats, i * 16, globalMats, nodes[i].parent * 16, localMat, 0);
    } else {
      globalMats.set(localMat, i * 16);
    }
  }

  const inverseBindMatrices = new Float32Array(jCount * 16);
  for (let i = 0; i < jCount; i++) {
    mat4Invert(inverseBindMatrices, i * 16, globalMats, i * 16);
  }

  const positions: number[] = [];
  const normals: number[] = [];
  const uvList: number[] = [];
  const jointIds: number[] = [];
  const jointWeights: number[] = [];
  const indices: number[] = [];

  const pushVertex = (
    px: number, py: number, pz: number,
    nx: number, ny: number, nz: number,
    u: number, v: number,
    j0: number, w0: number,
    j1: number, w1: number,
  ): number => {
    const idx = positions.length / 3;
    const [unx, uny, unz] = normalize3(nx, ny, nz);
    positions.push(px, py, pz);
    normals.push(unx, uny, unz);
    uvList.push(u, v);
    const sum = w0 + w1 || 1;
    jointIds.push(j0, j1, 0, 0);
    jointWeights.push(w0 / sum, w1 / sum, 0, 0);
    return idx;
  };

  // Add tapered capsule segment between world positions A and B with smooth joint blending
  const addCapsuleSegment = (
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    ra: number, rb: number,
    jointA: number, jointB: number,
    rings = 5, segs = 12,
    capStart = true, capEnd = true,
  ) => {
    const dx = bx - ax, dy = by - ay, dz = bz - az;
    const axis = normalize3(dx, dy, dz);
    const upRef: [number, number, number] = Math.abs(axis[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
    const tx = axis[1] * upRef[2] - axis[2] * upRef[1];
    const ty = axis[2] * upRef[0] - axis[0] * upRef[2];
    const tz = axis[0] * upRef[1] - axis[1] * upRef[0];
    const tan = normalize3(tx, ty, tz);
    const bit: [number, number, number] = [
      axis[1] * tan[2] - axis[2] * tan[1],
      axis[2] * tan[0] - axis[0] * tan[2],
      axis[0] * tan[1] - axis[1] * tan[0],
    ];

    const ringStarts: number[] = [];
    for (let r = 0; r <= rings; r++) {
      const t = r / rings;
      const rad = ra + (rb - ra) * t;
      const cx = ax + dx * t;
      const cy = ay + dy * t;
      const cz = az + dz * t;
      const wB = Math.max(0, Math.min(1, t));
      const wA = 1 - wB;
      ringStarts.push(positions.length / 3);
      for (let s = 0; s <= segs; s++) {
        const ang = (s / segs) * Math.PI * 2;
        const ca = Math.cos(ang);
        const sa = Math.sin(ang);
        const nx = tan[0] * ca + bit[0] * sa;
        const ny = tan[1] * ca + bit[1] * sa;
        const nz = tan[2] * ca + bit[2] * sa;
        pushVertex(
          cx + nx * rad,
          cy + ny * rad,
          cz + nz * rad,
          nx, ny, nz,
          s / segs, t,
          jointA, wA,
          jointB, wB,
        );
      }
    }

    const rowStride = segs + 1;
    for (let r = 0; r < rings; r++) {
      const r0 = ringStarts[r];
      const r1 = ringStarts[r + 1];
      for (let s = 0; s < segs; s++) {
        const a = r0 + s;
        const b = r0 + s + 1;
        const c = r1 + s;
        const d = r1 + s + 1;
        indices.push(a, c, b, b, c, d);
      }
    }

    if (capStart) {
      const tipIdx = pushVertex(
        ax - axis[0] * (ra * 0.45),
        ay - axis[1] * (ra * 0.45),
        az - axis[2] * (ra * 0.45),
        -axis[0], -axis[1], -axis[2],
        0.5, 0,
        jointA, 1, jointB, 0,
      );
      const r0 = ringStarts[0];
      for (let s = 0; s < segs; s++) {
        indices.push(tipIdx, r0 + s + 1, r0 + s);
      }
    }

    if (capEnd) {
      const tipIdx = pushVertex(
        bx + axis[0] * (rb * 0.45),
        by + axis[1] * (rb * 0.45),
        bz + axis[2] * (rb * 0.45),
        axis[0], axis[1], axis[2],
        0.5, 1,
        jointB, 1, jointA, 0,
      );
      const rLast = ringStarts[rings];
      for (let s = 0; s < segs; s++) {
        indices.push(tipIdx, rLast + s, rLast + s + 1);
      }
    }
    void rowStride;
  };

  // Helper to get joint bind-pose world position
  const jPos = (idx: number): [number, number, number] => [
    globalMats[idx * 16 + 12],
    globalMats[idx * 16 + 13],
    globalMats[idx * 16 + 14],
  ];

  // Pelvis -> Spine -> Chest (broad torso)
  addCapsuleSegment(0, 0.86, 0, 0, 1.12, 0, 0.145, 0.135, 0, 1, 4, 14, true, false);
  addCapsuleSegment(0, 1.12, 0, 0, 1.40, 0, 0.135, 0.165, 1, 2, 4, 14, false, true);
  // Shoulders crossbar
  addCapsuleSegment(-0.24, 1.52, 0, 0.24, 1.52, 0, 0.085, 0.085, 2, 2, 2, 10, true, true);
  // Head sphere-like capsule
  addCapsuleSegment(0, 1.55, 0, 0, 1.78, 0, 0.11, 0.115, 2, 3, 5, 14, true, true);

  // Left arm (4 -> 5 -> hand)
  const lSh = jPos(4);
  const lEl = jPos(5);
  addCapsuleSegment(lSh[0], lSh[1], lSh[2], lEl[0], lEl[1], lEl[2], 0.062, 0.052, 4, 5, 4, 10);
  addCapsuleSegment(lEl[0], lEl[1], lEl[2], lEl[0], lEl[1] - 0.28, lEl[2] + 0.02, 0.052, 0.042, 5, 5, 4, 10);

  // Right arm (6 -> 7 -> hand)
  const rSh = jPos(6);
  const rEl = jPos(7);
  addCapsuleSegment(rSh[0], rSh[1], rSh[2], rEl[0], rEl[1], rEl[2], 0.062, 0.052, 6, 7, 4, 10);
  addCapsuleSegment(rEl[0], rEl[1], rEl[2], rEl[0], rEl[1] - 0.28, rEl[2] + 0.02, 0.052, 0.042, 7, 7, 4, 10);

  // Left leg (8 -> 9 -> foot)
  const lHp = jPos(8);
  const lKn = jPos(9);
  addCapsuleSegment(lHp[0], lHp[1], lHp[2], lKn[0], lKn[1], lKn[2], 0.082, 0.062, 8, 9, 4, 10);
  addCapsuleSegment(lKn[0], lKn[1], lKn[2], lKn[0], 0.04, 0.02, 0.062, 0.05, 9, 9, 4, 10);

  // Right leg (10 -> 11 -> foot)
  const rHp = jPos(10);
  const rKn = jPos(11);
  addCapsuleSegment(rHp[0], rHp[1], rHp[2], rKn[0], rKn[1], rKn[2], 0.082, 0.062, 10, 11, 4, 10);
  addCapsuleSegment(rKn[0], rKn[1], rKn[2], rKn[0], 0.04, 0.02, 0.062, 0.05, 11, 11, 4, 10);

  const vCount = positions.length / 3;
  const triCount = indices.length / 3;

  const rawPos = new Float32Array(positions);
  const rawNorm = new Float32Array(normals);

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < vCount; i++) {
    const x = rawPos[i * 3], y = rawPos[i * 3 + 1], z = rawPos[i * 3 + 2];
    if (x < minX) minX = x; if (y < minY) minY = y; if (z < minZ) minZ = z;
    if (x > maxX) maxX = x; if (y > maxY) maxY = y; if (z > maxZ) maxZ = z;
  }
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const extent = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-6);
  const normScale = 1.0 / extent;
  const normOffset: [number, number, number] = [-cx * normScale, -cy * normScale, -cz * normScale];

  const triangles = new Float32Array(triCount * 18);
  const uvs = new Float32Array(triCount * 6);
  const triVertIndices = new Uint32Array(indices);

  for (let t = 0; t < triCount; t++) {
    const i0 = triVertIndices[t * 3];
    const i1 = triVertIndices[t * 3 + 1];
    const i2 = triVertIndices[t * 3 + 2];
    const b = t * 18;
    triangles[b + 0] = rawPos[i0 * 3 + 0] * normScale + normOffset[0];
    triangles[b + 1] = rawPos[i0 * 3 + 1] * normScale + normOffset[1];
    triangles[b + 2] = rawPos[i0 * 3 + 2] * normScale + normOffset[2];
    triangles[b + 3] = rawPos[i1 * 3 + 0] * normScale + normOffset[0];
    triangles[b + 4] = rawPos[i1 * 3 + 1] * normScale + normOffset[1];
    triangles[b + 5] = rawPos[i1 * 3 + 2] * normScale + normOffset[2];
    triangles[b + 6] = rawPos[i2 * 3 + 0] * normScale + normOffset[0];
    triangles[b + 7] = rawPos[i2 * 3 + 1] * normScale + normOffset[1];
    triangles[b + 8] = rawPos[i2 * 3 + 2] * normScale + normOffset[2];

    triangles[b + 9] = rawNorm[i0 * 3 + 0];
    triangles[b + 10] = rawNorm[i0 * 3 + 1];
    triangles[b + 11] = rawNorm[i0 * 3 + 2];
    triangles[b + 12] = rawNorm[i1 * 3 + 0];
    triangles[b + 13] = rawNorm[i1 * 3 + 1];
    triangles[b + 14] = rawNorm[i1 * 3 + 2];
    triangles[b + 15] = rawNorm[i2 * 3 + 0];
    triangles[b + 16] = rawNorm[i2 * 3 + 1];
    triangles[b + 17] = rawNorm[i2 * 3 + 2];

    const ub = t * 6;
    uvs[ub + 0] = uvList[i0 * 2 + 0]; uvs[ub + 1] = uvList[i0 * 2 + 1];
    uvs[ub + 2] = uvList[i1 * 2 + 0]; uvs[ub + 3] = uvList[i1 * 2 + 1];
    uvs[ub + 4] = uvList[i2 * 2 + 0]; uvs[ub + 5] = uvList[i2 * 2 + 1];
  }

  // Build looping procedural keyframe clips
  const makeSampledClip = (
    name: string,
    duration: number,
    numSamples: number,
    poseFn: (phase: number) => {
      pelvisOffset?: [number, number, number];
      rotations: Record<number, [number, number, number]>;
    },
  ): SkinAnimationClip => {
    const times = new Float32Array(numSamples);
    const affectedJoints = new Set<number>();
    const samples: { pelvisOffset: [number, number, number]; rotations: Record<number, [number, number, number]> }[] = [];

    for (let s = 0; s < numSamples; s++) {
      const frac = s / (numSamples - 1);
      times[s] = frac * duration;
      const pose = poseFn(frac * Math.PI * 2);
      samples.push({
        pelvisOffset: pose.pelvisOffset ?? [0, 0, 0],
        rotations: pose.rotations,
      });
      for (const k of Object.keys(pose.rotations)) {
        affectedJoints.add(Number(k));
      }
    }

    const samplers: SkinAnimationClip['samplers'] = [];
    const channels: SkinAnimationClip['channels'] = [];

    // Pelvis translation channel
    const pelOut = new Float32Array(numSamples * 3);
    for (let s = 0; s < numSamples; s++) {
      const o = samples[s].pelvisOffset;
      pelOut[s * 3 + 0] = JOINT_DEFS[0].t[0] + o[0];
      pelOut[s * 3 + 1] = JOINT_DEFS[0].t[1] + o[1];
      pelOut[s * 3 + 2] = JOINT_DEFS[0].t[2] + o[2];
    }
    samplers.push({
      inputTimes: times,
      outputValues: pelOut,
      interpolation: 'LINEAR',
      numComponents: 3,
    });
    channels.push({
      targetNode: 0,
      path: 'translation',
      samplerIndex: 0,
    });

    for (const j of affectedJoints) {
      const qOut = new Float32Array(numSamples * 4);
      for (let s = 0; s < numSamples; s++) {
        const e = samples[s].rotations[j] ?? [0, 0, 0];
        const q = quatFromEulerXYZ(e[0], e[1], e[2]);
        qOut[s * 4 + 0] = q[0];
        qOut[s * 4 + 1] = q[1];
        qOut[s * 4 + 2] = q[2];
        qOut[s * 4 + 3] = q[3];
      }
      const sIdx = samplers.length;
      samplers.push({
        inputTimes: times,
        outputValues: qOut,
        interpolation: 'LINEAR',
        numComponents: 4,
      });
      channels.push({
        targetNode: j,
        path: 'rotation',
        samplerIndex: sIdx,
      });
    }

    return { name, duration, samplers, channels };
  };

  const walkClip = makeSampledClip('Walk Cycle', 1.4, 29, (ph) => {
    const s = Math.sin(ph);
    const c = Math.cos(ph);
    return {
      pelvisOffset: [0, Math.abs(c) * 0.045 - 0.02, 0],
      rotations: {
        0: [0.04, 0.14 * s, 0.03 * c],
        1: [0.04, -0.08 * s, 0],
        2: [0.02, -0.14 * s, 0],
        3: [-0.04, 0.12 * s, 0],
        4: [0.55 * s, 0, 0.12],
        5: [-0.45 - 0.25 * Math.max(0, s), 0, 0],
        6: [-0.55 * s, 0, -0.12],
        7: [-0.45 - 0.25 * Math.max(0, -s), 0, 0],
        8: [-0.58 * s, 0, 0],
        9: [Math.max(0, 0.85 * Math.sin(ph + 0.55)), 0, 0],
        10: [0.58 * s, 0, 0],
        11: [Math.max(0, -0.85 * Math.sin(ph + 0.55)), 0, 0],
      },
    };
  });

  const waveClip = makeSampledClip('Wave & Look', 2.4, 33, (ph) => {
    const s = Math.sin(ph);
    const w = Math.sin(ph * 3.0);
    return {
      pelvisOffset: [0, 0.02 * Math.sin(ph * 2.0), 0],
      rotations: {
        0: [0, 0.12 * s, 0.03 * s],
        1: [0.05 * Math.cos(ph), 0.14 * s, 0.06 * s],
        2: [0, 0.12 * s, 0.04 * s],
        3: [0.1 * Math.cos(ph * 2), 0.35 * s, 0.08 * Math.cos(ph)],
        4: [0.15, 0, 0.22 + 0.06 * s],
        5: [-0.35 + 0.1 * s, 0, 0],
        6: [-0.25, 0, -2.35 + 0.12 * w],
        7: [-0.35, 0, -0.45 + 0.48 * w],
        8: [-0.08 * s, 0, 0],
        9: [0.12 * Math.max(0, s), 0, 0],
        10: [0.08 * s, 0, 0],
        11: [0.12 * Math.max(0, -s), 0, 0],
      },
    };
  });

  const skinData: SkinnedMeshSource = {
    vertexCount: vCount,
    positions: rawPos,
    normals: rawNorm,
    joints: new Uint16Array(jointIds),
    weights: new Float32Array(jointWeights),
    normScale,
    normOffset,
    nodes,
    jointNodeIndices: Array.from({ length: jCount }, (_, i) => i),
    meshNodeIndex: -1,
    inverseBindMatrices,
    animations: [walkClip, waveClip],
  };
  skinData.capsules = extractBoneCapsules(skinData);

  return {
    name: 'Skinned Rig',
    mesh: {
      name: 'Skinned Rig',
      triangles,
      uvs,
      triVertIndices,
      triangleCount: triCount,
      vertexCount: vCount,
      localMin: [(minX - cx) * normScale, (minY - cy) * normScale, (minZ - cz) * normScale],
      localMax: [(maxX - cx) * normScale, (maxY - cy) * normScale, (maxZ - cz) * normScale],
    },
    skinData,
    baseColorHex: '#d4a359',
    metallic: 0.72,
    roughness: 0.26,
    clearcoat: 0.35,
  };
}
