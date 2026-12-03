import { ParsedObjMesh } from './objParser';
import { decodeImageBlobToRgba512 } from './pbrTextures';
import {
  extractBoneCapsules,
  mat4FromTRS,
  mat4Identity,
  mat4Multiply,
  SkinAnimationClip,
  SkinChannel,
  SkinnedMeshSource,
  SkinNodeTransform,
  SkinSampler,
} from './skinning';

export interface ParsedGltfTexture {
  rgba512: Uint8Array;
}

export interface ParsedGltfPrimitive {
  name: string;
  mesh: ParsedObjMesh;
  skinData?: SkinnedMeshSource;
  baseColorHex: string;
  metallic: number;
  roughness: number;
  clearcoat: number;
  emissive: boolean;
  emissiveIntensity: number;
  albedoTexIndex: number;   // index into `textures`, or -1
  mrTexIndex: number;       // index into `textures`, or -1
  normalTexIndex: number;   // index into `textures`, or -1
  emissiveTexIndex: number; // index into `textures`, or -1
}

export interface ParsedGltfScene {
  name: string;
  primitives: ParsedGltfPrimitive[];
  textures: ParsedGltfTexture[];
}

interface GltfAccessor {
  bufferView?: number;
  byteOffset?: number;
  componentType: number;
  normalized?: boolean;
  count: number;
  type: 'SCALAR' | 'VEC2' | 'VEC3' | 'VEC4' | 'MAT2' | 'MAT3' | 'MAT4';
  sparse?: {
    count: number;
    indices: { bufferView: number; byteOffset?: number; componentType: number };
    values: { bufferView: number; byteOffset?: number };
  };
}

interface GltfBufferView {
  buffer: number;
  byteOffset?: number;
  byteLength: number;
  byteStride?: number;
}

interface GltfRoot {
  buffers?: { uri?: string; byteLength: number }[];
  bufferViews?: GltfBufferView[];
  accessors?: GltfAccessor[];
  meshes?: {
    name?: string;
    primitives: {
      attributes: Record<string, number>;
      indices?: number;
      material?: number;
      mode?: number;
    }[];
  }[];
  nodes?: {
    name?: string;
    mesh?: number;
    skin?: number;
    children?: number[];
    translation?: [number, number, number];
    rotation?: [number, number, number, number];
    scale?: [number, number, number];
    matrix?: number[];
  }[];
  skins?: {
    name?: string;
    inverseBindMatrices?: number;
    skeleton?: number;
    joints: number[];
  }[];
  animations?: {
    name?: string;
    samplers: {
      input: number;
      output: number;
      interpolation?: 'LINEAR' | 'STEP' | 'CUBICSPLINE';
    }[];
    channels: {
      sampler: number;
      target: { node?: number; path: string };
    }[];
  }[];
  materials?: {
    name?: string;
    pbrMetallicRoughness?: {
      baseColorFactor?: [number, number, number, number];
      baseColorTexture?: { index: number };
      metallicFactor?: number;
      roughnessFactor?: number;
      metallicRoughnessTexture?: { index: number };
    };
    normalTexture?: { index: number };
    emissiveTexture?: { index: number };
    emissiveFactor?: [number, number, number];
    extensions?: {
      KHR_materials_clearcoat?: {
        clearcoatFactor?: number;
      };
    };
  }[];
  textures?: { source?: number }[];
  images?: { uri?: string; bufferView?: number; mimeType?: string }[];
}

function numComponentsForType(type: GltfAccessor['type']): number {
  switch (type) {
    case 'SCALAR': return 1;
    case 'VEC2': return 2;
    case 'VEC3': return 3;
    case 'VEC4':
    case 'MAT2': return 4;
    case 'MAT3': return 9;
    case 'MAT4': return 16;
  }
}

function componentByteSize(compType: number): number {
  switch (compType) {
    case 5120:
    case 5121: return 1;
    case 5122:
    case 5123: return 2;
    case 5125:
    case 5126: return 4;
    default: return 4;
  }
}

function readComponent(
  dv: DataView,
  byteOffset: number,
  compType: number,
  normalized: boolean,
): number {
  switch (compType) {
    case 5120: {
      const v = dv.getInt8(byteOffset);
      return normalized ? Math.max(-1, v / 127) : v;
    }
    case 5121: {
      const v = dv.getUint8(byteOffset);
      return normalized ? v / 255 : v;
    }
    case 5122: {
      const v = dv.getInt16(byteOffset, true);
      return normalized ? Math.max(-1, v / 32767) : v;
    }
    case 5123: {
      const v = dv.getUint16(byteOffset, true);
      return normalized ? v / 65535 : v;
    }
    case 5125: return dv.getUint32(byteOffset, true);
    case 5126: return dv.getFloat32(byteOffset, true);
    default: return 0;
  }
}

function decodeDataUri(uri: string): Uint8Array {
  const comma = uri.indexOf(',');
  if (comma < 0) throw new Error('Malformed data URI in glTF file');
  const meta = uri.slice(0, comma);
  const body = uri.slice(comma + 1);
  if (meta.includes(';base64')) {
    const bin = atob(body);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  const decoded = decodeURIComponent(body);
  return new TextEncoder().encode(decoded);
}

function readAccessorFloat32(
  gltf: GltfRoot,
  buffers: Uint8Array[],
  accessorIdx: number,
): Float32Array {
  const acc = gltf.accessors?.[accessorIdx];
  if (!acc) throw new Error(`Missing glTF accessor ${accessorIdx}`);
  const nc = numComponentsForType(acc.type);
  const out = new Float32Array(acc.count * nc);

  if (acc.bufferView !== undefined) {
    const bv = gltf.bufferViews?.[acc.bufferView];
    if (!bv) throw new Error(`Missing glTF bufferView ${acc.bufferView}`);
    const buf = buffers[bv.buffer];
    const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    const compBytes = componentByteSize(acc.componentType);
    const stride = bv.byteStride ?? nc * compBytes;
    const baseOff = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
    const norm = Boolean(acc.normalized);

    for (let i = 0; i < acc.count; i++) {
      const elemOff = baseOff + i * stride;
      for (let c = 0; c < nc; c++) {
        out[i * nc + c] = readComponent(dv, elemOff + c * compBytes, acc.componentType, norm);
      }
    }
  }

  if (acc.sparse) {
    const sp = acc.sparse;
    const ibv = gltf.bufferViews?.[sp.indices.bufferView];
    const vbv = gltf.bufferViews?.[sp.values.bufferView];
    if (ibv && vbv) {
      const idv = new DataView(buffers[ibv.buffer].buffer, buffers[ibv.buffer].byteOffset, buffers[ibv.buffer].byteLength);
      const vdv = new DataView(buffers[vbv.buffer].buffer, buffers[vbv.buffer].byteOffset, buffers[vbv.buffer].byteLength);
      const iComp = sp.indices.componentType;
      const iCompBytes = componentByteSize(iComp);
      const vCompBytes = componentByteSize(acc.componentType);
      const iBase = (ibv.byteOffset ?? 0) + (sp.indices.byteOffset ?? 0);
      const vBase = (vbv.byteOffset ?? 0) + (sp.values.byteOffset ?? 0);
      const norm = Boolean(acc.normalized);
      for (let s = 0; s < sp.count; s++) {
        const idx = readComponent(idv, iBase + s * iCompBytes, iComp, false) | 0;
        for (let c = 0; c < nc; c++) {
          out[idx * nc + c] = readComponent(vdv, vBase + (s * nc + c) * vCompBytes, acc.componentType, norm);
        }
      }
    }
  }

  return out;
}

function readAccessorUint16(
  gltf: GltfRoot,
  buffers: Uint8Array[],
  accessorIdx: number,
): Uint16Array {
  const acc = gltf.accessors?.[accessorIdx];
  if (!acc) throw new Error(`Missing glTF accessor ${accessorIdx}`);
  const nc = numComponentsForType(acc.type);
  const out = new Uint16Array(acc.count * nc);
  if (acc.bufferView === undefined) return out;
  const bv = gltf.bufferViews?.[acc.bufferView];
  if (!bv) return out;
  const buf = buffers[bv.buffer];
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const compBytes = componentByteSize(acc.componentType);
  const stride = bv.byteStride ?? nc * compBytes;
  const baseOff = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);

  for (let i = 0; i < acc.count; i++) {
    const elemOff = baseOff + i * stride;
    for (let c = 0; c < nc; c++) {
      out[i * nc + c] = Math.max(0, Math.round(readComponent(dv, elemOff + c * compBytes, acc.componentType, false)));
    }
  }
  return out;
}

function linearChannelToSrgbByte(c: number): number {
  const clamped = Math.max(0, Math.min(1, c));
  const srgb = Math.pow(clamped, 1 / 2.2);
  return Math.max(0, Math.min(255, Math.round(srgb * 255)));
}

function linearRgbToHex(r: number, g: number, b: number): string {
  const rh = linearChannelToSrgbByte(r).toString(16).padStart(2, '0');
  const gh = linearChannelToSrgbByte(g).toString(16).padStart(2, '0');
  const bh = linearChannelToSrgbByte(b).toString(16).padStart(2, '0');
  return `#${rh}${gh}${bh}`;
}

function normalize3(x: number, y: number, z: number): [number, number, number] {
  const len = Math.hypot(x, y, z);
  if (len < 1e-8) return [0, 1, 0];
  return [x / len, y / len, z / len];
}

function transformPointMat4(m: Float32Array, off: number, x: number, y: number, z: number): [number, number, number] {
  return [
    m[off + 0] * x + m[off + 4] * y + m[off + 8] * z + m[off + 12],
    m[off + 1] * x + m[off + 5] * y + m[off + 9] * z + m[off + 13],
    m[off + 2] * x + m[off + 6] * y + m[off + 10] * z + m[off + 14],
  ];
}

function transformDirMat4(m: Float32Array, off: number, x: number, y: number, z: number): [number, number, number] {
  return normalize3(
    m[off + 0] * x + m[off + 4] * y + m[off + 8] * z,
    m[off + 1] * x + m[off + 5] * y + m[off + 9] * z,
    m[off + 2] * x + m[off + 6] * y + m[off + 10] * z,
  );
}

export async function parseGltfOrGlb(
  arrayBuffer: ArrayBuffer,
  fileName: string,
): Promise<ParsedGltfScene> {
  const bytes = new Uint8Array(arrayBuffer);
  const dv = new DataView(arrayBuffer);

  let gltf: GltfRoot;
  let binChunk: Uint8Array | null = null;

  if (bytes.byteLength >= 12 && dv.getUint32(0, true) === 0x46546c67) {
    const version = dv.getUint32(4, true);
    if (version !== 2) {
      throw new Error(`Unsupported GLB version ${version} (expected glTF 2.0)`);
    }
    const totalLen = dv.getUint32(8, true);
    let offset = 12;
    let jsonChunk: Uint8Array | null = null;
    while (offset + 8 <= totalLen && offset + 8 <= bytes.byteLength) {
      const chunkLen = dv.getUint32(offset, true);
      const chunkType = dv.getUint32(offset + 4, true);
      const dataStart = offset + 8;
      const dataEnd = Math.min(bytes.byteLength, dataStart + chunkLen);
      if (chunkType === 0x4e4f534a) {
        jsonChunk = bytes.subarray(dataStart, dataEnd);
      } else if (chunkType === 0x004e4942) {
        binChunk = bytes.subarray(dataStart, dataEnd);
      }
      offset = dataStart + chunkLen;
    }
    if (!jsonChunk) {
      throw new Error(`GLB "${fileName}" is missing a JSON chunk.`);
    }
    gltf = JSON.parse(new TextDecoder().decode(jsonChunk)) as GltfRoot;
  } else {
    const text = new TextDecoder().decode(bytes);
    gltf = JSON.parse(text) as GltfRoot;
  }

  const buffers: Uint8Array[] = (gltf.buffers ?? []).map((b, idx) => {
    if (!b.uri) {
      if (idx === 0 && binChunk) return binChunk;
      throw new Error(`glTF buffer ${idx} has no URI or GLB BIN chunk.`);
    }
    if (b.uri.startsWith('data:')) {
      return decodeDataUri(b.uri);
    }
    throw new Error(
      `External buffer "${b.uri}" is not embedded. Please export as self-contained .glb or embedded .gltf.`,
    );
  });

  // Decode embedded images into 512x512 RGBA layers
  const imageCache = new Map<number, number>();
  const textures: ParsedGltfTexture[] = [];

  const getTextureIndex = async (texIdx?: number): Promise<number> => {
    if (texIdx === undefined) return -1;
    const texDef = gltf.textures?.[texIdx];
    const imgIdx = texDef?.source;
    if (imgIdx === undefined) return -1;
    if (imageCache.has(imgIdx)) return imageCache.get(imgIdx)!;

    const imgDef = gltf.images?.[imgIdx];
    if (!imgDef) return -1;

    let blob: Blob | null = null;
    if (imgDef.bufferView !== undefined) {
      const bv = gltf.bufferViews?.[imgDef.bufferView];
      if (bv) {
        const buf = buffers[bv.buffer];
        const start = bv.byteOffset ?? 0;
        const slice = buf.slice(start, start + bv.byteLength);
        blob = new Blob([slice], { type: imgDef.mimeType || 'image/png' });
      }
    } else if (imgDef.uri && imgDef.uri.startsWith('data:')) {
      const decoded = decodeDataUri(imgDef.uri);
      const mimeMatch = imgDef.uri.match(/^data:([^;,]+)/);
      blob = new Blob([decoded.slice()], { type: mimeMatch ? mimeMatch[1] : 'image/png' });
    }

    if (!blob) return -1;
    try {
      const rgba512 = await decodeImageBlobToRgba512(blob);
      const idx = textures.length;
      textures.push({ rgba512 });
      imageCache.set(imgIdx, idx);
      return idx;
    } catch {
      return -1;
    }
  };

  // Build node hierarchy & compute static world matrices
  const rawNodes = gltf.nodes ?? [];
  const nodeCount = rawNodes.length;
  const parentMap = new Int32Array(nodeCount).fill(-1);
  for (let i = 0; i < nodeCount; i++) {
    const ch = rawNodes[i].children ?? [];
    for (const c of ch) {
      if (c >= 0 && c < nodeCount) parentMap[c] = i;
    }
  }

  const skinNodes: SkinNodeTransform[] = rawNodes.map((n, i) => ({
    name: n.name ?? `Joint ${i}`,
    parent: parentMap[i],
    translation: n.translation ? [...n.translation] : [0, 0, 0],
    rotation: n.rotation ? [...n.rotation] : [0, 0, 0, 1],
    scale: n.scale ? [...n.scale] : [1, 1, 1],
    fixedMatrix: n.matrix && n.matrix.length === 16 ? new Float32Array(n.matrix) : undefined,
  }));

  const localMats = new Float32Array(Math.max(1, nodeCount) * 16);
  const globalMats = new Float32Array(Math.max(1, nodeCount) * 16);
  const computed = new Uint8Array(nodeCount);
  for (let i = 0; i < nodeCount; i++) {
    const sn = skinNodes[i];
    if (sn.fixedMatrix) {
      localMats.set(sn.fixedMatrix, i * 16);
    } else {
      mat4FromTRS(localMats, i * 16, sn.translation, sn.rotation, sn.scale);
    }
  }
  const ensureGlobal = (idx: number) => {
    if (computed[idx]) return;
    computed[idx] = 1;
    const p = parentMap[idx];
    if (p >= 0) {
      ensureGlobal(p);
      mat4Multiply(globalMats, idx * 16, globalMats, p * 16, localMats, idx * 16);
    } else {
      globalMats.set(localMats.subarray(idx * 16, idx * 16 + 16), idx * 16);
    }
  };
  for (let i = 0; i < nodeCount; i++) ensureGlobal(i);

  // Parse animations
  const animations: SkinAnimationClip[] = (gltf.animations ?? []).map((anim, aIdx) => {
    let duration = 0;
    const samplers: SkinSampler[] = anim.samplers.map((s) => {
      const inputTimes = readAccessorFloat32(gltf, buffers, s.input);
      const outputValues = readAccessorFloat32(gltf, buffers, s.output);
      const outAcc = gltf.accessors?.[s.output];
      const nc = outAcc ? numComponentsForType(outAcc.type) : 3;
      if (inputTimes.length > 0) {
        const last = inputTimes[inputTimes.length - 1];
        if (last > duration) duration = last;
      }
      return {
        inputTimes,
        outputValues,
        interpolation: s.interpolation ?? 'LINEAR',
        numComponents: nc,
      };
    });
    const channels: SkinChannel[] = anim.channels
      .filter(
        (c) =>
          c.target.node !== undefined &&
          (c.target.path === 'translation' ||
            c.target.path === 'rotation' ||
            c.target.path === 'scale'),
      )
      .map((c) => ({
        targetNode: c.target.node!,
        path: c.target.path as 'translation' | 'rotation' | 'scale',
        samplerIndex: c.sampler,
      }));
    return {
      name: anim.name || `Clip ${aIdx + 1}`,
      duration: Math.max(duration, 0.01),
      samplers,
      channels,
    };
  });

  // Collect mesh instances (via nodes referencing meshes, or fallback to all meshes)
  interface MeshInstanceRef {
    meshIdx: number;
    nodeIdx: number;
    skinIdx: number;
  }
  const refs: MeshInstanceRef[] = [];
  for (let ni = 0; ni < nodeCount; ni++) {
    const n = rawNodes[ni];
    if (n.mesh !== undefined) {
      refs.push({
        meshIdx: n.mesh,
        nodeIdx: ni,
        skinIdx: n.skin !== undefined ? n.skin : -1,
      });
    }
  }
  if (refs.length === 0 && gltf.meshes) {
    for (let mi = 0; mi < gltf.meshes.length; mi++) {
      refs.push({ meshIdx: mi, nodeIdx: -1, skinIdx: -1 });
    }
  }

  const cleanFileName = fileName.replace(/\.(glb|gltf)$/i, '') || 'GLTF Mesh';
  const primitives: ParsedGltfPrimitive[] = [];

  for (const ref of refs) {
    const meshDef = gltf.meshes?.[ref.meshIdx];
    if (!meshDef) continue;

    for (let pIdx = 0; pIdx < meshDef.primitives.length; pIdx++) {
      const prim = meshDef.primitives[pIdx];
      if (prim.mode !== undefined && prim.mode !== 4) continue; // TRIANGLES only
      const posAccIdx = prim.attributes.POSITION;
      if (posAccIdx === undefined) continue;

      const rawPos = readAccessorFloat32(gltf, buffers, posAccIdx);
      const vCount = Math.floor(rawPos.length / 3);
      if (vCount === 0) continue;

      const hasExplicitNormals = prim.attributes.NORMAL !== undefined;
      const rawNorm = hasExplicitNormals
        ? readAccessorFloat32(gltf, buffers, prim.attributes.NORMAL)
        : new Float32Array(vCount * 3);
      const rawUv =
        prim.attributes.TEXCOORD_0 !== undefined
          ? readAccessorFloat32(gltf, buffers, prim.attributes.TEXCOORD_0)
          : null;

      let indices: Uint32Array;
      if (prim.indices !== undefined) {
        const idxAcc = gltf.accessors?.[prim.indices];
        if (!idxAcc) continue;
        const bv = idxAcc.bufferView !== undefined ? gltf.bufferViews?.[idxAcc.bufferView] : undefined;
        indices = new Uint32Array(idxAcc.count);
        if (bv) {
          const buf = buffers[bv.buffer];
          const dvB = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
          const cb = componentByteSize(idxAcc.componentType);
          const stride = bv.byteStride ?? cb;
          const base = (bv.byteOffset ?? 0) + (idxAcc.byteOffset ?? 0);
          for (let i = 0; i < idxAcc.count; i++) {
            indices[i] = readComponent(dvB, base + i * stride, idxAcc.componentType, false) >>> 0;
          }
        }
      } else {
        indices = new Uint32Array(vCount);
        for (let i = 0; i < vCount; i++) indices[i] = i;
      }

      const triCount = Math.floor(indices.length / 3);
      if (triCount === 0) continue;

      const skinDef = ref.skinIdx >= 0 ? gltf.skins?.[ref.skinIdx] : undefined;
      const hasSkin =
        Boolean(skinDef) &&
        prim.attributes.JOINTS_0 !== undefined &&
        prim.attributes.WEIGHTS_0 !== undefined;

      // For static primitives, bake node world transform so multi-part glTF assemblies align.
      const bakedPos = new Float32Array(vCount * 3);
      const bakedNorm = new Float32Array(vCount * 3);
      if (!hasSkin && ref.nodeIdx >= 0) {
        const mOff = ref.nodeIdx * 16;
        for (let i = 0; i < vCount; i++) {
          const [px, py, pz] = transformPointMat4(
            globalMats,
            mOff,
            rawPos[i * 3],
            rawPos[i * 3 + 1],
            rawPos[i * 3 + 2],
          );
          bakedPos[i * 3] = px;
          bakedPos[i * 3 + 1] = py;
          bakedPos[i * 3 + 2] = pz;
          if (hasExplicitNormals) {
            const [nx, ny, nz] = transformDirMat4(
              globalMats,
              mOff,
              rawNorm[i * 3],
              rawNorm[i * 3 + 1],
              rawNorm[i * 3 + 2],
            );
            bakedNorm[i * 3] = nx;
            bakedNorm[i * 3 + 1] = ny;
            bakedNorm[i * 3 + 2] = nz;
          }
        }
      } else {
        bakedPos.set(rawPos);
        if (hasExplicitNormals) bakedNorm.set(rawNorm);
      }

      if (!hasExplicitNormals) {
        for (let t = 0; t < triCount; t++) {
          const i0 = indices[t * 3];
          const i1 = indices[t * 3 + 1];
          const i2 = indices[t * 3 + 2];
          const e1x = bakedPos[i1 * 3] - bakedPos[i0 * 3];
          const e1y = bakedPos[i1 * 3 + 1] - bakedPos[i0 * 3 + 1];
          const e1z = bakedPos[i1 * 3 + 2] - bakedPos[i0 * 3 + 2];
          const e2x = bakedPos[i2 * 3] - bakedPos[i0 * 3];
          const e2y = bakedPos[i2 * 3 + 1] - bakedPos[i0 * 3 + 1];
          const e2z = bakedPos[i2 * 3 + 2] - bakedPos[i0 * 3 + 2];
          const fnx = e1y * e2z - e1z * e2y;
          const fny = e1z * e2x - e1x * e2z;
          const fnz = e1x * e2y - e1y * e2x;
          bakedNorm[i0 * 3] += fnx; bakedNorm[i0 * 3 + 1] += fny; bakedNorm[i0 * 3 + 2] += fnz;
          bakedNorm[i1 * 3] += fnx; bakedNorm[i1 * 3 + 1] += fny; bakedNorm[i1 * 3 + 2] += fnz;
          bakedNorm[i2 * 3] += fnx; bakedNorm[i2 * 3 + 1] += fny; bakedNorm[i2 * 3 + 2] += fnz;
        }
        for (let i = 0; i < vCount; i++) {
          const [nx, ny, nz] = normalize3(
            bakedNorm[i * 3],
            bakedNorm[i * 3 + 1],
            bakedNorm[i * 3 + 2],
          );
          bakedNorm[i * 3] = nx;
          bakedNorm[i * 3 + 1] = ny;
          bakedNorm[i * 3 + 2] = nz;
        }
      }

      // Compute raw bbox and unit normalization scale/offset
      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      for (let i = 0; i < vCount; i++) {
        const x = bakedPos[i * 3], y = bakedPos[i * 3 + 1], z = bakedPos[i * 3 + 2];
        if (x < minX) minX = x; if (y < minY) minY = y; if (z < minZ) minZ = z;
        if (x > maxX) maxX = x; if (y > maxY) maxY = y; if (z > maxZ) maxZ = z;
      }
      const cx = (minX + maxX) * 0.5;
      const cy = (minY + maxY) * 0.5;
      const cz = (minZ + maxZ) * 0.5;
      const extent = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-6);
      const normScale = 1.0 / extent;
      const normOffset: [number, number, number] = [
        -cx * normScale,
        -cy * normScale,
        -cz * normScale,
      ];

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

      const triangles = new Float32Array(triCount * 18);
      const uvs = new Float32Array(triCount * 6);
      const triVertIndices = new Uint32Array(triCount * 3);

      for (let t = 0; t < triCount; t++) {
        const i0 = indices[t * 3];
        const i1 = indices[t * 3 + 1];
        const i2 = indices[t * 3 + 2];

        triVertIndices[t * 3 + 0] = i0;
        triVertIndices[t * 3 + 1] = i1;
        triVertIndices[t * 3 + 2] = i2;

        const b = t * 18;
        triangles[b + 0] = bakedPos[i0 * 3 + 0] * normScale + normOffset[0];
        triangles[b + 1] = bakedPos[i0 * 3 + 1] * normScale + normOffset[1];
        triangles[b + 2] = bakedPos[i0 * 3 + 2] * normScale + normOffset[2];

        triangles[b + 3] = bakedPos[i1 * 3 + 0] * normScale + normOffset[0];
        triangles[b + 4] = bakedPos[i1 * 3 + 1] * normScale + normOffset[1];
        triangles[b + 5] = bakedPos[i1 * 3 + 2] * normScale + normOffset[2];

        triangles[b + 6] = bakedPos[i2 * 3 + 0] * normScale + normOffset[0];
        triangles[b + 7] = bakedPos[i2 * 3 + 1] * normScale + normOffset[1];
        triangles[b + 8] = bakedPos[i2 * 3 + 2] * normScale + normOffset[2];

        triangles[b + 9] = bakedNorm[i0 * 3 + 0];
        triangles[b + 10] = bakedNorm[i0 * 3 + 1];
        triangles[b + 11] = bakedNorm[i0 * 3 + 2];

        triangles[b + 12] = bakedNorm[i1 * 3 + 0];
        triangles[b + 13] = bakedNorm[i1 * 3 + 1];
        triangles[b + 14] = bakedNorm[i1 * 3 + 2];

        triangles[b + 15] = bakedNorm[i2 * 3 + 0];
        triangles[b + 16] = bakedNorm[i2 * 3 + 1];
        triangles[b + 17] = bakedNorm[i2 * 3 + 2];

        if (rawUv) {
          const ub = t * 6;
          uvs[ub + 0] = rawUv[i0 * 2 + 0] ?? 0;
          uvs[ub + 1] = rawUv[i0 * 2 + 1] ?? 0;
          uvs[ub + 2] = rawUv[i1 * 2 + 0] ?? 0;
          uvs[ub + 3] = rawUv[i1 * 2 + 1] ?? 0;
          uvs[ub + 4] = rawUv[i2 * 2 + 0] ?? 0;
          uvs[ub + 5] = rawUv[i2 * 2 + 1] ?? 0;
        }
      }

      let skinData: SkinnedMeshSource | undefined;
      if (hasSkin && skinDef) {
        const joints = readAccessorUint16(gltf, buffers, prim.attributes.JOINTS_0);
        const weightsRaw = readAccessorFloat32(gltf, buffers, prim.attributes.WEIGHTS_0);
        const weights = new Float32Array(vCount * 4);
        for (let i = 0; i < vCount; i++) {
          const w0 = weightsRaw[i * 4 + 0] ?? 0;
          const w1 = weightsRaw[i * 4 + 1] ?? 0;
          const w2 = weightsRaw[i * 4 + 2] ?? 0;
          const w3 = weightsRaw[i * 4 + 3] ?? 0;
          const sum = w0 + w1 + w2 + w3;
          if (sum > 1e-6) {
            weights[i * 4 + 0] = w0 / sum;
            weights[i * 4 + 1] = w1 / sum;
            weights[i * 4 + 2] = w2 / sum;
            weights[i * 4 + 3] = w3 / sum;
          } else {
            weights[i * 4 + 0] = 1;
          }
        }

        const jCount = skinDef.joints.length;
        let ibm: Float32Array;
        if (skinDef.inverseBindMatrices !== undefined) {
          ibm = readAccessorFloat32(gltf, buffers, skinDef.inverseBindMatrices);
        } else {
          ibm = new Float32Array(Math.max(1, jCount) * 16);
          for (let j = 0; j < jCount; j++) mat4Identity(ibm, j * 16);
        }

        skinData = {
          vertexCount: vCount,
          positions: bakedPos,
          normals: bakedNorm,
          joints,
          weights,
          normScale,
          normOffset,
          nodes: skinNodes,
          jointNodeIndices: [...skinDef.joints],
          meshNodeIndex: ref.nodeIdx,
          inverseBindMatrices: ibm,
          animations,
        };
        skinData.capsules = extractBoneCapsules(skinData);
      }

      const mat = prim.material !== undefined ? gltf.materials?.[prim.material] : undefined;
      const pbr = mat?.pbrMetallicRoughness;
      const bcf = pbr?.baseColorFactor ?? [0.85, 0.85, 0.85, 1.0];
      const metallic = pbr?.metallicFactor ?? 0.0;
      const roughness = Math.max(0.04, pbr?.roughnessFactor ?? 0.55);
      const clearcoat = mat?.extensions?.KHR_materials_clearcoat?.clearcoatFactor ?? 0.0;

      const ef = mat?.emissiveFactor ?? [0, 0, 0];
      const maxEf = Math.max(ef[0], ef[1], ef[2]);
      const emissiveTexIndex = await getTextureIndex(mat?.emissiveTexture?.index);
      const albedoTexIndex = await getTextureIndex(pbr?.baseColorTexture?.index);
      const mrTexIndex = await getTextureIndex(pbr?.metallicRoughnessTexture?.index);
      const normalTexIndex = await getTextureIndex(mat?.normalTexture?.index);

      const isEmissive = maxEf > 0.05 && emissiveTexIndex < 0;
      const baseColorHex = isEmissive
        ? linearRgbToHex(ef[0] / Math.max(1, maxEf), ef[1] / Math.max(1, maxEf), ef[2] / Math.max(1, maxEf))
        : linearRgbToHex(bcf[0], bcf[1], bcf[2]);

      const partSuffix = meshDef.primitives.length > 1 ? ` #${pIdx + 1}` : '';
      const primName = `${meshDef.name || cleanFileName}${partSuffix}`;

      primitives.push({
        name: primName,
        mesh: {
          name: primName,
          triangles,
          uvs,
          triVertIndices,
          triangleCount: triCount,
          vertexCount: vCount,
          localMin,
          localMax,
        },
        skinData,
        baseColorHex,
        metallic: Math.max(0, Math.min(1, metallic)),
        roughness: Math.max(0.04, Math.min(1, roughness)),
        clearcoat: Math.max(0, Math.min(1, clearcoat)),
        emissive: isEmissive,
        emissiveIntensity: isEmissive ? Math.max(1.5, maxEf * 3.0) : 4.0,
        albedoTexIndex,
        mrTexIndex,
        normalTexIndex,
        emissiveTexIndex,
      });
    }
  }

  if (primitives.length === 0) {
    throw new Error(`glTF/GLB "${fileName}" contains no triangle primitives.`);
  }

  return {
    name: cleanFileName,
    primitives,
    textures,
  };
}
