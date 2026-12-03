import { Camera } from './camera';

export type QualityPreset = 'low' | 'medium' | 'high' | 'ultra';

export interface QualityConfig {
  id: QualityPreset;
  label: string;
  code: number;
  renderScale: number;
  maxDpr: number;
  cascadeStride: number;
}

export const QUALITY_CONFIGS: Record<QualityPreset, QualityConfig> = {
  low: {
    id: 'low',
    label: 'Low',
    code: 0,
    renderScale: 0.65,
    maxDpr: 1.0,
    cascadeStride: 2,
  },
  medium: {
    id: 'medium',
    label: 'Med',
    code: 1,
    renderScale: 1.0,
    maxDpr: 1.25,
    cascadeStride: 1,
  },
  high: {
    id: 'high',
    label: 'High',
    code: 2,
    renderScale: 1.0,
    maxDpr: 1.75,
    cascadeStride: 1,
  },
  ultra: {
    id: 'ultra',
    label: 'Ultra',
    code: 3,
    renderScale: 1.15,
    maxDpr: 2.0,
    cascadeStride: 1,
  },
};

export interface RoomWallsState {
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  zMin: number;
  zMax: number;
  interiorZ: number;
}

export function createDefaultRoomWalls(): RoomWallsState {
  return {
    xMin: 0.0,
    xMax: 1.0,
    yMin: 0.0,
    yMax: 0.5,
    zMin: 0.0,
    zMax: 1.0,
    interiorZ: 0.5,
  };
}

export interface RadianceVolumeState {
  origin: [number, number, number];
  size: [number, number, number];
}

export function createDefaultRadianceVolume(
  walls: RoomWallsState,
  roomScale = 1.0,
): RadianceVolumeState {
  const S = Math.max(0.25, roomScale);
  const wx = Math.max(0.1, walls.xMax - walls.xMin);
  const wy = Math.max(0.08, walls.yMax - walls.yMin);
  const wz = Math.max(0.1, walls.zMax - walls.zMin);
  return {
    origin: [
      ((walls.xMin + walls.xMax) * 0.5) * S,
      ((walls.yMin + walls.yMax) * 0.5) * S,
      ((walls.zMin + walls.zMax) * 0.5) * S,
    ],
    size: [wx * 0.94 * S, wy * 0.94 * S, wz * 0.94 * S],
  };
}

export interface PrevCameraState {
  pos: [number, number, number];
  right: [number, number, number];
  up: [number, number, number];
  forward: [number, number, number];
  animTime: number;
  historyValid: boolean;
}

export interface VolumetricState {
  enabled: boolean;
  density: number;
  anisotropy: number;
  intensity: number;
  maxDistance: number;
}

export function createDefaultVolumetricState(): VolumetricState {
  return {
    enabled: true,
    density: 0.4,
    anisotropy: 0.62,
    intensity: 1.35,
    maxDistance: 8.0,
  };
}

export type IblPreset = 'procedural' | 'studio' | 'cathedral' | 'neon' | 'sunset' | 'custom';

export interface IblState {
  enabled: boolean;
  preset: IblPreset;
  texId: number; // -1 = procedural open sky, >= 1 = PBR_TEX array layer
  intensity: number;
  rotationDeg: number;
  showBackground: boolean;
  diffuseWeight: number;
}

export function createDefaultIblState(): IblState {
  return {
    enabled: true,
    preset: 'studio',
    texId: 6,
    intensity: 0.85,
    rotationDeg: 0,
    showBackground: true,
    diffuseWeight: 0.35,
  };
}

export type GiMethod = 'default' | 'cascades3d';

export type DebugProbeMode = 'sh' | 'validity' | 'distance';

export function debugProbeModeCode(mode: DebugProbeMode): number {
  if (mode === 'validity') return 1;
  if (mode === 'distance') return 2;
  return 0;
}

export const UNIFORMS_BYTE_SIZE = 272; // 68 x 32-bit words

export function packUniforms(
  fOut: Float32Array,
  uOut: Uint32Array,
  iOut: Int32Array,
  cam: Camera,
  width: number,
  height: number,
  animTime: number,
  cameraMode: number,
  frameIndex: number,
  scene: number,
  meshCount: number,
  selectedMesh: number,
  roomScale: number,
  lightCount: number,
  showRoom: boolean,
  qualityCode: number,
  walls: RoomWallsState,
  debugCascadeBounds = false,
  radianceVolume?: RadianceVolumeState,
  prevCam?: PrevCameraState,
  jitter: [number, number] = [0, 0],
  taaBlend = 0.1,
  taaEnabled = true,
  softShadowsEnabled = true,
  tlasHasNodes = false,
  volumetric?: VolumetricState,
  ssaoEnabled = true,
  ssaoIntensity = 0.75,
  rasterOnly = false,
  ibl?: IblState,
  debugProbeGrid = false,
  debugProbeMode: DebugProbeMode = 'sh',
  debugProbeScale = 1.0,
  debugProbeHideInvalid = false,
  studioMask = 0,
  giAccumBase = 0,
  wallFaceCount = 0,
  giMethod: GiMethod = 'default',
): void {
  const [r, u, f] = cam.basis();

  // cam_pos (vec3f) + anim_time (f32)
  fOut[0] = cam.pos[0];
  fOut[1] = cam.pos[1];
  fOut[2] = cam.pos[2];
  fOut[3] = animTime;

  // cam_right (vec3f) + camera_mode (f32)
  fOut[4] = r[0];
  fOut[5] = r[1];
  fOut[6] = r[2];
  fOut[7] = cameraMode;

  // cam_up (vec3f) + mesh_count (u32)
  fOut[8] = u[0];
  fOut[9] = u[1];
  fOut[10] = u[2];
  uOut[11] = meshCount >>> 0;

  // cam_forward (vec3f) + selected_mesh (i32)
  fOut[12] = f[0];
  fOut[13] = f[1];
  fOut[14] = f[2];
  iOut[15] = selectedMesh | 0;

  // resolution (vec2f) + frame_index (f32) + scene (f32)
  fOut[16] = width;
  fOut[17] = height;
  fOut[18] = frameIndex;
  fOut[19] = scene;

  // room_scale (f32) + light_count (u32) + show_room (u32) + quality (u32)
  fOut[20] = roomScale;
  uOut[21] = lightCount >>> 0;
  uOut[22] = showRoom ? 1 : 0;
  uOut[23] = qualityCode >>> 0;

  // wall_min: (xMin, yMin, zMin, interiorZ)
  fOut[24] = walls.xMin;
  fOut[25] = walls.yMin;
  fOut[26] = walls.zMin;
  fOut[27] = walls.interiorZ;

  // wall_max: (xMax, yMax, zMax, debugCascadeBounds)
  fOut[28] = walls.xMax;
  fOut[29] = walls.yMax;
  fOut[30] = walls.zMax;
  fOut[31] = debugCascadeBounds ? 1.0 : 0.0;

  const rv = radianceVolume ?? createDefaultRadianceVolume(walls, roomScale);
  const hx = Math.max(0.05, rv.size[0] * 0.5);
  const hy = Math.max(0.04, rv.size[1] * 0.5);
  const hz = Math.max(0.05, rv.size[2] * 0.5);

  // rad_min (vec4f: xyz = min, w = prev_anim_time)
  fOut[32] = rv.origin[0] - hx;
  fOut[33] = rv.origin[1] - hy;
  fOut[34] = rv.origin[2] - hz;
  fOut[35] = prevCam ? prevCam.animTime : animTime;

  // rad_max (vec4f: xyz = max, w = taa_history_valid)
  fOut[36] = rv.origin[0] + hx;
  fOut[37] = rv.origin[1] + hy;
  fOut[38] = rv.origin[2] + hz;
  fOut[39] = prevCam && prevCam.historyValid && taaEnabled ? 1.0 : 0.0;

  const pc = prevCam ?? {
    pos: cam.pos,
    right: r,
    up: u,
    forward: f,
    animTime,
    historyValid: false,
  };

  // prev_cam_pos (vec3f) + taa_blend (f32)
  fOut[40] = pc.pos[0];
  fOut[41] = pc.pos[1];
  fOut[42] = pc.pos[2];
  fOut[43] = taaBlend;

  // prev_cam_right (vec3f) + jitter_x (f32)
  fOut[44] = pc.right[0];
  fOut[45] = pc.right[1];
  fOut[46] = pc.right[2];
  fOut[47] = taaEnabled ? jitter[0] : 0.0;

  // prev_cam_up (vec3f) + jitter_y (f32)
  fOut[48] = pc.up[0];
  fOut[49] = pc.up[1];
  fOut[50] = pc.up[2];
  fOut[51] = taaEnabled ? jitter[1] : 0.0;

  // vol_params (vec4f: x=density, y=anisotropy, z=max_dist_world, w=intensity)
  const vol = volumetric ?? createDefaultVolumetricState();
  const volActive = Boolean(vol.enabled && vol.density > 1e-4 && lightCount > 0);

  const iblState = ibl ?? createDefaultIblState();

  // prev_cam_forward (vec3f) + taa_flags (u32: bit0..7 + bit8=debugProbeGrid, bit9..10=debugProbeMode, bit11=hideInvalid, bit12..18=studioMask, bit19=cascades3d)
  const probeModeBits = (debugProbeModeCode(debugProbeMode) & 3) << 9;
  const studioMaskBits = (studioMask & 0x7f) << 12;
  const cascades3dBit = giMethod === 'cascades3d' ? 524288 : 0;
  fOut[52] = pc.forward[0];
  fOut[53] = pc.forward[1];
  fOut[54] = pc.forward[2];
  uOut[55] =
    (taaEnabled ? 1 : 0) |
    (softShadowsEnabled ? 2 : 0) |
    (tlasHasNodes ? 4 : 0) |
    (ssaoEnabled ? 8 : 0) |
    (volActive ? 16 : 0) |
    (rasterOnly ? 32 : 0) |
    (iblState.enabled ? 64 : 0) |
    (iblState.showBackground ? 128 : 0) |
    (debugProbeGrid ? 256 : 0) |
    probeModeBits |
    (debugProbeHideInvalid ? 2048 : 0) |
    studioMaskBits |
    cascades3dBit;

  const S = Math.max(0.25, roomScale);
  fOut[56] = vol.enabled ? Math.max(0.0, vol.density) : 0.0;
  fOut[57] = Math.max(-0.4, Math.min(0.92, vol.anisotropy));
  fOut[58] = Math.max(0.5, vol.maxDistance) * S;
  fOut[59] = Math.max(0.0, vol.intensity);

  // ssao_params (vec4f: x=intensity, y=debugProbeScale, z=giAccumBase, w=wallFaceCount)
  fOut[60] = Math.max(0.0, Math.min(2.5, ssaoIntensity));
  fOut[61] = Math.max(0.2, Math.min(2.0, debugProbeScale));
  fOut[62] = Math.max(0, giAccumBase);
  fOut[63] = Math.max(0, wallFaceCount);

  // ibl_params (vec4f: x=intensity, y=rotationRad, z=texId (-1 procedural), w=diffuseWeight)
  fOut[64] = Math.max(0.0, iblState.intensity);
  fOut[65] = ((iblState.rotationDeg || 0) * Math.PI) / 180.0;
  fOut[66] = iblState.texId;
  fOut[67] = Math.max(0.0, Math.min(2.0, iblState.diffuseWeight));
}

export function createUniformBindGroupLayout(device: GPUDevice): GPUBindGroupLayout {
  return device.createBindGroupLayout({
    label: 'uniforms and scene bgl',
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT,
        buffer: {
          type: 'uniform',
          hasDynamicOffset: false,
        },
      },
      {
        binding: 1,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT,
        buffer: {
          type: 'read-only-storage',
          hasDynamicOffset: false,
        },
      },
      {
        binding: 2,
        visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT,
        buffer: {
          type: 'read-only-storage',
          hasDynamicOffset: false,
        },
      },
      {
        binding: 3,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT,
        buffer: {
          type: 'read-only-storage',
          hasDynamicOffset: false,
        },
      },
      {
        binding: 4,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT,
        buffer: {
          type: 'read-only-storage',
          hasDynamicOffset: false,
        },
      },
      {
        binding: 5,
        visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT,
        texture: {
          sampleType: 'float',
          viewDimension: '2d-array',
          multisampled: false,
        },
      },
      {
        binding: 6,
        visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT,
        sampler: {
          type: 'filtering',
        },
      },
      {
        binding: 7,
        visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT,
        buffer: {
          type: 'read-only-storage',
          hasDynamicOffset: false,
        },
      },
      {
        binding: 8,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT,
        buffer: {
          type: 'uniform',
          hasDynamicOffset: false,
        },
      },
    ],
  });
}
