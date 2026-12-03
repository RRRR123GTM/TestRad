import { Camera } from './camera';
import { assertShaderCompiled, CascadeResources } from './cascades';
import { PbrTextureManager } from './pbrTextures';
import {
  buildProxyBoxPlan,
  buildSceneTlas,
  buildWallSurfacePlan,
  BVH_NODE_BYTES,
  CAPSULE_BUFFER_BYTES,
  computeWorldAabb,
  hasTriangleBvh,
  MESH_GPU_BYTES,
  packCapsulesBuffer,
  packFullSceneGeometry,
  packMeshesMetadataOnly,
  SceneMesh,
  TRI_GPU_BYTES,
  writeOffsetBvhNodes,
} from './sceneMeshes';
import {
  gbufferSource,
  gbufResolveSource,
  imageSource,
  shadowSource,
  ssaoBlurSource,
  ssaoSource,
  taaSource,
  volumetricSource,
} from './shaders';
import {
  LIGHT_GPU_BYTES,
  lightDirection,
  packLights,
  SceneLight,
} from './lights';
import {
  createUniformBindGroupLayout,
  DebugProbeMode,
  GiMethod,
  IblState,
  packUniforms,
  PrevCameraState,
  QUALITY_CONFIGS,
  QualityPreset,
  RadianceVolumeState,
  RoomWallsState,
  UNIFORMS_BYTE_SIZE,
  VolumetricState,
} from './uniforms';

export type LightingMode = 'live' | 'interval' | 'baked';

export interface RenderOptions {
  lightingMode: LightingMode;
  intervalN: number;
  pendingBakePasses: number;
  roomScale: number;
  showRoom: boolean;
  quality: QualityPreset;
  walls: RoomWallsState;
  giMethod?: GiMethod;
  debugCascadeBounds?: boolean;
  debugProbeGrid?: boolean;
  debugProbeMode?: DebugProbeMode;
  debugProbeScale?: number;
  debugProbeHideInvalid?: boolean;
  radianceVolume?: RadianceVolumeState;
  taaEnabled?: boolean;
  softShadows?: boolean;
  volumetric?: VolumetricState;
  ssaoEnabled?: boolean;
  ssaoIntensity?: number;
  rasterOnly?: boolean;
  ibl?: IblState;
  shadowResolution?: number;
  studioMask?: number;
}

function halton(index: number, base: number): number {
  let f = 1;
  let r = 0;
  let i = index;
  while (i > 0) {
    f /= base;
    r += f * (i % base);
    i = Math.floor(i / base);
  }
  return r;
}

const DEFAULT_SHADOW_RES = 512;
const MAX_SHADOW_SLICES = 64;
const SHADOW_LIGHT_BYTES = 32; // 8 x 32-bit words
const SHADOW_SLICE_BYTES = 96; // 24 x 32-bit words
const SHADOW_VIEW_STRIDE = 256; // WebGPU dynamic uniform alignment
const CUBE_TAN_HALF = 1.03;
const CUBE_FOV = 2 * Math.atan(CUBE_TAN_HALF);

type Vec3Tuple = [number, number, number];

const CUBE_FACES: Array<{ f: Vec3Tuple; u: Vec3Tuple; r: Vec3Tuple }> = [
  { f: [1, 0, 0], u: [0, 1, 0], r: [0, 0, -1] },  // +X
  { f: [-1, 0, 0], u: [0, 1, 0], r: [0, 0, 1] },  // -X
  { f: [0, 1, 0], u: [0, 0, -1], r: [1, 0, 0] },  // +Y
  { f: [0, -1, 0], u: [0, 0, 1], r: [1, 0, 0] },  // -Y
  { f: [0, 0, 1], u: [0, 1, 0], r: [1, 0, 0] },   // +Z
  { f: [0, 0, -1], u: [0, 1, 0], r: [-1, 0, 0] }, // -Z
];

function normalize3(v: Vec3Tuple): Vec3Tuple {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len < 1e-6) return [0, 0, 1];
  return [v[0] / len, v[1] / len, v[2] / len];
}

function cross3(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function dot3(a: Vec3Tuple, b: Vec3Tuple): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function makeBasisFromFwd(fwdIn: Vec3Tuple): { r: Vec3Tuple; u: Vec3Tuple; f: Vec3Tuple } {
  const f = normalize3(fwdIn);
  const upRef: Vec3Tuple = Math.abs(f[1]) > 0.99 ? [0, 0, 1] : [0, 1, 0];
  const r = normalize3(cross3(upRef, f));
  const u = cross3(f, r);
  return { r, u, f };
}

function makePerspectiveShadowMat(
  eye: Vec3Tuple,
  r: Vec3Tuple,
  u: Vec3Tuple,
  f: Vec3Tuple,
  fovY: number,
  near: number,
  far: number,
  out: Float32Array,
  offset: number,
): void {
  const t = 1 / Math.tan(fovY * 0.5);
  const invD = 1 / Math.max(1e-4, far - near);
  const a = far * invD;
  const b = -far * near * invD;

  out[offset + 0] = t * r[0];
  out[offset + 1] = t * u[0];
  out[offset + 2] = a * f[0];
  out[offset + 3] = f[0];

  out[offset + 4] = t * r[1];
  out[offset + 5] = t * u[1];
  out[offset + 6] = a * f[1];
  out[offset + 7] = f[1];

  out[offset + 8] = t * r[2];
  out[offset + 9] = t * u[2];
  out[offset + 10] = a * f[2];
  out[offset + 11] = f[2];

  out[offset + 12] = -t * dot3(r, eye);
  out[offset + 13] = -t * dot3(u, eye);
  out[offset + 14] = -a * dot3(f, eye) + b;
  out[offset + 15] = -dot3(f, eye);
}

function makeOrthoShadowMat(
  eye: Vec3Tuple,
  r: Vec3Tuple,
  u: Vec3Tuple,
  f: Vec3Tuple,
  halfW: number,
  halfH: number,
  near: number,
  far: number,
  out: Float32Array,
  offset: number,
): void {
  const invW = 1 / Math.max(1e-4, halfW);
  const invH = 1 / Math.max(1e-4, halfH);
  const invD = 1 / Math.max(1e-4, far - near);

  out[offset + 0] = r[0] * invW;
  out[offset + 1] = u[0] * invH;
  out[offset + 2] = f[0] * invD;
  out[offset + 3] = 0;

  out[offset + 4] = r[1] * invW;
  out[offset + 5] = u[1] * invH;
  out[offset + 6] = f[1] * invD;
  out[offset + 7] = 0;

  out[offset + 8] = r[2] * invW;
  out[offset + 9] = u[2] * invH;
  out[offset + 10] = f[2] * invD;
  out[offset + 11] = 0;

  out[offset + 12] = -dot3(r, eye) * invW;
  out[offset + 13] = -dot3(u, eye) * invH;
  out[offset + 14] = (-dot3(f, eye) - near) * invD;
  out[offset + 15] = 1;
}

export class Renderer {
  readonly ubgl: GPUBindGroupLayout;
  readonly uniformBuf: GPUBuffer;
  uniformBg: GPUBindGroup;
  readonly cascades: CascadeResources;
  readonly pbrTextures: PbrTextureManager;
  private readonly gbufPipeline: GPURenderPipeline;
  private readonly gbufBoxPipeline: GPURenderPipeline;
  private readonly gbufSpherePipeline: GPURenderPipeline;
  private readonly gbufRoomPipeline: GPURenderPipeline;
  private readonly gbufSwarmPipeline: GPURenderPipeline;
  private readonly gbufFixturePipeline: GPURenderPipeline;
  private readonly gbufResolveBgl: GPUBindGroupLayout;
  private readonly gbufResolvePipeline: GPURenderPipeline;
  private gbufResolveBg: GPUBindGroup | null = null;
  private readonly ssaoBgl: GPUBindGroupLayout;
  private readonly ssaoPipeline: GPURenderPipeline;
  private ssaoBg: GPUBindGroup | null = null;
  private readonly ssaoBlurBgl: GPUBindGroupLayout;
  private readonly ssaoBlurHPipeline: GPURenderPipeline;
  private readonly ssaoBlurVPipeline: GPURenderPipeline;
  private ssaoBlurHBg: GPUBindGroup | null = null;
  private ssaoBlurVBg: GPUBindGroup | null = null;
  private readonly volBgl: GPUBindGroupLayout;
  private readonly volPipeline: GPURenderPipeline;
  private volBg: GPUBindGroup | null = null;
  private readonly pipeline: GPURenderPipeline;
  private readonly imageBgl: GPUBindGroupLayout;
  private readonly imageSampler: GPUSampler;
  private imageBgs: [GPUBindGroup, GPUBindGroup] | null = null;
  private readonly taaBgl: GPUBindGroupLayout;
  private readonly taaPipeline: GPURenderPipeline;
  private readonly taaSampler: GPUSampler;

  private readonly shadowViewBgl: GPUBindGroupLayout;
  private readonly shadowViewUniformBuf: GPUBuffer;
  private readonly shadowViewBg: GPUBindGroup;
  private readonly shadowSampleBgl: GPUBindGroupLayout;
  private readonly shadowSampler: GPUSampler;
  private readonly shadowMeshPipeline: GPURenderPipeline;
  private readonly shadowBoxPipeline: GPURenderPipeline;
  private readonly shadowSpherePipeline: GPURenderPipeline;
  private readonly shadowRoomPipeline: GPURenderPipeline;
  private readonly shadowSwarmPipeline: GPURenderPipeline;
  private shadowLightsBuf: GPUBuffer;
  private shadowLightsCapBytes: number;
  private readonly shadowSlicesBuf: GPUBuffer;
  private shadowTex: GPUTexture;
  private shadowTexArrayView: GPUTextureView;
  private shadowLayerViews: GPUTextureView[] = [];
  private shadowLayerCount = 0;
  private shadowTexRes = 0;
  private shadowSampleBg: GPUBindGroup;
  private shadowLightsScratch = new ArrayBuffer(SHADOW_LIGHT_BYTES * 64);
  private readonly shadowSlicesScratch = new ArrayBuffer(SHADOW_SLICE_BYTES * MAX_SHADOW_SLICES);
  private readonly shadowViewScratch = new ArrayBuffer(SHADOW_VIEW_STRIDE * MAX_SHADOW_SLICES);
  private cachedMeshes: SceneMesh[] = [];
  private cachedLights: SceneLight[] = [];

  private gbufNormTex: GPUTexture | null = null;
  private gbufNormView: GPUTextureView | null = null;
  private gbufUvTex: GPUTexture | null = null;
  private gbufUvView: GPUTextureView | null = null;
  private gbufDepthValTex: GPUTexture | null = null;
  private gbufDepthValView: GPUTextureView | null = null;
  private gbufHwDepthTex: GPUTexture | null = null;
  private gbufHwDepthView: GPUTextureView | null = null;

  private sceneNormTex: GPUTexture | null = null;
  private sceneNormView: GPUTextureView | null = null;
  private sceneDepthTex: GPUTexture | null = null;
  private sceneDepthView: GPUTextureView | null = null;
  private ssaoTexA: GPUTexture | null = null;
  private ssaoViewA: GPUTextureView | null = null;
  private ssaoTexB: GPUTexture | null = null;
  private ssaoViewB: GPUTextureView | null = null;
  private volTex: GPUTexture | null = null;
  private volView: GPUTextureView | null = null;

  private currColorTex: GPUTexture | null = null;
  private currColorView: GPUTextureView | null = null;
  private taaHistTextures: [GPUTexture, GPUTexture] | null = null;
  private taaHistViews: [GPUTextureView, GPUTextureView] | null = null;
  private taaBgs: [GPUBindGroup, GPUBindGroup] | null = null;
  private targetW = 0;
  private targetH = 0;
  private taaParity: 0 | 1 = 0;
  private taaHistoryValid = false;
  private prevCam: PrevCameraState | undefined = undefined;
  private prevScene = -1;
  private gbufferDraws: Array<{ meshIndex: number; firstVertex: number; vertexCount: number }> = [];
  private boxIndices: number[] = [];
  private sphereIndices: number[] = [];

  private readonly uniformBufferRaw = new ArrayBuffer(UNIFORMS_BYTE_SIZE);
  private readonly uniformF32 = new Float32Array(this.uniformBufferRaw);
  private readonly uniformU32 = new Uint32Array(this.uniformBufferRaw);
  private readonly uniformI32 = new Int32Array(this.uniformBufferRaw);

  private meshesBuf: GPUBuffer;
  private bvhNodesBuf: GPUBuffer;
  private trisBuf: GPUBuffer;
  private lightsBuf: GPUBuffer;
  private tlasBuf: GPUBuffer;
  private readonly capsulesBuf: GPUBuffer;
  private meshesCapBytes: number;
  private bvhNodesCapBytes: number;
  private trisCapBytes: number;
  private lightsCapBytes: number;
  private tlasCapBytes: number;
  private geometryVersionKey = '__uninit__';
  private bvhRootMap = new Map<string, { bvhRoot: number; triOffset: number }>();
  private meshCount = 0;
  private lightCount = 0;
  private tlasNodeCount = 0;
  private wallTileBaseByIndex: number[] = [];
  private wallFaceCount = 0;
  private proxyTileBaseByIndex: number[] = [];
  private proxyFaceCount = 0;
  private giAccumCount = 0;
  private prevStudioMask = 0;
  private prevGiMethod: GiMethod = 'default';
  private skinScratchBuf = new ArrayBuffer(1024 * BVH_NODE_BYTES);

  writeParity: 0 | 1 = 0;
  displayParity: 0 | 1 = 0;
  hasInitialCascade = false;
  frameIndex = 0;
  cascadeTickCount = 0;

  private constructor(
    ubgl: GPUBindGroupLayout,
    uniformBuf: GPUBuffer,
    uniformBg: GPUBindGroup,
    meshesBuf: GPUBuffer,
    bvhNodesBuf: GPUBuffer,
    trisBuf: GPUBuffer,
    lightsBuf: GPUBuffer,
    tlasBuf: GPUBuffer,
    capsulesBuf: GPUBuffer,
    meshesCapBytes: number,
    bvhNodesCapBytes: number,
    trisCapBytes: number,
    lightsCapBytes: number,
    tlasCapBytes: number,
    pbrTextures: PbrTextureManager,
    cascades: CascadeResources,
    gbufPipeline: GPURenderPipeline,
    gbufBoxPipeline: GPURenderPipeline,
    gbufSpherePipeline: GPURenderPipeline,
    gbufRoomPipeline: GPURenderPipeline,
    gbufSwarmPipeline: GPURenderPipeline,
    gbufFixturePipeline: GPURenderPipeline,
    gbufResolveBgl: GPUBindGroupLayout,
    gbufResolvePipeline: GPURenderPipeline,
    ssaoBgl: GPUBindGroupLayout,
    ssaoPipeline: GPURenderPipeline,
    ssaoBlurBgl: GPUBindGroupLayout,
    ssaoBlurHPipeline: GPURenderPipeline,
    ssaoBlurVPipeline: GPURenderPipeline,
    volBgl: GPUBindGroupLayout,
    volPipeline: GPURenderPipeline,
    pipeline: GPURenderPipeline,
    imageBgl: GPUBindGroupLayout,
    imageSampler: GPUSampler,
    taaBgl: GPUBindGroupLayout,
    taaPipeline: GPURenderPipeline,
    taaSampler: GPUSampler,
    shadowViewBgl: GPUBindGroupLayout,
    shadowViewUniformBuf: GPUBuffer,
    shadowViewBg: GPUBindGroup,
    shadowSampleBgl: GPUBindGroupLayout,
    shadowSampler: GPUSampler,
    shadowMeshPipeline: GPURenderPipeline,
    shadowBoxPipeline: GPURenderPipeline,
    shadowSpherePipeline: GPURenderPipeline,
    shadowRoomPipeline: GPURenderPipeline,
    shadowSwarmPipeline: GPURenderPipeline,
    shadowLightsBuf: GPUBuffer,
    shadowLightsCapBytes: number,
    shadowSlicesBuf: GPUBuffer,
    shadowTex: GPUTexture,
    shadowTexArrayView: GPUTextureView,
    shadowSampleBg: GPUBindGroup,
  ) {
    this.ubgl = ubgl;
    this.uniformBuf = uniformBuf;
    this.uniformBg = uniformBg;
    this.meshesBuf = meshesBuf;
    this.bvhNodesBuf = bvhNodesBuf;
    this.trisBuf = trisBuf;
    this.lightsBuf = lightsBuf;
    this.tlasBuf = tlasBuf;
    this.capsulesBuf = capsulesBuf;
    this.meshesCapBytes = meshesCapBytes;
    this.bvhNodesCapBytes = bvhNodesCapBytes;
    this.trisCapBytes = trisCapBytes;
    this.lightsCapBytes = lightsCapBytes;
    this.tlasCapBytes = tlasCapBytes;
    this.pbrTextures = pbrTextures;
    this.cascades = cascades;
    this.gbufPipeline = gbufPipeline;
    this.gbufBoxPipeline = gbufBoxPipeline;
    this.gbufSpherePipeline = gbufSpherePipeline;
    this.gbufRoomPipeline = gbufRoomPipeline;
    this.gbufSwarmPipeline = gbufSwarmPipeline;
    this.gbufFixturePipeline = gbufFixturePipeline;
    this.gbufResolveBgl = gbufResolveBgl;
    this.gbufResolvePipeline = gbufResolvePipeline;
    this.ssaoBgl = ssaoBgl;
    this.ssaoPipeline = ssaoPipeline;
    this.ssaoBlurBgl = ssaoBlurBgl;
    this.ssaoBlurHPipeline = ssaoBlurHPipeline;
    this.ssaoBlurVPipeline = ssaoBlurVPipeline;
    this.volBgl = volBgl;
    this.volPipeline = volPipeline;
    this.pipeline = pipeline;
    this.imageBgl = imageBgl;
    this.imageSampler = imageSampler;
    this.taaBgl = taaBgl;
    this.taaPipeline = taaPipeline;
    this.taaSampler = taaSampler;
    this.shadowViewBgl = shadowViewBgl;
    this.shadowViewUniformBuf = shadowViewUniformBuf;
    this.shadowViewBg = shadowViewBg;
    this.shadowSampleBgl = shadowSampleBgl;
    this.shadowSampler = shadowSampler;
    this.shadowMeshPipeline = shadowMeshPipeline;
    this.shadowBoxPipeline = shadowBoxPipeline;
    this.shadowSpherePipeline = shadowSpherePipeline;
    this.shadowRoomPipeline = shadowRoomPipeline;
    this.shadowSwarmPipeline = shadowSwarmPipeline;
    this.shadowLightsBuf = shadowLightsBuf;
    this.shadowLightsCapBytes = shadowLightsCapBytes;
    this.shadowSlicesBuf = shadowSlicesBuf;
    this.shadowTex = shadowTex;
    this.shadowTexArrayView = shadowTexArrayView;
    this.shadowSampleBg = shadowSampleBg;
  }

  private static createBindGroup(
    device: GPUDevice,
    ubgl: GPUBindGroupLayout,
    uniformBuf: GPUBuffer,
    meshesBuf: GPUBuffer,
    bvhNodesBuf: GPUBuffer,
    trisBuf: GPUBuffer,
    lightsBuf: GPUBuffer,
    pbrTexView: GPUTextureView,
    pbrSampler: GPUSampler,
    tlasBuf: GPUBuffer,
    capsulesBuf: GPUBuffer,
  ): GPUBindGroup {
    return device.createBindGroup({
      label: 'uniforms + scene bg',
      layout: ubgl,
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: { buffer: meshesBuf } },
        { binding: 2, resource: { buffer: bvhNodesBuf } },
        { binding: 3, resource: { buffer: trisBuf } },
        { binding: 4, resource: { buffer: lightsBuf } },
        { binding: 5, resource: pbrTexView },
        { binding: 6, resource: pbrSampler },
        { binding: 7, resource: { buffer: tlasBuf } },
        { binding: 8, resource: { buffer: capsulesBuf } },
      ],
    });
  }

  private rebuildUniformBg(device: GPUDevice): void {
    this.uniformBg = Renderer.createBindGroup(
      device,
      this.ubgl,
      this.uniformBuf,
      this.meshesBuf,
      this.bvhNodesBuf,
      this.trisBuf,
      this.lightsBuf,
      this.pbrTextures.getView(),
      this.pbrTextures.sampler,
      this.tlasBuf,
      this.capsulesBuf,
    );
  }

  private ensureFrameTargets(device: GPUDevice, width: number, height: number): void {
    if (this.currColorTex && this.targetW === width && this.targetH === height) {
      return;
    }

    this.gbufNormTex?.destroy();
    this.gbufUvTex?.destroy();
    this.gbufDepthValTex?.destroy();
    this.gbufHwDepthTex?.destroy();
    this.sceneNormTex?.destroy();
    this.sceneDepthTex?.destroy();
    this.ssaoTexA?.destroy();
    this.ssaoTexB?.destroy();
    this.volTex?.destroy();
    this.currColorTex?.destroy();
    if (this.taaHistTextures) {
      this.taaHistTextures[0].destroy();
      this.taaHistTextures[1].destroy();
    }

    const halfW = Math.max(1, Math.ceil(width / 2));
    const halfH = Math.max(1, Math.ceil(height / 2));

    const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    const gbufNormTex = device.createTexture({
      label: 'gbuffer normal + mesh',
      size: [width, height, 1],
      format: 'rgba16float',
      usage,
    });
    const gbufUvTex = device.createTexture({
      label: 'gbuffer uv',
      size: [width, height, 1],
      format: 'rgba16float',
      usage,
    });
    const gbufDepthValTex = device.createTexture({
      label: 'gbuffer ray dist',
      size: [width, height, 1],
      format: 'r32float',
      usage,
    });
    const gbufHwDepthTex = device.createTexture({
      label: 'gbuffer hw depth',
      size: [width, height, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });

    const gbufNormView = gbufNormTex.createView();
    const gbufUvView = gbufUvTex.createView();
    const gbufDepthValView = gbufDepthValTex.createView();
    const gbufHwDepthView = gbufHwDepthTex.createView();

    const sceneNormTex = device.createTexture({
      label: 'scene normal',
      size: [width, height, 1],
      format: 'rgba16float',
      usage,
    });
    const sceneDepthTex = device.createTexture({
      label: 'scene ray dist',
      size: [width, height, 1],
      format: 'r32float',
      usage,
    });
    const ssaoTexA = device.createTexture({
      label: 'ssao a',
      size: [halfW, halfH, 1],
      format: 'r8unorm',
      usage,
    });
    const ssaoTexB = device.createTexture({
      label: 'ssao b',
      size: [halfW, halfH, 1],
      format: 'r8unorm',
      usage,
    });
    const volTex = device.createTexture({
      label: 'volumetric half res',
      size: [halfW, halfH, 1],
      format: 'rgba16float',
      usage,
    });

    const sceneNormView = sceneNormTex.createView();
    const sceneDepthView = sceneDepthTex.createView();
    const ssaoViewA = ssaoTexA.createView();
    const ssaoViewB = ssaoTexB.createView();
    const volView = volTex.createView();

    const gbufResolveBg = device.createBindGroup({
      label: 'gbuf resolve bg',
      layout: this.gbufResolveBgl,
      entries: [
        { binding: 0, resource: gbufNormView },
        { binding: 1, resource: gbufDepthValView },
      ],
    });
    const ssaoBg = device.createBindGroup({
      label: 'ssao bg',
      layout: this.ssaoBgl,
      entries: [
        { binding: 0, resource: sceneNormView },
        { binding: 1, resource: sceneDepthView },
      ],
    });
    const ssaoBlurHBg = device.createBindGroup({
      label: 'ssao blur h bg',
      layout: this.ssaoBlurBgl,
      entries: [
        { binding: 0, resource: ssaoViewA },
        { binding: 1, resource: sceneNormView },
        { binding: 2, resource: sceneDepthView },
      ],
    });
    const ssaoBlurVBg = device.createBindGroup({
      label: 'ssao blur v bg',
      layout: this.ssaoBlurBgl,
      entries: [
        { binding: 0, resource: ssaoViewB },
        { binding: 1, resource: sceneNormView },
        { binding: 2, resource: sceneDepthView },
      ],
    });
    const volBg = device.createBindGroup({
      label: 'volumetric bg',
      layout: this.volBgl,
      entries: [{ binding: 0, resource: sceneDepthView }],
    });

    const imageBgs: [GPUBindGroup, GPUBindGroup] = [0, 1].map((p) =>
      device.createBindGroup({
        label: `image bg ${p}`,
        layout: this.imageBgl,
        entries: [
          { binding: 0, resource: this.cascades.cascade0Views[p] },
          { binding: 1, resource: this.imageSampler },
          { binding: 2, resource: { buffer: this.cascades.probeGridBuffers[p] } },
          { binding: 3, resource: gbufNormView },
          { binding: 4, resource: gbufUvView },
          { binding: 5, resource: gbufDepthValView },
          { binding: 6, resource: ssaoViewA },
          { binding: 7, resource: volView },
          { binding: 8, resource: this.cascades.wallC0Views[p] },
          { binding: 9, resource: this.cascades.proxyC0Views[p] },
        ],
      }),
    ) as [GPUBindGroup, GPUBindGroup];

    const currColorTex = device.createTexture({
      label: 'hdr curr frame',
      size: [width, height, 1],
      format: 'rgba16float',
      usage,
    });
    const hist0 = device.createTexture({
      label: 'taa history 0',
      size: [width, height, 1],
      format: 'rgba16float',
      usage,
    });
    const hist1 = device.createTexture({
      label: 'taa history 1',
      size: [width, height, 1],
      format: 'rgba16float',
      usage,
    });

    const currView = currColorTex.createView();
    const histViews: [GPUTextureView, GPUTextureView] = [hist0.createView(), hist1.createView()];

    const taaBgs: [GPUBindGroup, GPUBindGroup] = [0, 1].map((writeIdx) =>
      device.createBindGroup({
        label: `taa bg ${writeIdx}`,
        layout: this.taaBgl,
        entries: [
          { binding: 0, resource: currView },
          { binding: 1, resource: histViews[1 - writeIdx] },
          { binding: 2, resource: this.taaSampler },
        ],
      }),
    ) as [GPUBindGroup, GPUBindGroup];

    this.gbufNormTex = gbufNormTex;
    this.gbufNormView = gbufNormView;
    this.gbufUvTex = gbufUvTex;
    this.gbufUvView = gbufUvView;
    this.gbufDepthValTex = gbufDepthValTex;
    this.gbufDepthValView = gbufDepthValView;
    this.gbufHwDepthTex = gbufHwDepthTex;
    this.gbufHwDepthView = gbufHwDepthView;
    this.sceneNormTex = sceneNormTex;
    this.sceneNormView = sceneNormView;
    this.sceneDepthTex = sceneDepthTex;
    this.sceneDepthView = sceneDepthView;
    this.ssaoTexA = ssaoTexA;
    this.ssaoViewA = ssaoViewA;
    this.ssaoTexB = ssaoTexB;
    this.ssaoViewB = ssaoViewB;
    this.volTex = volTex;
    this.volView = volView;
    this.gbufResolveBg = gbufResolveBg;
    this.ssaoBg = ssaoBg;
    this.ssaoBlurHBg = ssaoBlurHBg;
    this.ssaoBlurVBg = ssaoBlurVBg;
    this.volBg = volBg;
    this.imageBgs = imageBgs;
    this.currColorTex = currColorTex;
    this.currColorView = currView;
    this.taaHistTextures = [hist0, hist1];
    this.taaHistViews = histViews;
    this.taaBgs = taaBgs;
    this.targetW = width;
    this.targetH = height;
    this.taaHistoryValid = false;
    this.taaParity = 0;
  }

  static async create(
    device: GPUDevice,
    targetFormat: GPUTextureFormat,
    manualSrgbEncode = false,
  ): Promise<Renderer> {
    const ubgl = createUniformBindGroupLayout(device);

    const uniformBuf = device.createBuffer({
      label: 'uniforms',
      size: UNIFORMS_BYTE_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const meshesCapBytes = MESH_GPU_BYTES * 8;
    const bvhNodesCapBytes = BVH_NODE_BYTES * 64;
    const trisCapBytes = TRI_GPU_BYTES * 64;
    const lightsCapBytes = LIGHT_GPU_BYTES * 8;
    const tlasCapBytes = BVH_NODE_BYTES * 32;

    const meshesBuf = device.createBuffer({
      label: 'scene meshes',
      size: meshesCapBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const bvhNodesBuf = device.createBuffer({
      label: 'bvh nodes',
      size: bvhNodesCapBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const trisBuf = device.createBuffer({
      label: 'mesh triangles',
      size: trisCapBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const lightsBuf = device.createBuffer({
      label: 'scene lights',
      size: lightsCapBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const tlasBuf = device.createBuffer({
      label: 'tlas nodes',
      size: tlasCapBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const capsulesBuf = device.createBuffer({
      label: 'bone capsules',
      size: CAPSULE_BUFFER_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const pbrTextures = new PbrTextureManager(device);

    const uniformBg = Renderer.createBindGroup(
      device,
      ubgl,
      uniformBuf,
      meshesBuf,
      bvhNodesBuf,
      trisBuf,
      lightsBuf,
      pbrTextures.getView(),
      pbrTextures.sampler,
      tlasBuf,
      capsulesBuf,
    );

    const cascades = await CascadeResources.create(device, ubgl);

    const gbufShader = device.createShaderModule({
      label: 'gbuffer',
      code: gbufferSource(),
    });
    await assertShaderCompiled(gbufShader, 'gbuffer.wgsl');

    const gbufLayout = device.createPipelineLayout({
      label: 'gbuffer pl',
      bindGroupLayouts: [ubgl],
    });

    const gbufTargets: GPUColorTargetState[] = [
      { format: 'rgba16float' },
      { format: 'rgba16float' },
      { format: 'r32float' },
    ];
    const gbufDepthStencil: GPUDepthStencilState = {
      format: 'depth32float',
      depthWriteEnabled: true,
      depthCompare: 'less',
    };
    const makeGbufPipeline = (label: string, vsEntry: string, fsEntry: string) =>
      device.createRenderPipelineAsync({
        label,
        layout: gbufLayout,
        vertex: { module: gbufShader, entryPoint: vsEntry },
        fragment: { module: gbufShader, entryPoint: fsEntry, targets: gbufTargets },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: gbufDepthStencil,
      });

    const [
      gbufPipeline,
      gbufBoxPipeline,
      gbufSpherePipeline,
      gbufRoomPipeline,
      gbufSwarmPipeline,
      gbufFixturePipeline,
    ] = await Promise.all([
      makeGbufPipeline('gbuffer pipeline', 'vs_main', 'fs_main'),
      makeGbufPipeline('gbuffer box pipeline', 'vs_box', 'fs_box'),
      makeGbufPipeline('gbuffer sphere pipeline', 'vs_sphere', 'fs_sphere'),
      makeGbufPipeline('gbuffer room pipeline', 'vs_room', 'fs_room'),
      makeGbufPipeline('gbuffer swarm pipeline', 'vs_swarm', 'fs_emissive'),
      makeGbufPipeline('gbuffer fixture pipeline', 'vs_fixture', 'fs_emissive'),
    ]);

    const gbufResolveBgl = device.createBindGroupLayout({
      label: 'gbuf resolve bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d', multisampled: false },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d', multisampled: false },
        },
      ],
    });
    const gbufResolveShader = device.createShaderModule({
      label: 'gbuf resolve',
      code: gbufResolveSource(),
    });
    await assertShaderCompiled(gbufResolveShader, 'gbuf_resolve.wgsl');
    const gbufResolvePipeline = await device.createRenderPipelineAsync({
      label: 'gbuf resolve pipeline',
      layout: device.createPipelineLayout({
        label: 'gbuf resolve pl',
        bindGroupLayouts: [ubgl, gbufResolveBgl],
      }),
      vertex: { module: gbufResolveShader, entryPoint: 'vs_main' },
      fragment: {
        module: gbufResolveShader,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba16float' }, { format: 'r32float' }],
      },
      primitive: { topology: 'triangle-list' },
    });

    const ssaoBgl = device.createBindGroupLayout({
      label: 'ssao bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d', multisampled: false },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d', multisampled: false },
        },
      ],
    });
    const ssaoShader = device.createShaderModule({
      label: 'ssao',
      code: ssaoSource(),
    });
    await assertShaderCompiled(ssaoShader, 'ssao.wgsl');
    const ssaoPipeline = await device.createRenderPipelineAsync({
      label: 'ssao pipeline',
      layout: device.createPipelineLayout({
        label: 'ssao pl',
        bindGroupLayouts: [ubgl, ssaoBgl],
      }),
      vertex: { module: ssaoShader, entryPoint: 'vs_main' },
      fragment: {
        module: ssaoShader,
        entryPoint: 'fs_main',
        targets: [{ format: 'r8unorm' }],
      },
      primitive: { topology: 'triangle-list' },
    });

    const ssaoBlurBgl = device.createBindGroupLayout({
      label: 'ssao blur bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d', multisampled: false },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d', multisampled: false },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d', multisampled: false },
        },
      ],
    });
    const ssaoBlurShader = device.createShaderModule({
      label: 'ssao blur',
      code: ssaoBlurSource(),
    });
    await assertShaderCompiled(ssaoBlurShader, 'ssao_blur.wgsl');
    const ssaoBlurPl = device.createPipelineLayout({
      label: 'ssao blur pl',
      bindGroupLayouts: [ubgl, ssaoBlurBgl],
    });
    const ssaoBlurHPipeline = await device.createRenderPipelineAsync({
      label: 'ssao blur h pipeline',
      layout: ssaoBlurPl,
      vertex: { module: ssaoBlurShader, entryPoint: 'vs_main' },
      fragment: {
        module: ssaoBlurShader,
        entryPoint: 'fs_blur_h',
        targets: [{ format: 'r8unorm' }],
      },
      primitive: { topology: 'triangle-list' },
    });
    const ssaoBlurVPipeline = await device.createRenderPipelineAsync({
      label: 'ssao blur v pipeline',
      layout: ssaoBlurPl,
      vertex: { module: ssaoBlurShader, entryPoint: 'vs_main' },
      fragment: {
        module: ssaoBlurShader,
        entryPoint: 'fs_blur_v',
        targets: [{ format: 'r8unorm' }],
      },
      primitive: { topology: 'triangle-list' },
    });

    const shadowViewBgl = device.createBindGroupLayout({
      label: 'shadow view bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX,
          buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 64 },
        },
      ],
    });
    const shadowViewUniformBuf = device.createBuffer({
      label: 'shadow view matrices',
      size: SHADOW_VIEW_STRIDE * MAX_SHADOW_SLICES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const shadowViewBg = device.createBindGroup({
      label: 'shadow view bg',
      layout: shadowViewBgl,
      entries: [
        {
          binding: 0,
          resource: { buffer: shadowViewUniformBuf, offset: 0, size: 64 },
        },
      ],
    });

    const shadowSampleBgl = device.createBindGroupLayout({
      label: 'shadow sample bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'read-only-storage', hasDynamicOffset: false },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'read-only-storage', hasDynamicOffset: false },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'depth', viewDimension: '2d-array', multisampled: false },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'comparison' },
        },
      ],
    });
    const shadowSampler = device.createSampler({
      label: 'shadow pcf sampler',
      compare: 'less',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    const shadowLightsCapBytes = SHADOW_LIGHT_BYTES * 64;
    const shadowLightsBuf = device.createBuffer({
      label: 'shadow lights',
      size: shadowLightsCapBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const shadowSlicesBuf = device.createBuffer({
      label: 'shadow slices',
      size: SHADOW_SLICE_BYTES * MAX_SHADOW_SLICES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const shadowTex = device.createTexture({
      label: 'shadow dummy tex',
      size: [1, 1, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const shadowTexArrayView = shadowTex.createView({
      dimension: '2d-array',
      baseArrayLayer: 0,
      arrayLayerCount: 1,
    });
    const shadowSampleBg = device.createBindGroup({
      label: 'shadow sample bg',
      layout: shadowSampleBgl,
      entries: [
        { binding: 0, resource: { buffer: shadowLightsBuf } },
        { binding: 1, resource: { buffer: shadowSlicesBuf } },
        { binding: 2, resource: shadowTexArrayView },
        { binding: 3, resource: shadowSampler },
      ],
    });

    const shadowShader = device.createShaderModule({
      label: 'shadow depth',
      code: shadowSource(),
    });
    await assertShaderCompiled(shadowShader, 'shadow.wgsl');
    const shadowPl = device.createPipelineLayout({
      label: 'shadow pl',
      bindGroupLayouts: [ubgl, shadowViewBgl],
    });
    const shadowDepthStencil: GPUDepthStencilState = {
      format: 'depth32float',
      depthWriteEnabled: true,
      depthCompare: 'less',
      depthBias: 2,
      depthBiasSlopeScale: 1.5,
    };
    const makeShadowDepthPipeline = (label: string, vsEntry: string) =>
      device.createRenderPipelineAsync({
        label,
        layout: shadowPl,
        vertex: { module: shadowShader, entryPoint: vsEntry },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: shadowDepthStencil,
      });

    const [
      shadowMeshPipeline,
      shadowBoxPipeline,
      shadowSpherePipeline,
      shadowSwarmPipeline,
      shadowRoomPipeline,
    ] = await Promise.all([
      makeShadowDepthPipeline('shadow mesh pipeline', 'vs_shadow_mesh'),
      device.createRenderPipelineAsync({
        label: 'shadow box pipeline',
        layout: shadowPl,
        vertex: { module: shadowShader, entryPoint: 'vs_shadow_box' },
        fragment: { module: shadowShader, entryPoint: 'fs_shadow_box', targets: [] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: shadowDepthStencil,
      }),
      makeShadowDepthPipeline('shadow sphere pipeline', 'vs_shadow_sphere'),
      makeShadowDepthPipeline('shadow swarm pipeline', 'vs_shadow_swarm'),
      device.createRenderPipelineAsync({
        label: 'shadow room pipeline',
        layout: shadowPl,
        vertex: { module: shadowShader, entryPoint: 'vs_shadow_room' },
        fragment: { module: shadowShader, entryPoint: 'fs_shadow_room', targets: [] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: shadowDepthStencil,
      }),
    ]);

    const volBgl = device.createBindGroupLayout({
      label: 'volumetric bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d', multisampled: false },
        },
      ],
    });
    const volShader = device.createShaderModule({
      label: 'volumetric',
      code: volumetricSource(),
    });
    await assertShaderCompiled(volShader, 'volumetric.wgsl');
    const volPipeline = await device.createRenderPipelineAsync({
      label: 'volumetric pipeline',
      layout: device.createPipelineLayout({
        label: 'volumetric pl',
        bindGroupLayouts: [ubgl, volBgl, shadowSampleBgl],
      }),
      vertex: { module: volShader, entryPoint: 'vs_main' },
      fragment: {
        module: volShader,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list' },
    });

    const imageBgl = device.createBindGroupLayout({
      label: 'image bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'filtering' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: {
            type: 'read-only-storage',
            hasDynamicOffset: false,
          },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 5,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {
            sampleType: 'unfilterable-float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 6,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 7,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 8,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 9,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
      ],
    });

    const imageSampler = device.createSampler({
      label: 'image bilinear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      magFilter: 'linear',
      minFilter: 'linear',
    });

    const shader = device.createShaderModule({
      label: 'image',
      code: imageSource(),
    });
    await assertShaderCompiled(shader, 'image.wgsl');

    const layout = device.createPipelineLayout({
      label: 'image pl',
      bindGroupLayouts: [ubgl, imageBgl, shadowSampleBgl],
    });

    const pipeline = await device.createRenderPipelineAsync({
      label: 'image pipeline',
      layout,
      vertex: {
        module: shader,
        entryPoint: 'vs_main',
      },
      fragment: {
        module: shader,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list' },
    });

    const taaBgl = device.createBindGroupLayout({
      label: 'taa bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'filtering' },
        },
      ],
    });

    const taaSampler = device.createSampler({
      label: 'taa bilinear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      magFilter: 'linear',
      minFilter: 'linear',
    });

    const taaShader = device.createShaderModule({
      label: 'taa',
      code: taaSource(manualSrgbEncode),
    });
    await assertShaderCompiled(taaShader, 'taa.wgsl');

    const taaLayout = device.createPipelineLayout({
      label: 'taa pl',
      bindGroupLayouts: [ubgl, taaBgl],
    });

    const taaPipeline = await device.createRenderPipelineAsync({
      label: 'taa pipeline',
      layout: taaLayout,
      vertex: {
        module: taaShader,
        entryPoint: 'vs_main',
      },
      fragment: {
        module: taaShader,
        entryPoint: 'fs_main',
        targets: [{ format: targetFormat }, { format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list' },
    });

    return new Renderer(
      ubgl,
      uniformBuf,
      uniformBg,
      meshesBuf,
      bvhNodesBuf,
      trisBuf,
      lightsBuf,
      tlasBuf,
      capsulesBuf,
      meshesCapBytes,
      bvhNodesCapBytes,
      trisCapBytes,
      lightsCapBytes,
      tlasCapBytes,
      pbrTextures,
      cascades,
      gbufPipeline,
      gbufBoxPipeline,
      gbufSpherePipeline,
      gbufRoomPipeline,
      gbufSwarmPipeline,
      gbufFixturePipeline,
      gbufResolveBgl,
      gbufResolvePipeline,
      ssaoBgl,
      ssaoPipeline,
      ssaoBlurBgl,
      ssaoBlurHPipeline,
      ssaoBlurVPipeline,
      volBgl,
      volPipeline,
      pipeline,
      imageBgl,
      imageSampler,
      taaBgl,
      taaPipeline,
      taaSampler,
      shadowViewBgl,
      shadowViewUniformBuf,
      shadowViewBg,
      shadowSampleBgl,
      shadowSampler,
      shadowMeshPipeline,
      shadowBoxPipeline,
      shadowSpherePipeline,
      shadowRoomPipeline,
      shadowSwarmPipeline,
      shadowLightsBuf,
      shadowLightsCapBytes,
      shadowSlicesBuf,
      shadowTex,
      shadowTexArrayView,
      shadowSampleBg,
    );
  }

  private rebuildShadowSampleBg(device: GPUDevice): void {
    this.shadowSampleBg = device.createBindGroup({
      label: 'shadow sample bg',
      layout: this.shadowSampleBgl,
      entries: [
        { binding: 0, resource: { buffer: this.shadowLightsBuf } },
        { binding: 1, resource: { buffer: this.shadowSlicesBuf } },
        { binding: 2, resource: this.shadowTexArrayView },
        { binding: 3, resource: this.shadowSampler },
      ],
    });
  }

  private ensureShadowSlices(device: GPUDevice, neededSlices: number, shadowRes: number): void {
    if (neededSlices <= this.shadowLayerCount && shadowRes === this.shadowTexRes) return;
    const allocLayers = Math.min(
      MAX_SHADOW_SLICES,
      Math.max(6, Math.ceil(neededSlices / 6) * 6),
    );
    this.shadowTex.destroy();
    const tex = device.createTexture({
      label: `shadow depth array (${shadowRes}px)`,
      size: [shadowRes, shadowRes, allocLayers],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.shadowTex = tex;
    this.shadowTexRes = shadowRes;
    this.shadowTexArrayView = tex.createView({
      dimension: '2d-array',
      baseArrayLayer: 0,
      arrayLayerCount: allocLayers,
    });
    this.shadowLayerViews = [];
    for (let s = 0; s < allocLayers; s++) {
      this.shadowLayerViews.push(
        tex.createView({
          dimension: '2d',
          baseArrayLayer: s,
          arrayLayerCount: 1,
        }),
      );
    }
    this.shadowLayerCount = allocLayers;
    this.rebuildShadowSampleBg(device);
  }

  private buildShadowData(
    device: GPUDevice,
    scene: number,
    animTime: number,
    roomScale: number,
    showRoom: boolean,
    walls: RoomWallsState,
    shadowRes: number,
    radianceVolume?: RadianceVolumeState,
  ): { totalSlices: number; shadowLightsBytes: number } {
    const S = Math.max(0.25, roomScale);
    let minX = Infinity;
    let minY = Infinity;
    let minZ = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let maxZ = -Infinity;

    if (showRoom) {
      minX = Math.min(minX, walls.xMin * S);
      minY = Math.min(minY, walls.yMin * S);
      minZ = Math.min(minZ, walls.zMin * S);
      maxX = Math.max(maxX, walls.xMax * S);
      maxY = Math.max(maxY, walls.yMax * S);
      maxZ = Math.max(maxZ, walls.zMax * S);
    }

    for (let i = 0; i < this.cachedMeshes.length; i++) {
      const m = this.cachedMeshes[i];
      if (!m.visible) continue;
      const aabb = computeWorldAabb(m);
      minX = Math.min(minX, aabb.min[0]);
      minY = Math.min(minY, aabb.min[1]);
      minZ = Math.min(minZ, aabb.min[2]);
      maxX = Math.max(maxX, aabb.max[0]);
      maxY = Math.max(maxY, aabb.max[1]);
      maxZ = Math.max(maxZ, aabb.max[2]);
    }

    if (radianceVolume) {
      const hx = radianceVolume.size[0] * 0.5;
      const hy = radianceVolume.size[1] * 0.5;
      const hz = radianceVolume.size[2] * 0.5;
      minX = Math.min(minX, radianceVolume.origin[0] - hx);
      minY = Math.min(minY, radianceVolume.origin[1] - hy);
      minZ = Math.min(minZ, radianceVolume.origin[2] - hz);
      maxX = Math.max(maxX, radianceVolume.origin[0] + hx);
      maxY = Math.max(maxY, radianceVolume.origin[1] + hy);
      maxZ = Math.max(maxZ, radianceVolume.origin[2] + hz);
    }

    if (!Number.isFinite(minX)) {
      minX = 0;
      minY = 0;
      minZ = 0;
      maxX = S;
      maxY = 0.5 * S;
      maxZ = S;
    }

    const sceneCenter: Vec3Tuple = [
      (minX + maxX) * 0.5,
      (minY + maxY) * 0.5,
      (minZ + maxZ) * 0.5,
    ];
    const sceneRadius = Math.max(
      0.8 * S,
      0.5 * Math.hypot(maxX - minX, maxY - minY, maxZ - minZ),
    );

    const lightsCount = 1 + this.cachedLights.length;
    const shadowLightsBytes = lightsCount * SHADOW_LIGHT_BYTES;
    if (shadowLightsBytes > this.shadowLightsScratch.byteLength) {
      this.shadowLightsScratch = new ArrayBuffer(Math.max(shadowLightsBytes, this.shadowLightsScratch.byteLength * 2));
    }
    if (shadowLightsBytes > this.shadowLightsCapBytes) {
      this.shadowLightsBuf.destroy();
      this.shadowLightsCapBytes = Math.max(shadowLightsBytes, this.shadowLightsCapBytes * 2);
      this.shadowLightsBuf = device.createBuffer({
        label: 'shadow lights',
        size: this.shadowLightsCapBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.rebuildShadowSampleBg(device);
    }

    const slU32 = new Uint32Array(this.shadowLightsScratch);
    const slF32 = new Float32Array(this.shadowLightsScratch);
    const ssF32 = new Float32Array(this.shadowSlicesScratch);
    const svF32 = new Float32Array(this.shadowViewScratch);

    slU32.fill(0, 0, lightsCount * 8);
    let totalSlices = 0;

    const writeSliceOrtho = (
      sliceIdx: number,
      toLight: Vec3Tuple,
      eye: Vec3Tuple,
      halfSpan: number,
      near: number,
      far: number,
    ) => {
      const fwd: Vec3Tuple = [-toLight[0], -toLight[1], -toLight[2]];
      const { r, u, f } = makeBasisFromFwd(fwd);
      const sOff = sliceIdx * 24;
      const vOff = sliceIdx * 64;
      makeOrthoShadowMat(eye, r, u, f, halfSpan, halfSpan, near, far, ssF32, sOff);
      svF32.set(ssF32.subarray(sOff, sOff + 16), vOff);
      ssF32[sOff + 16] = 0.0006;
      ssF32[sOff + 17] = (2 * halfSpan) / shadowRes;
      ssF32[sOff + 18] = 1 / shadowRes;
      ssF32[sOff + 19] = 1.0;
      ssF32[sOff + 20] = toLight[0];
      ssF32[sOff + 21] = toLight[1];
      ssF32[sOff + 22] = toLight[2];
      ssF32[sOff + 23] = 0;
    };

    const writeSlicePersp = (
      sliceIdx: number,
      eye: Vec3Tuple,
      r: Vec3Tuple,
      u: Vec3Tuple,
      f: Vec3Tuple,
      fovY: number,
      near: number,
      far: number,
      bias: number,
      texelWorldFactor: number,
    ) => {
      const sOff = sliceIdx * 24;
      const vOff = sliceIdx * 64;
      makePerspectiveShadowMat(eye, r, u, f, fovY, near, far, ssF32, sOff);
      svF32.set(ssF32.subarray(sOff, sOff + 16), vOff);
      ssF32[sOff + 16] = bias;
      ssF32[sOff + 17] = texelWorldFactor;
      ssF32[sOff + 18] = 1 / shadowRes;
      ssF32[sOff + 19] = 0.0;
      ssF32[sOff + 20] = -f[0];
      ssF32[sOff + 21] = -f[1];
      ssF32[sOff + 22] = -f[2];
      ssF32[sOff + 23] = 0;
    };

    // Index 0: Open-World Sun (when room enclosure is hidden)
    if (!showRoom && totalSlices + 1 <= MAX_SHADOW_SLICES) {
      const nt = 1.0 + animTime * 0.2;
      const toLight = normalize3([-Math.sin(nt * 2.4), 1.0, -Math.cos(nt * 2.4)]);
      const halfSpan = sceneRadius * 1.15;
      const distBack = halfSpan + 0.5 * S;
      const eye: Vec3Tuple = [
        sceneCenter[0] + toLight[0] * distBack,
        sceneCenter[1] + toLight[1] * distBack,
        sceneCenter[2] + toLight[2] * distBack,
      ];
      const near = 0.05 * S;
      const far = distBack + halfSpan + 0.5 * S;

      slU32[0] = totalSlices;
      slU32[1] = 1;
      slU32[2] = 2;
      slF32[4] = eye[0];
      slF32[5] = eye[1];
      slF32[6] = eye[2];

      writeSliceOrtho(totalSlices, toLight, eye, halfSpan, near, far);
      totalSlices += 1;
    }

    // Indices 1 .. lights.length: SceneLights
    for (let i = 0; i < this.cachedLights.length; i++) {
      const lt = this.cachedLights[i];
      const lOff = (1 + i) * 8;
      if (!lt.enabled || lt.intensity <= 0 || !lt.castShadows) {
        continue;
      }

      const typeCode =
        lt.type === 'spot'
          ? 0
          : lt.type === 'point'
            ? 1
            : lt.type === 'directional'
              ? 2
              : lt.type === 'rect'
                ? 3
                : lt.type === 'torus'
                  ? 4
                  : 5;

      if (lt.type === 'directional') {
        if (totalSlices + 1 > MAX_SHADOW_SLICES) continue;
        const ltDir = normalize3(lightDirection(lt.yaw, lt.pitch));
        const toLight: Vec3Tuple = [-ltDir[0], -ltDir[1], -ltDir[2]];
        const halfSpan = sceneRadius * 1.15;
        const distBack = halfSpan + 0.5 * S;
        const eye: Vec3Tuple = [
          sceneCenter[0] + toLight[0] * distBack,
          sceneCenter[1] + toLight[1] * distBack,
          sceneCenter[2] + toLight[2] * distBack,
        ];
        const near = 0.05 * S;
        const far = distBack + halfSpan + 0.5 * S;

        slU32[lOff + 0] = totalSlices;
        slU32[lOff + 1] = 1;
        slU32[lOff + 2] = typeCode;
        slF32[lOff + 4] = eye[0];
        slF32[lOff + 5] = eye[1];
        slF32[lOff + 6] = eye[2];

        writeSliceOrtho(totalSlices, toLight, eye, halfSpan, near, far);
        totalSlices += 1;
      } else if (lt.type === 'spot' && lt.outerAngleDeg <= 60) {
        if (totalSlices + 1 > MAX_SHADOW_SLICES) continue;
        const ltDir = normalize3(lightDirection(lt.yaw, lt.pitch));
        const { r, u, f } = makeBasisFromFwd(ltDir);
        const fovY = Math.max(0.2, ((lt.outerAngleDeg * 2 * Math.PI) / 180) * 1.08);
        const far = Math.max(0.15 * S, lt.range * 1.15);
        const near = Math.max(0.01 * S, Math.min(0.06 * S, far * 0.006));
        const texelWorldFactor = (2 * Math.tan(fovY * 0.5)) / shadowRes;

        slU32[lOff + 0] = totalSlices;
        slU32[lOff + 1] = 1;
        slU32[lOff + 2] = typeCode;
        slF32[lOff + 4] = lt.pos[0];
        slF32[lOff + 5] = lt.pos[1];
        slF32[lOff + 6] = lt.pos[2];

        writeSlicePersp(
          totalSlices,
          lt.pos,
          r,
          u,
          f,
          fovY,
          near,
          far,
          0.0002,
          texelWorldFactor,
        );
        totalSlices += 1;
      } else {
        if (totalSlices + 6 > MAX_SHADOW_SLICES) continue;
        const far = Math.max(0.15 * S, lt.range * 1.15);
        const near = Math.max(0.01 * S, Math.min(0.06 * S, far * 0.006));
        const texelWorldFactor = (2 * CUBE_TAN_HALF) / shadowRes;

        slU32[lOff + 0] = totalSlices;
        slU32[lOff + 1] = 6;
        slU32[lOff + 2] = typeCode;
        slF32[lOff + 4] = lt.pos[0];
        slF32[lOff + 5] = lt.pos[1];
        slF32[lOff + 6] = lt.pos[2];

        for (let face = 0; face < 6; face++) {
          const cf = CUBE_FACES[face];
          writeSlicePersp(
            totalSlices + face,
            lt.pos,
            cf.r,
            cf.u,
            cf.f,
            CUBE_FOV,
            near,
            far,
            0.00025,
            texelWorldFactor,
          );
        }
        totalSlices += 6;
      }
    }

    return { totalSlices, shadowLightsBytes };
  }

  registerPbrTexture(device: GPUDevice, rgba512: Uint8Array): number {
    const id = this.pbrTextures.addLayer(rgba512);
    const { rebound } = this.pbrTextures.syncToGpu(device);
    if (rebound) {
      this.rebuildUniformBg(device);
    }
    return id;
  }

  invalidateCascades(): void {
    this.hasInitialCascade = false;
    this.giAccumCount = 0;
  }

  syncLights(device: GPUDevice, lights: SceneLight[]): void {
    this.cachedLights = lights;
    this.lightCount = lights.length;
    this.giAccumCount = 0;
    const packed = packLights(lights);
    if (packed.byteLength > this.lightsCapBytes) {
      this.lightsBuf.destroy();
      this.lightsCapBytes = Math.max(packed.byteLength, this.lightsCapBytes * 2);
      this.lightsBuf = device.createBuffer({
        label: 'scene lights',
        size: this.lightsCapBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.rebuildUniformBg(device);
    }
    device.queue.writeBuffer(this.lightsBuf, 0, packed);
  }

  private rebuildGbufferDraws(meshes: SceneMesh[]): void {
    this.gbufferDraws = [];
    this.boxIndices = [];
    this.sphereIndices = [];
    for (let i = 0; i < meshes.length; i++) {
      const m = meshes[i];
      if (!m.visible) continue;
      if (hasTriangleBvh(m)) {
        if (!m.bvhData || m.bvhData.triCount <= 0) continue;
        const offsets = this.bvhRootMap.get(m.id);
        if (!offsets) continue;
        this.gbufferDraws.push({
          meshIndex: i,
          firstVertex: offsets.triOffset * 3,
          vertexCount: m.bvhData.triCount * 3,
        });
      } else if (m.kind === 'sphere') {
        this.sphereIndices.push(i);
      } else if (m.kind === 'box' || m.kind === 'wall') {
        this.boxIndices.push(i);
      }
    }
  }

  private syncTlas(device: GPUDevice, meshes: SceneMesh[]): boolean {
    const tlas = buildSceneTlas(meshes);
    this.tlasNodeCount = tlas.nodeCount;
    let rebound = false;
    if (tlas.nodesBuf.byteLength > this.tlasCapBytes) {
      this.tlasBuf.destroy();
      this.tlasCapBytes = Math.max(tlas.nodesBuf.byteLength, this.tlasCapBytes * 2);
      this.tlasBuf = device.createBuffer({
        label: 'tlas nodes',
        size: this.tlasCapBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      rebound = true;
    }
    if (tlas.nodeCount > 0) {
      device.queue.writeBuffer(this.tlasBuf, 0, tlas.nodesBuf);
    }
    return rebound;
  }

  syncSceneMeshes(device: GPUDevice, meshes: SceneMesh[], forceFullPack = false): void {
    this.cachedMeshes = meshes;
    this.meshCount = meshes.length;
    this.giAccumCount = 0;

    const wallPlan = buildWallSurfacePlan(meshes);
    this.wallTileBaseByIndex = wallPlan.wallTileBaseByIndex;
    this.wallFaceCount = wallPlan.wallFaceCount;
    this.cascades.updateWallFaces(device, wallPlan.wallFacesBuf, wallPlan.wallFaceCount);

    const proxyPlan = buildProxyBoxPlan(meshes);
    this.proxyTileBaseByIndex = proxyPlan.proxyTileBaseByIndex;
    this.proxyFaceCount = proxyPlan.proxyFaceCount;
    this.cascades.updateProxyFaces(device, proxyPlan.proxyFacesBuf, proxyPlan.proxyFaceCount);

    const key = meshes
      .map((m) =>
        (m.kind === 'obj' || m.kind === 'gltf' || m.kind === 'skinned') && m.bvhData
          ? `${m.id}:${m.bvhData.nodeCount}:${m.bvhData.triCount}`
          : '',
      )
      .filter(Boolean)
      .join('|');

    const neededMeshesBytes = Math.max(MESH_GPU_BYTES, meshes.length * MESH_GPU_BYTES);

    const texSync = this.pbrTextures.syncToGpu(device);
    let rebind = texSync.rebound;

    if (forceFullPack || key !== this.geometryVersionKey || neededMeshesBytes > this.meshesCapBytes) {
      const { packed, bvhRootMap } = packFullSceneGeometry(
        meshes,
        this.wallTileBaseByIndex,
        this.proxyTileBaseByIndex,
      );
      this.bvhRootMap = bvhRootMap;
      this.geometryVersionKey = packed.geometryVersionKey;

      if (packed.meshesBuf.byteLength > this.meshesCapBytes) {
        this.meshesBuf.destroy();
        this.meshesCapBytes = Math.max(packed.meshesBuf.byteLength, this.meshesCapBytes * 2);
        this.meshesBuf = device.createBuffer({
          label: 'scene meshes',
          size: this.meshesCapBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        rebind = true;
      }

      if (packed.bvhNodesBuf.byteLength > this.bvhNodesCapBytes) {
        this.bvhNodesBuf.destroy();
        this.bvhNodesCapBytes = Math.max(packed.bvhNodesBuf.byteLength, this.bvhNodesCapBytes * 2);
        this.bvhNodesBuf = device.createBuffer({
          label: 'bvh nodes',
          size: this.bvhNodesCapBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        rebind = true;
      }

      if (packed.trisBuf.byteLength > this.trisCapBytes) {
        this.trisBuf.destroy();
        this.trisCapBytes = Math.max(packed.trisBuf.byteLength, this.trisCapBytes * 2);
        this.trisBuf = device.createBuffer({
          label: 'mesh triangles',
          size: this.trisCapBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        rebind = true;
      }

      device.queue.writeBuffer(this.meshesBuf, 0, packed.meshesBuf);
      device.queue.writeBuffer(this.bvhNodesBuf, 0, packed.bvhNodesBuf);
      device.queue.writeBuffer(this.trisBuf, 0, packed.trisBuf);
      device.queue.writeBuffer(this.capsulesBuf, 0, packCapsulesBuffer(meshes));

      if (this.syncTlas(device, meshes)) {
        rebind = true;
      }

      if (rebind) {
        this.rebuildUniformBg(device);
      }
      this.rebuildGbufferDraws(meshes);
      return;
    }

    if (this.syncTlas(device, meshes)) {
      rebind = true;
    }

    if (rebind) {
      this.rebuildUniformBg(device);
    }

    // Fast path: update mesh transforms, colors, PBR params, and flags in-place without touching BVH or triangles.
    const meshesBuf = packMeshesMetadataOnly(
      meshes,
      this.bvhRootMap,
      this.wallTileBaseByIndex,
      this.proxyTileBaseByIndex,
    );
    device.queue.writeBuffer(this.meshesBuf, 0, meshesBuf);
    device.queue.writeBuffer(this.capsulesBuf, 0, packCapsulesBuffer(meshes));
    this.rebuildGbufferDraws(meshes);
  }

  /**
   * Partial GPU sub-buffer upload for refitted skinned meshes (avoids re-uploading static meshes or rebuilding BVHs).
   */
  syncSkinnedMeshSlices(device: GPUDevice, meshes: SceneMesh[], dirtyIds: Set<string>): void {
    this.cachedMeshes = meshes;
    if (dirtyIds.size === 0) return;

    for (const m of meshes) {
      if (!dirtyIds.has(m.id) || !m.bvhData) continue;
      const offsets = this.bvhRootMap.get(m.id);
      if (!offsets) {
        this.syncSceneMeshes(device, meshes, true);
        return;
      }

      const bvh = m.bvhData;
      const triByteOffset = offsets.triOffset * TRI_GPU_BYTES;
      device.queue.writeBuffer(
        this.trisBuf,
        triByteOffset,
        bvh.trisFloat32.buffer,
        bvh.trisFloat32.byteOffset,
        bvh.trisFloat32.byteLength,
      );

      const neededNodeBytes = bvh.nodeCount * BVH_NODE_BYTES;
      if (neededNodeBytes > this.skinScratchBuf.byteLength) {
        this.skinScratchBuf = new ArrayBuffer(neededNodeBytes * 2);
      }
      writeOffsetBvhNodes(bvh, offsets.bvhRoot, offsets.triOffset, this.skinScratchBuf);
      device.queue.writeBuffer(
        this.bvhNodesBuf,
        offsets.bvhRoot * BVH_NODE_BYTES,
        this.skinScratchBuf,
        0,
        neededNodeBytes,
      );
    }

    const meshesBuf = packMeshesMetadataOnly(
      meshes,
      this.bvhRootMap,
      this.wallTileBaseByIndex,
      this.proxyTileBaseByIndex,
    );
    device.queue.writeBuffer(this.meshesBuf, 0, meshesBuf);
    device.queue.writeBuffer(this.capsulesBuf, 0, packCapsulesBuffer(meshes));
    if (this.syncTlas(device, meshes)) {
      this.rebuildUniformBg(device);
    }
  }

  /**
   * Returns true if cascades ran during this frame.
   */
  render(
    device: GPUDevice,
    target: GPUTextureView,
    cam: Camera,
    width: number,
    height: number,
    animTime: number,
    cameraMode: number,
    scene: number,
    selectedMesh: number,
    opts: RenderOptions,
  ): boolean {
    const qCfg = QUALITY_CONFIGS[opts.quality];
    const taaEnabled = opts.taaEnabled ?? true;
    const softShadows = opts.softShadows ?? true;
    const ssaoEnabled = opts.ssaoEnabled ?? true;
    const ssaoIntensity = opts.ssaoIntensity ?? 0.75;
    const rasterOnly = Boolean(opts.rasterOnly);
    const giMethod: GiMethod = opts.giMethod ?? 'default';
    const studioMask = (opts.studioMask ?? 0) & 0x7f;
    const volActive = Boolean(
      opts.volumetric?.enabled && opts.volumetric.density > 1e-4 && this.lightCount > 0,
    );

    this.ensureFrameTargets(device, width, height);
    if (this.prevScene !== scene) {
      this.taaHistoryValid = false;
      this.giAccumCount = 0;
      this.hasInitialCascade = false;
      this.prevScene = scene;
    }
    if (this.prevStudioMask !== studioMask) {
      this.taaHistoryValid = false;
      this.giAccumCount = 0;
      this.hasInitialCascade = false;
      this.prevStudioMask = studioMask;
    }
    if (this.prevGiMethod !== giMethod) {
      this.taaHistoryValid = false;
      this.giAccumCount = 0;
      this.hasInitialCascade = false;
      this.prevGiMethod = giMethod;
    }

    const haltonIdx = (this.frameIndex % 16) + 1;
    const jitter: [number, number] = taaEnabled
      ? [halton(haltonIdx, 2) - 0.5, halton(haltonIdx, 3) - 0.5]
      : [0, 0];

    const prevState: PrevCameraState | undefined = this.prevCam
      ? { ...this.prevCam, historyValid: this.taaHistoryValid && taaEnabled }
      : undefined;

    packUniforms(
      this.uniformF32,
      this.uniformU32,
      this.uniformI32,
      cam,
      width,
      height,
      animTime,
      cameraMode,
      this.frameIndex,
      scene,
      this.meshCount,
      selectedMesh,
      opts.roomScale,
      this.lightCount,
      opts.showRoom,
      qCfg.code,
      opts.walls,
      Boolean(opts.debugCascadeBounds),
      opts.radianceVolume,
      prevState,
      jitter,
      0.12,
      taaEnabled,
      softShadows,
      this.tlasNodeCount > 0,
      opts.volumetric,
      ssaoEnabled,
      ssaoIntensity,
      rasterOnly,
      opts.ibl,
      Boolean(opts.debugProbeGrid),
      opts.debugProbeMode ?? 'sh',
      opts.debugProbeScale ?? 1.0,
      Boolean(opts.debugProbeHideInvalid),
      studioMask,
      this.giAccumCount,
      this.wallFaceCount,
      giMethod,
    );
    device.queue.writeBuffer(this.uniformBuf, 0, this.uniformBufferRaw);

    let shadowSliceCount = 0;
    if (rasterOnly) {
      const maxDim = device.limits.maxTextureDimension2D || 2048;
      const reqRes = Math.round(opts.shadowResolution ?? DEFAULT_SHADOW_RES);
      const shadowRes = Math.max(256, Math.min(2048, Math.min(maxDim, reqRes)));
      const sd = this.buildShadowData(
        device,
        scene,
        animTime,
        opts.roomScale,
        opts.showRoom,
        opts.walls,
        shadowRes,
        opts.radianceVolume,
      );
      shadowSliceCount = sd.totalSlices;
      device.queue.writeBuffer(this.shadowLightsBuf, 0, this.shadowLightsScratch, 0, sd.shadowLightsBytes);
      if (shadowSliceCount > 0) {
        this.ensureShadowSlices(device, shadowSliceCount, shadowRes);
        device.queue.writeBuffer(
          this.shadowSlicesBuf,
          0,
          this.shadowSlicesScratch,
          0,
          shadowSliceCount * SHADOW_SLICE_BYTES,
        );
        device.queue.writeBuffer(
          this.shadowViewUniformBuf,
          0,
          this.shadowViewScratch,
          0,
          shadowSliceCount * SHADOW_VIEW_STRIDE,
        );
      }
    }

    let cascadePassesToRun = 0;
    if (opts.pendingBakePasses > 0) {
      cascadePassesToRun = opts.pendingBakePasses;
    } else if (!this.hasInitialCascade) {
      cascadePassesToRun = 1;
    } else if (opts.lightingMode === 'live') {
      const stride = qCfg.cascadeStride;
      if (this.frameIndex % stride === 0) {
        cascadePassesToRun = 1;
      }
    } else if (opts.lightingMode === 'interval') {
      const n = Math.max(1, opts.intervalN | 0);
      if (this.frameIndex % n === 0) {
        cascadePassesToRun = 1;
      }
    }

    const enc = device.createCommandEncoder({ label: 'frame' });

    for (let p = 0; p < cascadePassesToRun; p++) {
      this.cascades.encode(
        enc,
        this.uniformBg,
        this.writeParity,
        opts.showRoom,
        this.wallFaceCount,
        p,
        giMethod === 'cascades3d',
        this.proxyFaceCount,
      );
      this.displayParity = this.writeParity;
      this.writeParity = this.writeParity === 0 ? 1 : 0;
      this.hasInitialCascade = true;
      this.cascadeTickCount += 1;
      this.giAccumCount += 1;
    }

    const gp = enc.beginRenderPass({
      label: 'gbuffer pass',
      colorAttachments: [
        {
          view: this.gbufNormView!,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
        },
        {
          view: this.gbufUvView!,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
        },
        {
          view: this.gbufDepthValView!,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: -1, g: 0, b: 0, a: 0 },
        },
      ],
      depthStencilAttachment: {
        view: this.gbufHwDepthView!,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
        depthClearValue: 1.0,
      },
    });
    if (this.gbufferDraws.length > 0) {
      gp.setPipeline(this.gbufPipeline);
      gp.setBindGroup(0, this.uniformBg);
      for (let i = 0; i < this.gbufferDraws.length; i++) {
        const d = this.gbufferDraws[i];
        gp.draw(d.vertexCount, 1, d.firstVertex, d.meshIndex);
      }
    }
    if (rasterOnly) {
      if (this.boxIndices.length > 0) {
        gp.setPipeline(this.gbufBoxPipeline);
        gp.setBindGroup(0, this.uniformBg);
        for (let i = 0; i < this.boxIndices.length; i++) {
          gp.draw(60, 1, 0, this.boxIndices[i]);
        }
      }
      if (this.sphereIndices.length > 0) {
        gp.setPipeline(this.gbufSpherePipeline);
        gp.setBindGroup(0, this.uniformBg);
        for (let i = 0; i < this.sphereIndices.length; i++) {
          gp.draw(2304, 1, 0, this.sphereIndices[i]);
        }
      }
      if (opts.showRoom) {
        gp.setPipeline(this.gbufRoomPipeline);
        gp.setBindGroup(0, this.uniformBg);
        gp.draw(432, 1, 0, 0);
      }
      if (Math.round(scene) === 1) {
        gp.setPipeline(this.gbufSwarmPipeline);
        gp.setBindGroup(0, this.uniformBg);
        gp.draw(1152, 9, 0, 0);
      }
      if (this.lightCount > 0) {
        gp.setPipeline(this.gbufFixturePipeline);
        gp.setBindGroup(0, this.uniformBg);
        gp.draw(1728, this.lightCount, 0, 0);
      }
    }
    gp.end();

    if (ssaoEnabled || volActive) {
      const grp = enc.beginRenderPass({
        label: 'gbuffer resolve pass',
        colorAttachments: [
          {
            view: this.sceneNormView!,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
          },
          {
            view: this.sceneDepthView!,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: -1, g: 0, b: 0, a: 0 },
          },
        ],
      });
      grp.setPipeline(this.gbufResolvePipeline);
      grp.setBindGroup(0, this.uniformBg);
      grp.setBindGroup(1, this.gbufResolveBg!);
      grp.draw(3, 1);
      grp.end();
    }

    if (ssaoEnabled) {
      const sp = enc.beginRenderPass({
        label: 'ssao pass',
        colorAttachments: [
          {
            view: this.ssaoViewA!,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 1, g: 1, b: 1, a: 1 },
          },
        ],
      });
      sp.setPipeline(this.ssaoPipeline);
      sp.setBindGroup(0, this.uniformBg);
      sp.setBindGroup(1, this.ssaoBg!);
      sp.draw(3, 1);
      sp.end();

      const bhp = enc.beginRenderPass({
        label: 'ssao blur h pass',
        colorAttachments: [
          {
            view: this.ssaoViewB!,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 1, g: 1, b: 1, a: 1 },
          },
        ],
      });
      bhp.setPipeline(this.ssaoBlurHPipeline);
      bhp.setBindGroup(0, this.uniformBg);
      bhp.setBindGroup(1, this.ssaoBlurHBg!);
      bhp.draw(3, 1);
      bhp.end();

      const bvp = enc.beginRenderPass({
        label: 'ssao blur v pass',
        colorAttachments: [
          {
            view: this.ssaoViewA!,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 1, g: 1, b: 1, a: 1 },
          },
        ],
      });
      bvp.setPipeline(this.ssaoBlurVPipeline);
      bvp.setBindGroup(0, this.uniformBg);
      bvp.setBindGroup(1, this.ssaoBlurVBg!);
      bvp.draw(3, 1);
      bvp.end();
    }

    if (rasterOnly && shadowSliceCount > 0) {
      for (let s = 0; s < shadowSliceCount; s++) {
        const sp = enc.beginRenderPass({
          label: `shadow slice ${s}`,
          colorAttachments: [],
          depthStencilAttachment: {
            view: this.shadowLayerViews[s],
            depthLoadOp: 'clear',
            depthStoreOp: 'store',
            depthClearValue: 1.0,
          },
        });
        sp.setBindGroup(0, this.uniformBg);
        sp.setBindGroup(1, this.shadowViewBg, [s * SHADOW_VIEW_STRIDE]);

        if (this.gbufferDraws.length > 0) {
          sp.setPipeline(this.shadowMeshPipeline);
          for (let i = 0; i < this.gbufferDraws.length; i++) {
            const d = this.gbufferDraws[i];
            sp.draw(d.vertexCount, 1, d.firstVertex, d.meshIndex);
          }
        }
        if (this.boxIndices.length > 0) {
          sp.setPipeline(this.shadowBoxPipeline);
          for (let i = 0; i < this.boxIndices.length; i++) {
            sp.draw(60, 1, 0, this.boxIndices[i]);
          }
        }
        if (this.sphereIndices.length > 0) {
          sp.setPipeline(this.shadowSpherePipeline);
          for (let i = 0; i < this.sphereIndices.length; i++) {
            sp.draw(2304, 1, 0, this.sphereIndices[i]);
          }
        }
        if (opts.showRoom) {
          sp.setPipeline(this.shadowRoomPipeline);
          sp.draw(432, 1, 0, 0);
        }
        if (Math.round(scene) === 1) {
          sp.setPipeline(this.shadowSwarmPipeline);
          sp.draw(1152, 9, 0, 0);
        }
        sp.end();
      }
    }

    if (volActive) {
      const vp = enc.beginRenderPass({
        label: 'volumetric pass',
        colorAttachments: [
          {
            view: this.volView!,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
      });
      vp.setPipeline(this.volPipeline);
      vp.setBindGroup(0, this.uniformBg);
      vp.setBindGroup(1, this.volBg!);
      vp.setBindGroup(2, this.shadowSampleBg);
      vp.draw(3, 1);
      vp.end();
    }

    const rp = enc.beginRenderPass({
      label: 'image pass',
      colorAttachments: [
        {
          view: this.currColorView!,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: -1 },
        },
      ],
    });
    rp.setPipeline(this.pipeline);
    rp.setBindGroup(0, this.uniformBg);
    rp.setBindGroup(1, this.imageBgs![this.displayParity]);
    rp.setBindGroup(2, this.shadowSampleBg);
    rp.draw(3, 1);
    rp.end();

    const writeHistIdx = this.taaParity;
    const tp = enc.beginRenderPass({
      label: 'taa pass',
      colorAttachments: [
        {
          view: target,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
        {
          view: this.taaHistViews![writeHistIdx],
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: -1 },
        },
      ],
    });
    tp.setPipeline(this.taaPipeline);
    tp.setBindGroup(0, this.uniformBg);
    tp.setBindGroup(1, this.taaBgs![writeHistIdx]);
    tp.draw(3, 1);
    tp.end();

    device.queue.submit([enc.finish()]);

    const [r, u, f] = cam.basis();
    this.prevCam = {
      pos: [cam.pos[0], cam.pos[1], cam.pos[2]],
      right: [r[0], r[1], r[2]],
      up: [u[0], u[1], u[2]],
      forward: [f[0], f[1], f[2]],
      animTime,
      historyValid: taaEnabled,
    };
    this.taaHistoryValid = taaEnabled;
    this.taaParity = this.taaParity === 0 ? 1 : 0;
    this.frameIndex += 1;

    return cascadePassesToRun > 0;
  }

  destroy(): void {
    this.gbufNormTex?.destroy();
    this.gbufUvTex?.destroy();
    this.gbufDepthValTex?.destroy();
    this.gbufHwDepthTex?.destroy();
    this.sceneNormTex?.destroy();
    this.sceneDepthTex?.destroy();
    this.ssaoTexA?.destroy();
    this.ssaoTexB?.destroy();
    this.volTex?.destroy();
    this.currColorTex?.destroy();
    if (this.taaHistTextures) {
      this.taaHistTextures[0].destroy();
      this.taaHistTextures[1].destroy();
    }
    this.shadowTex.destroy();
    this.shadowLightsBuf.destroy();
    this.shadowSlicesBuf.destroy();
    this.shadowViewUniformBuf.destroy();
    this.uniformBuf.destroy();
    this.meshesBuf.destroy();
    this.bvhNodesBuf.destroy();
    this.trisBuf.destroy();
    this.lightsBuf.destroy();
    this.tlasBuf.destroy();
    this.capsulesBuf.destroy();
    this.pbrTextures.destroy();
    this.cascades.destroy();
  }
}

export async function renderSnapshotBlob(
  device: GPUDevice,
  cam: Camera,
  meshes: SceneMesh[],
  lights: SceneLight[],
  width: number,
  height: number,
  animTime: number,
  cameraMode: number,
  scene: number,
  roomScale: number,
  showRoom: boolean,
  quality: QualityPreset,
  walls: RoomWallsState,
  warmupFrames = 60,
  pbrTextureLayers?: readonly Uint8Array[],
  radianceVolume?: RadianceVolumeState,
  volumetric?: VolumetricState,
  ssaoEnabled = true,
  ssaoIntensity = 0.75,
  rasterOnly = false,
  ibl?: IblState,
  shadowResolution = 512,
  studioMask = 0,
): Promise<Blob> {
  const format: GPUTextureFormat = 'rgba8unorm-srgb';
  const target = device.createTexture({
    label: 'offscreen snapshot',
    size: [width, height, 1],
    format,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const view = target.createView();
  const offscreen = await Renderer.create(device, format, false);

  try {
    const baseCount = offscreen.pbrTextures.getLayers().length;
    if (pbrTextureLayers && pbrTextureLayers.length > baseCount) {
      for (let i = baseCount; i < pbrTextureLayers.length; i++) {
        offscreen.pbrTextures.addLayer(pbrTextureLayers[i]);
      }
    }
    offscreen.syncSceneMeshes(device, meshes, true);
    offscreen.syncLights(device, lights);
    offscreen.render(device, view, cam, width, height, animTime, cameraMode, scene, -1, {
      lightingMode: 'baked',
      intervalN: 1,
      pendingBakePasses: Math.max(1, warmupFrames),
      roomScale,
      showRoom,
      quality,
      walls,
      debugCascadeBounds: false,
      radianceVolume,
      taaEnabled: false,
      softShadows: false,
      volumetric,
      ssaoEnabled,
      ssaoIntensity,
      rasterOnly,
      ibl,
      shadowResolution,
      studioMask,
    });

    const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
    const readBuf = device.createBuffer({
      label: 'snapshot readback',
      size: bytesPerRow * height,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    try {
      const enc = device.createCommandEncoder({ label: 'snapshot copy' });
      enc.copyTextureToBuffer(
        { texture: target },
        { buffer: readBuf, bytesPerRow },
        [width, height, 1],
      );
      device.queue.submit([enc.finish()]);

      await readBuf.mapAsync(GPUMapMode.READ);
      const mapped = new Uint8Array(readBuf.getMappedRange());
      const pixels = new Uint8ClampedArray(width * height * 4);
      for (let row = 0; row < height; row++) {
        const srcStart = row * bytesPerRow;
        const dstStart = row * width * 4;
        pixels.set(mapped.subarray(srcStart, srcStart + width * 4), dstStart);
      }
      readBuf.unmap();

      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext('2d');
      if (!ctx) throw new Error('2D context unavailable for PNG export');
      ctx.putImageData(new ImageData(pixels, width, height), 0, 0);

      return await new Promise<Blob>((resolve, reject) => {
        canvas.toBlob((blob) => {
          if (blob) resolve(blob);
          else reject(new Error('Failed to encode PNG'));
        }, 'image/png');
      });
    } finally {
      readBuf.destroy();
    }
  } finally {
    offscreen.destroy();
    target.destroy();
  }
}
