import { cascades3dSource, cascadesSource, probeGridSource, proxyAtlasSource, wallAtlasSource } from './shaders';
import {
  MAX_PROXY_SLOTS,
  MAX_WALL_ATLAS_SLOTS,
  PROXY_ATLAS_H,
  PROXY_ATLAS_W,
  PROXY_TILE_SIZE,
  WALL_ATLAS_H,
  WALL_ATLAS_TILE_SIZE,
  WALL_ATLAS_W,
} from './sceneMeshes';

export const ATLAS_W = 1280;
export const ATLAS_H = 256;
export const NUM_CASCADES = 6;

export const PROBE_GRID_COUNT = 24 * 12 * 24; // 6912 probes
export const PROBE_SH_BYTES = 80; // 5 x vec4f per probe (sh_r, sh_g, sh_b, probe_info, reloc)

export const RC3D_LEVEL_COUNTS = [110592, 55296, 27648, 18432] as const;
export const RC3D_TOTAL_TEXELS = 211968;
export const RC3D_LOCAL_TEXELS = 110592;

const MAX_PASS_OFFSETS = 128;
const PASS_STRIDE = 256;

function layerView(tex: GPUTexture, layer: number): GPUTextureView {
  return tex.createView({
    dimension: '2d',
    baseArrayLayer: layer,
    arrayLayerCount: 1,
  });
}

export async function assertShaderCompiled(
  module: GPUShaderModule,
  label: string,
): Promise<void> {
  if (typeof module.getCompilationInfo !== 'function') return;
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === 'error');
  if (errors.length > 0) {
    const details = errors
      .map((e) => `line ${e.lineNum}:${e.linePos} ${e.message}`)
      .join('\n');
    throw new Error(`WGSL compilation error in ${label}:\n${details}`);
  }
}

export class CascadeResources {
  readonly pipeline: GPUComputePipeline;
  readonly probeGridPipeline: GPUComputePipeline;
  readonly wallAtlasPipeline: GPUComputePipeline;
  readonly proxyAtlasPipeline: GPUComputePipeline;
  readonly cascade3dPipeline: GPUComputePipeline;
  readonly cascade3dFinalizePipeline: GPUComputePipeline;
  readonly atlases: [GPUTexture, GPUTexture];
  readonly cascade0Views: [GPUTextureView, GPUTextureView];
  readonly probeGridBuffers: [GPUBuffer, GPUBuffer];
  readonly wallC0Textures: [GPUTexture, GPUTexture];
  readonly wallC0Views: [GPUTextureView, GPUTextureView];
  readonly wallPyramidTextures: GPUTexture[];
  readonly wallPyramidViews: GPUTextureView[];
  readonly wallFacesBuf: GPUBuffer;
  readonly proxyC0Textures: [GPUTexture, GPUTexture];
  readonly proxyC0Views: [GPUTextureView, GPUTextureView];
  readonly proxyPyramidTextures: GPUTexture[];
  readonly proxyPyramidViews: GPUTextureView[];
  readonly proxyFacesBuf: GPUBuffer;
  readonly rc3dDataBuf: GPUBuffer;
  private readonly passParamBuf: GPUBuffer;
  private readonly bindGroups: [GPUBindGroup[], GPUBindGroup[]];
  private readonly probeGridBgs: [GPUBindGroup, GPUBindGroup];
  private readonly wallCascadeBgs: [GPUBindGroup[], GPUBindGroup[]];
  private readonly proxyCascadeBgs: [GPUBindGroup[], GPUBindGroup[]];
  private readonly rc3dBgs: [GPUBindGroup[], GPUBindGroup[]];
  private readonly paramBuffers: GPUBuffer[];
  private readonly wallParamBuffers: GPUBuffer[];
  private readonly proxyParamBuffers: GPUBuffer[];
  private readonly rc3dParamBuffers: GPUBuffer[];
  private lastWallFaceCount = -1;
  private lastProxyFaceCount = -1;

  private constructor(
    pipeline: GPUComputePipeline,
    probeGridPipeline: GPUComputePipeline,
    wallAtlasPipeline: GPUComputePipeline,
    proxyAtlasPipeline: GPUComputePipeline,
    cascade3dPipeline: GPUComputePipeline,
    cascade3dFinalizePipeline: GPUComputePipeline,
    atlases: [GPUTexture, GPUTexture],
    cascade0Views: [GPUTextureView, GPUTextureView],
    probeGridBuffers: [GPUBuffer, GPUBuffer],
    wallC0Textures: [GPUTexture, GPUTexture],
    wallC0Views: [GPUTextureView, GPUTextureView],
    wallPyramidTextures: GPUTexture[],
    wallPyramidViews: GPUTextureView[],
    wallFacesBuf: GPUBuffer,
    proxyC0Textures: [GPUTexture, GPUTexture],
    proxyC0Views: [GPUTextureView, GPUTextureView],
    proxyPyramidTextures: GPUTexture[],
    proxyPyramidViews: GPUTextureView[],
    proxyFacesBuf: GPUBuffer,
    rc3dDataBuf: GPUBuffer,
    passParamBuf: GPUBuffer,
    bindGroups: [GPUBindGroup[], GPUBindGroup[]],
    probeGridBgs: [GPUBindGroup, GPUBindGroup],
    wallCascadeBgs: [GPUBindGroup[], GPUBindGroup[]],
    proxyCascadeBgs: [GPUBindGroup[], GPUBindGroup[]],
    rc3dBgs: [GPUBindGroup[], GPUBindGroup[]],
    paramBuffers: GPUBuffer[],
    wallParamBuffers: GPUBuffer[],
    proxyParamBuffers: GPUBuffer[],
    rc3dParamBuffers: GPUBuffer[],
  ) {
    this.pipeline = pipeline;
    this.probeGridPipeline = probeGridPipeline;
    this.wallAtlasPipeline = wallAtlasPipeline;
    this.proxyAtlasPipeline = proxyAtlasPipeline;
    this.cascade3dPipeline = cascade3dPipeline;
    this.cascade3dFinalizePipeline = cascade3dFinalizePipeline;
    this.atlases = atlases;
    this.cascade0Views = cascade0Views;
    this.probeGridBuffers = probeGridBuffers;
    this.wallC0Textures = wallC0Textures;
    this.wallC0Views = wallC0Views;
    this.wallPyramidTextures = wallPyramidTextures;
    this.wallPyramidViews = wallPyramidViews;
    this.wallFacesBuf = wallFacesBuf;
    this.proxyC0Textures = proxyC0Textures;
    this.proxyC0Views = proxyC0Views;
    this.proxyPyramidTextures = proxyPyramidTextures;
    this.proxyPyramidViews = proxyPyramidViews;
    this.proxyFacesBuf = proxyFacesBuf;
    this.rc3dDataBuf = rc3dDataBuf;
    this.passParamBuf = passParamBuf;
    this.bindGroups = bindGroups;
    this.probeGridBgs = probeGridBgs;
    this.wallCascadeBgs = wallCascadeBgs;
    this.proxyCascadeBgs = proxyCascadeBgs;
    this.rc3dBgs = rc3dBgs;
    this.paramBuffers = paramBuffers;
    this.wallParamBuffers = wallParamBuffers;
    this.proxyParamBuffers = proxyParamBuffers;
    this.rc3dParamBuffers = rc3dParamBuffers;
  }

  static async create(
    device: GPUDevice,
    uniformLayout: GPUBindGroupLayout,
  ): Promise<CascadeResources> {
    const makeAtlas = (label: string): GPUTexture =>
      device.createTexture({
        label,
        size: [ATLAS_W, ATLAS_H, NUM_CASCADES],
        mipLevelCount: 1,
        sampleCount: 1,
        dimension: '2d',
        format: 'rgba16float',
        usage:
          GPUTextureUsage.STORAGE_BINDING |
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_SRC,
      });

    const atlases: [GPUTexture, GPUTexture] = [
      makeAtlas('cascade atlas 0'),
      makeAtlas('cascade atlas 1'),
    ];

    const views: [GPUTextureView[], GPUTextureView[]] = [
      Array.from({ length: NUM_CASCADES }, (_, l) => layerView(atlases[0], l)),
      Array.from({ length: NUM_CASCADES }, (_, l) => layerView(atlases[1], l)),
    ];

    const cascade0Views: [GPUTextureView, GPUTextureView] = [
      layerView(atlases[0], 0),
      layerView(atlases[1], 0),
    ];

    // 2D Surface Radiance Cascades for Custom/Mesh Walls (6 levels: C = 5 -> 0, 2048x1536 rgba16float)
    const makeWallTex = (label: string): GPUTexture =>
      device.createTexture({
        label,
        size: [WALL_ATLAS_W, WALL_ATLAS_H, 1],
        mipLevelCount: 1,
        sampleCount: 1,
        dimension: '2d',
        format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      });

    const wallC0Textures: [GPUTexture, GPUTexture] = [
      makeWallTex('wall cascade c0 0'),
      makeWallTex('wall cascade c0 1'),
    ];
    const wallC0Views: [GPUTextureView, GPUTextureView] = [
      wallC0Textures[0].createView(),
      wallC0Textures[1].createView(),
    ];

    const wallPyramidTextures: GPUTexture[] = Array.from(
      { length: NUM_CASCADES - 1 },
      (_, idx) => makeWallTex(`wall cascade c${idx + 1}`),
    );
    const wallPyramidViews: GPUTextureView[] = wallPyramidTextures.map((t) =>
      t.createView(),
    );

    const bgl = device.createBindGroupLayout({
      label: 'cascade bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: {
            access: 'write-only',
            format: 'rgba16float',
            viewDimension: '2d',
          },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          sampler: { type: 'filtering' },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: 'uniform',
            hasDynamicOffset: false,
          },
        },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
      ],
    });

    const shader = device.createShaderModule({
      label: 'cascades',
      code: cascadesSource(),
    });
    await assertShaderCompiled(shader, 'cascades.wgsl');

    const layout = device.createPipelineLayout({
      label: 'cascade pl',
      bindGroupLayouts: [uniformLayout, bgl],
    });

    const pipeline = await device.createComputePipelineAsync({
      label: 'cascade pipeline',
      layout,
      compute: {
        module: shader,
        entryPoint: 'cascade_main',
      },
    });

    const sampler = device.createSampler({
      label: 'cascade bilinear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      magFilter: 'linear',
      minFilter: 'linear',
    });

    const paramBuffers: GPUBuffer[] = Array.from({ length: NUM_CASCADES }, (_, c) => {
      const buf = device.createBuffer({
        label: `cascade params ${c}`,
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(buf, 0, new Uint32Array([c, 0, 0, 0]));
      return buf;
    });

    const makeBindGroups = (parity: 0 | 1): GPUBindGroup[] =>
      Array.from({ length: NUM_CASCADES }, (_, c) => {
        const parent =
          c + 1 < NUM_CASCADES ? views[parity][c + 1] : views[1 - parity][0];
        return device.createBindGroup({
          label: `cascade bg p${parity} c${c}`,
          layout: bgl,
          entries: [
            { binding: 0, resource: views[parity][c] },
            { binding: 1, resource: parent },
            { binding: 2, resource: views[1 - parity][0] },
            { binding: 3, resource: sampler },
            { binding: 4, resource: { buffer: paramBuffers[c] } },
            { binding: 5, resource: wallC0Views[1 - parity] },
          ],
        });
      });

    const bindGroups: [GPUBindGroup[], GPUBindGroup[]] = [
      makeBindGroups(0),
      makeBindGroups(1),
    ];

    // Dynamic pass offset uniform buffer (128 x 256B = 32768B) for PG_PASS
    const passParamBuf = device.createBuffer({
      label: 'gi pass param offsets',
      size: MAX_PASS_OFFSETS * PASS_STRIDE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const passInit = new Uint32Array((MAX_PASS_OFFSETS * PASS_STRIDE) / 4);
    for (let i = 0; i < MAX_PASS_OFFSETS; i++) {
      passInit[i * (PASS_STRIDE / 4)] = i;
    }
    device.queue.writeBuffer(passParamBuf, 0, passInit);

    // 3D SH Probe Grid ping-pong resources (80B per probe with reloc)
    const makeProbeBuf = (p: number): GPUBuffer =>
      device.createBuffer({
        label: `3d sh probe grid ${p}`,
        size: PROBE_GRID_COUNT * PROBE_SH_BYTES,
        usage: GPUBufferUsage.STORAGE,
      });
    const probeGridBuffers: [GPUBuffer, GPUBuffer] = [makeProbeBuf(0), makeProbeBuf(1)];

    const pgBgl = device.createBindGroupLayout({
      label: 'probe grid bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          sampler: { type: 'filtering' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: 'storage',
            hasDynamicOffset: false,
          },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: 'read-only-storage',
            hasDynamicOffset: false,
          },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: 'uniform',
            hasDynamicOffset: true,
            minBindingSize: 16,
          },
        },
      ],
    });

    const pgShader = device.createShaderModule({
      label: 'probe grid',
      code: probeGridSource(),
    });
    await assertShaderCompiled(pgShader, 'probe_grid.wgsl');

    const probeGridPipeline = await device.createComputePipelineAsync({
      label: 'probe grid pipeline',
      layout: device.createPipelineLayout({
        label: 'probe grid pl',
        bindGroupLayouts: [uniformLayout, pgBgl],
      }),
      compute: {
        module: pgShader,
        entryPoint: 'probe_grid_main',
      },
    });

    const probeGridBgs: [GPUBindGroup, GPUBindGroup] = [0, 1].map((p) =>
      device.createBindGroup({
        label: `probe grid bg ${p}`,
        layout: pgBgl,
        entries: [
          { binding: 0, resource: cascade0Views[p] },
          { binding: 1, resource: sampler },
          { binding: 2, resource: { buffer: probeGridBuffers[p] } },
          { binding: 3, resource: { buffer: probeGridBuffers[1 - p] } },
          { binding: 4, resource: { buffer: passParamBuf, offset: 0, size: 16 } },
        ],
      }),
    ) as [GPUBindGroup, GPUBindGroup];

    const wallFacesBuf = device.createBuffer({
      label: 'wall surface faces',
      size: MAX_WALL_ATLAS_SLOTS * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    const wallParamBuffers: GPUBuffer[] = Array.from({ length: NUM_CASCADES }, (_, c) => {
      const buf = device.createBuffer({
        label: `wall cascade params ${c}`,
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(buf, 0, new Uint32Array([c, 0, 0, 0]));
      return buf;
    });

    const waBgl = device.createBindGroupLayout({
      label: 'wall atlas bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: {
            access: 'write-only',
            format: 'rgba16float',
            viewDimension: '2d',
          },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          sampler: { type: 'filtering' },
        },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: 'read-only-storage',
            hasDynamicOffset: false,
          },
        },
        {
          binding: 6,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: 'read-only-storage',
            hasDynamicOffset: false,
          },
        },
        {
          binding: 7,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: 'uniform',
            hasDynamicOffset: false,
          },
        },
      ],
    });

    const waShader = device.createShaderModule({
      label: 'wall atlas',
      code: wallAtlasSource(),
    });
    await assertShaderCompiled(waShader, 'wall_atlas.wgsl');

    const wallAtlasPipeline = await device.createComputePipelineAsync({
      label: 'wall atlas pipeline',
      layout: device.createPipelineLayout({
        label: 'wall atlas pl',
        bindGroupLayouts: [uniformLayout, waBgl],
      }),
      compute: {
        module: waShader,
        entryPoint: 'wall_atlas_main',
      },
    });

    const makeWallCascadeBgs = (parity: 0 | 1): GPUBindGroup[] =>
      Array.from({ length: NUM_CASCADES }, (_, c) => {
        const wallOut = c === 0 ? wallC0Views[parity] : wallPyramidViews[c - 1];
        const wallParent =
          c + 1 < NUM_CASCADES ? wallPyramidViews[c] : wallC0Views[1 - parity];
        return device.createBindGroup({
          label: `wall cascade bg p${parity} c${c}`,
          layout: waBgl,
          entries: [
            { binding: 0, resource: wallOut },
            { binding: 1, resource: wallParent },
            { binding: 2, resource: wallC0Views[1 - parity] },
            { binding: 3, resource: cascade0Views[parity] },
            { binding: 4, resource: sampler },
            { binding: 5, resource: { buffer: probeGridBuffers[parity] } },
            { binding: 6, resource: { buffer: wallFacesBuf } },
            { binding: 7, resource: { buffer: wallParamBuffers[c] } },
          ],
        });
      });

    const wallCascadeBgs: [GPUBindGroup[], GPUBindGroup[]] = [
      makeWallCascadeBgs(0),
      makeWallCascadeBgs(1),
    ];

    // 2D Surface Radiance Cascades for Static Diffuse Mesh Proxy Boxes (6 levels: C = 5 -> 0, 64x64 per face on 1536x1024 rgba16float)
    const makeProxyTex = (label: string): GPUTexture =>
      device.createTexture({
        label,
        size: [PROXY_ATLAS_W, PROXY_ATLAS_H, 1],
        mipLevelCount: 1,
        sampleCount: 1,
        dimension: '2d',
        format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      });

    const proxyC0Textures: [GPUTexture, GPUTexture] = [
      makeProxyTex('proxy cascade c0 0'),
      makeProxyTex('proxy cascade c0 1'),
    ];
    const proxyC0Views: [GPUTextureView, GPUTextureView] = [
      proxyC0Textures[0].createView(),
      proxyC0Textures[1].createView(),
    ];

    const proxyPyramidTextures: GPUTexture[] = Array.from(
      { length: NUM_CASCADES - 1 },
      (_, idx) => makeProxyTex(`proxy cascade c${idx + 1}`),
    );
    const proxyPyramidViews: GPUTextureView[] = proxyPyramidTextures.map((t) =>
      t.createView(),
    );

    const proxyFacesBuf = device.createBuffer({
      label: 'proxy surface faces',
      size: MAX_PROXY_SLOTS * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    const proxyParamBuffers: GPUBuffer[] = Array.from({ length: NUM_CASCADES }, (_, c) => {
      const buf = device.createBuffer({
        label: `proxy cascade params ${c}`,
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(buf, 0, new Uint32Array([c, 0, 0, 0]));
      return buf;
    });

    const paBgl = device.createBindGroupLayout({
      label: 'proxy atlas bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: {
            access: 'write-only',
            format: 'rgba16float',
            viewDimension: '2d',
          },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          texture: {
            sampleType: 'float',
            viewDimension: '2d',
            multisampled: false,
          },
        },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          sampler: { type: 'filtering' },
        },
        {
          binding: 6,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: 'read-only-storage',
            hasDynamicOffset: false,
          },
        },
        {
          binding: 7,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: 'read-only-storage',
            hasDynamicOffset: false,
          },
        },
        {
          binding: 8,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: 'uniform',
            hasDynamicOffset: false,
          },
        },
      ],
    });

    const paShader = device.createShaderModule({
      label: 'proxy atlas',
      code: proxyAtlasSource(),
    });
    await assertShaderCompiled(paShader, 'proxy_atlas.wgsl');

    const proxyAtlasPipeline = await device.createComputePipelineAsync({
      label: 'proxy atlas pipeline',
      layout: device.createPipelineLayout({
        label: 'proxy atlas pl',
        bindGroupLayouts: [uniformLayout, paBgl],
      }),
      compute: {
        module: paShader,
        entryPoint: 'proxy_atlas_main',
      },
    });

    const makeProxyCascadeBgs = (parity: 0 | 1): GPUBindGroup[] =>
      Array.from({ length: NUM_CASCADES }, (_, c) => {
        const proxyOut = c === 0 ? proxyC0Views[parity] : proxyPyramidViews[c - 1];
        const proxyParent =
          c + 1 < NUM_CASCADES ? proxyPyramidViews[c] : proxyC0Views[1 - parity];
        return device.createBindGroup({
          label: `proxy cascade bg p${parity} c${c}`,
          layout: paBgl,
          entries: [
            { binding: 0, resource: proxyOut },
            { binding: 1, resource: proxyParent },
            { binding: 2, resource: proxyC0Views[1 - parity] },
            { binding: 3, resource: cascade0Views[parity] },
            { binding: 4, resource: wallC0Views[parity] },
            { binding: 5, resource: sampler },
            { binding: 6, resource: { buffer: probeGridBuffers[parity] } },
            { binding: 7, resource: { buffer: proxyFacesBuf } },
            { binding: 8, resource: { buffer: proxyParamBuffers[c] } },
          ],
        });
      });

    const proxyCascadeBgs: [GPUBindGroup[], GPUBindGroup[]] = [
      makeProxyCascadeBgs(0),
      makeProxyCascadeBgs(1),
    ];

    // 4-Level 3D Radiance Cascades buffers & pipelines (cascades_3d.wgsl)
    // Combined buffer: [0..RC3D_TOTAL_TEXELS) radiance + [RC3D_TOTAL_TEXELS..+RC3D_LOCAL_TEXELS) c0 hit/normal data
    // Keeps total compute-stage storage buffers at 5 (group 0) + 3 (group 1) = 8 (WebGPU minimum guarantee).
    const rc3dDataBuf = device.createBuffer({
      label: '3d cascades data',
      size: (RC3D_TOTAL_TEXELS + RC3D_LOCAL_TEXELS) * 16,
      usage: GPUBufferUsage.STORAGE,
    });
    const rc3dParamBuffers: GPUBuffer[] = Array.from({ length: 4 }, (_, c) => {
      const buf = device.createBuffer({
        label: `rc3d level params ${c}`,
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(buf, 0, new Uint32Array([c, 0, 0, 0]));
      return buf;
    });

    const rc3dBgl = device.createBindGroupLayout({
      label: 'rc3d bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'storage', hasDynamicOffset: false },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'storage', hasDynamicOffset: false },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'read-only-storage', hasDynamicOffset: false },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform', hasDynamicOffset: false },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 },
        },
      ],
    });

    const rc3dShader = device.createShaderModule({
      label: 'cascades 3d',
      code: cascades3dSource(),
    });
    await assertShaderCompiled(rc3dShader, 'cascades_3d.wgsl');

    const rc3dPl = device.createPipelineLayout({
      label: 'rc3d pl',
      bindGroupLayouts: [uniformLayout, rc3dBgl],
    });

    const cascade3dPipeline = await device.createComputePipelineAsync({
      label: 'cascade 3d main pipeline',
      layout: rc3dPl,
      compute: {
        module: rc3dShader,
        entryPoint: 'cascade3d_main',
      },
    });

    const cascade3dFinalizePipeline = await device.createComputePipelineAsync({
      label: 'cascade 3d finalize pipeline',
      layout: rc3dPl,
      compute: {
        module: rc3dShader,
        entryPoint: 'cascade3d_finalize',
      },
    });

    const makeRc3dBgs = (parity: 0 | 1): GPUBindGroup[] =>
      Array.from({ length: 4 }, (_, c) =>
        device.createBindGroup({
          label: `rc3d bg p${parity} c${c}`,
          layout: rc3dBgl,
          entries: [
            { binding: 0, resource: { buffer: rc3dDataBuf } },
            { binding: 1, resource: { buffer: probeGridBuffers[parity] } },
            { binding: 2, resource: { buffer: probeGridBuffers[1 - parity] } },
            { binding: 3, resource: { buffer: rc3dParamBuffers[c] } },
            { binding: 4, resource: { buffer: passParamBuf, offset: 0, size: 16 } },
          ],
        }),
      );

    const rc3dBgs: [GPUBindGroup[], GPUBindGroup[]] = [makeRc3dBgs(0), makeRc3dBgs(1)];

    return new CascadeResources(
      pipeline,
      probeGridPipeline,
      wallAtlasPipeline,
      proxyAtlasPipeline,
      cascade3dPipeline,
      cascade3dFinalizePipeline,
      atlases,
      cascade0Views,
      probeGridBuffers,
      wallC0Textures,
      wallC0Views,
      wallPyramidTextures,
      wallPyramidViews,
      wallFacesBuf,
      proxyC0Textures,
      proxyC0Views,
      proxyPyramidTextures,
      proxyPyramidViews,
      proxyFacesBuf,
      rc3dDataBuf,
      passParamBuf,
      bindGroups,
      probeGridBgs,
      wallCascadeBgs,
      proxyCascadeBgs,
      rc3dBgs,
      paramBuffers,
      wallParamBuffers,
      proxyParamBuffers,
      rc3dParamBuffers,
    );
  }

  updateWallFaces(device: GPUDevice, wallFacesBuf: ArrayBuffer, wallFaceCount: number): void {
    device.queue.writeBuffer(this.wallFacesBuf, 0, wallFacesBuf);
    if (wallFaceCount !== this.lastWallFaceCount) {
      this.lastWallFaceCount = wallFaceCount;
      for (let c = 0; c < NUM_CASCADES; c++) {
        device.queue.writeBuffer(
          this.wallParamBuffers[c],
          0,
          new Uint32Array([c, wallFaceCount, 0, 0]),
        );
      }
    }
  }

  updateProxyFaces(device: GPUDevice, proxyFacesBuf: ArrayBuffer, proxyFaceCount: number): void {
    device.queue.writeBuffer(this.proxyFacesBuf, 0, proxyFacesBuf);
    if (proxyFaceCount !== this.lastProxyFaceCount) {
      this.lastProxyFaceCount = proxyFaceCount;
      for (let c = 0; c < NUM_CASCADES; c++) {
        device.queue.writeBuffer(
          this.proxyParamBuffers[c],
          0,
          new Uint32Array([c, proxyFaceCount, 0, 0]),
        );
      }
    }
  }

  encode(
    encoder: GPUCommandEncoder,
    uniformBg: GPUBindGroup,
    parity: 0 | 1,
    showRoom = true,
    wallFaceCount = 0,
    passInFrame = 0,
    use3dCascades = false,
    proxyFaceCount = 0,
  ): void {
    const dynOff = Math.min(passInFrame, MAX_PASS_OFFSETS - 1) * PASS_STRIDE;

    if (use3dCascades) {
      for (let c = 3; c >= 0; c--) {
        const pass = encoder.beginComputePass({ label: `cascade 3d pass ${c}` });
        pass.setPipeline(this.cascade3dPipeline);
        pass.setBindGroup(0, uniformBg);
        pass.setBindGroup(1, this.rc3dBgs[parity][c], [dynOff]);
        pass.dispatchWorkgroups(RC3D_LEVEL_COUNTS[c] / 64, 1, 1);
        pass.end();
      }
      const finPass = encoder.beginComputePass({ label: 'cascade 3d finalize pass' });
      finPass.setPipeline(this.cascade3dFinalizePipeline);
      finPass.setBindGroup(0, uniformBg);
      finPass.setBindGroup(1, this.rc3dBgs[parity][0], [dynOff]);
      finPass.dispatchWorkgroups(PROBE_GRID_COUNT / 64, 1, 1);
      finPass.end();
      return;
    }

    if (showRoom) {
      for (let c = NUM_CASCADES - 1; c >= 0; c--) {
        const pass = encoder.beginComputePass({ label: `cascade pass ${c}` });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, uniformBg);
        pass.setBindGroup(1, this.bindGroups[parity][c]);
        pass.dispatchWorkgroups(ATLAS_W / 8, ATLAS_H / 8, 1);
        pass.end();
      }
    }

    const pgPass = encoder.beginComputePass({ label: 'probe grid pass' });
    pgPass.setPipeline(this.probeGridPipeline);
    pgPass.setBindGroup(0, uniformBg);
    pgPass.setBindGroup(1, this.probeGridBgs[parity], [dynOff]);
    pgPass.dispatchWorkgroups(PROBE_GRID_COUNT / 64, 1, 1);
    pgPass.end();

    if (wallFaceCount > 0) {
      for (let c = NUM_CASCADES - 1; c >= 0; c--) {
        const waPass = encoder.beginComputePass({ label: `wall cascade pass ${c}` });
        waPass.setPipeline(this.wallAtlasPipeline);
        waPass.setBindGroup(0, uniformBg);
        waPass.setBindGroup(1, this.wallCascadeBgs[parity][c]);
        waPass.dispatchWorkgroups(
          WALL_ATLAS_TILE_SIZE / 8,
          WALL_ATLAS_TILE_SIZE / 8,
          wallFaceCount,
        );
        waPass.end();
      }
    }

    if (proxyFaceCount > 0) {
      for (let c = NUM_CASCADES - 1; c >= 0; c--) {
        const paPass = encoder.beginComputePass({ label: `proxy cascade pass ${c}` });
        paPass.setPipeline(this.proxyAtlasPipeline);
        paPass.setBindGroup(0, uniformBg);
        paPass.setBindGroup(1, this.proxyCascadeBgs[parity][c]);
        paPass.dispatchWorkgroups(
          PROXY_TILE_SIZE / 8,
          PROXY_TILE_SIZE / 8,
          proxyFaceCount,
        );
        paPass.end();
      }
    }
  }

  destroy(): void {
    this.atlases[0].destroy();
    this.atlases[1].destroy();
    this.probeGridBuffers[0].destroy();
    this.probeGridBuffers[1].destroy();
    this.wallC0Textures[0].destroy();
    this.wallC0Textures[1].destroy();
    for (const tex of this.wallPyramidTextures) {
      tex.destroy();
    }
    this.wallFacesBuf.destroy();
    this.proxyC0Textures[0].destroy();
    this.proxyC0Textures[1].destroy();
    for (const tex of this.proxyPyramidTextures) {
      tex.destroy();
    }
    this.proxyFacesBuf.destroy();
    this.rc3dDataBuf.destroy();
    this.passParamBuf.destroy();
    for (const buf of this.paramBuffers) {
      buf.destroy();
    }
    for (const buf of this.wallParamBuffers) {
      buf.destroy();
    }
    for (const buf of this.proxyParamBuffers) {
      buf.destroy();
    }
    for (const buf of this.rc3dParamBuffers) {
      buf.destroy();
    }
  }
}
