export const PBR_TEX_SIZE = 512;

export interface BuiltinTexturePreset {
  id: string;
  label: string;
  layer: number;
}

export const PROJECTOR_PRESETS: readonly BuiltinTexturePreset[] = [
  { id: 'disturb', label: 'Disturb (Caustics)', layer: 1 },
  { id: 'stained', label: 'Stained Window', layer: 2 },
  { id: 'mandala', label: 'Rose Mandala', layer: 3 },
  { id: 'blinds', label: 'Venetian Blinds', layer: 4 },
  { id: 'reticle', label: 'Sci-Fi Reticle', layer: 5 },
];

export const IBL_TEXTURE_PRESETS: readonly BuiltinTexturePreset[] = [
  { id: 'studio', label: 'Studio Softbox', layer: 6 },
  { id: 'cathedral', label: 'Cathedral Sunbeams', layer: 7 },
  { id: 'neon', label: 'Cyber Neon', layer: 8 },
  { id: 'sunset', label: 'Golden Sunset', layer: 9 },
];

export const BUILTIN_PBR_LAYER_COUNT = 10; // 0 = white, 1..5 = gobos, 6..9 = IBL maps

function clampByte(v: number): number {
  return Math.max(0, Math.min(255, Math.round(v * 255)));
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / Math.max(1e-6, e1 - e0)));
  return t * t * (3 - 2 * t);
}

function generateProceduralLayer(layerIdx: number): Uint8Array {
  const S = PBR_TEX_SIZE;
  const out = new Uint8Array(S * S * 4);

  for (let y = 0; y < S; y++) {
    const v = (y + 0.5) / S;
    for (let x = 0; x < S; x++) {
      const u = (x + 0.5) / S;
      const idx = (y * S + x) * 4;
      let r = 1.0;
      let g = 1.0;
      let b = 1.0;

      if (layerIdx === 1) {
        // Disturb (Caustics) — vibrant swirled Three.js spotlight disturb.jpg aesthetic
        const cx = u - 0.5;
        const cy = v - 0.5;
        const rad = Math.hypot(cx, cy) * 2.0;
        const ang = Math.atan2(cy, cx);
        const mask = 1.0 - smoothstep(0.72, 1.0, rad);
        const wx = u * 9.0 + Math.sin(v * 11.0 + ang * 2.0) * 0.85;
        const wy = v * 9.0 + Math.cos(u * 10.0 - rad * 4.0) * 0.85;
        const n1 = Math.sin(wx + Math.cos(wy * 1.4)) * 0.5 + 0.5;
        const n2 = Math.cos(wy * 1.3 - Math.sin(wx * 1.2)) * 0.5 + 0.5;
        const caustic = Math.pow(0.5 + 0.5 * Math.sin((n1 - n2) * 9.5 + rad * 5.0), 2.2);
        const swirl = 0.5 + 0.5 * Math.cos(ang * 4.0 + rad * 8.0);
        r = (0.18 + 0.85 * caustic + 0.35 * swirl * n1) * mask;
        g = (0.12 + 0.78 * n2 + 0.65 * caustic) * mask;
        b = (0.35 + 0.85 * (1.0 - n1) + 0.45 * caustic) * mask;
      } else if (layerIdx === 2) {
        // Stained Window — gothic cathedral rosette
        const cx = (u - 0.5) * 2.0;
        const cy = (v - 0.5) * 2.0;
        const rad = Math.hypot(cx, cy);
        const ang = Math.atan2(cy, cx);
        const mask = 1.0 - smoothstep(0.84, 0.98, rad);
        const sector = Math.floor(((ang + Math.PI) / (2 * Math.PI)) * 12.0);
        const ring = Math.floor(rad * 4.0);
        const angCell = Math.abs((((ang + Math.PI) / (2 * Math.PI)) * 12.0) % 1.0 - 0.5);
        const radCell = Math.abs((rad * 4.0) % 1.0 - 0.5);
        const lead = smoothstep(0.04, 0.09, angCell * Math.max(0.25, rad)) * smoothstep(0.05, 0.11, radCell);
        const pal = (sector + ring * 2) % 4;
        if (pal === 0) { r = 0.96; g = 0.16; b = 0.18; }
        else if (pal === 1) { r = 0.15; g = 0.48; b = 0.98; }
        else if (pal === 2) { r = 0.98; g = 0.76; b = 0.14; }
        else { r = 0.14; g = 0.86; b = 0.52; }
        const mullion = rad < 0.22 ? 1.0 : lead;
        r *= mask * mullion;
        g *= mask * mullion;
        b *= mask * mullion;
      } else if (layerIdx === 3) {
        // Rose Mandala — crisp concentric kaleidoscope
        const cx = (u - 0.5) * 2.0;
        const cy = (v - 0.5) * 2.0;
        const rad = Math.hypot(cx, cy);
        const ang = Math.atan2(cy, cx);
        const mask = 1.0 - smoothstep(0.76, 0.98, rad);
        const p1 = Math.pow(0.5 + 0.5 * Math.cos(ang * 8.0 + rad * 7.0), 1.6);
        const p2 = Math.pow(0.5 + 0.5 * Math.sin(ang * 16.0 - rad * 11.0), 2.0);
        const rings = 0.5 + 0.5 * Math.cos(rad * 22.0);
        const pat = Math.max(p1 * rings, p2 * 0.85);
        r = (0.35 + 0.65 * pat) * mask;
        g = (0.18 + 0.78 * p1 * (1.0 - 0.35 * rad)) * mask;
        b = (0.42 + 0.58 * p2) * mask;
      } else if (layerIdx === 4) {
        // Venetian Blinds — architectural angled slats
        const cx = (u - 0.5) * 2.0;
        const cy = (v - 0.5) * 2.0;
        const rad = Math.hypot(cx, cy);
        const mask = 1.0 - smoothstep(0.84, 0.99, rad);
        const coord = u * 0.35 + v * 0.94;
        const slat = smoothstep(0.32, 0.40, (coord * 11.0) % 1.0) * (1.0 - smoothstep(0.84, 0.92, (coord * 11.0) % 1.0));
        const warm = 0.92 + 0.08 * (1.0 - v);
        r = slat * 1.0 * warm * mask;
        g = slat * 0.95 * warm * mask;
        b = slat * 0.86 * mask;
      } else if (layerIdx === 5) {
        // Sci-Fi Reticle — cyan/amber HUD rings & hex optics
        const cx = (u - 0.5) * 2.0;
        const cy = (v - 0.5) * 2.0;
        const rad = Math.hypot(cx, cy);
        const ang = Math.atan2(cy, cx);
        const mask = 1.0 - smoothstep(0.85, 0.99, rad);
        const r1 = 1.0 - smoothstep(0.0, 0.035, Math.abs(rad - 0.34));
        const r2 = 1.0 - smoothstep(0.0, 0.03, Math.abs(rad - 0.64));
        const r3 = 1.0 - smoothstep(0.0, 0.04, Math.abs(rad - 0.82));
        const ticks = rad > 0.38 && rad < 0.78 ? smoothstep(0.82, 0.95, Math.cos(ang * 24.0)) : 0.0;
        const cross = (Math.abs(cx) < 0.018 || Math.abs(cy) < 0.018) && rad > 0.14 && rad < 0.82 ? 0.7 : 0.0;
        const cyan = Math.max(r1, Math.max(r3, cross));
        const amber = Math.max(r2, ticks);
        r = (0.04 + 0.12 * cyan + 1.0 * amber) * mask;
        g = (0.08 + 0.95 * cyan + 0.55 * amber) * mask;
        b = (0.12 + 1.0 * cyan + 0.1 * amber) * mask;
      } else if (layerIdx === 6) {
        // IBL: Studio Softbox (equirectangular u=azimuth, v=0 zenith -> v=1 nadir)
        const theta = u * Math.PI * 2.0;
        const phi = v * Math.PI;
        const dx = Math.cos(theta) * Math.sin(phi);
        const dy = Math.cos(phi);
        const dz = Math.sin(theta) * Math.sin(phi);
        // Dark neutral studio backdrop
        const floorFade = smoothstep(0.08, -0.35, dy);
        r = 0.07 - floorFade * 0.04;
        g = 0.075 - floorFade * 0.04;
        b = 0.085 - floorFade * 0.045;
        // Overhead warm softbox
        const topBox = smoothstep(0.55, 0.88, dy) * (1.0 - Math.min(1.0, Math.abs(dx) * 1.4));
        // Key right warm panel
        const keyDot = Math.max(0.0, dx * 0.72 + dy * 0.45 + dz * 0.52);
        const keyPanel = smoothstep(0.86, 0.94, keyDot);
        // Cool cyan rim strip on opposite side
        const rimDot = Math.max(0.0, -dx * 0.82 + dy * 0.25 - dz * 0.51);
        const rimPanel = smoothstep(0.89, 0.96, rimDot);
        r += topBox * 0.88 + keyPanel * 0.98 + rimPanel * 0.22;
        g += topBox * 0.85 + keyPanel * 0.88 + rimPanel * 0.72;
        b += topBox * 0.82 + keyPanel * 0.74 + rimPanel * 0.98;
      } else if (layerIdx === 7) {
        // IBL: Cathedral Sunbeams
        const theta = u * Math.PI * 2.0;
        const phi = v * Math.PI;
        const dx = Math.cos(theta) * Math.sin(phi);
        const dy = Math.cos(phi);
        const dz = Math.sin(theta) * Math.sin(phi);
        const sky = smoothstep(-0.1, 0.8, dy);
        r = 0.06 + 0.10 * sky;
        g = 0.07 + 0.13 * sky;
        b = 0.10 + 0.22 * sky;
        const arches = Math.pow(Math.max(0.0, Math.cos(theta * 3.0)), 6.0) * smoothstep(0.05, 0.35, dy) * smoothstep(0.75, 0.35, dy);
        const sunDot = Math.max(0.0, dx * 0.55 + dy * 0.52 + dz * 0.65);
        const sun = Math.pow(sunDot, 24.0) * 1.4 + smoothstep(0.96, 0.995, sunDot);
        r += arches * 0.85 + sun * 1.0;
        g += arches * 0.68 + sun * 0.82;
        b += arches * 0.42 + sun * 0.48;
      } else if (layerIdx === 8) {
        // IBL: Cyber Neon
        const theta = u * Math.PI * 2.0;
        const phi = v * Math.PI;
        const dy = Math.cos(phi);
        const horizon = Math.exp(-Math.abs(dy) * 7.0);
        r = 0.04 + 0.09 * horizon;
        g = 0.03 + 0.05 * horizon;
        b = 0.11 + 0.18 * horizon;
        const s1 = smoothstep(0.86, 0.97, Math.sin(theta * 2.0 + 0.4)) * smoothstep(0.55, 0.05, Math.abs(dy - 0.12));
        const s2 = smoothstep(0.88, 0.97, Math.cos(theta * 3.0 - 0.8)) * smoothstep(0.45, 0.04, Math.abs(dy + 0.05));
        const ring = smoothstep(0.18, 0.02, Math.abs(dy - 0.58));
        r += s1 * 0.98 + s2 * 0.12 + ring * 0.95;
        g += s1 * 0.16 + s2 * 0.92 + ring * 0.65;
        b += s1 * 0.78 + s2 * 0.98 + ring * 0.25;
      } else if (layerIdx === 9) {
        // IBL: Golden Sunset
        const theta = u * Math.PI * 2.0;
        const phi = v * Math.PI;
        const dx = Math.cos(theta) * Math.sin(phi);
        const dy = Math.cos(phi);
        const dz = Math.sin(theta) * Math.sin(phi);
        if (dy >= 0.0) {
          const h = Math.pow(1.0 - dy, 2.4);
          r = 0.10 + 0.82 * h;
          g = 0.22 + 0.45 * h;
          b = 0.58 - 0.28 * h;
        } else {
          const gnd = smoothstep(0.0, -0.5, dy);
          r = 0.22 - 0.16 * gnd;
          g = 0.15 - 0.10 * gnd;
          b = 0.12 - 0.08 * gnd;
        }
        const sunDot = Math.max(0.0, dx * 0.72 + dy * 0.24 + dz * 0.65);
        const sun = Math.pow(sunDot, 36.0) + smoothstep(0.985, 0.997, sunDot);
        r += sun * 1.0;
        g += sun * 0.78;
        b += sun * 0.42;
      }

      out[idx + 0] = clampByte(r);
      out[idx + 1] = clampByte(g);
      out[idx + 2] = clampByte(b);
      out[idx + 3] = 255;
    }
  }
  return out;
}

export async function decodeImageBlobToRgba512(blob: Blob): Promise<Uint8Array> {
  const bitmap = await createImageBitmap(blob);
  try {
    const canvas = document.createElement('canvas');
    canvas.width = PBR_TEX_SIZE;
    canvas.height = PBR_TEX_SIZE;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('2D canvas unavailable for PBR texture decoding');
    }
    ctx.drawImage(bitmap, 0, 0, PBR_TEX_SIZE, PBR_TEX_SIZE);
    const img = ctx.getImageData(0, 0, PBR_TEX_SIZE, PBR_TEX_SIZE);
    return new Uint8Array(img.data.buffer);
  } finally {
    bitmap.close();
  }
}

export class PbrTextureManager {
  private layers: Uint8Array[] = [];
  private gpuTexture: GPUTexture;
  private gpuView: GPUTextureView;
  readonly sampler: GPUSampler;
  private uploadedCount = 0;

  constructor(device: GPUDevice) {
    // Layer 0: solid white fallback texture
    const fallback = new Uint8Array(PBR_TEX_SIZE * PBR_TEX_SIZE * 4);
    fallback.fill(255);
    this.layers.push(fallback);

    // Layers 1..5: built-in spotlight gobo projectors; 6..9: equirectangular IBL panoramas
    for (let i = 1; i < BUILTIN_PBR_LAYER_COUNT; i++) {
      this.layers.push(generateProceduralLayer(i));
    }

    this.sampler = device.createSampler({
      label: 'pbr texture sampler',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      magFilter: 'linear',
      minFilter: 'linear',
    });

    this.gpuTexture = this.createArrayTexture(device, this.layers.length);
    this.gpuView = this.gpuTexture.createView({ dimension: '2d-array' });
    this.uploadLayers(device, 0, this.layers.length);
    this.uploadedCount = this.layers.length;
  }

  private createArrayTexture(device: GPUDevice, layerCount: number): GPUTexture {
    return device.createTexture({
      label: `pbr texture array (${layerCount} layers)`,
      size: [PBR_TEX_SIZE, PBR_TEX_SIZE, Math.max(1, layerCount)],
      mipLevelCount: 1,
      sampleCount: 1,
      dimension: '2d',
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
  }

  private uploadLayers(device: GPUDevice, startLayer: number, endLayer: number): void {
    const bytesPerRow = PBR_TEX_SIZE * 4;
    for (let i = startLayer; i < endLayer; i++) {
      const data = this.layers[i];
      device.queue.writeTexture(
        { texture: this.gpuTexture, origin: [0, 0, i] },
        data as Uint8Array<ArrayBuffer>,
        { bytesPerRow, rowsPerImage: PBR_TEX_SIZE },
        [PBR_TEX_SIZE, PBR_TEX_SIZE, 1],
      );
    }
  }

  addLayer(rgba512: Uint8Array): number {
    const id = this.layers.length;
    this.layers.push(rgba512);
    return id;
  }

  syncToGpu(device: GPUDevice): { view: GPUTextureView; sampler: GPUSampler; rebound: boolean } {
    if (this.uploadedCount === this.layers.length) {
      return { view: this.gpuView, sampler: this.sampler, rebound: false };
    }

    if (this.layers.length > this.gpuTexture.depthOrArrayLayers) {
      this.gpuTexture.destroy();
      this.gpuTexture = this.createArrayTexture(device, this.layers.length);
      this.gpuView = this.gpuTexture.createView({ dimension: '2d-array' });
      this.uploadLayers(device, 0, this.layers.length);
    } else {
      this.uploadLayers(device, this.uploadedCount, this.layers.length);
    }

    this.uploadedCount = this.layers.length;
    return { view: this.gpuView, sampler: this.sampler, rebound: true };
  }

  getLayers(): readonly Uint8Array[] {
    return this.layers;
  }

  getView(): GPUTextureView {
    return this.gpuView;
  }

  destroy(): void {
    this.gpuTexture.destroy();
  }
}
