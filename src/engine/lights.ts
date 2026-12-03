import { Vec3 } from './camera';

export type LightType = 'spot' | 'point' | 'directional' | 'rect' | 'torus' | 'tube';

export interface SceneLight {
  id: string;
  name: string;
  type: LightType;
  pos: Vec3;
  yaw: number;   // radians
  pitch: number; // radians
  color: string; // #rrggbb
  intensity: number;
  innerAngleDeg: number;
  outerAngleDeg: number;
  range: number;
  width: number;        // rect width or tube length
  height: number;       // rect height
  radius: number;       // torus major radius
  tubeRadius: number;   // torus/tube minor radius or point orb radius
  twoSided: boolean;    // rect two-sided emission
  showFixture: boolean; // render glowing fixture in primary & reflection rays
  castShadows: boolean;
  enabled: boolean;
  projectorTexId?: number; // -1 or undefined = none; >= 1 = PBR_TEX array layer for Spot gobo map
  projectorName?: string;
}

export const LIGHT_GPU_BYTES = 80; // 20 x 32-bit words (5 x vec4)

export function lightDirection(yaw: number, pitch: number): Vec3 {
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  return [sy * cp, sp, cy * cp];
}

export function directionToYawPitch(dir: Vec3): { yaw: number; pitch: number } {
  const len = Math.hypot(dir[0], dir[1], dir[2]);
  if (len < 1e-6) return { yaw: 0, pitch: -0.5 };
  const x = dir[0] / len;
  const y = Math.max(-1, Math.min(1, dir[1] / len));
  const z = dir[2] / len;
  return {
    yaw: Math.atan2(x, z),
    pitch: Math.asin(y),
  };
}

function hexToLinearRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  if (clean.length !== 6) return [1, 1, 1];
  const r = parseInt(clean.slice(0, 2), 16) / 255;
  const g = parseInt(clean.slice(2, 4), 16) / 255;
  const b = parseInt(clean.slice(4, 6), 16) / 255;
  return [Math.pow(r, 2.2), Math.pow(g, 2.2), Math.pow(b, 2.2)];
}

export function packLights(lights: SceneLight[]): ArrayBuffer {
  const count = Math.max(1, lights.length);
  const buf = new ArrayBuffer(count * LIGHT_GPU_BYTES);
  const f = new Float32Array(buf);
  const u = new Uint32Array(buf);

  for (let i = 0; i < lights.length; i++) {
    const lt = lights[i];
    const base = i * 20;
    const dir = lightDirection(lt.yaw, lt.pitch);
    const [r, g, b] = hexToLinearRgb(lt.color);

    const innerDeg = Math.max(1, Math.min(88, lt.innerAngleDeg));
    const outerDeg = Math.max(innerDeg + 0.5, Math.min(89.5, lt.outerAngleDeg));
    const cosInner = Math.cos((innerDeg * Math.PI) / 180);
    const cosOuter = Math.cos((outerDeg * Math.PI) / 180);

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

    let shapeX = Math.max(0.008, lt.tubeRadius || 0.025);
    let shapeY = Math.max(0.008, lt.tubeRadius || 0.025);
    if (lt.type === 'spot') {
      shapeX = lt.projectorTexId != null && lt.projectorTexId >= 0 ? lt.projectorTexId : -1.0;
    } else if (lt.type === 'rect') {
      shapeX = Math.max(0.02, (lt.width || 0.3) * 0.5);
      shapeY = Math.max(0.02, (lt.height || 0.2) * 0.5);
    } else if (lt.type === 'torus') {
      shapeX = Math.max(0.03, lt.radius || 0.14);
      shapeY = Math.max(0.006, Math.min(shapeX * 0.45, lt.tubeRadius || 0.02));
    } else if (lt.type === 'tube') {
      shapeX = Math.max(0.03, (lt.width || 0.4) * 0.5);
      shapeY = Math.max(0.006, lt.tubeRadius || 0.018);
    }

    f[base + 0] = lt.pos[0];
    f[base + 1] = lt.pos[1];
    f[base + 2] = lt.pos[2];
    f[base + 3] = lt.intensity;

    let cosInnerOut = cosInner;
    if (lt.type === 'rect') {
      cosInnerOut = lt.projectorTexId != null && lt.projectorTexId >= 1 ? lt.projectorTexId : -1.0;
    }

    f[base + 4] = dir[0];
    f[base + 5] = dir[1];
    f[base + 6] = dir[2];
    f[base + 7] = cosInnerOut;

    f[base + 8] = r;
    f[base + 9] = g;
    f[base + 10] = b;
    f[base + 11] = cosOuter;

    f[base + 12] = Math.max(0.05, lt.range);
    u[base + 13] = lt.castShadows ? 1 : 0;
    u[base + 14] = lt.enabled ? 1 : 0;
    u[base + 15] = typeCode;

    f[base + 16] = shapeX;
    f[base + 17] = shapeY;
    f[base + 18] = lt.twoSided ? 1.0 : 0.0;
    f[base + 19] = lt.showFixture ? 1.0 : 0.0;
  }

  return buf;
}
