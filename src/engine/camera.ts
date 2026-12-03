export type Vec3 = [number, number, number];

// Matches the Shadertoy camera at t=0: pos (0.5, 0.2, 0.8) looking at (0.837, 0.1, 0.131).
export const INITIAL_POS: Vec3 = [0.5, 0.2, 0.8];
export const INITIAL_YAW = 2.674;
export const INITIAL_PITCH = -0.133;

function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function normalize(v: Vec3): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len === 0) return [0, 0, 0];
  return [v[0] / len, v[1] / len, v[2] / len];
}

export class Camera {
  pos: Vec3;
  yaw: number;
  pitch: number;

  constructor() {
    this.pos = [...INITIAL_POS];
    this.yaw = INITIAL_YAW;
    this.pitch = INITIAL_PITCH;
  }

  reset(): void {
    this.pos = [...INITIAL_POS];
    this.yaw = INITIAL_YAW;
    this.pitch = INITIAL_PITCH;
  }

  forward(): Vec3 {
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    return [sy * cp, sp, cy * cp];
  }

  /**
   * (right, up, forward). Matches the shader's tbn(): the screen-x axis is
   * cross(forward, world_up), so free-fly and Shadertoy camera modes agree.
   */
  basis(): [Vec3, Vec3, Vec3] {
    const f = this.forward();
    const r = normalize(cross(f, [0, 1, 0]));
    const u = normalize(cross(r, f));
    return [r, u, f];
  }

  /**
   * Raw mouse deltas (+dy = cursor moved down).
   */
  rotate(dx: number, dy: number): void {
    this.yaw -= dx * 0.002;
    this.pitch = Math.max(-1.55, Math.min(1.55, this.pitch - dy * 0.002));
  }

  move(keys: Set<string>, dt: number, speedMultiplier = 1.0): void {
    const [r, _u, f] = this.basis();
    let vx = 0;
    let vy = 0;
    let vz = 0;

    if (keys.has('KeyW')) { vx += f[0]; vy += f[1]; vz += f[2]; }
    if (keys.has('KeyS')) { vx -= f[0]; vy -= f[1]; vz -= f[2]; }
    if (keys.has('KeyD')) { vx += r[0]; vy += r[1]; vz += r[2]; }
    if (keys.has('KeyA')) { vx -= r[0]; vy -= r[1]; vz -= r[2]; }
    if (keys.has('Space')) { vy += 1; }
    if (keys.has('ShiftLeft') || keys.has('ShiftRight')) { vy -= 1; }

    const len = Math.hypot(vx, vy, vz);
    if (len > 0) {
      const speed = (0.4 * speedMultiplier * dt) / len;
      this.pos[0] += vx * speed;
      this.pos[1] += vy * speed;
      this.pos[2] += vz * speed;
    }
  }
}
