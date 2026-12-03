// Port of reference/shadertoy/common.glsl (Shadertoy X3XfRM) + BVH mesh, PBR BRDF/Textures, Spot/Point/Dir Lights & scalable rooms.

const ICYCLETIME: f32 = 1.0 / 5.0;
const CYCLETIME_OFFSET: f32 = 1.0;
const PI: f32 = 3.141592653;
const PI_TYPO: f32 = 3.14192653;

const FLAG_EMISSIVE: u32 = 1u;
const FLAG_MIRROR: u32 = 2u;
const FLAG_EXCLUDE_RADIANCE: u32 = 4u;
const FLAG_VISIBLE: u32 = 8u;
const FLAG_CAPSULE_SHADOW: u32 = 16u;
const FLAG_WALL_DOOR: u32 = 32u;
const FLAG_WALL_WINDOW: u32 = 64u;
const FLAG_PROXY_BOX: u32 = 128u;

const MAT_ROOM: u32 = 0u;
const MAT_OBJECT_DIFFUSE: u32 = 1u;
const MAT_EMISSIVE: u32 = 2u;
const MAT_MIRROR: u32 = 3u;

const GRID_X: u32 = 24u;
const GRID_Y: u32 = 12u;
const GRID_Z: u32 = 24u;
const GRID_MIN: vec3f = vec3f(0.03, 0.03, 0.03);
const GRID_MAX: vec3f = vec3f(0.97, 0.47, 0.97);

const WALL_TILE_SIZE: u32 = 128u;
const WALL_ATLAS_COLS: u32 = 16u;
const WALL_ATLAS_W: f32 = 2048.0;
const WALL_ATLAS_H: f32 = 1536.0;

const PROXY_TILE_SIZE: u32 = 64u;
const PROXY_ATLAS_COLS: u32 = 24u;
const PROXY_ATLAS_W: f32 = 1536.0;
const PROXY_ATLAS_H: f32 = 1024.0;
const MAX_PROXY_SLOTS: u32 = 384u;

struct Uniforms {
    cam_pos: vec3f,
    anim_time: f32,
    cam_right: vec3f,
    camera_mode: f32, // 0 = free-fly, 1 = original Shadertoy camera path
    cam_up: vec3f,
    mesh_count: u32,
    cam_forward: vec3f,
    selected_mesh: i32,
    resolution: vec2f,
    frame_index: f32,
    scene: f32,       // 0 = original Sunlit Room, 1..4 = demo scenes
    room_scale: f32,  // >= 1.0 world scale for bigger scenes
    light_count: u32,
    show_room: u32,   // 1 = render room enclosure, 0 = open world
    quality: u32,     // 0 = low, 1 = medium, 2 = high, 3 = ultra
    wall_min: vec4f,         // xyz = (xMin, yMin, zMin), w = interiorZ
    wall_max: vec4f,         // xyz = (xMax, yMax, zMax), w = debug_cascade_bounds (>0.5 enabled)
    rad_min: vec4f,          // xyz = radiance probe volume world min, w = prev_anim_time
    rad_max: vec4f,          // xyz = radiance probe volume world max, w = taa_history_valid
    prev_cam_pos: vec3f,
    taa_blend: f32,
    prev_cam_right: vec3f,
    jitter_x: f32,
    prev_cam_up: vec3f,
    jitter_y: f32,
    prev_cam_forward: vec3f,
    taa_flags: u32,          // bit 0..7 + bit 8 = debugProbeGrid, bit 9..10 = debugProbeMode, bit 11 = hideInvalid, bit 12..18 = studioMask, bit 19 = 3D Cascades GI
    vol_params: vec4f,       // x = density, y = anisotropy (g), z = max_dist, w = intensity
    ssao_params: vec4f,      // x = intensity, y = debug_probe_scale, z = gi_accum_base, w = wall_face_count
    ibl_params: vec4f,       // x = intensity, y = rotation_rad, z = tex_id (-1 procedural), w = diffuse_weight
}

struct MeshGpu {
    pos: vec3f,
    scale: f32,
    aabb_min: vec3f,
    bvh_root: u32,
    aabb_max: vec3f,
    mesh_type: u32, // 0 = tri bvh, 1 = sphere, 2 = box/wall
    color: vec3f,
    flags: u32,
    emissive_power: f32,
    rot_y: f32,
    inv_scale: f32,
    tri_offset: u32,
    dims: vec3f,
    metallic: f32,
    pbr_params: vec4f, // x = roughness, y = clearcoat, z = ior, w = wall_tile_base (0 = none, >=1 = 1-based face slot)
    tex_ids: vec4i,    // x = albedo, y = metallicRoughness, z = normal, w = emissive (-1 = none)
}

struct BvhNodeGpu {
    bmin: vec3f,
    left_or_first: u32,
    bmax: vec3f,
    tri_count: u32,
}

struct TriGpu {
    v0: vec4f, // xyz = v0, w = uv0.x
    e1: vec4f, // xyz = e1, w = uv0.y
    e2: vec4f, // xyz = e2, w = uv1.x
    n0: vec4f, // xyz = n0, w = uv1.y
    n1: vec4f, // xyz = n1, w = uv2.x
    n2: vec4f, // xyz = n2, w = uv2.y
}

struct ProbeSh {
    sh_r: vec4f,
    sh_g: vec4f,
    sh_b: vec4f,
    probe_info: vec4f,
    reloc: vec4f,
}

const LIGHT_SPOT: u32 = 0u;
const LIGHT_POINT: u32 = 1u;
const LIGHT_DIRECTIONAL: u32 = 2u;
const LIGHT_RECT: u32 = 3u;
const LIGHT_TORUS: u32 = 4u;
const LIGHT_TUBE: u32 = 5u;

struct LightGpu {
    pos: vec3f,
    intensity: f32,
    dir: vec3f,
    cos_inner: f32,
    color: vec3f,
    cos_outer: f32,
    range: f32,
    cast_shadows: u32,
    enabled: u32,
    light_type: u32, // 0 = spot, 1 = point, 2 = directional, 3 = rect, 4 = torus, 5 = tube
    shape: vec4f,    // x = hx / R / hl, y = hy / tubeR, z = twoSided, w = showFixture
}

@group(0) @binding(0) var<uniform> U: Uniforms;
@group(0) @binding(1) var<storage, read> MESHES: array<MeshGpu>;
@group(0) @binding(2) var<storage, read> BVH_NODES: array<BvhNodeGpu>;
@group(0) @binding(3) var<storage, read> TRIS: array<TriGpu>;
@group(0) @binding(4) var<storage, read> LIGHTS: array<LightGpu>;
@group(0) @binding(5) var PBR_TEX: texture_2d_array<f32>;
@group(0) @binding(6) var PBR_SAMPLER: sampler;
@group(0) @binding(7) var<storage, read> TLAS_NODES: array<BvhNodeGpu>;

struct CapsuleGpu {
    a_rad: vec4f,
    b_soft: vec4f,
    cap_meta: vec4f,
}

struct CapsuleBuffer {
    cap_header: vec4u,
    caps: array<CapsuleGpu, 256>,
    cap_pad: array<vec4f, 15>,
}

@group(0) @binding(8) var<uniform> CAPSULES: CapsuleBuffer;

struct Hit {
    t: f32,
    uv: vec2f,
    uvo: vec2f,
    res: vec2f,
    n: vec3f,
    c: vec3f,
    mat_type: u32,
    mesh_uv: vec2f,
    pbr: vec3f,       // x = metallic, y = roughness, z = clearcoat
    emissive_c: vec3f,
}

fn rotate2(p: vec2f, ang: f32) -> vec2f {
    let c = cos(ang);
    let s = sin(ang);
    return vec2f(p.x * c - p.y * s, p.x * s + p.y * c);
}

fn rot_y_vec(v: vec3f, ang: f32) -> vec3f {
    let c = cos(ang);
    let s = sin(ang);
    return vec3f(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

fn safe_inv(d: vec3f) -> vec3f {
    return vec3f(
        select(1e8, 1.0 / d.x, abs(d.x) > 1e-8),
        select(1e8, 1.0 / d.y, abs(d.y) > 1e-8),
        select(1e8, 1.0 / d.z, abs(d.z) > 1e-8),
    );
}

fn get_studio_mask() -> u32 {
    return (U.taa_flags >> 12u) & 0x7fu;
}

fn studio_face_visible(idx: u32) -> bool {
    return (get_studio_mask() & (1u << idx)) == 0u;
}

fn studio_any_hidden() -> bool {
    return get_studio_mask() != 0u;
}

fn box_face_uv_from_local(lp: vec3f, dims: vec3f) -> vec3f {
    let sd = max(dims, vec3f(1e-4));
    let q = clamp(lp / sd, vec3f(-1.0), vec3f(1.0));
    let aq = abs(q);
    let lhit = q * 0.5 + 0.5;
    if (aq.x >= aq.y && aq.x >= aq.z) {
        let face = select(1u, 0u, q.x >= 0.0);
        return vec3f(lhit.zy, f32(face));
    }
    if (aq.y >= aq.z) {
        let face = select(3u, 2u, q.y >= 0.0);
        return vec3f(lhit.xz, f32(face));
    }
    let face = select(5u, 4u, q.z >= 0.0);
    return vec3f(lhit.xy, f32(face));
}

struct ProxyBoxBounds {
    center: vec3f,
    he: vec3f,
}

fn proxy_box_bounds(m: MeshGpu, S: f32) -> ProxyBoxBounds {
    if (m.mesh_type == 0u) {
        let root = BVH_NODES[m.bvh_root];
        let lmin = root.bmin * m.scale;
        let lmax = root.bmax * m.scale;
        let lc = (lmin + lmax) * 0.5;
        let he = max((lmax - lmin) * 0.5, vec3f(0.004 * S)) + vec3f(0.002 * S);
        return ProxyBoxBounds(lc, he);
    }
    if (m.mesh_type == 1u) {
        let r = max(m.scale, 0.004 * S) + 0.002 * S;
        return ProxyBoxBounds(vec3f(0.0), vec3f(r));
    }
    return ProxyBoxBounds(vec3f(0.0), max(m.dims, vec3f(1e-4)));
}

fn repeat2(p: vec2f, n: f32) -> vec2f {
    let ang = 2.0 * PI / n;
    let sector = floor(atan2(p.x, p.y) / ang + 0.5);
    return rotate2(p, sector * ang);
}

fn dfbox2(p: vec2f, b: vec2f) -> f32 {
    let d = abs(p - b * 0.5) - b * 0.5;
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0)));
}

fn dfbox3(p: vec3f, b: vec3f) -> f32 {
    let d = abs(p - b * 0.5) - b * 0.5;
    return min(max(d.x, max(d.y, d.z)), 0.0) + length(max(d, vec3f(0.0)));
}

fn get_sun_direction(t: f32) -> vec3f {
    let nt = CYCLETIME_OFFSET + t * ICYCLETIME;
    return normalize(vec3f(-sin(nt * 2.4), 1.0, -cos(nt * 2.4)));
}

fn get_sky_light(d: vec3f) -> vec3f {
    if (U.scene > 0.5 && U.show_room != 0u && !studio_any_hidden()) { return vec3f(0.0); }
    let up = clamp(d.y, -1.0, 1.0);
    let zenith = vec3f(0.36, 0.58, 0.98);
    let horizon = vec3f(0.86, 0.88, 0.94);
    let ground = vec3f(0.28, 0.25, 0.22);
    var sky = mix(horizon, zenith, pow(max(up, 0.0), 0.55));
    if (up < 0.0) {
        sky = mix(horizon * 0.72, ground, pow(clamp(-up, 0.0, 1.0), 0.6));
    }
    if (U.scene < 0.5 && U.show_room != 0u) {
        // Scene 0 studio room has no default directional sun: keep soft skylight only.
        return sky * 0.42;
    }
    let sun_dir = get_sun_direction(U.anim_time);
    let sun_cos = max(dot(normalize(d), sun_dir), 0.0);
    let mie = pow(sun_cos, 10.0) * 0.35 + pow(sun_cos, 96.0) * 1.4;
    sky += vec3f(1.0, 0.86, 0.62) * mie * smoothstep(-0.08, 0.25, up);
    return sky * 1.08;
}

fn eval_procedural_ibl_sky(d_in: vec3f) -> vec3f {
    let d = normalize(d_in);
    let up = clamp(d.y, -1.0, 1.0);
    let zenith = vec3f(0.28, 0.50, 0.96);
    let horizon = vec3f(0.84, 0.87, 0.94);
    let ground = vec3f(0.22, 0.19, 0.17);
    var sky = mix(horizon, zenith, pow(max(up, 0.0), 0.55));
    if (up < 0.0) {
        sky = mix(horizon * 0.65, ground, pow(clamp(-up, 0.0, 1.0), 0.6));
    }
    let sun_dir = normalize(vec3f(0.55, 0.48, 0.68));
    let sun_cos = max(dot(d, sun_dir), 0.0);
    let mie = pow(sun_cos, 12.0) * 0.42 + pow(sun_cos, 96.0) * 2.1;
    sky += vec3f(1.0, 0.88, 0.65) * mie * smoothstep(-0.1, 0.25, up);
    return sky;
}

fn sample_equirect_ibl_tap(d_in: vec3f, layer: i32) -> vec3f {
    let d = normalize(d_in);
    let phi = acos(clamp(d.y, -1.0, 1.0));
    let theta = atan2(d.z, d.x);
    let uv = vec2f(
        fract(theta / (2.0 * PI)),
        clamp(phi / PI, 0.5 / 512.0, 511.5 / 512.0),
    );
    let srgb = textureSampleLevel(PBR_TEX, PBR_SAMPLER, uv, layer, 0.0).rgb;
    let lin = pow(max(srgb, vec3f(0.0)), vec3f(2.2));
    let peak = max(lin.x, max(lin.y, lin.z));
    return lin * (1.0 + 1.15 * peak);
}

fn sample_ibl_env(dir_in: vec3f, roughness: f32) -> vec3f {
    let d = normalize(rot_y_vec(dir_in, U.ibl_params.y));
    let intensity = max(0.0, U.ibl_params.x);
    if (intensity <= 1e-5) { return vec3f(0.0); }
    if (U.ibl_params.z < -0.5) {
        return eval_procedural_ibl_sky(d) * intensity;
    }
    let layer = i32(round(U.ibl_params.z));
    if (roughness <= 0.08) {
        return sample_equirect_ibl_tap(d, layer) * intensity;
    }
    let up_ref = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(d.y) > 0.95);
    let tang = normalize(cross(up_ref, d));
    let bitang = cross(d, tang);
    let spread = clamp(roughness * roughness * 0.28, 0.0, 0.35);
    var acc = sample_equirect_ibl_tap(d, layer) * 0.36;
    acc += sample_equirect_ibl_tap(d + tang * spread, layer) * 0.16;
    acc += sample_equirect_ibl_tap(d - tang * spread, layer) * 0.16;
    acc += sample_equirect_ibl_tap(d + bitang * spread, layer) * 0.16;
    acc += sample_equirect_ibl_tap(d - bitang * spread, layer) * 0.16;
    return acc * intensity;
}

fn get_background_env(d: vec3f) -> vec3f {
    if ((U.taa_flags & 64u) != 0u && (U.taa_flags & 128u) != 0u) {
        return sample_ibl_env(d, 0.02);
    }
    return get_sky_light(d);
}

fn get_sun_light(t: f32) -> vec3f {
    if (U.show_room != 0u) { return vec3f(0.0); }
    return vec3f(1.0, 0.9, 0.65) * 2.5;
}

fn palette(t: f32) -> vec3f {
    return 0.5 + 0.5 * cos(2.0 * PI * (vec3f(t) + vec3f(0.0, 0.33, 0.67)));
}

fn surf_mat(id: i32) -> vec3f {
    let sc = i32(U.scene + 0.5);
    let t = U.anim_time;
    if (sc == 1) {
        return vec3f(0.55);
    } else if (sc == 2) {
        switch id {
            case 1: { return vec3f(3.0, 2.3, 1.5); }
            case 2: { return vec3f(0.95, 0.04, 0.04); }
            case 3: { return vec3f(0.04, 0.9, 0.1); }
            case 4: { return vec3f(0.06, 0.16, 1.0); }
            default: { return vec3f(0.55); }
        }
    } else if (sc == 3) {
        if (id == 4) {
            return (0.7 + 0.3 * palette(t * 0.05)) * 5.5;
        }
        return vec3f(0.4);
    } else if (sc == 4) {
        let pulse = 0.35 + 0.65 * (0.5 + 0.5 * sin(t * 2.5));
        if (id == 2) { return palette(t * 0.15) * 7.0 * pulse; }
        if (id == 3) { return palette(t * 0.15 + 0.5) * 7.0 * pulse; }
        return vec3f(0.18);
    }
    switch id {
        case 2: { return vec3f(0.9, 0.1, 0.1); }
        case 3: { return vec3f(0.05, 0.95, 0.1); }
        case 6: { return vec3f(0.99); }
        default: { return vec3f(0.9); }
    }
}

// get_sun_direction moved above get_sky_light for Mie sun halo support.

fn interior_intersection(p: vec3f, w0: vec3f, ws: vec3f) -> bool {
    let r_scale = min(1.0, min(ws.x, ws.y * 2.0));
    if (length(p.xy - vec2f(w0.x + 0.5 * ws.x, w0.y)) < 0.25 * r_scale) { return true; }
    if (length(p.xy - vec2f(w0.x + 0.87 * ws.x, w0.y + 0.5 * ws.y)) < 0.12 * r_scale) { return true; }
    return false;
}

fn df_intersection(p: vec3f, t: f32, w0: vec3f, ws: vec3f, y1: f32, iz: f32) -> bool {
    if (U.scene > 0.5) { return false; }
    let nt = CYCLETIME_OFFSET + t * ICYCLETIME;
    let cx = w0.x + (0.21 + (sin(nt) * 0.5 + 0.5) * 0.58) * ws.x;
    let cz = w0.z + (0.21 + (cos(nt) * 0.5 + 0.5) * 0.58) * ws.z;
    let rp = p - vec3f(cx, y1, cz);
    let rep = repeat2(rp.xz, 8.0);
    let r = length(rp.xz);
    if (p.y > y1 - 0.01 && abs(p.z - iz) > 0.04 && r < 0.2 && abs(r - 0.1375) > 0.01 &&
        dfbox2(vec2f(rep.x + 0.01, rep.y - 0.015), vec2f(0.02, 0.3)) > 0.0) {
        return true;
    }
    return false;
}

fn aquad(p: vec3f, d: vec3f, v_tan: vec3f, v_bit: vec3f, v_nor: vec3f, p_size: vec2f) -> vec3f {
    let nor_dot = dot(v_nor, d);
    let p_dot = dot(v_nor, p);
    if (sign(nor_dot * p_dot) < -0.5) {
        let t = -p_dot / nor_dot;
        let hit2 = vec2f(dot(p + d * t, v_tan), dot(p + d * t, v_bit));
        if (dfbox2(hit2, p_size) <= 0.0) { return vec3f(hit2, t); }
    }
    return vec3f(-1.0);
}

struct BoxHit {
    near_far: vec2f,
    n: vec3f,
}

fn abox_normal(origin: vec3f, idir: vec3f, bmin: vec3f, bmax: vec3f) -> BoxHit {
    let t_min = (bmin - origin) * idir;
    let t_max = (bmax - origin) * idir;
    let t1 = min(t_min, t_max);
    let t2 = max(t_min, t_max);
    let signdir = -(max(vec3f(0.0), sign(idir)) * 2.0 - 1.0);
    var n: vec3f;
    if (t1.x > max(t1.y, t1.z)) {
        n = vec3f(signdir.x, 0.0, 0.0);
    } else if (t1.y > t1.z) {
        n = vec3f(0.0, signdir.y, 0.0);
    } else {
        n = vec3f(0.0, 0.0, signdir.z);
    }
    return BoxHit(vec2f(max(max(t1.x, t1.y), t1.z), min(min(t2.x, t2.y), t2.z)), n);
}

struct WallOpeningBounds {
    is_open: bool,
    ox: f32,
    oy0: f32,
    oy1: f32,
}

fn wall_opening_bounds(dims: vec3f, flags: u32) -> WallOpeningBounds {
    let open_mode = (flags >> 5u) & 3u;
    if (open_mode != 1u && open_mode != 2u) {
        return WallOpeningBounds(false, 0.0, 0.0, 0.0);
    }
    let len = 2.0 * dims.x;
    let h = 2.0 * dims.y;
    let thick = 2.0 * dims.z;
    if (len < thick * 2.4 || h < 0.08) {
        return WallOpeningBounds(false, 0.0, 0.0, 0.0);
    }
    var raw_half_w = min(dims.x * 0.56, max(dims.x * 0.24, dims.y * 0.62));
    if (open_mode == 1u) {
        raw_half_w = min(dims.x * 0.54, max(dims.x * 0.20, dims.y * 0.48));
    }
    let margin_x = max(0.02 * dims.y, dims.z * 0.55);
    let ox = min(raw_half_w, dims.x - margin_x);
    if (ox <= 0.02 * dims.x) {
        return WallOpeningBounds(false, 0.0, 0.0, 0.0);
    }
    if (open_mode == 1u) {
        let door_h = min(h * 0.80, max(h * 0.55, h - thick * 1.4));
        let oy0 = -dims.y - max(0.001, dims.y * 0.01);
        let oy1 = -dims.y + door_h;
        return WallOpeningBounds(true, ox, oy0, oy1);
    }
    let oy0 = -dims.y + h * 0.34;
    let oy1 = -dims.y + h * 0.78;
    return WallOpeningBounds(true, ox, oy0, oy1);
}

fn is_wall_inner_reveal(lp: vec3f, wn: vec3f, m: MeshGpu) -> bool {
    if ((m.flags & (FLAG_WALL_DOOR | FLAG_WALL_WINDOW)) == 0u) {
        return false;
    }
    let ln = rot_y_vec(wn, -m.rot_y);
    return abs(lp.z) < m.dims.z * 0.98 &&
           ((abs(ln.x) > 0.5 && abs(lp.x) < m.dims.x * 0.95) ||
            (abs(ln.y) > 0.5 && abs(lp.y) < m.dims.y * 0.95));
}

fn wall_cutout_discard(lp: vec3f, ln: vec3f, dims: vec3f, flags: u32) -> bool {
    let ob = wall_opening_bounds(dims, flags);
    if (!ob.is_open) {
        return false;
    }
    if (abs(ln.z) > 0.5) {
        return abs(lp.x) < ob.ox && lp.y > ob.oy0 && lp.y < ob.oy1;
    }
    if (ln.y < -0.5 && abs(lp.y + dims.y) < max(0.005, dims.y * 0.04)) {
        return ob.oy0 < -dims.y && abs(lp.x) < ob.ox;
    }
    return false;
}

fn intersect_wall_box_csg(lp: vec3f, ld: vec3f, dims: vec3f, flags: u32) -> BoxHit {
    let idir = safe_inv(ld);
    let bh = abox_normal(lp, idir, -dims, dims);
    let t_near = bh.near_far.x;
    let t_far = bh.near_far.y;
    if (t_far <= max(t_near, 0.0) || t_far <= 1e-4) {
        return BoxHit(vec2f(-1.0), vec3f(0.0));
    }
    let ob = wall_opening_bounds(dims, flags);
    if (!ob.is_open) {
        if (t_near > 1e-4) {
            return BoxHit(vec2f(t_near, t_far), bh.n);
        }
        return BoxHit(vec2f(-1.0), vec3f(0.0));
    }

    let hz_pad = dims.z + max(0.02, dims.z * 0.25);
    let h_min_v = (vec3f(-ob.ox, ob.oy0, -hz_pad) - lp) * idir;
    let h_max_v = (vec3f(ob.ox, ob.oy1, hz_pad) - lp) * idir;
    let h1 = min(h_min_v, h_max_v);
    let h2 = max(h_min_v, h_max_v);
    let h_near = max(max(h1.x, h1.y), h1.z);
    let h_far = min(min(h2.x, h2.y), h2.z);

    if (h_near >= h_far || h_far <= t_near || h_near >= t_far) {
        if (t_near > 1e-4) {
            return BoxHit(vec2f(t_near, t_far), bh.n);
        }
        return BoxHit(vec2f(-1.0), vec3f(0.0));
    }
    if (t_near < h_near) {
        if (t_near > 1e-4) {
            return BoxHit(vec2f(t_near, h_near), bh.n);
        }
        if (h_near > 1e-4) {
            return BoxHit(vec2f(-1.0), vec3f(0.0));
        }
    }
    if (h_far < t_far && h_far > 1e-4) {
        let signdir = -(max(vec3f(0.0), sign(idir)) * 2.0 - 1.0);
        var n_exit: vec3f;
        if (h2.x < min(h2.y, h2.z)) {
            n_exit = vec3f(signdir.x, 0.0, 0.0);
        } else if (h2.y < h2.z) {
            n_exit = vec3f(0.0, signdir.y, 0.0);
        } else {
            n_exit = vec3f(0.0, 0.0, signdir.z);
        }
        return BoxHit(vec2f(h_far, t_far), n_exit);
    }
    return BoxHit(vec2f(-1.0), vec3f(0.0));
}

fn abox_fast(origin: vec3f, idir: vec3f, bmin: vec3f, bmax: vec3f, max_t: f32) -> f32 {
    let t1 = (bmin - origin) * idir;
    let t2 = (bmax - origin) * idir;
    let tmin_v = min(t1, t2);
    let tmax_v = max(t1, t2);
    let tnear = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 0.0));
    let tfar = min(min(tmax_v.x, tmax_v.y), min(tmax_v.z, max_t));
    if (tfar >= tnear) { return tnear; }
    return 1e30;
}

fn asphere(p: vec3f, d: vec3f, r: f32) -> f32 {
    let a = dot(p, p) - r * r;
    let b = 2.0 * dot(p, d);
    let re = b * b * 0.25 - a;
    if (dot(p, d) < 0.0 && re > 0.0) {
        return -b * 0.5 - sqrt(re);
    }
    return -1.0;
}

fn acyl_z(p: vec3f, d: vec3f, r: f32) -> f32 {
    let dd = dot(d.xy, d.xy);
    if (dd < 1e-10) { return -1.0; }
    let a = (dot(p.xy, p.xy) - r * r) / dd;
    let b = 2.0 * dot(p.xy, d.xy) / dd;
    let re = b * b * 0.25 - a;
    if (re > 0.0) {
        return -b * 0.5 + sqrt(re);
    }
    return -1.0;
}

struct BvhHit {
    t: f32,
    n: vec3f,
    uv: vec2f,
}

fn trace_bvh_closest(root: u32, lp: vec3f, ld: vec3f, max_t: f32) -> BvhHit {
    var res = BvhHit(max_t, vec3f(0.0), vec2f(0.0));
    var hit_any = false;
    let lid = safe_inv(ld);

    var stack: array<u32, 48>;
    var sp: i32 = 0;

    let root_node = BVH_NODES[root];
    if (abox_fast(lp, lid, root_node.bmin, root_node.bmax, res.t) < 1e29) {
        stack[0] = root;
        sp = 1;
    }

    while (sp > 0) {
        sp = sp - 1;
        let node = BVH_NODES[stack[sp]];
        if (node.tri_count > 0u) {
            let first = node.left_or_first;
            let end = first + node.tri_count;
            for (var ti = first; ti < end; ti = ti + 1u) {
                let tri = TRIS[ti];
                let pvec = cross(ld, tri.e2.xyz);
                let det = dot(tri.e1.xyz, pvec);
                if (abs(det) < 1e-7) { continue; }
                let inv_det = 1.0 / det;
                let tvec = lp - tri.v0.xyz;
                let u = dot(tvec, pvec) * inv_det;
                if (u < 0.0 || u > 1.0) { continue; }
                let qvec = cross(tvec, tri.e1.xyz);
                let v = dot(ld, qvec) * inv_det;
                if (v < 0.0 || u + v > 1.0) { continue; }
                let t = dot(tri.e2.xyz, qvec) * inv_det;
                if (t > 1e-5 && t < res.t) {
                    res.t = t;
                    let w0 = 1.0 - u - v;
                    let n_raw = tri.n0.xyz * w0 + tri.n1.xyz * u + tri.n2.xyz * v;
                    let n_len = length(n_raw);
                    let face_n = cross(tri.e1.xyz, tri.e2.xyz);
                    let f_len = length(face_n);
                    var n = select(vec3f(0.0, 1.0, 0.0), face_n / max(f_len, 1e-6), f_len > 1e-6);
                    if (n_len > 1e-5) {
                        n = n_raw / n_len;
                    }
                    if (dot(n, ld) > 0.0) { n = -n; }
                    res.n = n;

                    let uv0 = vec2f(tri.v0.w, tri.e1.w);
                    let uv1 = vec2f(tri.e2.w, tri.n0.w);
                    let uv2 = vec2f(tri.n1.w, tri.n2.w);
                    res.uv = uv0 * w0 + uv1 * u + uv2 * v;
                    hit_any = true;
                }
            }
        } else {
            let lc = node.left_or_first;
            let rc = lc + 1u;
            let ln = BVH_NODES[lc];
            let rn = BVH_NODES[rc];
            let tl = abox_fast(lp, lid, ln.bmin, ln.bmax, res.t);
            let tr = abox_fast(lp, lid, rn.bmin, rn.bmax, res.t);
            if (tl < 1e29 && tr < 1e29) {
                if (tl < tr) {
                    if (sp < 47) { stack[sp] = rc; sp = sp + 1; stack[sp] = lc; sp = sp + 1; }
                } else {
                    if (sp < 47) { stack[sp] = lc; sp = sp + 1; stack[sp] = rc; sp = sp + 1; }
                }
            } else if (tl < 1e29) {
                if (sp < 48) { stack[sp] = lc; sp = sp + 1; }
            } else if (tr < 1e29) {
                if (sp < 48) { stack[sp] = rc; sp = sp + 1; }
            }
        }
    }

    if (!hit_any) {
        res.t = -1.0;
    }
    return res;
}

fn trace_bvh_any(root: u32, lp: vec3f, ld: vec3f, max_t: f32) -> bool {
    let lid = safe_inv(ld);
    var stack: array<u32, 48>;
    var sp: i32 = 0;

    let root_node = BVH_NODES[root];
    if (abox_fast(lp, lid, root_node.bmin, root_node.bmax, max_t) < 1e29) {
        stack[0] = root;
        sp = 1;
    }

    while (sp > 0) {
        sp = sp - 1;
        let node = BVH_NODES[stack[sp]];
        if (node.tri_count > 0u) {
            let first = node.left_or_first;
            let end = first + node.tri_count;
            for (var ti = first; ti < end; ti = ti + 1u) {
                let tri = TRIS[ti];
                let pvec = cross(ld, tri.e2.xyz);
                let det = dot(tri.e1.xyz, pvec);
                if (abs(det) < 1e-7) { continue; }
                let inv_det = 1.0 / det;
                let tvec = lp - tri.v0.xyz;
                let u = dot(tvec, pvec) * inv_det;
                if (u < 0.0 || u > 1.0) { continue; }
                let qvec = cross(tvec, tri.e1.xyz);
                let v = dot(ld, qvec) * inv_det;
                if (v < 0.0 || u + v > 1.0) { continue; }
                let t = dot(tri.e2.xyz, qvec) * inv_det;
                if (t > 1e-5 && t < max_t) {
                    return true;
                }
            }
        } else {
            let lc = node.left_or_first;
            let rc = lc + 1u;
            let ln = BVH_NODES[lc];
            let rn = BVH_NODES[rc];
            let tl = abox_fast(lp, lid, ln.bmin, ln.bmax, max_t);
            let tr = abox_fast(lp, lid, rn.bmin, rn.bmax, max_t);
            if (tl < 1e29 && tr < 1e29) {
                if (tl < tr) {
                    if (sp < 47) { stack[sp] = rc; sp = sp + 1; stack[sp] = lc; sp = sp + 1; }
                } else {
                    if (sp < 47) { stack[sp] = lc; sp = sp + 1; stack[sp] = rc; sp = sp + 1; }
                }
            } else if (tl < 1e29) {
                if (sp < 48) { stack[sp] = lc; sp = sp + 1; }
            } else if (tr < 1e29) {
                if (sp < 48) { stack[sp] = rc; sp = sp + 1; }
            }
        }
    }
    return false;
}

fn tbn(n: vec3f) -> mat3x3f {
    var nb: vec3f;
    var nt: vec3f;
    if (abs(n.y) > 0.999) {
        nb = vec3f(1.0, 0.0, 0.0);
        nt = vec3f(0.0, 0.0, 1.0);
    } else {
        nb = normalize(cross(n, vec3f(0.0, 1.0, 0.0)));
        nt = normalize(cross(nb, n));
    }
    return mat3x3f(vec3f(nb.x, nt.x, n.x), vec3f(nb.y, nt.y, n.y), vec3f(nb.z, nt.z, n.z));
}

struct CamBasis {
    pos: vec3f,
    right: vec3f,
    up: vec3f,
    forward: vec3f,
}

fn get_cam_basis() -> CamBasis {
    let S = max(U.room_scale, 0.25);
    if (U.camera_mode > 0.5) {
        let nt = CYCLETIME_OFFSET + U.anim_time * ICYCLETIME;
        let cycle_time = (nt - CYCLETIME_OFFSET) * 2.0;
        let pos = vec3f(0.5, 0.2, 0.2 + (cos(cycle_time) * 0.5 + 0.5) * 0.6) * S;
        let sun_a = nt * 2.4;
        let tgt = vec3f(sin(sun_a) * 0.5 + 0.5, 0.1, cos(sun_a) * 0.5 + 0.5) * S;
        let fwd = normalize(tgt - pos);
        let bt = tbn(fwd);
        let right = vec3f(bt[0].x, bt[1].x, bt[2].x);
        let up = vec3f(bt[0].y, bt[1].y, bt[2].y);
        return CamBasis(pos, right, up, fwd);
    }
    return CamBasis(U.cam_pos, U.cam_right, U.cam_up, U.cam_forward);
}

fn mesh_hit_mat_type(m: MeshGpu) -> u32 {
    if ((m.flags & FLAG_EMISSIVE) != 0u) { return MAT_EMISSIVE; }
    if ((m.flags & FLAG_MIRROR) != 0u) { return MAT_MIRROR; }
    return MAT_OBJECT_DIFFUSE;
}

fn resolve_mesh_hit(m: MeshGpu, hit_t: f32, wn_in: vec3f, mesh_uv: vec2f) -> Hit {
    var wn = wn_in;
    var albedo = m.color;
    var metallic = m.metallic;
    var roughness = max(0.04, m.pbr_params.x);
    let clearcoat = m.pbr_params.y;
    var emissive_c = vec3f(0.0);

    if (m.tex_ids.x >= 0) {
        let srgb = textureSampleLevel(PBR_TEX, PBR_SAMPLER, mesh_uv, m.tex_ids.x, 0.0).xyz;
        albedo *= pow(max(srgb, vec3f(0.0)), vec3f(2.2));
    }
    if (m.tex_ids.y >= 0) {
        let mr = textureSampleLevel(PBR_TEX, PBR_SAMPLER, mesh_uv, m.tex_ids.y, 0.0);
        roughness = max(0.04, roughness * mr.g);
        metallic = clamp(metallic * mr.b, 0.0, 1.0);
    }
    if (m.tex_ids.z >= 0) {
        let nm = textureSampleLevel(PBR_TEX, PBR_SAMPLER, mesh_uv, m.tex_ids.z, 0.0).xyz * 2.0 - 1.0;
        let perturbed = normalize(nm * tbn(wn));
        if (dot(perturbed, wn) > 0.05) {
            wn = perturbed;
        }
    }
    if (m.tex_ids.w >= 0) {
        let esrgb = textureSampleLevel(PBR_TEX, PBR_SAMPLER, mesh_uv, m.tex_ids.w, 0.0).xyz;
        emissive_c = pow(max(esrgb, vec3f(0.0)), vec3f(2.2)) * m.emissive_power;
    }

    let mt = mesh_hit_mat_type(m);
    if (mt == MAT_EMISSIVE) {
        albedo = m.color * m.emissive_power;
        emissive_c = albedo;
    }

    return Hit(
        hit_t,
        vec2f(1.0),
        vec2f(-1.0),
        vec2f(-1.0),
        wn,
        albedo,
        mt,
        mesh_uv,
        vec3f(metallic, roughness, clearcoat),
        emissive_c,
    );
}

fn trace_ray_internal(p: vec3f, d: vec3f, maxt: f32, time: f32, include_excluded: bool, skip_bvh: bool) -> Hit {
    var info = Hit(
        maxt,
        vec2f(-1.0),
        vec2f(-1.0),
        vec2f(-1.0),
        vec3f(-20.0),
        vec3f(-1.0),
        MAT_ROOM,
        vec2f(0.0),
        vec3f(0.0, 0.85, 0.0),
        vec3f(0.0),
    );
    let S = max(U.room_scale, 0.25);
    let pn = p / S;
    var uvt: vec3f;
    var sp: vec3f;
    var st: f32;

    let w0 = U.wall_min.xyz;
    let w1 = U.wall_max.xyz;
    let ws = max(w1 - w0, vec3f(0.1, 0.08, 0.1));
    let iz = U.wall_min.w;
    let iz0 = iz - 0.03 - 1.0 / 256.0;
    let iz1 = iz + 0.03 - 1.0 / 256.0;

    if (U.show_room != 0u) {
        // Floor (y = w0.y)
        if (studio_face_visible(0u)) {
            uvt = aquad(pn - w0, d, vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0), ws.xz);
            if (uvt.z > -0.5 && uvt.z * S < info.t && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) {
                info = Hit(uvt.z * S, uvt.xy / ws.xz, vec2f(0.0, 0.0), vec2f(256.0), vec3f(0.0, 1.0, 0.0), surf_mat(0), MAT_ROOM, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
        }

        // Ceiling (y = w1.y)
        if (studio_face_visible(1u)) {
            uvt = aquad(pn - vec3f(w0.x, w1.y, w0.z), d, vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0), ws.xz);
            if (uvt.z > -0.5 && uvt.z * S < info.t && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) {
                let cm = surf_mat(1);
                let mt = select(MAT_ROOM, MAT_EMISSIVE, max(cm.x, max(cm.y, cm.z)) > 1.0);
                info = Hit(uvt.z * S, uvt.xy / ws.xz, vec2f(256.0, 0.0), vec2f(256.0), vec3f(0.0, -1.0, 0.0), cm, mt, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
        }

        // Wall X- (x = w0.x)
        if (studio_face_visible(2u)) {
            uvt = aquad(pn - w0, d, vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), ws.yz);
            if (uvt.z > -0.5 && uvt.z * S < info.t && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) {
                let cm = surf_mat(2);
                let mt = select(MAT_ROOM, MAT_EMISSIVE, max(cm.x, max(cm.y, cm.z)) > 1.0);
                info = Hit(uvt.z * S, vec2f(uvt.x / (ws.y * 2.0), uvt.y / ws.z), vec2f(512.0, 0.0), vec2f(128.0, 256.0), vec3f(1.0, 0.0, 0.0), cm, mt, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
        }
        // Wall X+ (x = w1.x)
        if (studio_face_visible(3u)) {
            uvt = aquad(pn - vec3f(w1.x, w0.y, w0.z), d, vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(-1.0, 0.0, 0.0), ws.yz);
            if (uvt.z > -0.5 && uvt.z * S < info.t && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) {
                let cm = surf_mat(3);
                let mt = select(MAT_ROOM, MAT_EMISSIVE, max(cm.x, max(cm.y, cm.z)) > 1.0);
                info = Hit(uvt.z * S, vec2f(uvt.x / (ws.y * 2.0), uvt.y / ws.z), vec2f(640.0, 0.0), vec2f(128.0, 256.0), vec3f(-1.0, 0.0, 0.0), cm, mt, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
        }

        // Wall Z- (z = w0.z)
        if (studio_face_visible(4u)) {
            uvt = aquad(pn - w0, d, vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, -1.0), ws.yx);
            if (uvt.z > -0.5 && uvt.z * S < info.t && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) {
                let cm = surf_mat(4);
                let mt = select(MAT_ROOM, MAT_EMISSIVE, max(cm.x, max(cm.y, cm.z)) > 1.0);
                info = Hit(uvt.z * S, vec2f(uvt.x / (ws.y * 2.0), uvt.y / ws.x), vec2f(768.0, 0.0), vec2f(128.0, 256.0), vec3f(0.0, 0.0, 1.0), cm, mt, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
        }
        // Wall Z+ (z = w1.z)
        if (studio_face_visible(5u)) {
            uvt = aquad(pn - vec3f(w0.x, w0.y, w1.z), d, vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, -1.0), ws.yx);
            if (uvt.z > -0.5 && uvt.z * S < info.t && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) {
                let cm = surf_mat(5);
                let mt = select(MAT_ROOM, MAT_EMISSIVE, max(cm.x, max(cm.y, cm.z)) > 1.0);
                info = Hit(uvt.z * S, vec2f(uvt.x / (ws.y * 2.0), uvt.y / ws.x), vec2f(896.0, 0.0), vec2f(128.0, 256.0), vec3f(0.0, 0.0, -1.0), cm, mt, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
        }

        // Interior wall & hole rims
        if (studio_face_visible(6u)) {
            uvt = aquad(pn - vec3f(w0.x, w0.y, iz0), d, vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, -1.0), ws.yx);
            if (uvt.z > -0.5 && uvt.z * S < info.t && !interior_intersection(pn + d * uvt.z, w0, ws)) {
                info = Hit(uvt.z * S, vec2f(uvt.x / (ws.y * 2.0), uvt.y / ws.x), vec2f(1024.0, 0.0), vec2f(128.0, 256.0), vec3f(0.0, 0.0, -1.0), surf_mat(6), MAT_ROOM, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
            uvt = aquad(pn - vec3f(w0.x, w0.y, iz1), d, vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, -1.0), ws.yx);
            if (uvt.z > -0.5 && uvt.z * S < info.t && !interior_intersection(pn + d * uvt.z, w0, ws)) {
                info = Hit(uvt.z * S, vec2f(uvt.x / (ws.y * 2.0), uvt.y / ws.x), vec2f(1152.0, 0.0), vec2f(128.0, 256.0), vec3f(0.0, 0.0, 1.0), surf_mat(6), MAT_ROOM, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }

            // Hole rims (cylinders through the interior wall)
            let r_scale = min(1.0, min(ws.x, ws.y * 2.0));
            sp = pn - vec3f(w0.x + 0.5 * ws.x, w0.y, 0.0);
            st = acyl_z(sp, d, 0.25 * r_scale);
            if (st > 0.0 && st * S < info.t && sp.z + d.z * st >= iz0 && sp.z + d.z * st <= iz1) {
                info = Hit(st * S, vec2f(1.0), vec2f(-1.0), vec2f(-1.0), vec3f(-normalize(sp.xy + d.xy * st), 0.0), vec3f(0.0), MAT_OBJECT_DIFFUSE, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
            sp = pn - vec3f(w0.x + 0.87 * ws.x, w0.y + 0.5 * ws.y, 0.0);
            st = acyl_z(sp, d, 0.12 * r_scale);
            if (st > 0.0 && st * S < info.t && sp.z + d.z * st >= iz0 && sp.z + d.z * st <= iz1) {
                info = Hit(st * S, vec2f(1.0), vec2f(-1.0), vec2f(-1.0), vec3f(-normalize(sp.xy + d.xy * st), 0.0), vec3f(0.0), MAT_OBJECT_DIFFUSE, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
        }
    }

    // Scene 1 "Swarm": emissive spheres orbiting on Lissajous paths.
    if (i32(U.scene + 0.5) == 1) {
        let swarm_center = w0 + ws * 0.5;
        for (var i: i32 = 0; i < 9; i = i + 1) {
            let fi = f32(i);
            let ph = fi * 2.3999632;
            let center = swarm_center + vec3f(
                0.34 * ws.x * sin(time * 0.7 + ph),
                0.34 * ws.y * sin(time * 1.1 + ph * 1.7),
                0.34 * ws.z * cos(time * 0.7 + ph));
            sp = pn - center;
            st = asphere(sp, d, 0.035);
            if (st > 0.0 && st * S < info.t) {
                let col = palette(fi / 9.0) * 5.0;
                info = Hit(st * S, vec2f(1.0), vec2f(-1.0), vec2f(-1.0), normalize(sp + d * st), col, MAT_EMISSIVE, vec2f(0.0), vec3f(0.0, 1.0, 0.0), col);
            }
        }
    }

    // Scene Meshes (TLAS BVH over visible mesh AABBs: Mirror Sphere, Mirror Box, Movable Walls, OBJ/glTF/Skinned BVH meshes)
    if ((U.taa_flags & 4u) != 0u && U.mesh_count > 0u) {
        let idir = safe_inv(d);
        var tlas_stack: array<u32, 48>;
        var tsp: i32 = 0;

        let tlas_root = TLAS_NODES[0u];
        if (abox_fast(p, idir, tlas_root.bmin, tlas_root.bmax, info.t) < 1e29) {
            tlas_stack[0] = 0u;
            tsp = 1;
        }

        while (tsp > 0) {
            tsp = tsp - 1;
            let tnode = TLAS_NODES[tlas_stack[tsp]];
            if (tnode.tri_count > 0u) {
                if (abox_fast(p, idir, tnode.bmin, tnode.bmax, info.t) >= 1e29) { continue; }
                let m = MESHES[tnode.left_or_first];
                if ((m.flags & FLAG_VISIBLE) == 0u) { continue; }
                if (!include_excluded && (m.flags & FLAG_EXCLUDE_RADIANCE) != 0u) { continue; }
                if (skip_bvh && m.mesh_type == 0u) { continue; }

                if (m.mesh_type == 1u) {
                    let rel = p - m.pos;
                    let hit_t = asphere(rel, d, m.scale);
                    if (hit_t > -0.5 && hit_t < info.t) {
                        let wn = normalize(rel + d * hit_t);
                        let sph_uv = vec2f(atan2(wn.z, wn.x) / (2.0 * PI) + 0.5, acos(clamp(wn.y, -1.0, 1.0)) / PI);
                        info = resolve_mesh_hit(m, hit_t, wn, sph_uv);
                        info.uvo.x = f32(tnode.left_or_first);
                    }
                } else if (m.mesh_type == 2u) {
                    let lp = rot_y_vec(p - m.pos, -m.rot_y);
                    let ld = rot_y_vec(d, -m.rot_y);
                    let bh = intersect_wall_box_csg(lp, ld, m.dims, m.flags);
                    if (bh.near_far.x > 0.0 && bh.near_far.y > bh.near_far.x && bh.near_far.x < info.t) {
                        let lhit = (lp + ld * bh.near_far.x) / max(m.dims, vec3f(1e-4)) * 0.5 + 0.5;
                        var box_uv = lhit.xy;
                        if (abs(bh.n.x) > 0.5) {
                            box_uv = lhit.zy;
                        } else if (abs(bh.n.y) > 0.5) {
                            box_uv = lhit.xz;
                        }
                        let wn = normalize(rot_y_vec(bh.n, m.rot_y));
                        info = resolve_mesh_hit(m, bh.near_far.x, wn, box_uv);
                        info.uvo.x = f32(tnode.left_or_first);
                    }
                } else {
                    let lp = rot_y_vec(p - m.pos, -m.rot_y) * m.inv_scale;
                    let ld = rot_y_vec(d, -m.rot_y) * m.inv_scale;
                    let bvh_hit = trace_bvh_closest(m.bvh_root, lp, ld, info.t);
                    if (bvh_hit.t > 0.0 && bvh_hit.t < info.t) {
                        let wn = normalize(rot_y_vec(bvh_hit.n, m.rot_y));
                        info = resolve_mesh_hit(m, bvh_hit.t, wn, bvh_hit.uv);
                        info.uvo.x = f32(tnode.left_or_first);
                    }
                }
            } else {
                let lc = tnode.left_or_first;
                let rc = lc + 1u;
                let ln = TLAS_NODES[lc];
                let rn = TLAS_NODES[rc];
                let tl = abox_fast(p, idir, ln.bmin, ln.bmax, info.t);
                let tr = abox_fast(p, idir, rn.bmin, rn.bmax, info.t);
                if (tl < 1e29 && tr < 1e29) {
                    if (tl < tr) {
                        if (tsp < 47) { tlas_stack[tsp] = rc; tsp = tsp + 1; tlas_stack[tsp] = lc; tsp = tsp + 1; }
                    } else {
                        if (tsp < 47) { tlas_stack[tsp] = lc; tsp = tsp + 1; tlas_stack[tsp] = rc; tsp = tsp + 1; }
                    }
                } else if (tl < 1e29) {
                    if (tsp < 48) { tlas_stack[tsp] = lc; tsp = tsp + 1; }
                } else if (tr < 1e29) {
                    if (tsp < 48) { tlas_stack[tsp] = rc; tsp = tsp + 1; }
                }
            }
        }
    }

    return info;
}

fn trace_ray(p: vec3f, d: vec3f, maxt: f32, time: f32, include_excluded: bool) -> Hit {
    return trace_ray_internal(p, d, maxt, time, include_excluded, false);
}

fn trace_ray_analytic(p: vec3f, d: vec3f, maxt: f32, time: f32, include_excluded: bool) -> Hit {
    return trace_ray_internal(p, d, maxt, time, include_excluded, true);
}

fn trace_any_hit_impl(p: vec3f, d: vec3f, maxt: f32, time: f32, include_excluded: bool, skip_capsule_casters: bool) -> bool {
    let S = max(U.room_scale, 0.25);
    let pn = p / S;
    let maxt_n = maxt / S;
    var uvt: vec3f;
    var sp: vec3f;
    var st: f32;

    let w0 = U.wall_min.xyz;
    let w1 = U.wall_max.xyz;
    let ws = max(w1 - w0, vec3f(0.1, 0.08, 0.1));
    let iz = U.wall_min.w;
    let iz0 = iz - 0.03 - 1.0 / 256.0;
    let iz1 = iz + 0.03 - 1.0 / 256.0;

    if (U.show_room != 0u) {
        if (studio_face_visible(0u)) {
            uvt = aquad(pn - w0, d, vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0), ws.xz);
            if (uvt.z > -0.5 && uvt.z < maxt_n && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) { return true; }
        }

        if (studio_face_visible(1u)) {
            uvt = aquad(pn - vec3f(w0.x, w1.y, w0.z), d, vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0), ws.xz);
            if (uvt.z > -0.5 && uvt.z < maxt_n && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) { return true; }
        }

        if (studio_face_visible(2u)) {
            uvt = aquad(pn - w0, d, vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), ws.yz);
            if (uvt.z > -0.5 && uvt.z < maxt_n && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) { return true; }
        }

        if (studio_face_visible(3u)) {
            uvt = aquad(pn - vec3f(w1.x, w0.y, w0.z), d, vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(-1.0, 0.0, 0.0), ws.yz);
            if (uvt.z > -0.5 && uvt.z < maxt_n && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) { return true; }
        }

        if (studio_face_visible(4u)) {
            uvt = aquad(pn - w0, d, vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, -1.0), ws.yx);
            if (uvt.z > -0.5 && uvt.z < maxt_n && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) { return true; }
        }

        if (studio_face_visible(5u)) {
            uvt = aquad(pn - vec3f(w0.x, w0.y, w1.z), d, vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, -1.0), ws.yx);
            if (uvt.z > -0.5 && uvt.z < maxt_n && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) { return true; }
        }

        if (studio_face_visible(6u)) {
            uvt = aquad(pn - vec3f(w0.x, w0.y, iz0), d, vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, -1.0), ws.yx);
            if (uvt.z > -0.5 && uvt.z < maxt_n && !interior_intersection(pn + d * uvt.z, w0, ws)) { return true; }

            uvt = aquad(pn - vec3f(w0.x, w0.y, iz1), d, vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, -1.0), ws.yx);
            if (uvt.z > -0.5 && uvt.z < maxt_n && !interior_intersection(pn + d * uvt.z, w0, ws)) { return true; }

            let r_scale = min(1.0, min(ws.x, ws.y * 2.0));
            sp = pn - vec3f(w0.x + 0.5 * ws.x, w0.y, 0.0);
            st = acyl_z(sp, d, 0.25 * r_scale);
            if (st > 0.0 && st < maxt_n && sp.z + d.z * st >= iz0 && sp.z + d.z * st <= iz1) { return true; }

            sp = pn - vec3f(w0.x + 0.87 * ws.x, w0.y + 0.5 * ws.y, 0.0);
            st = acyl_z(sp, d, 0.12 * r_scale);
            if (st > 0.0 && st < maxt_n && sp.z + d.z * st >= iz0 && sp.z + d.z * st <= iz1) { return true; }
        }
    }

    if (i32(U.scene + 0.5) == 1) {
        let swarm_center = w0 + ws * 0.5;
        for (var i: i32 = 0; i < 9; i = i + 1) {
            let fi = f32(i);
            let ph = fi * 2.3999632;
            let center = swarm_center + vec3f(
                0.34 * ws.x * sin(time * 0.7 + ph),
                0.34 * ws.y * sin(time * 1.1 + ph * 1.7),
                0.34 * ws.z * cos(time * 0.7 + ph));
            st = asphere(pn - center, d, 0.035);
            if (st > 0.0 && st < maxt_n) { return true; }
        }
    }

    if ((U.taa_flags & 4u) != 0u && U.mesh_count > 0u) {
        let idir = safe_inv(d);
        var tlas_stack: array<u32, 48>;
        var tsp: i32 = 0;

        let tlas_root = TLAS_NODES[0u];
        if (abox_fast(p, idir, tlas_root.bmin, tlas_root.bmax, maxt) < 1e29) {
            tlas_stack[0] = 0u;
            tsp = 1;
        }

        while (tsp > 0) {
            tsp = tsp - 1;
            let tnode = TLAS_NODES[tlas_stack[tsp]];
            if (tnode.tri_count > 0u) {
                let m = MESHES[tnode.left_or_first];
                if ((m.flags & FLAG_VISIBLE) == 0u) { continue; }
                if (!include_excluded && (m.flags & FLAG_EXCLUDE_RADIANCE) != 0u) { continue; }
                if (skip_capsule_casters && (m.flags & FLAG_CAPSULE_SHADOW) != 0u) { continue; }

                if (m.mesh_type == 1u) {
                    let st_m = asphere(p - m.pos, d, m.scale);
                    if (st_m > -0.5 && st_m < maxt) { return true; }
                } else if (m.mesh_type == 2u) {
                    let lp = rot_y_vec(p - m.pos, -m.rot_y);
                    let ld = rot_y_vec(d, -m.rot_y);
                    let bh = intersect_wall_box_csg(lp, ld, m.dims, m.flags);
                    if (bh.near_far.x > 0.0 && bh.near_far.y > bh.near_far.x && bh.near_far.x < maxt) { return true; }
                } else {
                    let lp = rot_y_vec(p - m.pos, -m.rot_y) * m.inv_scale;
                    let ld = rot_y_vec(d, -m.rot_y) * m.inv_scale;
                    if (trace_bvh_any(m.bvh_root, lp, ld, maxt)) { return true; }
                }
            } else {
                let lc = tnode.left_or_first;
                let rc = lc + 1u;
                let ln = TLAS_NODES[lc];
                let rn = TLAS_NODES[rc];
                let tl = abox_fast(p, idir, ln.bmin, ln.bmax, maxt);
                let tr = abox_fast(p, idir, rn.bmin, rn.bmax, maxt);
                if (tl < 1e29 && tr < 1e29) {
                    if (tl < tr) {
                        if (tsp < 47) { tlas_stack[tsp] = rc; tsp = tsp + 1; tlas_stack[tsp] = lc; tsp = tsp + 1; }
                    } else {
                        if (tsp < 47) { tlas_stack[tsp] = lc; tsp = tsp + 1; tlas_stack[tsp] = rc; tsp = tsp + 1; }
                    }
                } else if (tl < 1e29) {
                    if (tsp < 48) { tlas_stack[tsp] = lc; tsp = tsp + 1; }
                } else if (tr < 1e29) {
                    if (tsp < 48) { tlas_stack[tsp] = rc; tsp = tsp + 1; }
                }
            }
        }
    }

    return false;
}

fn trace_any_hit(p: vec3f, d: vec3f, maxt: f32, time: f32, include_excluded: bool) -> bool {
    return trace_any_hit_impl(p, d, maxt, time, include_excluded, false);
}

fn trace_any_hit_shadow(p: vec3f, d: vec3f, maxt: f32, time: f32, include_excluded: bool) -> bool {
    return trace_any_hit_impl(p, d, maxt, time, include_excluded, true);
}

fn eval_capsule_shadow(ro: vec3f, rd: vec3f, max_t: f32, self_mesh_idx: i32) -> f32 {
    let cap_count = min(CAPSULES.cap_header.x, 256u);
    if (cap_count == 0u || max_t <= 1e-4) {
        return 1.0;
    }
    var vis = 1.0;
    for (var k: u32 = 0u; k < cap_count; k = k + 1u) {
        let c = CAPSULES.caps[k];
        let A = c.a_rad.xyz;
        let r = c.a_rad.w;
        if (r <= 1e-5) { continue; }
        let B = c.b_soft.xyz;
        let soft = max(0.15, c.b_soft.w);
        let cm = i32(round(c.cap_meta.x));
        let ab = B - A;
        let ab_len2 = dot(ab, ab);
        var s_seg = 0.0;
        if (ab_len2 > 1e-10) {
            let u_d = dot(ab, rd);
            let w0 = ro - A;
            let denom = ab_len2 - u_d * u_d;
            var t_ray = clamp(dot(A + ab * 0.5 - ro, rd), 0.0, max_t);
            if (abs(denom) > 1e-8) {
                t_ray = clamp((ab_len2 * (-dot(rd, w0)) + u_d * dot(ab, w0)) / denom, 0.0, max_t);
            }
            s_seg = clamp(dot((ro + rd * t_ray) - A, ab) / ab_len2, 0.0, 1.0);
            let t2 = clamp(dot((A + ab * s_seg) - ro, rd), 0.0, max_t);
            s_seg = clamp(dot((ro + rd * t2) - A, ab) / ab_len2, 0.0, 1.0);
        }
        let P_seg = A + ab * s_seg;
        if (self_mesh_idx >= 0 && cm == self_mesh_idx && length(ro - P_seg) < r * 1.15 + 0.015) {
            continue;
        }
        let v = P_seg - ro;
        let d_along = dot(v, rd);
        if (d_along <= 1e-4 || d_along >= max_t) {
            continue;
        }
        let perp = length(v - rd * d_along);
        let pen = max(0.025, 0.085 * soft) * d_along;
        let occ = 1.0 - smoothstep(max(0.0, r - pen * 0.35), r + pen, perp);
        vis = min(vis, 1.0 - occ * 0.96);
        if (vis <= 0.04) {
            return vis;
        }
    }
    return vis;
}

fn eval_capsule_ao(pos: vec3f, n: vec3f, self_mesh_idx: i32) -> f32 {
    let cap_count = min(CAPSULES.cap_header.x, 256u);
    if (cap_count == 0u) {
        return 1.0;
    }
    var max_occ = 0.0;
    for (var k: u32 = 0u; k < cap_count; k = k + 1u) {
        let c = CAPSULES.caps[k];
        let A = c.a_rad.xyz;
        let r = c.a_rad.w;
        if (r <= 1e-5) { continue; }
        let B = c.b_soft.xyz;
        let soft = max(0.15, c.b_soft.w);
        let cm = i32(round(c.cap_meta.x));
        let ab = B - A;
        let ab_len2 = dot(ab, ab);
        let s_seg = select(0.0, clamp(dot(pos - A, ab) / max(ab_len2, 1e-10), 0.0, 1.0), ab_len2 > 1e-10);
        let P_seg = A + ab * s_seg;
        let vp = P_seg - pos;
        let dist = length(vp);
        if (self_mesh_idx >= 0 && cm == self_mesh_idx && dist < r * 1.15 + 0.015) {
            continue;
        }
        let max_range = r * (5.2 * max(0.4, soft));
        if (dist >= max_range || dist <= 1e-5) {
            continue;
        }
        let cos_n = clamp((dot(vp / dist, n) + 0.25) / 1.25, 0.0, 1.0);
        let sin_a = clamp(r / max(dist, r), 0.0, 1.0);
        let falloff = 1.0 - smoothstep(r * 1.05, max_range, dist);
        let cap_occ = clamp(sin_a * sin_a * cos_n * falloff * 1.35, 0.0, 0.68);
        max_occ = max(max_occ, cap_occ);
    }
    return 1.0 - max_occ * 0.88;
}

// --- Cook-Torrance GGX PBR Helpers ---

fn distribution_ggx(ndoth: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let ndoth2 = ndoth * ndoth;
    let denom = ndoth2 * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

fn geometry_schlick_ggx(ndotv: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-5);
}

fn geometry_smith(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3f) -> vec3f {
    return f0 + (vec3f(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3f, roughness: f32) -> vec3f {
    return f0 + (max(vec3f(1.0 - roughness), f0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn env_brdf_approx(f0: vec3f, roughness: f32, ndotv: f32) -> vec3f {
    let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * ndotv)) * r.x + r.y;
    let ab = vec2f(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + ab.y;
}

// Evaluates (kD * albedo + specular * PI) * NdotL so legacy irradiance intensities stay physically matched.
fn eval_pbr_direct(
    N: vec3f,
    V: vec3f,
    L: vec3f,
    albedo: vec3f,
    metallic: f32,
    roughness: f32,
    clearcoat: f32,
) -> vec3f {
    let ndotl = max(dot(N, L), 0.0);
    if (ndotl <= 0.0) { return vec3f(0.0); }
    let ndotv = max(dot(N, V), 1e-4);
    let H = normalize(V + L);
    let ndoth = max(dot(N, H), 0.0);
    let vdoth = max(dot(V, H), 0.0);

    let f0 = mix(vec3f(0.04), albedo, metallic);
    let F = fresnel_schlick(vdoth, f0);
    let D = distribution_ggx(ndoth, roughness);
    let G = geometry_smith(ndotv, ndotl, roughness);

    let spec = (D * G * F) / max(4.0 * ndotv * ndotl, 0.001);
    let kD = (vec3f(1.0) - F) * (1.0 - metallic);

    var brdf = kD * albedo + spec * PI;
    if (clearcoat > 0.01) {
        let cc_rough = 0.08;
        let cc_D = distribution_ggx(ndoth, cc_rough);
        let cc_G = geometry_smith(ndotv, ndotl, cc_rough);
        let cc_F = 0.04 + 0.96 * pow(clamp(1.0 - vdoth, 0.0, 1.0), 5.0);
        let cc_spec = (cc_D * cc_G * cc_F) / max(4.0 * ndotv * ndotl, 0.001);
        brdf = brdf * (1.0 - 0.25 * clearcoat * cc_F) + vec3f(cc_spec * PI * clearcoat);
    }
    return brdf * ndotl;
}

fn light_basis(fwd_in: vec3f) -> mat3x3f {
    let f_len = length(fwd_in);
    let f_ax = select(vec3f(0.0, 0.0, 1.0), fwd_in / max(f_len, 1e-6), f_len > 1e-6);
    let up_ref = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(f_ax.y) > 0.99);
    let r_ax = normalize(cross(up_ref, f_ax));
    let u_ax = cross(f_ax, r_ax);
    return mat3x3f(r_ax, u_ax, f_ax);
}

fn eval_spot_projector(lt: LightGpu, pos: vec3f) -> vec3f {
    if (lt.light_type != LIGHT_SPOT || lt.shape.x < 0.5) {
        return vec3f(1.0);
    }
    let b = light_basis(lt.dir);
    let rel = pos - lt.pos;
    let z = dot(rel, b[2]);
    if (z <= 1e-4) {
        return vec3f(0.0);
    }
    let sin_o = sqrt(max(0.0, 1.0 - lt.cos_outer * lt.cos_outer));
    let tan_o = sin_o / max(lt.cos_outer, 1e-4);
    let proj_uv = vec2f(dot(rel, b[0]), -dot(rel, b[1])) / (2.0 * z * tan_o) + 0.5;
    let uv = clamp(proj_uv, vec2f(0.5 / 512.0), vec2f(511.5 / 512.0));
    let srgb = textureSampleLevel(PBR_TEX, PBR_SAMPLER, uv, i32(round(lt.shape.x)), 0.0).rgb;
    return pow(max(srgb, vec3f(0.0)), vec3f(2.2));
}

fn eval_rect_texture(lt: LightGpu, raw_uv: vec2f, blur_uv: f32) -> vec3f {
    if (lt.light_type != LIGHT_RECT || lt.cos_inner < 0.5) {
        return vec3f(1.0);
    }
    let layer = i32(round(lt.cos_inner));
    let uv = clamp(raw_uv, vec2f(0.5 / 512.0), vec2f(511.5 / 512.0));
    var srgb = textureSampleLevel(PBR_TEX, PBR_SAMPLER, uv, layer, 0.0).rgb;
    if (blur_uv > 1e-4) {
        let d = clamp(blur_uv, 0.0, 0.35);
        let c1 = textureSampleLevel(PBR_TEX, PBR_SAMPLER, clamp(uv + vec2f(d, 0.0), vec2f(0.5 / 512.0), vec2f(511.5 / 512.0)), layer, 0.0).rgb;
        let c2 = textureSampleLevel(PBR_TEX, PBR_SAMPLER, clamp(uv - vec2f(d, 0.0), vec2f(0.5 / 512.0), vec2f(511.5 / 512.0)), layer, 0.0).rgb;
        let c3 = textureSampleLevel(PBR_TEX, PBR_SAMPLER, clamp(uv + vec2f(0.0, d), vec2f(0.5 / 512.0), vec2f(511.5 / 512.0)), layer, 0.0).rgb;
        let c4 = textureSampleLevel(PBR_TEX, PBR_SAMPLER, clamp(uv - vec2f(0.0, d), vec2f(0.5 / 512.0), vec2f(511.5 / 512.0)), layer, 0.0).rgb;
        srgb = srgb * 0.4 + (c1 + c2 + c3 + c4) * 0.15;
    }
    return pow(max(srgb, vec3f(0.0)), vec3f(2.2));
}

fn trace_light_fixtures(p: vec3f, d: vec3f, max_t: f32) -> Hit {
    var best = Hit(
        max_t,
        vec2f(-1.0),
        vec2f(-1.0),
        vec2f(-1.0),
        vec3f(-20.0),
        vec3f(0.0),
        MAT_EMISSIVE,
        vec2f(0.0),
        vec3f(0.0, 1.0, 0.0),
        vec3f(0.0),
    );
    let S = max(U.room_scale, 0.25);

    for (var i: u32 = 0u; i < U.light_count; i = i + 1u) {
        let lt = LIGHTS[i];
        if (lt.enabled == 0u || lt.intensity <= 0.0 || lt.shape.w < 0.5) { continue; }
        let emit_col = lt.color * clamp(lt.intensity * 1.35, 1.5, 16.0);

        if (lt.light_type == LIGHT_POINT || lt.light_type == LIGHT_SPOT) {
            let rad = max(0.008 * S, lt.shape.y);
            let rel = p - lt.pos;
            let t = asphere(rel, d, rad);
            if (t > 1e-4 && t < best.t) {
                let n = normalize(rel + d * t);
                best = Hit(t, vec2f(1.0), vec2f(-1.0), vec2f(-1.0), n, emit_col, MAT_EMISSIVE, vec2f(0.0), vec3f(0.0, 1.0, 0.0), emit_col);
            }
        } else if (lt.light_type == LIGHT_RECT) {
            let b = light_basis(lt.dir);
            let rel = p - lt.pos;
            let lp = vec3f(dot(rel, b[0]), dot(rel, b[1]), dot(rel, b[2]));
            let ld = vec3f(dot(d, b[0]), dot(d, b[1]), dot(d, b[2]));
            let thick = max(0.003 * S, min(lt.shape.x, lt.shape.y) * 0.06);
            let ext = vec3f(lt.shape.x, lt.shape.y, thick);
            let bh = abox_normal(lp, safe_inv(ld), -ext, ext);
            if (bh.near_far.x > 1e-4 && bh.near_far.y > bh.near_far.x && bh.near_far.x < best.t) {
                let wn = normalize(b[0] * bh.n.x + b[1] * bh.n.y + b[2] * bh.n.z);
                let is_emit_face = lt.shape.z > 0.5 || dot(wn, lt.dir) > 0.2;
                var face_col = select(emit_col * 0.2, emit_col, is_emit_face);
                if (is_emit_face && lt.cos_inner >= 0.5) {
                    let hit_lp = lp + ld * bh.near_far.x;
                    let rect_uv = vec2f(hit_lp.x / max(2.0 * lt.shape.x, 1e-4) + 0.5, 0.5 - hit_lp.y / max(2.0 * lt.shape.y, 1e-4));
                    face_col *= eval_rect_texture(lt, rect_uv, 0.0);
                }
                best = Hit(bh.near_far.x, vec2f(1.0), vec2f(-1.0), vec2f(-1.0), wn, face_col, MAT_EMISSIVE, vec2f(0.0), vec3f(0.0, 1.0, 0.0), face_col);
            }
        } else if (lt.light_type == LIGHT_TORUS) {
            let b = light_basis(lt.dir);
            let rel = p - lt.pos;
            let lp = vec3f(dot(rel, b[0]), dot(rel, b[1]), dot(rel, b[2]));
            let ld = vec3f(dot(d, b[0]), dot(d, b[1]), dot(d, b[2]));
            let maj_r = lt.shape.x;
            let min_r = lt.shape.y;
            let ext = vec3f(maj_r + min_r + 0.002 * S, maj_r + min_r + 0.002 * S, min_r + 0.002 * S);
            let bh = abox_normal(lp, safe_inv(ld), -ext, ext);
            if (bh.near_far.y > max(0.0, bh.near_far.x) && bh.near_far.x < best.t) {
                var tm = max(1e-4, bh.near_far.x);
                let tmax = min(bh.near_far.y, best.t);
                var hit_torus = false;
                for (var s: i32 = 0; s < 32; s = s + 1) {
                    if (tm >= tmax) { break; }
                    let q = lp + ld * tm;
                    let sd = length(vec2f(length(q.xy) - maj_r, q.z)) - min_r;
                    if (sd < 0.0008 * S) {
                        hit_torus = true;
                        break;
                    }
                    tm += max(sd * 0.9, 0.0006 * S);
                }
                if (hit_torus && tm < best.t) {
                    let q = lp + ld * tm;
                    let q_len = max(length(q.xy), 1e-6);
                    let ring_p = vec3f(q.xy * (maj_r / q_len), 0.0);
                    let ln = normalize(q - ring_p);
                    let wn = normalize(b[0] * ln.x + b[1] * ln.y + b[2] * ln.z);
                    best = Hit(tm, vec2f(1.0), vec2f(-1.0), vec2f(-1.0), wn, emit_col, MAT_EMISSIVE, vec2f(0.0), vec3f(0.0, 1.0, 0.0), emit_col);
                }
            }
        } else if (lt.light_type == LIGHT_TUBE) {
            let b = light_basis(lt.dir);
            let rel = p - lt.pos;
            let lp = vec3f(dot(rel, b[0]), dot(rel, b[1]), dot(rel, b[2]));
            let ld = vec3f(dot(d, b[0]), dot(d, b[1]), dot(d, b[2]));
            let hl = lt.shape.x;
            let tr = lt.shape.y;
            let ext = vec3f(hl + tr + 0.002 * S, tr + 0.002 * S, tr + 0.002 * S);
            let bh = abox_normal(lp, safe_inv(ld), -ext, ext);
            if (bh.near_far.y > max(0.0, bh.near_far.x) && bh.near_far.x < best.t) {
                var tm = max(1e-4, bh.near_far.x);
                let tmax = min(bh.near_far.y, best.t);
                var hit_tube = false;
                for (var s: i32 = 0; s < 24; s = s + 1) {
                    if (tm >= tmax) { break; }
                    let q = lp + ld * tm;
                    let seg_p = vec3f(clamp(q.x, -hl, hl), 0.0, 0.0);
                    let sd = length(q - seg_p) - tr;
                    if (sd < 0.0008 * S) {
                        hit_tube = true;
                        break;
                    }
                    tm += max(sd * 0.9, 0.0006 * S);
                }
                if (hit_tube && tm < best.t) {
                    let q = lp + ld * tm;
                    let ln = normalize(q - vec3f(clamp(q.x, -hl, hl), 0.0, 0.0));
                    let wn = normalize(b[0] * ln.x + b[1] * ln.y + b[2] * ln.z);
                    best = Hit(tm, vec2f(1.0), vec2f(-1.0), vec2f(-1.0), wn, emit_col, MAT_EMISSIVE, vec2f(0.0), vec3f(0.0, 1.0, 0.0), emit_col);
                }
            }
        }
    }

    return best;
}

fn ign_noise(pix: vec2f, frame_idx: f32) -> f32 {
    let f = frame_idx % 64.0;
    let p = pix + vec2f(f * 5.588238, f * 5.588238);
    return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715))));
}

fn rand2_spatiotemporal(pix: vec2f, frame_idx: f32) -> vec2f {
    let u0 = ign_noise(pix, frame_idx);
    let u1 = ign_noise(pix + vec2f(17.0, 31.0), frame_idx + 11.0);
    return vec2f(u0, u1);
}

fn sample_cone_dir(axis: vec3f, u: vec2f, max_angle_rad: f32) -> vec3f {
    if (max_angle_rad <= 1e-5) { return axis; }
    let r = sqrt(u.x) * tan(max_angle_rad);
    let phi = 2.0 * PI * u.y;
    var up = vec3f(0.0, 1.0, 0.0);
    if (abs(axis.y) > 0.99) {
        up = vec3f(1.0, 0.0, 0.0);
    }
    let tang = normalize(cross(up, axis));
    let bitang = cross(axis, tang);
    return normalize(axis + (tang * cos(phi) + bitang * sin(phi)) * r);
}

fn eval_one_light_ex(
    i: u32,
    pos: vec3f,
    n: vec3f,
    v: vec3f,
    albedo: vec3f,
    pbr: vec3f,
    use_pbr: bool,
    include_excluded: bool,
    rand2: vec2f,
    soft_scale: f32,
    allow_ray_shadows: bool,
    self_mesh_idx: i32,
) -> vec3f {
    let S = max(U.room_scale, 0.25);
    let max_dir_d = 10000.0 * max(S, 1.0);
    let lt = LIGHTS[i];
    if (lt.enabled == 0u || lt.intensity <= 0.0) { return vec3f(0.0); }
    let r_jit = fract(rand2 + vec2f(f32(i) * 0.37, f32(i) * 0.71));

    if (lt.light_type == LIGHT_DIRECTIONAL) {
        let L = -lt.dir;
        let ndotl = dot(n, L);
        if (ndotl <= 0.0) { return vec3f(0.0); }
        var cap_vis = 1.0;
        if (lt.cast_shadows != 0u) {
            if (allow_ray_shadows) {
                let sL = select(L, sample_cone_dir(L, r_jit, 0.022 * soft_scale), soft_scale > 0.0);
                if (trace_any_hit_shadow(pos, sL, max_dir_d, U.anim_time, include_excluded)) {
                    return vec3f(0.0);
                }
            }
            cap_vis = eval_capsule_shadow(pos, L, max_dir_d, self_mesh_idx);
            if (cap_vis <= 1e-4) { return vec3f(0.0); }
        }
        let brdf_n = select(vec3f(ndotl), eval_pbr_direct(n, v, L, albedo, pbr.x, pbr.y, pbr.z), use_pbr);
        return lt.color * (lt.intensity * cap_vis * brdf_n);
    }

    if (lt.light_type == LIGHT_SPOT || lt.light_type == LIGHT_POINT) {
        let to_l = lt.pos - pos;
        let dist2 = dot(to_l, to_l);
        if (dist2 < 1e-7 || dist2 > lt.range * lt.range) { return vec3f(0.0); }
        let dist = sqrt(dist2);
        let L = to_l / dist;
        let ndotl = dot(n, L);
        if (ndotl <= 0.0) { return vec3f(0.0); }

        var cone = 1.0;
        var proj_col = vec3f(1.0);
        if (lt.light_type == LIGHT_SPOT) {
            let cos_theta = dot(-L, lt.dir);
            cone = smoothstep(lt.cos_outer, lt.cos_inner, cos_theta);
            if (cone <= 0.0) { return vec3f(0.0); }
            proj_col = eval_spot_projector(lt, pos);
            if (max(proj_col.x, max(proj_col.y, proj_col.z)) <= 1e-4) { return vec3f(0.0); }
        }

        let ratio = dist / lt.range;
        let win = max(0.0, 1.0 - ratio * ratio);
        let atten = (win * win) / (dist2 + 0.04);
        var cap_vis = 1.0;
        if (lt.cast_shadows != 0u) {
            if (allow_ray_shadows) {
                var sL = L;
                if (soft_scale > 0.0) {
                    let light_rad = min(max(0.032 * S, lt.shape.y) * soft_scale, dist * 0.2);
                    sL = sample_cone_dir(L, r_jit, atan2(light_rad, dist));
                }
                if (trace_any_hit_shadow(pos, sL, max(0.001, dist - 0.004), U.anim_time, include_excluded)) {
                    return vec3f(0.0);
                }
            }
            cap_vis = eval_capsule_shadow(pos, L, max(0.001, dist - 0.004), self_mesh_idx);
            if (cap_vis <= 1e-4) { return vec3f(0.0); }
        }
        let brdf_n = select(vec3f(ndotl), eval_pbr_direct(n, v, L, albedo, pbr.x, pbr.y, pbr.z), use_pbr);
        return lt.color * proj_col * (lt.intensity * cone * atten * cap_vis * brdf_n);
    }

    if (lt.light_type == LIGHT_RECT) {
        let b = light_basis(lt.dir);
        let r_ax = b[0];
        let u_ax = b[1];
        let f_ax = b[2];
        let hx = lt.shape.x;
        let hy = lt.shape.y;
        let two_sided = lt.shape.z > 0.5;

        let rel = pos - lt.pos;
        let lx = clamp(dot(rel, r_ax), -hx, hx);
        let ly = clamp(dot(rel, u_ax), -hy, hy);
        let close_p = lt.pos + r_ax * lx + u_ax * ly;

        let to_c = close_p - pos;
        let dist2 = dot(to_c, to_c);
        if (dist2 < 1e-7 || dist2 > lt.range * lt.range) { return vec3f(0.0); }
        let dist = sqrt(dist2);
        let L = to_c / dist;
        let ndotl = dot(n, L);
        if (ndotl <= 0.0) { return vec3f(0.0); }

        let emit_cos = dot(f_ax, -L);
        let emit_w = select(max(0.0, emit_cos), abs(emit_cos), two_sided);
        if (emit_w <= 1e-4) { return vec3f(0.0); }

        var cap_vis = 1.0;
        if (lt.cast_shadows != 0u) {
            if (allow_ray_shadows) {
                var sp = close_p;
                if (soft_scale > 0.0) {
                    let jitter_xy = (r_jit * 2.0 - 1.0) * soft_scale;
                    sp = lt.pos + r_ax * (jitter_xy.x * hx) + u_ax * (jitter_xy.y * hy);
                }
                let to_sp = sp - pos;
                let s_dist = length(to_sp);
                if (s_dist > 1e-4) {
                    if (trace_any_hit_shadow(pos, to_sp / s_dist, max(0.001, s_dist - 0.004), U.anim_time, include_excluded)) {
                        return vec3f(0.0);
                    }
                }
            }
            cap_vis = eval_capsule_shadow(pos, L, max(0.001, dist - 0.004), self_mesh_idx);
            if (cap_vis <= 1e-4) { return vec3f(0.0); }
        }

        let ratio = dist / lt.range;
        let win = max(0.0, 1.0 - ratio * ratio);
        let area_boost = clamp(0.75 + 1.35 * sqrt(hx * hy) / S, 0.75, 2.2);
        let atten = (win * win) / (dist2 + 0.04) * emit_w * area_boost * cap_vis;

        let diff_uv = vec2f(lx / max(2.0 * hx, 1e-4) + 0.5, 0.5 - ly / max(2.0 * hy, 1e-4));
        let diff_blur = clamp(dist / max(lt.range * 1.4, 1e-4), 0.02, 0.32);
        let diff_tex = eval_rect_texture(lt, diff_uv, diff_blur);

        if (use_pbr) {
            var spec_L = L;
            var spec_uv = diff_uv;
            let R_ref = reflect(-v, n);
            let denom = dot(R_ref, f_ax);
            if (abs(denom) > 1e-4) {
                let t_pl = dot(lt.pos - pos, f_ax) / denom;
                if (t_pl > 0.0) {
                    let hit_pl = pos + R_ref * t_pl - lt.pos;
                    let sx = clamp(dot(hit_pl, r_ax), -hx, hx);
                    let sy = clamp(dot(hit_pl, u_ax), -hy, hy);
                    let spec_p = lt.pos + r_ax * sx + u_ax * sy;
                    let to_spec = spec_p - pos;
                    if (dot(to_spec, to_spec) > 1e-7) {
                        spec_L = normalize(to_spec);
                    }
                    spec_uv = vec2f(sx / max(2.0 * hx, 1e-4) + 0.5, 0.5 - sy / max(2.0 * hy, 1e-4));
                }
            }
            let spec_tex = eval_rect_texture(lt, spec_uv, clamp(pbr.y * 0.35, 0.0, 0.32));
            let diff_part = eval_pbr_direct(n, v, L, albedo, pbr.x, pbr.y, pbr.z) * diff_tex;
            let spec_part = eval_pbr_direct(n, v, spec_L, albedo, pbr.x, pbr.y, pbr.z) * spec_tex;
            let brdf_n = mix(diff_part, spec_part, 0.55);
            return lt.color * (lt.intensity * atten * brdf_n);
        }
        return lt.color * diff_tex * (lt.intensity * ndotl * atten);
    }

    if (lt.light_type == LIGHT_TORUS) {
        let b = light_basis(lt.dir);
        let r_ax = b[0];
        let u_ax = b[1];
        let f_ax = b[2];
        let maj_r = lt.shape.x;
        let min_r = lt.shape.y;

        let rel = pos - lt.pos;
        let px = dot(rel, r_ax);
        let py = dot(rel, u_ax);
        let ang0 = select(0.0, atan2(py, px), px * px + py * py > 1e-8);

        var cap_vis = 1.0;
        if (lt.cast_shadows != 0u) {
            if (allow_ray_shadows) {
                var ang_s = ang0;
                var tube_off = vec3f(0.0);
                if (soft_scale > 0.0) {
                    ang_s = ang0 + (r_jit.x * 2.0 - 1.0) * PI * soft_scale;
                    tube_off = f_ax * ((r_jit.y * 2.0 - 1.0) * min_r * soft_scale);
                }
                let sp = lt.pos + (r_ax * cos(ang_s) + u_ax * sin(ang_s)) * maj_r + tube_off;
                let to_sp = sp - pos;
                let s_dist = length(to_sp);
                if (s_dist > 1e-4) {
                    if (trace_any_hit_shadow(pos, to_sp / s_dist, max(0.001, s_dist - 0.004), U.anim_time, include_excluded)) {
                        return vec3f(0.0);
                    }
                }
            }
            let to_c_t = lt.pos - pos;
            let d_t = length(to_c_t);
            if (d_t > 1e-4) {
                cap_vis = eval_capsule_shadow(pos, to_c_t / d_t, max(0.001, d_t - 0.004), self_mesh_idx);
            }
            if (cap_vis <= 1e-4) { return vec3f(0.0); }
        }

        var ring_sum = vec3f(0.0);
        for (var k: i32 = 0; k < 4; k = k + 1) {
            let ak = ang0 + f32(k) * (PI * 0.5);
            let rp = lt.pos + (r_ax * cos(ak) + u_ax * sin(ak)) * maj_r;
            let to_rp = rp - pos;
            let d2 = dot(to_rp, to_rp);
            if (d2 < 1e-7 || d2 > lt.range * lt.range) { continue; }
            let d1 = sqrt(d2);
            let Lk = to_rp / d1;
            let ndl = dot(n, Lk);
            if (ndl <= 0.0) { continue; }
            let ratio = d1 / lt.range;
            let win = max(0.0, 1.0 - ratio * ratio);
            let atten = (win * win) / (d2 + 0.04);
            let brdf_n = select(vec3f(ndl), eval_pbr_direct(n, v, Lk, albedo, pbr.x, pbr.y, pbr.z), use_pbr);
            ring_sum += lt.color * (lt.intensity * atten * brdf_n);
        }
        return ring_sum * (0.25 * cap_vis);
    }

    // LIGHT_TUBE
    let b = light_basis(lt.dir);
    let r_ax = b[0];
    let u_ax = b[1];
    let hl = lt.shape.x;
    let tr = lt.shape.y;

    let proj = clamp(dot(pos - lt.pos, r_ax), -hl, hl);
    let close_p = lt.pos + r_ax * proj;
    let to_c = close_p - pos;
    let dist2 = dot(to_c, to_c);
    if (dist2 < 1e-7 || dist2 > lt.range * lt.range) { return vec3f(0.0); }
    let dist = sqrt(dist2);
    let L = to_c / dist;
    let ndotl = dot(n, L);
    if (ndotl <= 0.0) { return vec3f(0.0); }

    var cap_vis = 1.0;
    if (lt.cast_shadows != 0u) {
        if (allow_ray_shadows) {
            var sp = close_p;
            if (soft_scale > 0.0) {
                let seg_u = (r_jit.x * 2.0 - 1.0) * hl * soft_scale;
                sp = lt.pos + r_ax * seg_u + u_ax * ((r_jit.y * 2.0 - 1.0) * tr * soft_scale);
            }
            let to_sp = sp - pos;
            let s_dist = length(to_sp);
            if (s_dist > 1e-4) {
                if (trace_any_hit_shadow(pos, to_sp / s_dist, max(0.001, s_dist - 0.004), U.anim_time, include_excluded)) {
                    return vec3f(0.0);
                }
            }
        }
        cap_vis = eval_capsule_shadow(pos, L, max(0.001, dist - 0.004), self_mesh_idx);
        if (cap_vis <= 1e-4) { return vec3f(0.0); }
    }

    let ratio = dist / lt.range;
    let win = max(0.0, 1.0 - ratio * ratio);
    let len_boost = clamp(0.8 + hl / S, 0.8, 2.0);
    let atten = (win * win) / (dist2 + 0.04) * len_boost * cap_vis;

    if (use_pbr) {
        var spec_L = L;
        let R_ref = reflect(-v, n);
        let ro_rel = lt.pos - pos;
        let rd_ax = dot(R_ref, r_ax);
        let denom = max(1.0 - rd_ax * rd_ax, 1e-4);
        let t_seg = clamp((dot(ro_rel, R_ref) * rd_ax - dot(ro_rel, r_ax)) / denom, -hl, hl);
        let spec_p = lt.pos + r_ax * t_seg;
        let to_spec = spec_p - pos;
        if (dot(to_spec, to_spec) > 1e-7) {
            spec_L = normalize(to_spec);
        }
        let diff_part = eval_pbr_direct(n, v, L, albedo, pbr.x, pbr.y, pbr.z);
        let spec_part = eval_pbr_direct(n, v, spec_L, albedo, pbr.x, pbr.y, pbr.z);
        return lt.color * (lt.intensity * atten * mix(diff_part, spec_part, 0.55));
    }
    return lt.color * (lt.intensity * ndotl * atten);
}

fn eval_one_light(
    i: u32,
    pos: vec3f,
    n: vec3f,
    v: vec3f,
    albedo: vec3f,
    pbr: vec3f,
    use_pbr: bool,
    include_excluded: bool,
    rand2: vec2f,
    soft_scale: f32,
    allow_ray_shadows: bool,
) -> vec3f {
    return eval_one_light_ex(i, pos, n, v, albedo, pbr, use_pbr, include_excluded, rand2, soft_scale, allow_ray_shadows, -1);
}

fn eval_lights_impl(
    pos: vec3f,
    n: vec3f,
    v: vec3f,
    albedo: vec3f,
    pbr: vec3f,
    use_pbr: bool,
    include_excluded: bool,
    rand2: vec2f,
    soft_scale: f32,
    allow_ray_shadows: bool,
    self_mesh_idx: i32,
) -> vec3f {
    var sum = vec3f(0.0);
    for (var i: u32 = 0u; i < U.light_count; i = i + 1u) {
        sum += eval_one_light_ex(i, pos, n, v, albedo, pbr, use_pbr, include_excluded, rand2, soft_scale, allow_ray_shadows, self_mesh_idx);
    }
    return sum;
}

fn eval_lights(pos: vec3f, n: vec3f, include_excluded: bool) -> vec3f {
    return eval_lights_impl(pos, n, vec3f(0.0, 1.0, 0.0), vec3f(1.0), vec3f(0.0, 0.85, 0.0), false, include_excluded, vec2f(0.5), 0.0, true, -1);
}

fn eval_lights_pbr(
    pos: vec3f,
    n: vec3f,
    v: vec3f,
    albedo: vec3f,
    pbr: vec3f,
    include_excluded: bool,
) -> vec3f {
    return eval_lights_impl(pos, n, v, albedo, pbr, true, include_excluded, vec2f(0.5), 0.0, true, -1);
}

fn eval_lights_soft(
    pos: vec3f,
    n: vec3f,
    include_excluded: bool,
    rand2: vec2f,
    soft_scale: f32,
) -> vec3f {
    return eval_lights_impl(pos, n, vec3f(0.0, 1.0, 0.0), vec3f(1.0), vec3f(0.0, 0.85, 0.0), false, include_excluded, rand2, soft_scale, true, -1);
}

fn eval_lights_pbr_soft(
    pos: vec3f,
    n: vec3f,
    v: vec3f,
    albedo: vec3f,
    pbr: vec3f,
    include_excluded: bool,
    rand2: vec2f,
    soft_scale: f32,
) -> vec3f {
    return eval_lights_impl(pos, n, v, albedo, pbr, true, include_excluded, rand2, soft_scale, true, -1);
}

fn eval_lights_soft_opt(
    pos: vec3f,
    n: vec3f,
    include_excluded: bool,
    rand2: vec2f,
    soft_scale: f32,
    allow_ray_shadows: bool,
) -> vec3f {
    return eval_lights_impl(pos, n, vec3f(0.0, 1.0, 0.0), vec3f(1.0), vec3f(0.0, 0.85, 0.0), false, include_excluded, rand2, soft_scale, allow_ray_shadows, -1);
}

fn eval_lights_soft_opt_ex(
    pos: vec3f,
    n: vec3f,
    include_excluded: bool,
    rand2: vec2f,
    soft_scale: f32,
    allow_ray_shadows: bool,
    self_mesh_idx: i32,
) -> vec3f {
    return eval_lights_impl(pos, n, vec3f(0.0, 1.0, 0.0), vec3f(1.0), vec3f(0.0, 0.85, 0.0), false, include_excluded, rand2, soft_scale, allow_ray_shadows, self_mesh_idx);
}

fn eval_lights_pbr_soft_opt(
    pos: vec3f,
    n: vec3f,
    v: vec3f,
    albedo: vec3f,
    pbr: vec3f,
    include_excluded: bool,
    rand2: vec2f,
    soft_scale: f32,
    allow_ray_shadows: bool,
) -> vec3f {
    return eval_lights_impl(pos, n, v, albedo, pbr, true, include_excluded, rand2, soft_scale, allow_ray_shadows, -1);
}

fn eval_lights_pbr_soft_opt_ex(
    pos: vec3f,
    n: vec3f,
    v: vec3f,
    albedo: vec3f,
    pbr: vec3f,
    include_excluded: bool,
    rand2: vec2f,
    soft_scale: f32,
    allow_ray_shadows: bool,
    self_mesh_idx: i32,
) -> vec3f {
    return eval_lights_impl(pos, n, v, albedo, pbr, true, include_excluded, rand2, soft_scale, allow_ray_shadows, self_mesh_idx);
}

fn phase_hg(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-3);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

// Evaluates volumetric single-scattering & transmittance along ray [0, max_ray_t].
// Returns vec4f(inscatter.rgb, transmittance).
fn eval_volumetric_opt(
    ro: vec3f,
    rd: vec3f,
    max_ray_t: f32,
    rand_u: f32,
    steps_per_light: i32,
    include_excluded: bool,
    allow_ray_shadows: bool,
) -> vec4f {
    let density = U.vol_params.x;
    if (density <= 1e-4 || U.light_count == 0u || steps_per_light <= 0) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    let S = max(U.room_scale, 0.25);
    let max_vol_t = min(max_ray_t, max(0.5 * S, U.vol_params.z));
    if (max_vol_t <= 1e-4) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    let sigma_t = density * 0.28 / S;
    let total_trans = exp(-sigma_t * max_vol_t);
    let g = clamp(U.vol_params.y, -0.4, 0.92);
    let vol_gain = (density * U.vol_params.w) / S;
    let max_dir_d = 10000.0 * max(S, 1.0);

    var inscatter = vec3f(0.0);

    for (var i: u32 = 0u; i < U.light_count; i = i + 1u) {
        let lt = LIGHTS[i];
        if (lt.enabled == 0u || lt.intensity <= 0.0) { continue; }
        let jit = fract(rand_u + f32(i) * 0.381966);

        if (lt.light_type == LIGHT_DIRECTIONAL) {
            let L = -lt.dir;
            let phase = phase_hg(dot(rd, L), g) * (4.0 * PI);
            let dt = max_vol_t / f32(steps_per_light);
            for (var k: i32 = 0; k < steps_per_light; k = k + 1) {
                let t = (f32(k) + jit) * dt;
                let sp = ro + rd * t;
                var cap_vis = 1.0;
                if (lt.cast_shadows != 0u) {
                    if (allow_ray_shadows && trace_any_hit_shadow(sp, L, max_dir_d, U.anim_time, include_excluded)) {
                        continue;
                    }
                    cap_vis = eval_capsule_shadow(sp, L, max_dir_d, -1);
                    if (cap_vis <= 1e-4) { continue; }
                }
                inscatter += lt.color * (lt.intensity * 0.28 * phase * exp(-sigma_t * t) * vol_gain * dt * cap_vis);
            }
            continue;
        }

        // Positional lights: intersect ray with light bounding sphere
        let shape_pad = select(0.0, lt.shape.x + lt.shape.y, lt.light_type >= LIGHT_RECT);
        let bound_r = lt.range + shape_pad;
        let oc = ro - lt.pos;
        let b_dot = dot(oc, rd);
        let c_val = dot(oc, oc) - bound_r * bound_r;
        let disc = b_dot * b_dot - c_val;
        if (disc <= 0.0) { continue; }
        let sq = sqrt(disc);
        let t_a = max(0.0, -b_dot - sq);
        let t_b = min(max_vol_t, -b_dot + sq);
        if (t_b <= t_a + 1e-4) { continue; }

        // Equi-angular sampling around lt.pos eliminates 1/dist^2 variance & shell banding
        let delta = dot(lt.pos - ro, rd);
        let D = max(length(lt.pos - (ro + rd * delta)), 0.015 * S);
        let theta_a = atan2(t_a - delta, D);
        let theta_b = atan2(t_b - delta, D);
        let theta_span = theta_b - theta_a;
        if (theta_span <= 1e-5) { continue; }
        let d_theta = theta_span / f32(steps_per_light);

        let is_oriented = lt.light_type >= LIGHT_RECT;
        var b_mat = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
        if (is_oriented) {
            b_mat = light_basis(lt.dir);
        }

        for (var k: i32 = 0; k < steps_per_light; k = k + 1) {
            let u = (f32(k) + jit) / f32(steps_per_light);
            let theta = theta_a + theta_span * u;
            let t = delta + D * tan(theta);
            let sp = ro + rd * t;

            var target_p = lt.pos;
            var emit_w = 1.0;
            var rect_uv = vec2f(0.5);

            if (lt.light_type == LIGHT_RECT) {
                let rel = sp - lt.pos;
                let lx = clamp(dot(rel, b_mat[0]), -lt.shape.x, lt.shape.x);
                let ly = clamp(dot(rel, b_mat[1]), -lt.shape.y, lt.shape.y);
                target_p = lt.pos + b_mat[0] * lx + b_mat[1] * ly;
                rect_uv = vec2f(lx / max(2.0 * lt.shape.x, 1e-4) + 0.5, 0.5 - ly / max(2.0 * lt.shape.y, 1e-4));
            } else if (lt.light_type == LIGHT_TORUS) {
                let rel = sp - lt.pos;
                let px = dot(rel, b_mat[0]);
                let py = dot(rel, b_mat[1]);
                let plen = length(vec2f(px, py));
                let r_dir = select(b_mat[0], (b_mat[0] * px + b_mat[1] * py) / plen, plen > 1e-5);
                target_p = lt.pos + r_dir * lt.shape.x;
            } else if (lt.light_type == LIGHT_TUBE) {
                let proj = clamp(dot(sp - lt.pos, b_mat[0]), -lt.shape.x, lt.shape.x);
                target_p = lt.pos + b_mat[0] * proj;
            }

            let to_l = target_p - sp;
            let dist2 = dot(to_l, to_l);
            if (dist2 < 1e-7 || dist2 > lt.range * lt.range) { continue; }
            let dist = sqrt(dist2);
            let L = to_l / dist;

            var proj_col = vec3f(1.0);
            if (lt.light_type == LIGHT_SPOT) {
                let cos_theta = dot(-L, lt.dir);
                emit_w = smoothstep(lt.cos_outer, lt.cos_inner, cos_theta);
                if (emit_w <= 0.0) { continue; }
                proj_col = eval_spot_projector(lt, sp);
            } else if (lt.light_type == LIGHT_RECT) {
                let emit_cos = dot(b_mat[2], -L);
                emit_w = select(max(0.0, emit_cos), abs(emit_cos), lt.shape.z > 0.5);
                if (emit_w <= 1e-4) { continue; }
                emit_w *= clamp(0.75 + 1.35 * sqrt(lt.shape.x * lt.shape.y) / S, 0.75, 2.2);
                proj_col = eval_rect_texture(lt, rect_uv, clamp(dist / max(lt.range * 1.4, 1e-4), 0.02, 0.25));
            } else if (lt.light_type == LIGHT_TUBE) {
                emit_w = clamp(0.8 + lt.shape.x / S, 0.8, 2.0);
            }

            var cap_vis = 1.0;
            if (lt.cast_shadows != 0u) {
                if (allow_ray_shadows && trace_any_hit_shadow(sp, L, max(0.001, dist - 0.004 * S), U.anim_time, include_excluded)) {
                    continue;
                }
                cap_vis = eval_capsule_shadow(sp, L, max(0.001, dist - 0.004 * S), -1);
                if (cap_vis <= 1e-4) { continue; }
            }

            let ratio = dist / lt.range;
            let win = max(0.0, 1.0 - ratio * ratio);
            let atten = (win * win) / (dist2 + 0.04);
            let cos_c = max(cos(theta), 1e-3);
            let step_dt = (D / (cos_c * cos_c)) * d_theta;
            let phase = phase_hg(dot(rd, L), g) * (4.0 * PI);

            inscatter += lt.color * proj_col * (lt.intensity * 0.42 * emit_w * atten * phase * exp(-sigma_t * t) * vol_gain * step_dt * cap_vis);
        }
    }

    return vec4f(inscatter, total_trans);
}

fn eval_volumetric(
    ro: vec3f,
    rd: vec3f,
    max_ray_t: f32,
    rand_u: f32,
    steps_per_light: i32,
    include_excluded: bool,
) -> vec4f {
    return eval_volumetric_opt(ro, rd, max_ray_t, rand_u, steps_per_light, include_excluded, true);
}

fn aces_film(x: vec3f) -> vec3f {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}
