// Hardware depth-only shadow map vertex & cutout shaders for Rasterizer Only mode.

@group(1) @binding(0) var<uniform> S_VIEW: mat4x4f;

fn shadow_unit_cube_vn(vid: u32) -> array<vec3f, 2> {
    let face = vid / 6u;
    let corner_i = vid % 6u;
    var qx = -1.0;
    var qy = -1.0;
    if (corner_i == 1u || corner_i == 2u || corner_i == 4u) { qx = 1.0; }
    if (corner_i == 2u || corner_i == 4u || corner_i == 5u) { qy = 1.0; }

    switch face {
        case 0u: { return array<vec3f, 2>(vec3f(1.0, qy, qx), vec3f(1.0, 0.0, 0.0)); }
        case 1u: { return array<vec3f, 2>(vec3f(-1.0, qy, -qx), vec3f(-1.0, 0.0, 0.0)); }
        case 2u: { return array<vec3f, 2>(vec3f(qx, 1.0, qy), vec3f(0.0, 1.0, 0.0)); }
        case 3u: { return array<vec3f, 2>(vec3f(qx, -1.0, -qy), vec3f(0.0, -1.0, 0.0)); }
        case 4u: { return array<vec3f, 2>(vec3f(qx, qy, 1.0), vec3f(0.0, 0.0, 1.0)); }
        default: { return array<vec3f, 2>(vec3f(-qx, qy, -1.0), vec3f(0.0, 0.0, -1.0)); }
    }
}

fn shadow_unit_sphere_pos(vid: u32, seg_u: u32, seg_v: u32) -> vec3f {
    let quad_idx = vid / 6u;
    let c_idx = vid % 6u;
    let iu = quad_idx % seg_u;
    let iv = quad_idx / seg_u;

    var du = 0u;
    var dv = 0u;
    if (c_idx == 1u || c_idx == 2u || c_idx == 4u) { du = 1u; }
    if (c_idx == 2u || c_idx == 4u || c_idx == 5u) { dv = 1u; }

    let u = f32(iu + du) / f32(seg_u);
    let v = f32(iv + dv) / f32(seg_v);
    let phi = u * (2.0 * PI);
    let theta = v * PI;
    let sin_t = sin(theta);
    return vec3f(cos(phi) * sin_t, cos(theta), sin(phi) * sin_t);
}

@vertex
fn vs_shadow_mesh(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) inst: u32,
) -> @builtin(position) vec4f {
    let m = MESHES[inst];
    if ((m.flags & (FLAG_VISIBLE | FLAG_CAPSULE_SHADOW)) != FLAG_VISIBLE) {
        return vec4f(0.0, 0.0, -2.0, 1.0);
    }
    let tri_idx = vid / 3u;
    let corner = vid % 3u;
    let tri = TRIS[tri_idx];

    var lp = tri.v0.xyz;
    if (corner == 1u) {
        lp = tri.v0.xyz + tri.e1.xyz;
    } else if (corner == 2u) {
        lp = tri.v0.xyz + tri.e2.xyz;
    }

    let wp = rot_y_vec(lp * m.scale, m.rot_y) + m.pos;
    return S_VIEW * vec4f(wp, 1.0);
}

struct ShadowBoxOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) local_norm: vec3f,
    @location(2) @interpolate(flat) mesh_idx: u32,
}

@vertex
fn vs_shadow_box(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) inst: u32,
) -> ShadowBoxOut {
    let m = MESHES[inst];
    if ((m.flags & FLAG_VISIBLE) == 0u) {
        return ShadowBoxOut(vec4f(0.0, 0.0, -2.0, 1.0), vec3f(0.0), vec3f(0.0, 1.0, 0.0), inst);
    }
    var local_p = vec3f(0.0);
    var ln = vec3f(0.0, 1.0, 0.0);
    if (vid < 36u) {
        let cv = shadow_unit_cube_vn(vid);
        local_p = cv[0] * m.dims;
        ln = cv[1];
    } else {
        let ob = wall_opening_bounds(m.dims, m.flags);
        if (!ob.is_open || vid >= 60u) {
            return ShadowBoxOut(vec4f(0.0, 0.0, -2.0, 1.0), vec3f(0.0), vec3f(0.0, 1.0, 0.0), inst);
        }
        let sub = vid - 36u;
        let quad = sub / 6u;
        let ci = sub % 6u;
        var u01 = 0.0;
        var v01 = 0.0;
        if (ci == 1u || ci == 2u || ci == 4u) { u01 = 1.0; }
        if (ci == 2u || ci == 4u || ci == 5u) { v01 = 1.0; }
        let y_bot = clamp(ob.oy0, -m.dims.y, m.dims.y);
        let y_top = clamp(ob.oy1, -m.dims.y, m.dims.y);
        let z_pos = mix(-m.dims.z, m.dims.z, u01);
        let z_v = mix(-m.dims.z, m.dims.z, v01);
        let x_u = mix(-ob.ox, ob.ox, u01);
        switch quad {
            case 0u: {
                local_p = vec3f(-ob.ox, mix(y_bot, y_top, v01), z_pos);
                ln = vec3f(1.0, 0.0, 0.0);
            }
            case 1u: {
                local_p = vec3f(ob.ox, mix(y_bot, y_top, v01), z_pos);
                ln = vec3f(-1.0, 0.0, 0.0);
            }
            case 2u: {
                local_p = vec3f(x_u, y_top, z_v);
                ln = vec3f(0.0, -1.0, 0.0);
            }
            default: {
                if (ob.oy0 <= -m.dims.y + 1e-4) {
                    return ShadowBoxOut(vec4f(0.0, 0.0, -2.0, 1.0), vec3f(0.0), vec3f(0.0, 1.0, 0.0), inst);
                }
                local_p = vec3f(x_u, y_bot, z_v);
                ln = vec3f(0.0, 1.0, 0.0);
            }
        }
    }
    let wp = rot_y_vec(local_p, m.rot_y) + m.pos;
    return ShadowBoxOut(S_VIEW * vec4f(wp, 1.0), wp, ln, inst);
}

@fragment
fn fs_shadow_box(frag_in: ShadowBoxOut) {
    let m = MESHES[frag_in.mesh_idx];
    let lp = rot_y_vec(frag_in.world_pos - m.pos, -m.rot_y);
    if (wall_cutout_discard(lp, frag_in.local_norm, m.dims, m.flags)) {
        discard;
    }
}

@vertex
fn vs_shadow_sphere(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) inst: u32,
) -> @builtin(position) vec4f {
    let m = MESHES[inst];
    if ((m.flags & FLAG_VISIBLE) == 0u) {
        return vec4f(0.0, 0.0, -2.0, 1.0);
    }
    let ln = shadow_unit_sphere_pos(vid, 24u, 16u);
    let wp = ln * m.scale + m.pos;
    return S_VIEW * vec4f(wp, 1.0);
}

@vertex
fn vs_shadow_swarm(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) inst: u32,
) -> @builtin(position) vec4f {
    if (i32(U.scene + 0.5) != 1 || inst >= 9u) {
        return vec4f(0.0, 0.0, -2.0, 1.0);
    }
    let S = max(U.room_scale, 0.25);
    let w0 = U.wall_min.xyz;
    let w1 = U.wall_max.xyz;
    let ws = max(w1 - w0, vec3f(0.1, 0.08, 0.1));
    let swarm_center = w0 + ws * 0.5;
    let fi = f32(inst);
    let ph = fi * 2.3999632;
    let center = (swarm_center + vec3f(
        0.34 * ws.x * sin(U.anim_time * 0.7 + ph),
        0.34 * ws.y * sin(U.anim_time * 1.1 + ph * 1.7),
        0.34 * ws.z * cos(U.anim_time * 0.7 + ph),
    )) * S;
    let ln = shadow_unit_sphere_pos(vid, 16u, 12u);
    let wp = center + ln * (0.035 * S);
    return S_VIEW * vec4f(wp, 1.0);
}

struct ShadowRoomOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) @interpolate(flat) face_id: u32,
}

@vertex
fn vs_shadow_room(@builtin(vertex_index) vid: u32) -> ShadowRoomOut {
    if (U.show_room == 0u) {
        return ShadowRoomOut(vec4f(0.0, 0.0, -2.0, 1.0), vec3f(0.0), 0u);
    }
    let S = max(U.room_scale, 0.25);
    let w0 = U.wall_min.xyz;
    let w1 = U.wall_max.xyz;
    let ws = max(w1 - w0, vec3f(0.1, 0.08, 0.1));
    let iz = U.wall_min.w;
    let iz0 = iz - 0.03 - 1.0 / 256.0;
    let iz1 = iz + 0.03 - 1.0 / 256.0;

    var pn = vec3f(0.0);
    var face_id = 0u;

    if (vid < 48u) {
        face_id = vid / 6u;
        let ci = vid % 6u;
        var u = 0.0;
        var v = 0.0;
        if (ci == 1u || ci == 2u || ci == 4u) { u = 1.0; }
        if (ci == 2u || ci == 4u || ci == 5u) { v = 1.0; }

        switch face_id {
            case 0u: { pn = vec3f(w0.x + u * ws.x, w0.y, w0.z + v * ws.z); }
            case 1u: { pn = vec3f(w0.x + u * ws.x, w1.y, w0.z + v * ws.z); }
            case 2u: { pn = vec3f(w0.x, w0.y + u * ws.y, w0.z + v * ws.z); }
            case 3u: { pn = vec3f(w1.x, w0.y + u * ws.y, w0.z + v * ws.z); }
            case 4u: { pn = vec3f(w0.x + v * ws.x, w0.y + u * ws.y, w0.z); }
            case 5u: { pn = vec3f(w0.x + v * ws.x, w0.y + u * ws.y, w1.z); }
            case 6u: { pn = vec3f(w0.x + v * ws.x, w0.y + u * ws.y, iz0); }
            default: { pn = vec3f(w0.x + v * ws.x, w0.y + u * ws.y, iz1); }
        }
    } else {
        face_id = 8u;
        let cyl_v = vid - 48u;
        let cyl_idx = cyl_v / 192u;
        let local_v = cyl_v % 192u;
        let seg = local_v / 6u;
        let ci = local_v % 6u;

        var ds = 0u;
        var dz = 0u;
        if (ci == 1u || ci == 2u || ci == 4u) { ds = 1u; }
        if (ci == 2u || ci == 4u || ci == 5u) { dz = 1u; }

        let ang = (f32(seg + ds) / 32.0) * (2.0 * PI);
        let r_scale = min(1.0, min(ws.x, ws.y * 2.0));
        var center_xy = vec2f(w0.x + 0.5 * ws.x, w0.y);
        var rad = 0.25 * r_scale;
        if (cyl_idx == 1u) {
            center_xy = vec2f(w0.x + 0.87 * ws.x, w0.y + 0.5 * ws.y);
            rad = 0.12 * r_scale;
        }
        let pz = select(iz0, iz1, dz == 1u);
        pn = vec3f(center_xy.x + cos(ang) * rad, center_xy.y + sin(ang) * rad, pz);
    }

    if (!studio_face_visible(min(face_id, 6u))) {
        return ShadowRoomOut(vec4f(0.0, 0.0, -2.0, 1.0), vec3f(0.0), face_id);
    }
    let wp = pn * S;
    return ShadowRoomOut(S_VIEW * vec4f(wp, 1.0), wp, face_id);
}

@fragment
fn fs_shadow_room(frag_in: ShadowRoomOut) {
    let S = max(U.room_scale, 0.25);
    let w0 = U.wall_min.xyz;
    let w1 = U.wall_max.xyz;
    let ws = max(w1 - w0, vec3f(0.1, 0.08, 0.1));
    let iz = U.wall_min.w;
    let pn = frag_in.world_pos / S;

    if (frag_in.face_id < 6u) {
        if (df_intersection(pn, U.anim_time, w0, ws, w1.y, iz)) {
            discard;
        }
    } else if (frag_in.face_id < 8u) {
        if (interior_intersection(pn, w0, ws)) {
            discard;
        }
    } else {
        if (pn.y < w0.y || pn.y > w1.y) {
            discard;
        }
    }
}
