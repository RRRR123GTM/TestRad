// Hybrid & Full-Scene Primary G-Buffer Rasterizer.
// Always rasterizes Triangle BVH meshes (vs_main/fs_main) and, in Rasterizer-Only mode,
// also rasterizes procedural spheres, boxes/walls, room enclosure + holes, Scene 1 swarm orbs,
// and visible light fixtures into the unified G-Buffer + hardware depth buffer.

struct GbCamBasis {
    pos: vec3f,
    right: vec3f,
    up: vec3f,
    forward: vec3f,
}

struct GbVsOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) local_norm: vec3f,
    @location(2) mesh_uv: vec2f,
    @location(3) @interpolate(flat) mesh_idx: u32,
}

struct GbOut {
    @location(0) norm_mesh: vec4f, // xyz = world normal, w = encoded ID (>0 mesh, -1..-9 room, -100.. swarm, -200.. fixture)
    @location(1) uv_pad: vec4f,    // xy = mesh_uv / room_uv
    @location(2) hit_dist: vec4f,  // x = Euclidean ray distance t (-1.0 when empty)
}

fn get_gb_cam() -> GbCamBasis {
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
        return GbCamBasis(pos, right, up, fwd);
    }
    return GbCamBasis(U.cam_pos, U.cam_right, U.cam_up, U.cam_forward);
}

fn gb_project(wp: vec3f, cam: GbCamBasis) -> vec4f {
    let rel = wp - cam.pos;
    let cx = dot(rel, cam.right);
    let cy = dot(rel, cam.up);
    let cz = dot(rel, cam.forward);

    let aspect_x = U.resolution.x / max(U.resolution.y, 1.0);
    let jitter_ndc = vec2f(
        -2.0 * U.jitter_x / max(U.resolution.x, 1.0),
        2.0 * U.jitter_y / max(U.resolution.y, 1.0),
    );
    let S = max(U.room_scale, 0.25);
    let near = 0.001 * min(S, 1.0);
    let far = 5000.0 * max(S, 1.0);

    let clip_xy = vec2f(cx / aspect_x, cy) + jitter_ndc * cz;
    let clip_z = (far / (far - near)) * (cz - near);
    return vec4f(clip_xy, clip_z, cz);
}

fn gb_discard_vs(idx: u32) -> GbVsOut {
    return GbVsOut(vec4f(0.0, 0.0, -2.0, 1.0), vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec2f(0.0), idx);
}

fn unit_cube_vertex(vid: u32) -> array<vec3f, 2> {
    let face = vid / 6u;
    let corner_i = vid % 6u;
    var qx = -1.0;
    var qy = -1.0;
    if (corner_i == 1u || corner_i == 2u || corner_i == 4u) { qx = 1.0; }
    if (corner_i == 2u || corner_i == 4u || corner_i == 5u) { qy = 1.0; }

    var p = vec3f(0.0);
    var n = vec3f(0.0);
    switch face {
        case 0u: { p = vec3f(1.0, qy, qx); n = vec3f(1.0, 0.0, 0.0); }
        case 1u: { p = vec3f(-1.0, qy, -qx); n = vec3f(-1.0, 0.0, 0.0); }
        case 2u: { p = vec3f(qx, 1.0, qy); n = vec3f(0.0, 1.0, 0.0); }
        case 3u: { p = vec3f(qx, -1.0, -qy); n = vec3f(0.0, -1.0, 0.0); }
        case 4u: { p = vec3f(qx, qy, 1.0); n = vec3f(0.0, 0.0, 1.0); }
        default: { p = vec3f(-qx, qy, -1.0); n = vec3f(0.0, 0.0, -1.0); }
    }
    return array<vec3f, 2>(p, n);
}

fn unit_sphere_vertex(vid: u32, seg_u: u32, seg_v: u32) -> vec3f {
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

// --- 1. Triangle BVH Meshes ---

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) inst: u32,
) -> GbVsOut {
    let m = MESHES[inst];
    if ((m.flags & FLAG_VISIBLE) == 0u) {
        return gb_discard_vs(inst);
    }

    let tri_idx = vid / 3u;
    let corner = vid % 3u;
    let tri = TRIS[tri_idx];

    var local_p = tri.v0.xyz;
    var local_n = tri.n0.xyz;
    var mesh_uv = vec2f(tri.v0.w, tri.e1.w);
    if (corner == 1u) {
        local_p = tri.v0.xyz + tri.e1.xyz;
        local_n = tri.n1.xyz;
        mesh_uv = vec2f(tri.e2.w, tri.n0.w);
    } else if (corner == 2u) {
        local_p = tri.v0.xyz + tri.e2.xyz;
        local_n = tri.n2.xyz;
        mesh_uv = vec2f(tri.n1.w, tri.n2.w);
    }

    if (length(local_n) <= 1e-5) {
        let face_n = cross(tri.e1.xyz, tri.e2.xyz);
        let flen = length(face_n);
        local_n = select(vec3f(0.0, 1.0, 0.0), face_n / max(flen, 1e-6), flen > 1e-6);
    } else {
        local_n = normalize(local_n);
    }

    let wp = rot_y_vec(local_p * m.scale, m.rot_y) + m.pos;
    let cam = get_gb_cam();
    return GbVsOut(gb_project(wp, cam), wp, local_n, mesh_uv, inst);
}

@fragment
fn fs_main(frag_in: GbVsOut) -> GbOut {
    let m = MESHES[frag_in.mesh_idx];
    let n_len = length(frag_in.local_norm);
    let n_local = select(vec3f(0.0, 1.0, 0.0), frag_in.local_norm / max(n_len, 1e-6), n_len > 1e-5);
    var wn = normalize(rot_y_vec(n_local, m.rot_y));

    let cam = get_gb_cam();
    let view_vec = frag_in.world_pos - cam.pos;
    if (dot(wn, view_vec) > 0.0) {
        wn = -wn;
    }
    let hit_t = length(view_vec);

    return GbOut(
        vec4f(wn, f32(frag_in.mesh_idx + 1u)),
        vec4f(frag_in.mesh_uv, 0.0, 0.0),
        vec4f(hit_t, 0.0, 0.0, 0.0),
    );
}

// --- 2. Primitive Boxes / Standalone Walls (mesh_type == 2u) ---

@vertex
fn vs_box(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) inst: u32,
) -> GbVsOut {
    let m = MESHES[inst];
    if ((m.flags & FLAG_VISIBLE) == 0u) {
        return gb_discard_vs(inst);
    }
    var local_p = vec3f(0.0);
    var ln = vec3f(0.0, 1.0, 0.0);
    if (vid < 36u) {
        let cv = unit_cube_vertex(vid);
        local_p = cv[0] * m.dims;
        ln = cv[1];
    } else {
        let ob = wall_opening_bounds(m.dims, m.flags);
        if (!ob.is_open || vid >= 60u) {
            return gb_discard_vs(inst);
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
                    return gb_discard_vs(inst);
                }
                local_p = vec3f(x_u, y_bot, z_v);
                ln = vec3f(0.0, 1.0, 0.0);
            }
        }
    }

    let q01 = clamp(local_p / max(m.dims, vec3f(1e-4)), vec3f(-1.0), vec3f(1.0)) * 0.5 + 0.5;
    var box_uv = q01.xy;
    if (abs(ln.x) > 0.5) {
        box_uv = q01.zy;
    } else if (abs(ln.y) > 0.5) {
        box_uv = q01.xz;
    }

    let wp = rot_y_vec(local_p, m.rot_y) + m.pos;
    let cam = get_gb_cam();
    return GbVsOut(gb_project(wp, cam), wp, ln, box_uv, inst);
}

@fragment
fn fs_box(frag_in: GbVsOut) -> GbOut {
    let m = MESHES[frag_in.mesh_idx];
    let lp = rot_y_vec(frag_in.world_pos - m.pos, -m.rot_y);
    if (wall_cutout_discard(lp, frag_in.local_norm, m.dims, m.flags)) {
        discard;
    }
    let n_len = length(frag_in.local_norm);
    let n_local = select(vec3f(0.0, 1.0, 0.0), frag_in.local_norm / max(n_len, 1e-6), n_len > 1e-5);
    var wn = normalize(rot_y_vec(n_local, m.rot_y));

    let cam = get_gb_cam();
    let view_vec = frag_in.world_pos - cam.pos;
    if (dot(wn, view_vec) > 0.0) {
        wn = -wn;
    }
    let hit_t = length(view_vec);

    return GbOut(
        vec4f(wn, f32(frag_in.mesh_idx + 1u)),
        vec4f(frag_in.mesh_uv, 0.0, 0.0),
        vec4f(hit_t, 0.0, 0.0, 0.0),
    );
}

// --- 3. Primitive Spheres (mesh_type == 1u) ---

@vertex
fn vs_sphere(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) inst: u32,
) -> GbVsOut {
    let m = MESHES[inst];
    if ((m.flags & FLAG_VISIBLE) == 0u) {
        return gb_discard_vs(inst);
    }
    let ln = unit_sphere_vertex(vid, 24u, 16u);
    let wp = ln * m.scale + m.pos;
    let cam = get_gb_cam();
    return GbVsOut(gb_project(wp, cam), wp, ln, vec2f(0.0), inst);
}

@fragment
fn fs_sphere(frag_in: GbVsOut) -> GbOut {
    let n_len = length(frag_in.local_norm);
    var wn = select(vec3f(0.0, 1.0, 0.0), frag_in.local_norm / max(n_len, 1e-6), n_len > 1e-5);
    let sph_uv = vec2f(atan2(wn.z, wn.x) / (2.0 * PI) + 0.5, acos(clamp(wn.y, -1.0, 1.0)) / PI);

    let cam = get_gb_cam();
    let view_vec = frag_in.world_pos - cam.pos;
    if (dot(wn, view_vec) > 0.0) {
        wn = -wn;
    }
    let hit_t = length(view_vec);

    return GbOut(
        vec4f(wn, f32(frag_in.mesh_idx + 1u)),
        vec4f(sph_uv, 0.0, 0.0),
        vec4f(hit_t, 0.0, 0.0, 0.0),
    );
}

// --- 4. Room Enclosure + Cutouts & Hole Rims (432 vertices) ---

@vertex
fn vs_room(@builtin(vertex_index) vid: u32) -> GbVsOut {
    if (U.show_room == 0u) {
        return gb_discard_vs(0u);
    }
    let S = max(U.room_scale, 0.25);
    let w0 = U.wall_min.xyz;
    let w1 = U.wall_max.xyz;
    let ws = max(w1 - w0, vec3f(0.1, 0.08, 0.1));
    let iz = U.wall_min.w;
    let iz0 = iz - 0.03 - 1.0 / 256.0;
    let iz1 = iz + 0.03 - 1.0 / 256.0;

    var pn = vec3f(0.0);
    var wn = vec3f(0.0, 1.0, 0.0);
    var ruv = vec2f(0.0);
    var face_id = 0u;

    if (vid < 48u) {
        face_id = vid / 6u;
        let ci = vid % 6u;
        var u = 0.0;
        var v = 0.0;
        if (ci == 1u || ci == 2u || ci == 4u) { u = 1.0; }
        if (ci == 2u || ci == 4u || ci == 5u) { v = 1.0; }

        switch face_id {
            case 0u: {
                // Floor
                pn = vec3f(w0.x + u * ws.x, w0.y, w0.z + v * ws.z);
                wn = vec3f(0.0, 1.0, 0.0);
                ruv = vec2f(u, v);
            }
            case 1u: {
                // Ceiling
                pn = vec3f(w0.x + u * ws.x, w1.y, w0.z + v * ws.z);
                wn = vec3f(0.0, -1.0, 0.0);
                ruv = vec2f(u, v);
            }
            case 2u: {
                // Wall X-
                pn = vec3f(w0.x, w0.y + u * ws.y, w0.z + v * ws.z);
                wn = vec3f(1.0, 0.0, 0.0);
                ruv = vec2f(u * 0.5, v);
            }
            case 3u: {
                // Wall X+
                pn = vec3f(w1.x, w0.y + u * ws.y, w0.z + v * ws.z);
                wn = vec3f(-1.0, 0.0, 0.0);
                ruv = vec2f(u * 0.5, v);
            }
            case 4u: {
                // Wall Z-
                pn = vec3f(w0.x + v * ws.x, w0.y + u * ws.y, w0.z);
                wn = vec3f(0.0, 0.0, 1.0);
                ruv = vec2f(u * 0.5, v);
            }
            case 5u: {
                // Wall Z+
                pn = vec3f(w0.x + v * ws.x, w0.y + u * ws.y, w1.z);
                wn = vec3f(0.0, 0.0, -1.0);
                ruv = vec2f(u * 0.5, v);
            }
            case 6u: {
                // Interior Z-
                pn = vec3f(w0.x + v * ws.x, w0.y + u * ws.y, iz0);
                wn = vec3f(0.0, 0.0, -1.0);
                ruv = vec2f(u * 0.5, v);
            }
            default: {
                // Interior Z+ (face_id == 7u)
                pn = vec3f(w0.x + v * ws.x, w0.y + u * ws.y, iz1);
                wn = vec3f(0.0, 0.0, 1.0);
                ruv = vec2f(u * 0.5, v);
            }
        }
    } else {
        // Two cylindrical hole rims inside the interior wall (32 segments each * 6 verts = 192 each)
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
        let c_ang = cos(ang);
        let s_ang = sin(ang);
        let pz = select(iz0, iz1, dz == 1u);
        pn = vec3f(center_xy.x + c_ang * rad, center_xy.y + s_ang * rad, pz);
        wn = vec3f(-c_ang, -s_ang, 0.0);
        ruv = vec2f(1.0);
    }

    if (!studio_face_visible(min(face_id, 6u))) {
        return gb_discard_vs(face_id);
    }
    let wp = pn * S;
    let cam = get_gb_cam();
    return GbVsOut(gb_project(wp, cam), wp, wn, ruv, face_id);
}

@fragment
fn fs_room(frag_in: GbVsOut) -> GbOut {
    let S = max(U.room_scale, 0.25);
    let w0 = U.wall_min.xyz;
    let w1 = U.wall_max.xyz;
    let ws = max(w1 - w0, vec3f(0.1, 0.08, 0.1));
    let iz = U.wall_min.w;
    let pn = frag_in.world_pos / S;

    if (frag_in.mesh_idx < 6u) {
        if (df_intersection(pn, U.anim_time, w0, ws, w1.y, iz)) {
            discard;
        }
    } else if (frag_in.mesh_idx < 8u) {
        if (interior_intersection(pn, w0, ws)) {
            discard;
        }
    } else {
        if (pn.y < w0.y || pn.y > w1.y) {
            discard;
        }
    }

    let n_len = length(frag_in.local_norm);
    let wn = select(vec3f(0.0, 1.0, 0.0), frag_in.local_norm / max(n_len, 1e-6), n_len > 1e-5);
    let cam = get_gb_cam();
    let hit_t = length(frag_in.world_pos - cam.pos);

    return GbOut(
        vec4f(wn, -(f32(frag_in.mesh_idx) + 1.0)),
        vec4f(frag_in.mesh_uv, 0.0, 0.0),
        vec4f(hit_t, 0.0, 0.0, 0.0),
    );
}

// --- 5. Scene 1 Swarm Orbs (16x12 sphere = 1152 vertices, 9 instances) ---

@vertex
fn vs_swarm(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) inst: u32,
) -> GbVsOut {
    if (i32(U.scene + 0.5) != 1 || inst >= 9u) {
        return gb_discard_vs(100u + inst);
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
    let ln = unit_sphere_vertex(vid, 16u, 12u);
    let wp = center + ln * (0.035 * S);
    let cam = get_gb_cam();
    return GbVsOut(gb_project(wp, cam), wp, ln, vec2f(1.0), 100u + inst);
}

// --- 6. Light Fixtures (1728 vertices, N instances) ---

@vertex
fn vs_fixture(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) inst: u32,
) -> GbVsOut {
    if (inst >= U.light_count) {
        return gb_discard_vs(200u + inst);
    }
    let lt = LIGHTS[inst];
    if (lt.enabled == 0u || lt.intensity <= 0.0 || lt.shape.w < 0.5 || lt.light_type == LIGHT_DIRECTIONAL) {
        return gb_discard_vs(200u + inst);
    }

    let S = max(U.room_scale, 0.25);
    var lp = vec3f(0.0);
    var ln = vec3f(0.0, 1.0, 0.0);
    var wp = lt.pos;
    var wn = vec3f(0.0, 1.0, 0.0);
    var fuv = vec2f(1.0);

    if (lt.light_type == LIGHT_POINT || lt.light_type == LIGHT_SPOT) {
        if (vid >= 1152u) { return gb_discard_vs(200u + inst); }
        let rad = max(0.008 * S, lt.shape.y);
        ln = unit_sphere_vertex(vid, 16u, 12u);
        wp = lt.pos + ln * rad;
        wn = ln;
    } else if (lt.light_type == LIGHT_RECT) {
        if (vid >= 36u) { return gb_discard_vs(200u + inst); }
        let b = light_basis(lt.dir);
        let thick = max(0.003 * S, min(lt.shape.x, lt.shape.y) * 0.06);
        let ext = vec3f(lt.shape.x, lt.shape.y, thick);
        let cv = unit_cube_vertex(vid);
        lp = cv[0] * ext;
        ln = cv[1];
        fuv = vec2f(cv[0].x * 0.5 + 0.5, 0.5 - cv[0].y * 0.5);
        wp = lt.pos + b[0] * lp.x + b[1] * lp.y + b[2] * lp.z;
        wn = normalize(b[0] * ln.x + b[1] * ln.y + b[2] * ln.z);
    } else if (lt.light_type == LIGHT_TORUS) {
        // 24 x 12 torus = 1728 vertices
        let b = light_basis(lt.dir);
        let maj_r = lt.shape.x;
        let min_r = lt.shape.y;
        let quad_idx = vid / 6u;
        let ci = vid % 6u;
        let iu = quad_idx % 24u;
        let iv = quad_idx / 24u;
        var du = 0u;
        var dv = 0u;
        if (ci == 1u || ci == 2u || ci == 4u) { du = 1u; }
        if (ci == 2u || ci == 4u || ci == 5u) { dv = 1u; }
        let phi = (f32(iu + du) / 24.0) * (2.0 * PI);
        let theta = (f32(iv + dv) / 12.0) * (2.0 * PI);
        let c_t = cos(theta);
        let s_t = sin(theta);
        let c_p = cos(phi);
        let s_p = sin(phi);
        let r_ring = maj_r + min_r * c_t;
        lp = vec3f(r_ring * c_p, r_ring * s_p, min_r * s_t);
        ln = vec3f(c_t * c_p, c_t * s_p, s_t);
        wp = lt.pos + b[0] * lp.x + b[1] * lp.y + b[2] * lp.z;
        wn = normalize(b[0] * ln.x + b[1] * ln.y + b[2] * ln.z);
    } else {
        // LIGHT_TUBE: 20 radial x 12 axial rings (capsule) = 1440 vertices
        if (vid >= 1440u) { return gb_discard_vs(200u + inst); }
        let b = light_basis(lt.dir);
        let hl = lt.shape.x;
        let tr = lt.shape.y;
        let quad_idx = vid / 6u;
        let ci = vid % 6u;
        let iu = quad_idx % 20u;
        let iv = quad_idx / 20u;
        var du = 0u;
        var dv = 0u;
        if (ci == 1u || ci == 2u || ci == 4u) { du = 1u; }
        if (ci == 2u || ci == 4u || ci == 5u) { dv = 1u; }
        let phi = (f32(iu + du) / 20.0) * (2.0 * PI);
        let ring = iv + dv;
        var ax_x = 0.0;
        var rad_yz = 0.0;
        var n_x = 0.0;
        var n_yz = 1.0;
        if (ring <= 4u) {
            let a = -0.5 * PI + (f32(ring) / 4.0) * (0.5 * PI);
            n_x = sin(a);
            n_yz = cos(a);
            ax_x = -hl + tr * n_x;
            rad_yz = tr * n_yz;
        } else if (ring >= 8u) {
            let a = (f32(ring - 8u) / 4.0) * (0.5 * PI);
            n_x = sin(a);
            n_yz = cos(a);
            ax_x = hl + tr * n_x;
            rad_yz = tr * n_yz;
        } else {
            let frac = f32(ring - 4u) / 4.0;
            ax_x = mix(-hl, hl, frac);
            rad_yz = tr;
            n_x = 0.0;
            n_yz = 1.0;
        }
        lp = vec3f(ax_x, rad_yz * cos(phi), rad_yz * sin(phi));
        ln = vec3f(n_x, n_yz * cos(phi), n_yz * sin(phi));
        wp = lt.pos + b[0] * lp.x + b[1] * lp.y + b[2] * lp.z;
        wn = normalize(b[0] * ln.x + b[1] * ln.y + b[2] * ln.z);
    }

    let cam = get_gb_cam();
    return GbVsOut(gb_project(wp, cam), wp, wn, fuv, 200u + inst);
}

@fragment
fn fs_emissive(frag_in: GbVsOut) -> GbOut {
    let n_len = length(frag_in.local_norm);
    let wn = select(vec3f(0.0, 1.0, 0.0), frag_in.local_norm / max(n_len, 1e-6), n_len > 1e-5);
    let cam = get_gb_cam();
    let hit_t = length(frag_in.world_pos - cam.pos);
    return GbOut(
        vec4f(wn, -f32(frag_in.mesh_idx)),
        vec4f(frag_in.mesh_uv, 0.0, 0.0),
        vec4f(hit_t, 0.0, 0.0, 0.0),
    );
}
