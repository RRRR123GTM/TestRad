// 2D Surface Radiance Cascades for static diffuse mesh proxy boxes (6 levels: C = 5 -> 0, 64x64 per face).
// Runs identical angular probing, hierarchical merging, and solid-angle integration as room walls,
// with zero temporal accumulation so there is no ghosting or noise.

struct ProxyCascadeParams {
    cascade: u32,
    face_count: u32,
    _p0: u32,
    _p1: u32,
}

@group(1) @binding(0) var proxy_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(1) var proxy_parent_tex: texture_2d<f32>;
@group(1) @binding(2) var prev_proxy_c0_tex: texture_2d<f32>;
@group(1) @binding(3) var room_c0_tex: texture_2d<f32>;
@group(1) @binding(4) var wall_c0_tex: texture_2d<f32>;
@group(1) @binding(5) var bilin: sampler;
@group(1) @binding(6) var<storage, read> PROBE_GRID: array<ProbeSh>;
@group(1) @binding(7) var<storage, read> PROXY_FACES: array<u32>;
@group(1) @binding(8) var<uniform> C: ProxyCascadeParams;

const PA_ROOM_ATLAS_SIZE: vec2f = vec2f(1280.0, 256.0);
const PROXY_TILE_RES: f32 = 64.0;

fn pa_load_parent(uv: vec2f) -> vec4f {
    return textureLoad(proxy_parent_tex, vec2i(uv), 0);
}

fn pa_sample_room_c0(uv: vec2f) -> vec4f {
    return textureSampleLevel(room_c0_tex, bilin, uv / PA_ROOM_ATLAS_SIZE, 0.0);
}

fn pa_room_irradiance_at(hit: Hit) -> vec3f {
    let suv = clamp(hit.uv * 128.0, vec2f(0.5), hit.res * 0.5 - 0.5) + hit.uvo;
    return pa_sample_room_c0(suv).xyz +
           pa_sample_room_c0(suv + vec2f(hit.res.x * 0.5, 0.0)).xyz +
           pa_sample_room_c0(suv + vec2f(0.0, hit.res.y * 0.5)).xyz +
           pa_sample_room_c0(suv + hit.res * 0.5).xyz;
}

fn pa_wall_c0_irradiance(world_hit_pos: vec3f, wn: vec3f, m: MeshGpu) -> vec4f {
    let base_1based = u32(round(m.pbr_params.w));
    if (base_1based == 0u || (m.flags & FLAG_PROXY_BOX) != 0u) {
        return vec4f(0.0);
    }
    let lp = rot_y_vec(world_hit_pos - m.pos, -m.rot_y);
    if (is_wall_inner_reveal(lp, wn, m)) {
        return vec4f(0.0);
    }
    let fuv = box_face_uv_from_local(lp, m.dims);
    let tile_slot = (base_1based - 1u) + u32(clamp(fuv.z + 0.5, 0.0, 5.0));
    let col_idx = f32(tile_slot % WALL_ATLAS_COLS);
    let row_idx = f32(tile_slot / WALL_ATLAS_COLS);
    let tile_origin = vec2f(col_idx, row_idx) * f32(WALL_TILE_SIZE);
    let wall_atlas_size = vec2f(WALL_ATLAS_W, WALL_ATLAS_H);
    let half_t = f32(WALL_TILE_SIZE) * 0.5;
    let suv = clamp(fuv.xy * half_t, vec2f(0.5), vec2f(half_t - 0.5)) + tile_origin;
    return vec4f(
        textureSampleLevel(wall_c0_tex, bilin, suv / wall_atlas_size, 0.0).xyz +
        textureSampleLevel(wall_c0_tex, bilin, (suv + vec2f(half_t, 0.0)) / wall_atlas_size, 0.0).xyz +
        textureSampleLevel(wall_c0_tex, bilin, (suv + vec2f(0.0, half_t)) / wall_atlas_size, 0.0).xyz +
        textureSampleLevel(wall_c0_tex, bilin, (suv + vec2f(half_t, half_t)) / wall_atlas_size, 0.0).xyz,
        1.0,
    );
}

fn pa_sample_prev_proxy_face(base_0based: u32, face_id: u32, face_uv: vec2f) -> vec3f {
    let tile_idx = base_0based + face_id;
    let tc = tile_idx % PROXY_ATLAS_COLS;
    let tr = tile_idx / PROXY_ATLAS_COLS;
    let tile_origin = vec2f(f32(tc * PROXY_TILE_SIZE), f32(tr * PROXY_TILE_SIZE));
    let pa_size = vec2f(PROXY_ATLAS_W, PROXY_ATLAS_H);
    let half_t = f32(PROXY_TILE_SIZE) * 0.5;
    let suv = clamp(face_uv * half_t, vec2f(0.5), vec2f(half_t - 0.5)) + tile_origin;
    return textureSampleLevel(prev_proxy_c0_tex, bilin, suv / pa_size, 0.0).xyz +
           textureSampleLevel(prev_proxy_c0_tex, bilin, (suv + vec2f(half_t, 0.0)) / pa_size, 0.0).xyz +
           textureSampleLevel(prev_proxy_c0_tex, bilin, (suv + vec2f(0.0, half_t)) / pa_size, 0.0).xyz +
           textureSampleLevel(prev_proxy_c0_tex, bilin, (suv + vec2f(half_t, half_t)) / pa_size, 0.0).xyz;
}

fn pa_prev_proxy_irradiance(world_hit_pos: vec3f, wn: vec3f, m: MeshGpu, S: f32) -> vec4f {
    if ((m.flags & FLAG_PROXY_BOX) == 0u || m.pbr_params.w < 0.5) {
        return vec4f(0.0);
    }
    let base_0based = u32(round(m.pbr_params.w)) - 1u;
    if (base_0based + 5u >= MAX_PROXY_SLOTS) {
        return vec4f(0.0);
    }
    let pb = proxy_box_bounds(m, S);
    let lp = rot_y_vec(world_hit_pos - m.pos, -m.rot_y) - pb.center;
    let ln = normalize(rot_y_vec(wn, -m.rot_y));
    let q01 = clamp(lp / max(pb.he, vec3f(1e-4)) * 0.5 + 0.5, vec3f(0.0), vec3f(1.0));

    var acc = vec3f(0.0);
    var wsum = 0.0;
    let wxp = max(0.0, ln.x);
    if (wxp > 1e-4) { acc += pa_sample_prev_proxy_face(base_0based, 0u, q01.zy) * wxp; wsum += wxp; }
    let wxm = max(0.0, -ln.x);
    if (wxm > 1e-4) { acc += pa_sample_prev_proxy_face(base_0based, 1u, q01.zy) * wxm; wsum += wxm; }
    let wyp = max(0.0, ln.y);
    if (wyp > 1e-4) { acc += pa_sample_prev_proxy_face(base_0based, 2u, q01.xz) * wyp; wsum += wyp; }
    let wym = max(0.0, -ln.y);
    if (wym > 1e-4) { acc += pa_sample_prev_proxy_face(base_0based, 3u, q01.xz) * wym; wsum += wym; }
    let wzp = max(0.0, ln.z);
    if (wzp > 1e-4) { acc += pa_sample_prev_proxy_face(base_0based, 4u, q01.xy) * wzp; wsum += wzp; }
    let wzm = max(0.0, -ln.z);
    if (wzm > 1e-4) { acc += pa_sample_prev_proxy_face(base_0based, 5u, q01.xy) * wzm; wsum += wzm; }

    if (wsum > 1e-4) {
        return vec4f(acc / wsum, 1.0);
    }
    return vec4f(0.0);
}

fn pa_eval_probe_sh(p: ProbeSh, n: vec3f) -> vec3f {
    let r = max(0.0, p.sh_r.x + p.sh_r.y * n.x + p.sh_r.z * n.y + p.sh_r.w * n.z);
    let g = max(0.0, p.sh_g.x + p.sh_g.y * n.x + p.sh_g.z * n.y + p.sh_g.w * n.z);
    let b = max(0.0, p.sh_b.x + p.sh_b.y * n.x + p.sh_b.z * n.y + p.sh_b.w * n.z);
    return vec3f(r, g, b);
}

fn pa_sample_probe_grid(world_pos: vec3f, n: vec3f, S: f32) -> vec3f {
    let gmin = U.rad_min.xyz;
    let gmax = max(U.rad_max.xyz, gmin + vec3f(0.05 * S));
    let span = gmax - gmin;
    let biased_pos = clamp(world_pos + n * (0.04 * S), gmin, gmax);
    let grid_steps = vec3f(f32(GRID_X - 1u), f32(GRID_Y - 1u), f32(GRID_Z - 1u));
    let gcoord = ((biased_pos - gmin) / span) * grid_steps;
    let i0 = vec3u(clamp(floor(gcoord), vec3f(0.0), vec3f(f32(GRID_X - 2u), f32(GRID_Y - 2u), f32(GRID_Z - 2u))));
    let f = clamp(gcoord - vec3f(i0), vec3f(0.0), vec3f(1.0));
    let cell_min = max(0.025 * S, min(span.x / f32(GRID_X - 1u), min(span.y / f32(GRID_Y - 1u), span.z / f32(GRID_Z - 1u))) * 0.50);

    var accum = vec3f(0.0);
    var wsum = 0.0;
    var f_acc = vec3f(0.0);
    var f_sum = 0.0;

    for (var dz: u32 = 0u; dz < 2u; dz = dz + 1u) {
        let wz = select(1.0 - f.z, f.z, dz == 1u);
        for (var dy: u32 = 0u; dy < 2u; dy = dy + 1u) {
            let wy = select(1.0 - f.y, f.y, dy == 1u);
            for (var dx: u32 = 0u; dx < 2u; dx = dx + 1u) {
                let wx = select(1.0 - f.x, f.x, dx == 1u);
                let p_coord = vec3f(f32(i0.x + dx), f32(i0.y + dy), f32(i0.z + dz)) / grid_steps;
                let pr = PROBE_GRID[(i0.x + dx) + (i0.y + dy) * GRID_X + (i0.z + dz) * GRID_X * GRID_Y];
                let probe_pos = mix(gmin, gmax, p_coord) + pr.reloc.xyz;
                let to_probe = probe_pos - biased_pos;
                let dist = length(to_probe);
                var dir_w = 1.0;
                var cheb_w = 1.0;
                if (dist > 1e-4) {
                    let wrap = clamp((dot(to_probe / dist, n) + 1.0) * 0.5, 0.0, 1.0);
                    dir_w = wrap * wrap + 0.16;
                    if (pr.probe_info.w > 0.5) {
                        let mean_d = pr.probe_info.y;
                        let mean_d2 = pr.probe_info.z;
                        if (dist > mean_d) {
                            let variance = max(abs(mean_d2 - mean_d * mean_d), cell_min * cell_min * 0.55);
                            let diff_d = dist - mean_d;
                            let cheb = variance / (variance + diff_d * diff_d);
                            cheb_w = max(0.04, mix(cheb, cheb * cheb, 0.35));
                        }
                    }
                }
                let w = max(1e-5, wx * wy * wz * dir_w * cheb_w);
                let v = pa_eval_probe_sh(pr, n);
                f_acc += v * w;
                f_sum += w;
                if (pr.probe_info.x > 0.5 && pr.probe_info.w > 0.5) {
                    accum += v * w;
                    wsum += w;
                }
            }
        }
    }
    if (wsum > 1e-4) {
        return accum / wsum;
    }
    if (f_sum > 1e-4) {
        return f_acc / f_sum;
    }
    let ibl_on = (U.taa_flags & 64u) != 0u;
    let env = select(get_sky_light(n), sample_ibl_env(n, 0.72), ibl_on);
    return select(vec3f(0.0), env * 0.45, U.scene < 0.5 || U.show_room == 0u);
}

struct ProxyFaceBasis {
    tan: vec3f,
    bit: vec3f,
    nor: vec3f,
    orig: vec3f,
    span: vec2f,
}

fn proxy_face_basis(m: MeshGpu, pb: ProxyBoxBounds, face_id: u32) -> ProxyFaceBasis {
    let lx = max(pb.he.x, 1e-4);
    let ly = max(pb.he.y, 1e-4);
    let lz = max(pb.he.z, 1e-4);

    var lorig = vec3f(0.0);
    var ltan = vec3f(1.0, 0.0, 0.0);
    var lbit = vec3f(0.0, 1.0, 0.0);
    var lnor = vec3f(0.0, 0.0, 1.0);
    var span = vec2f(2.0 * lx, 2.0 * ly);

    switch face_id {
        case 0u: {
            lorig = pb.center + vec3f(lx, -ly, -lz);
            ltan = vec3f(0.0, 0.0, 1.0);
            lbit = vec3f(0.0, 1.0, 0.0);
            lnor = vec3f(1.0, 0.0, 0.0);
            span = vec2f(2.0 * lz, 2.0 * ly);
        }
        case 1u: {
            lorig = pb.center + vec3f(-lx, -ly, -lz);
            ltan = vec3f(0.0, 0.0, 1.0);
            lbit = vec3f(0.0, 1.0, 0.0);
            lnor = vec3f(-1.0, 0.0, 0.0);
            span = vec2f(2.0 * lz, 2.0 * ly);
        }
        case 2u: {
            lorig = pb.center + vec3f(-lx, ly, -lz);
            ltan = vec3f(1.0, 0.0, 0.0);
            lbit = vec3f(0.0, 0.0, 1.0);
            lnor = vec3f(0.0, 1.0, 0.0);
            span = vec2f(2.0 * lx, 2.0 * lz);
        }
        case 3u: {
            lorig = pb.center + vec3f(-lx, -ly, -lz);
            ltan = vec3f(1.0, 0.0, 0.0);
            lbit = vec3f(0.0, 0.0, 1.0);
            lnor = vec3f(0.0, -1.0, 0.0);
            span = vec2f(2.0 * lx, 2.0 * lz);
        }
        case 4u: {
            lorig = pb.center + vec3f(-lx, -ly, lz);
            ltan = vec3f(1.0, 0.0, 0.0);
            lbit = vec3f(0.0, 1.0, 0.0);
            lnor = vec3f(0.0, 0.0, 1.0);
            span = vec2f(2.0 * lx, 2.0 * ly);
        }
        default: {
            lorig = pb.center + vec3f(-lx, -ly, -lz);
            ltan = vec3f(1.0, 0.0, 0.0);
            lbit = vec3f(0.0, 1.0, 0.0);
            lnor = vec3f(0.0, 0.0, -1.0);
            span = vec2f(2.0 * lx, 2.0 * ly);
        }
    }

    let worig = m.pos + rot_y_vec(lorig, m.rot_y);
    let wtan = normalize(rot_y_vec(ltan, m.rot_y));
    let wbit = normalize(rot_y_vec(lbit, m.rot_y));
    let wnor = normalize(rot_y_vec(lnor, m.rot_y));
    return ProxyFaceBasis(wtan, wbit, wnor, worig, span);
}

fn pa_weighted_sample(
    luvo: vec2f,
    luvd: vec2f,
    luvp: vec2f,
    uvo: vec2f,
    probe_pos: vec3f,
    g_tan: vec3f,
    g_bit: vec3f,
    g_orig: vec3f,
    g_span: vec2f,
    l_probe_size: f32,
    S: f32,
) -> vec4f {
    let last_probe_pos = g_orig +
                         g_tan * (luvp.x * l_probe_size * g_span.x / PROXY_TILE_RES) +
                         g_bit * (luvp.y * l_probe_size * g_span.y / PROXY_TILE_RES);
    let rel_vec = probe_pos - last_probe_pos;
    let theta = (l_probe_size * 0.5 - 0.5) / (l_probe_size * 0.5) * PI * 0.5;
    let phi = atan2(-dot(rel_vec, g_tan), -dot(rel_vec, g_bit));
    let phi_i = floor((phi / PI * 0.5 + 0.5) * (4.0 + 8.0 * (l_probe_size * 0.5 - 1.0))) + 0.5;
    var phi_uv: vec2f;
    let phi_len = l_probe_size - 1.0;
    if (phi_i < phi_len) {
        phi_uv = vec2f(l_probe_size - 0.5, l_probe_size - phi_i);
    } else if (phi_i < phi_len * 2.0) {
        phi_uv = vec2f(l_probe_size - (phi_i - phi_len), 0.5);
    } else if (phi_i < phi_len * 3.0) {
        phi_uv = vec2f(0.5, phi_i - phi_len * 2.0);
    } else {
        phi_uv = vec2f(phi_i - phi_len * 3.0, l_probe_size - 0.5);
    }
    let l_probe_ray_dist = pa_load_parent(luvo + floor(phi_uv) * uvo + luvp).w;
    if (l_probe_ray_dist < -0.5 || length(rel_vec) < l_probe_ray_dist * cos(PI * 0.5 - theta) + 0.01 * S) {
        let luv = luvo + luvd + clamp(luvp, vec2f(0.5), uvo - 0.5);
        return vec4f(
            pa_load_parent(luv).xyz +
            pa_load_parent(luv + vec2f(uvo.x, 0.0)).xyz +
            pa_load_parent(luv + vec2f(0.0, uvo.y)).xyz +
            pa_load_parent(luv + uvo).xyz,
            1.0,
        );
    }
    return vec4f(0.0);
}

@compute @workgroup_size(8, 8, 1)
fn proxy_atlas_main(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.z >= C.face_count || gid.x >= PROXY_TILE_SIZE || gid.y >= PROXY_TILE_SIZE) {
        return;
    }

    let tile_idx = gid.z;
    let packed = PROXY_FACES[tile_idx];
    let mesh_idx = packed >> 3u;
    let face_id = packed & 7u;
    let tc = tile_idx % PROXY_ATLAS_COLS;
    let tr = tile_idx / PROXY_ATLAS_COLS;
    let tile_origin = vec2f(f32(tc * PROXY_TILE_SIZE), f32(tr * PROXY_TILE_SIZE));
    let out_px = vec2i(i32(tc * PROXY_TILE_SIZE + gid.x), i32(tr * PROXY_TILE_SIZE + gid.y));

    if (mesh_idx >= U.mesh_count) {
        textureStore(proxy_out, out_px, vec4f(0.0));
        return;
    }

    let m = MESHES[mesh_idx];
    let S = max(U.room_scale, 0.25);
    let pb = proxy_box_bounds(m, S);
    let b = proxy_face_basis(m, pb, face_id);
    let mod_uv = vec2f(f32(gid.x), f32(gid.y)) + 0.5;

    let probe_cascade = f32(C.cascade);
    let probe_size = exp2(probe_cascade + 1.0);
    let probe_positions = vec2f(PROXY_TILE_RES / probe_size);

    let probe_pos = b.orig +
                    (mod_uv.x % probe_positions.x) * (probe_size * b.span.x / PROXY_TILE_RES) * b.tan +
                    (mod_uv.y % probe_positions.y) * (probe_size * b.span.y / PROXY_TILE_RES) * b.bit;
    let probe_uv = floor(mod_uv / probe_positions) + 0.5;
    let probe_rel = probe_uv - probe_size * 0.5;
    let probe_thetai = max(abs(probe_rel.x), abs(probe_rel.y));
    let probe_theta = probe_thetai / probe_size * PI_TYPO;

    var probe_phi = 0.0;
    if (probe_rel.x + 0.5 > probe_thetai && probe_rel.y - 0.5 > -probe_thetai) {
        probe_phi = probe_rel.x - probe_rel.y;
    } else if (probe_rel.y - 0.5 < -probe_thetai && probe_rel.x - 0.5 > -probe_thetai) {
        probe_phi = probe_thetai * 2.0 - probe_rel.y - probe_rel.x;
    } else if (probe_rel.x - 0.5 < -probe_thetai && probe_rel.y + 0.5 < probe_thetai) {
        probe_phi = probe_thetai * 4.0 - probe_rel.x + probe_rel.y;
    } else if (probe_rel.y + 0.5 > probe_thetai && probe_rel.x + 0.5 < probe_thetai) {
        probe_phi = probe_thetai * 8.0 - (probe_rel.y - probe_rel.x);
    }
    probe_phi = probe_phi * PI * 2.0 / (4.0 + 8.0 * floor(probe_thetai));

    let local_dir = vec3f(vec2f(sin(probe_phi), cos(probe_phi)) * sin(probe_theta), cos(probe_theta));
    let probe_dir = local_dir.x * b.tan + local_dir.y * b.bit + local_dir.z * b.nor;

    let world_span = max(S, max(b.span.x, b.span.y));
    var t_interval = ((1.0 / 32.0) * probe_size * 2.0) * world_span;
    if (probe_cascade > 4.5) {
        t_interval = 10000.0 * S;
    }
    let do_lights = (U.quality >= 2u) || (U.quality == 1u && C.cascade <= 3u) || (C.cascade <= 2u);
    let sun_dir = get_sun_direction(U.anim_time);
    let sun_light = get_sun_light(U.anim_time);
    let max_sun_d = 10000.0 * max(S, 1.0);

    var output = vec4f(0.0);
    var ray_origin = probe_pos + b.nor * (0.002 * min(S, 2.0));
    if (U.show_room != 0u) {
        let rw0 = U.wall_min.xyz * S;
        let rw1 = U.wall_max.xyz * S;
        let wcenter = m.pos + rot_y_vec(pb.center, m.rot_y);
        if (all(wcenter >= rw0) && all(wcenter <= rw1)) {
            let eps = 0.002 * S;
            ray_origin = clamp(ray_origin, rw0 + vec3f(eps), rw1 - vec3f(eps));
        }
    }

    let ray_hit = trace_ray(ray_origin, probe_dir, t_interval, U.anim_time, false);
    if (ray_hit.n.x > -1.5) {
        output.w = ray_hit.t;
        if (ray_hit.mat_type == MAT_MIRROR) {
            // Mirror surface: blocker distance only
        } else if (ray_hit.mat_type == MAT_EMISSIVE) {
            output = vec4f(ray_hit.c, output.w);
        } else if (ray_hit.mat_type == MAT_OBJECT_DIFFUSE) {
            if (dot(ray_hit.n, probe_dir) < 0.0) {
                let s_nor = ray_hit.n;
                let hp = ray_origin + probe_dir * ray_hit.t;
                let s_pos = hp + s_nor * (0.002 * min(S, 2.0));
                var col = vec3f(0.0);
                var sampled_hi = false;
                let hit_mi = i32(round(ray_hit.uvo.x));
                if (hit_mi >= 0 && hit_mi < i32(U.mesh_count)) {
                    let hm = MESHES[u32(hit_mi)];
                    if ((hm.flags & FLAG_PROXY_BOX) != 0u && hm.pbr_params.w > 0.5) {
                        let pa_prev = pa_prev_proxy_irradiance(hp, s_nor, hm, S);
                        if (pa_prev.w > 0.5) {
                            col = pa_prev.xyz;
                            sampled_hi = true;
                        }
                    } else if (hm.mesh_type == 2u && hm.pbr_params.w > 0.5) {
                        let wa_cur = pa_wall_c0_irradiance(hp, s_nor, hm);
                        if (wa_cur.w > 0.5) {
                            col = wa_cur.xyz;
                            sampled_hi = true;
                        }
                    }
                }
                if (!sampled_hi) {
                    col = pa_sample_probe_grid(s_pos, s_nor, S);
                }
                if (do_lights) {
                    col += eval_lights(s_pos, s_nor, false);
                    if (U.show_room == 0u && dot(s_nor, sun_dir) > 0.0) {
                        if (!trace_any_hit(s_pos, sun_dir, max_sun_d, U.anim_time, false)) {
                            col += sun_light * dot(s_nor, sun_dir);
                        }
                    }
                }
                let diffuse_albedo = ray_hit.c * (1.0 - ray_hit.pbr.x);
                output = vec4f(col * diffuse_albedo + ray_hit.emissive_c, output.w);
            }
        } else {
            if (dot(ray_hit.n, probe_dir) < 0.0) {
                var col = pa_room_irradiance_at(ray_hit);
                let s_nor = ray_hit.n;
                let s_pos = ray_origin + probe_dir * ray_hit.t + s_nor * (0.001 * S);
                if (do_lights) {
                    col += eval_lights(s_pos, s_nor, false);
                }
                output = vec4f(col * ray_hit.c, output.w);
            }
        }
    } else {
        let env = select(get_sky_light(probe_dir), sample_ibl_env(probe_dir, 0.55), (U.taa_flags & 64u) != 0u);
        output = vec4f(env, -1.0);
    }

    var rgb = output.xyz * (cos(probe_theta - PI / probe_size) - cos(probe_theta + PI / probe_size)) /
              (4.0 + 8.0 * floor(probe_thetai));
    rgb *= cos(probe_theta);

    if (C.cascade < 5u) {
        var interp_min_dist = ((1.0 / 128.0) * probe_size * 1.5) * world_span;
        var interp_max_interval = interp_min_dist;
        if (C.cascade == 0u) {
            interp_min_dist = 0.0;
            interp_max_interval *= 2.0;
        }
        let l = 1.0 - clamp((ray_hit.t - interp_min_dist) / interp_max_interval, 0.0, 1.0);

        let uvo = probe_positions * 0.5;
        let lp_uv_origin = tile_origin;
        let lp_uv_dirs = floor(mod_uv / probe_positions) * probe_positions;
        let lp_uv_pos = clamp((mod_uv % probe_positions) * 0.5, vec2f(0.5), uvo - 0.5);
        let f_puv = fract(lp_uv_pos - 0.5);
        let fl_puv = floor(lp_uv_pos - 0.5) + 0.5;

        let s0 = pa_weighted_sample(lp_uv_origin, lp_uv_dirs, fl_puv, uvo, probe_pos, b.tan, b.bit, b.orig, b.span, probe_size * 2.0, S);
        let s1 = pa_weighted_sample(lp_uv_origin, lp_uv_dirs, fl_puv + vec2f(1.0, 0.0), uvo, probe_pos, b.tan, b.bit, b.orig, b.span, probe_size * 2.0, S);
        let s2 = pa_weighted_sample(lp_uv_origin, lp_uv_dirs, fl_puv + vec2f(0.0, 1.0), uvo, probe_pos, b.tan, b.bit, b.orig, b.span, probe_size * 2.0, S);
        let s3 = pa_weighted_sample(lp_uv_origin, lp_uv_dirs, fl_puv + vec2f(1.0, 1.0), uvo, probe_pos, b.tan, b.bit, b.orig, b.span, probe_size * 2.0, S);

        let last_output = mix(mix(s0.xyz, s1.xyz, f_puv.x), mix(s2.xyz, s3.xyz, f_puv.x), f_puv.y) /
                          max(0.01, mix(mix(s0.w, s1.w, f_puv.x), mix(s2.w, s3.w, f_puv.x), f_puv.y));
        rgb = rgb * l + last_output * (1.0 - l);
    }

    textureStore(proxy_out, out_px, vec4f(max(vec3f(0.0), rgb), output.w));
}
