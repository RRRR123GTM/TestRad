// Port of the cascade pass from reference/shadertoy/cube_a.glsl.
// One thread = one probe-ray texel. Atlas layer = cascade index.

struct CascadeParams {
    cascade: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(1) @binding(0) var out_tex: texture_storage_2d<rgba16float, write>;
@group(1) @binding(1) var parent_tex: texture_2d<f32>;
@group(1) @binding(2) var prev_c0_tex: texture_2d<f32>;
@group(1) @binding(3) var bilin: sampler;
@group(1) @binding(4) var<uniform> C: CascadeParams;
@group(1) @binding(5) var prev_wall_c0_tex: texture_2d<f32>;

const ATLAS_SIZE: vec2f = vec2f(1280.0, 256.0);

fn load_parent(uv: vec2f) -> vec4f {
    return textureLoad(parent_tex, vec2i(uv), 0);
}

fn sample_prev_c0(uv: vec2f) -> vec4f {
    return textureSampleLevel(prev_c0_tex, bilin, uv / ATLAS_SIZE, 0.0);
}

fn prev_c0_irradiance(hit_uv: vec2f, hit_uvo: vec2f, hit_res: vec2f) -> vec3f {
    let suv = clamp(hit_uv * 128.0, vec2f(0.5), hit_res * 0.5 - 0.5) + hit_uvo;
    return sample_prev_c0(suv).xyz +
           sample_prev_c0(suv + vec2f(hit_res.x * 0.5, 0.0)).xyz +
           sample_prev_c0(suv + vec2f(0.0, hit_res.y * 0.5)).xyz +
           sample_prev_c0(suv + hit_res * 0.5).xyz;
}

fn prev_wall_c0_irradiance(world_hit_pos: vec3f, wn: vec3f, m: MeshGpu) -> vec4f {
    let base_1based = u32(round(m.pbr_params.w));
    if (base_1based == 0u) {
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
        textureSampleLevel(prev_wall_c0_tex, bilin, suv / wall_atlas_size, 0.0).xyz +
        textureSampleLevel(prev_wall_c0_tex, bilin, (suv + vec2f(half_t, 0.0)) / wall_atlas_size, 0.0).xyz +
        textureSampleLevel(prev_wall_c0_tex, bilin, (suv + vec2f(0.0, half_t)) / wall_atlas_size, 0.0).xyz +
        textureSampleLevel(prev_wall_c0_tex, bilin, (suv + vec2f(half_t, half_t)) / wall_atlas_size, 0.0).xyz,
        1.0,
    );
}

// p is normalized by room_scale (not yet shifted/scaled by movable walls).
fn sample_prev_c0_at_point(p: vec3f, n: vec3f) -> vec3f {
    let w0 = U.wall_min.xyz;
    let w1 = U.wall_max.xyz;
    if (p.x < w0.x || p.x > w1.x || p.y < w0.y || p.y > w1.y || p.z < w0.z || p.z > w1.z) {
        let env = select(get_sky_light(n), sample_ibl_env(n, 0.65), (U.taa_flags & 64u) != 0u);
        return select(vec3f(0.0), env * 0.45, U.scene < 0.5 || U.show_room == 0u);
    }
    let ws = max(w1 - w0, vec3f(0.1, 0.08, 0.1));
    let pr = clamp((p - w0) / ws, vec3f(0.02), vec3f(0.98));
    let cp = vec3f(pr.x, pr.y * 0.5, pr.z);
    var acc = vec3f(0.0);
    var wsum = 0.0;

    let w_floor = max(0.0, -n.y);
    if (w_floor > 0.01) {
        acc += prev_c0_irradiance(cp.xz, vec2f(0.0, 0.0), vec2f(256.0)) * surf_mat(0) * w_floor;
        wsum += w_floor;
    }
    let w_ceil = max(0.0, n.y);
    if (w_ceil > 0.01) {
        acc += prev_c0_irradiance(cp.xz, vec2f(256.0, 0.0), vec2f(256.0)) * surf_mat(1) * w_ceil;
        wsum += w_ceil;
    }
    let w_xm = max(0.0, -n.x);
    if (w_xm > 0.01) {
        acc += prev_c0_irradiance(cp.yz, vec2f(512.0, 0.0), vec2f(128.0, 256.0)) * surf_mat(2) * w_xm;
        wsum += w_xm;
    }
    let w_xp = max(0.0, n.x);
    if (w_xp > 0.01) {
        acc += prev_c0_irradiance(cp.yz, vec2f(640.0, 0.0), vec2f(128.0, 256.0)) * surf_mat(3) * w_xp;
        wsum += w_xp;
    }
    let w_zm = max(0.0, -n.z);
    if (w_zm > 0.01) {
        acc += prev_c0_irradiance(cp.yx, vec2f(768.0, 0.0), vec2f(128.0, 256.0)) * surf_mat(4) * w_zm;
        wsum += w_zm;
    }
    let w_zp = max(0.0, n.z);
    if (w_zp > 0.01) {
        acc += prev_c0_irradiance(cp.yx, vec2f(896.0, 0.0), vec2f(128.0, 256.0)) * surf_mat(5) * w_zp;
        wsum += w_zp;
    }
    return acc / max(wsum, 0.001);
}

struct Surface {
    tan: vec3f,
    bit: vec3f,
    nor: vec3f,
    pos: vec3f,
    res: vec2f,
    span: vec2f,
    x0: f32,
}

fn surface_at(x: f32) -> Surface {
    let w0 = U.wall_min.xyz;
    let w1 = U.wall_max.xyz;
    let ws = max(w1 - w0, vec3f(0.1, 0.08, 0.1));
    let iz = U.wall_min.w;
    let iz0 = iz - 0.03 - 1.0 / 256.0;
    let iz1 = iz + 0.03 - 1.0 / 256.0;

    if (x < 256.0) {
        return Surface(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0), w0, vec2f(256.0), ws.xz, 0.0);
    } else if (x < 512.0) {
        return Surface(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(0.0, -1.0, 0.0), vec3f(w0.x, w1.y, w0.z), vec2f(256.0), ws.xz, 256.0);
    } else if (x < 640.0) {
        return Surface(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), w0, vec2f(128.0, 256.0), vec2f(ws.y * 2.0, ws.z), 512.0);
    } else if (x < 768.0) {
        return Surface(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(-1.0, 0.0, 0.0), vec3f(w1.x, w0.y, w0.z), vec2f(128.0, 256.0), vec2f(ws.y * 2.0, ws.z), 640.0);
    } else if (x < 896.0) {
        return Surface(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), w0, vec2f(128.0, 256.0), vec2f(ws.y * 2.0, ws.x), 768.0);
    } else if (x < 1024.0) {
        return Surface(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, -1.0), vec3f(w0.x, w0.y, w1.z), vec2f(128.0, 256.0), vec2f(ws.y * 2.0, ws.x), 896.0);
    } else if (x < 1152.0) {
        return Surface(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, -1.0), vec3f(w0.x, w0.y, iz0), vec2f(128.0, 256.0), vec2f(ws.y * 2.0, ws.x), 1024.0);
    }
    return Surface(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(w0.x, w0.y, iz1), vec2f(128.0, 256.0), vec2f(ws.y * 2.0, ws.x), 1152.0);
}

fn weighted_sample(luvo: vec2f, luvd: vec2f, luvp: vec2f, uvo: vec2f, probe_pos: vec3f,
                   g_tan: vec3f, g_bit: vec3f, g_pos: vec3f, g_span: vec2f, l_probe_size: f32, room_scale: f32) -> vec4f {
    let last_probe_pos = g_pos * room_scale +
                         g_tan * (luvp.x * l_probe_size * room_scale * g_span.x / 256.0) +
                         g_bit * (luvp.y * l_probe_size * room_scale * g_span.y / 256.0);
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
    let l_probe_ray_dist = load_parent(luvo + floor(phi_uv) * uvo + luvp).w;
    if (l_probe_ray_dist < -0.5 || length(rel_vec) < l_probe_ray_dist * cos(PI * 0.5 - theta) + 0.01 * room_scale) {
        let luv = luvo + luvd + clamp(luvp, vec2f(0.5), uvo - 0.5);
        return vec4f(load_parent(luv).xyz + load_parent(luv + vec2f(uvo.x, 0.0)).xyz +
                     load_parent(luv + vec2f(0.0, uvo.y)).xyz + load_parent(luv + uvo).xyz, 1.0);
    }
    return vec4f(0.0);
}

fn studio_face_mask_idx(x: f32) -> u32 {
    if (x < 256.0) { return 0u; }
    if (x < 512.0) { return 1u; }
    if (x < 640.0) { return 2u; }
    if (x < 768.0) { return 3u; }
    if (x < 896.0) { return 4u; }
    if (x < 1024.0) { return 5u; }
    return 6u;
}

@compute @workgroup_size(8, 8)
fn cascade_main(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= 1280u || gid.y >= 256u) {
        return;
    }
    let UV = vec2f(gid.xy) + 0.5;
    if (U.show_room == 0u || !studio_face_visible(studio_face_mask_idx(UV.x))) {
        textureStore(out_tex, vec2i(gid.xy), vec4f(0.0));
        return;
    }

    let S = max(U.room_scale, 0.25);
    let s = surface_at(UV.x);
    let mod_uv = vec2f(UV.x - s.x0, UV.y);

    let probe_cascade = f32(C.cascade);
    let probe_size = exp2(probe_cascade + 1.0);
    let probe_positions = s.res / probe_size;

    let probe_pos = s.pos * S +
                    (mod_uv.x % probe_positions.x) * (probe_size * S * s.span.x / 256.0) * s.tan +
                    (mod_uv.y % probe_positions.y) * (probe_size * S * s.span.y / 256.0) * s.bit;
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
    let probe_dir = local_dir.x * s.tan + local_dir.y * s.bit + local_dir.z * s.nor;

    let max_span = max(s.span.x, s.span.y);
    var t_interval = ((1.0 / 64.0) * probe_size * 2.0) * S * max(1.0, max_span);
    if (probe_cascade > 4.5) {
        t_interval = 10000.0 * S;
    }
    let do_lights = (U.quality >= 2u) || (U.quality == 1u && C.cascade <= 3u) || (C.cascade <= 2u);

    var output = vec4f(0.0);
    let ray_origin = probe_pos + s.nor * (0.001 * S);
    let ray_hit = trace_ray(ray_origin, probe_dir, t_interval, U.anim_time, false);
    if (ray_hit.n.x > -1.5) {
        output.w = ray_hit.t;
        if (ray_hit.mat_type == MAT_MIRROR) {
            // Reflective: nothing
        } else if (ray_hit.mat_type == MAT_EMISSIVE) {
            output = vec4f(output.xyz + ray_hit.c, output.w);
        } else if (ray_hit.mat_type == MAT_OBJECT_DIFFUSE) {
            if (dot(ray_hit.n, probe_dir) < 0.0) {
                let s_nor = ray_hit.n;
                let hp = ray_origin + probe_dir * ray_hit.t;
                let s_pos = hp + s_nor * (0.0015 * min(S, 2.0));
                var col = vec3f(0.0);
                var sampled_wall = false;
                let hit_mi = i32(round(ray_hit.uvo.x));
                if (hit_mi >= 0 && hit_mi < i32(U.mesh_count)) {
                    let hm = MESHES[u32(hit_mi)];
                    if (hm.mesh_type == 2u && hm.pbr_params.w > 0.5) {
                        let wa_prev = prev_wall_c0_irradiance(hp, s_nor, hm);
                        if (wa_prev.w > 0.5) {
                            col = wa_prev.xyz;
                            sampled_wall = true;
                        }
                    }
                }
                if (!sampled_wall) {
                    col = sample_prev_c0_at_point(s_pos / S, s_nor);
                }
                if (do_lights) {
                    col += eval_lights(s_pos, s_nor, false);
                }
                let diffuse_albedo = ray_hit.c * (1.0 - ray_hit.pbr.x);
                output = vec4f(col * diffuse_albedo + ray_hit.emissive_c, output.w);
            }
        } else {
            if (dot(ray_hit.n, probe_dir) < 0.0) {
                var col = prev_c0_irradiance(ray_hit.uv, ray_hit.uvo, ray_hit.res);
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
        var interp_min_dist = ((1.0 / 256.0) * probe_size * 1.5) * S * max(1.0, max_span);
        var interp_max_interval = interp_min_dist;
        if (C.cascade == 0u) {
            interp_min_dist = 0.0;
            interp_max_interval *= 2.0;
        }
        let l = 1.0 - clamp((ray_hit.t - interp_min_dist) / interp_max_interval, 0.0, 1.0);

        let uvo = probe_positions * 0.5;
        let lp_uv_origin = vec2f(s.x0, 0.0);
        let lp_uv_dirs = floor(mod_uv / probe_positions) * probe_positions;
        let lp_uv_pos = clamp((mod_uv % probe_positions) * 0.5, vec2f(0.5), uvo - 0.5);
        let f_puv = fract(lp_uv_pos - 0.5);
        let fl_puv = floor(lp_uv_pos - 0.5) + 0.5;

        let s0 = weighted_sample(lp_uv_origin, lp_uv_dirs, fl_puv, uvo, probe_pos, s.tan, s.bit, s.pos, s.span, probe_size * 2.0, S);
        let s1 = weighted_sample(lp_uv_origin, lp_uv_dirs, fl_puv + vec2f(1.0, 0.0), uvo, probe_pos, s.tan, s.bit, s.pos, s.span, probe_size * 2.0, S);
        let s2 = weighted_sample(lp_uv_origin, lp_uv_dirs, fl_puv + vec2f(0.0, 1.0), uvo, probe_pos, s.tan, s.bit, s.pos, s.span, probe_size * 2.0, S);
        let s3 = weighted_sample(lp_uv_origin, lp_uv_dirs, fl_puv + vec2f(1.0, 1.0), uvo, probe_pos, s.tan, s.bit, s.pos, s.span, probe_size * 2.0, S);

        let last_output = mix(mix(s0.xyz, s1.xyz, f_puv.x), mix(s2.xyz, s3.xyz, f_puv.x), f_puv.y) /
                          max(0.01, mix(mix(s0.w, s1.w, f_puv.x), mix(s2.w, s3.w, f_puv.x), f_puv.y));
        rgb = rgb * l + last_output * (1.0 - l);
    }

    textureStore(out_tex, vec2i(gid.xy), vec4f(rgb, output.w));
}
