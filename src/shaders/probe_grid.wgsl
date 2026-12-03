// Builds a 24x12x24 3D L1 Spherical Harmonics irradiance probe grid over the room
// from the merged cascade 0 surface atlas + direct sunlight + point/spot/rect/tube/torus lights + emissive lights.
// Supports both Upgraded DDGI (probe relocation, temporal 3D ray rotation, hysteresis) and Legacy Probe Grid.

@group(1) @binding(0) var cascade0_tex: texture_2d<f32>;
@group(1) @binding(1) var bilin: sampler;
@group(1) @binding(2) var<storage, read_write> PROBE_GRID_OUT: array<ProbeSh>;
@group(1) @binding(3) var<storage, read> PREV_PROBE_GRID: array<ProbeSh>;
@group(1) @binding(4) var<uniform> PG_PASS: vec4u;

const ATLAS_SIZE: vec2f = vec2f(1280.0, 256.0);
const GOLDEN_ANGLE: f32 = 2.39996323;

fn pg_sample_c0(uv: vec2f) -> vec4f {
    return textureSampleLevel(cascade0_tex, bilin, uv / ATLAS_SIZE, 0.0);
}

fn pg_irradiance_at_uv(hit_uv: vec2f, hit_uvo: vec2f, hit_res: vec2f) -> vec3f {
    let suv = clamp(hit_uv * 128.0, vec2f(0.5), hit_res * 0.5 - 0.5) + hit_uvo;
    return pg_sample_c0(suv).xyz +
           pg_sample_c0(suv + vec2f(hit_res.x * 0.5, 0.0)).xyz +
           pg_sample_c0(suv + vec2f(0.0, hit_res.y * 0.5)).xyz +
           pg_sample_c0(suv + hit_res * 0.5).xyz;
}

fn pg_irradiance_at(hit: Hit) -> vec3f {
    return pg_irradiance_at_uv(hit.uv, hit.uvo, hit.res);
}

fn pg_eval_prev_sh(p: ProbeSh, n: vec3f) -> vec3f {
    let r = max(0.0, p.sh_r.x + p.sh_r.y * n.x + p.sh_r.z * n.y + p.sh_r.w * n.z);
    let g = max(0.0, p.sh_g.x + p.sh_g.y * n.x + p.sh_g.z * n.y + p.sh_g.w * n.z);
    let b = max(0.0, p.sh_b.x + p.sh_b.y * n.x + p.sh_b.z * n.y + p.sh_b.w * n.z);
    return vec3f(r, g, b);
}

fn pg_rot_dir(d: vec3f, pass_idx: u32) -> vec3f {
    if (pass_idx == 0u) {
        return d;
    }
    let fp = f32(pass_idx);
    let a1 = 2.0 * PI * fract(fp * 0.61803399);
    let a2 = 2.0 * PI * fract(fp * 0.32471796);
    let x3 = fract(fp * 0.22074408);
    let c1 = cos(a1);
    let s1 = sin(a1);
    let v = vec3f(d.x * c1 - d.z * s1, d.y, d.x * s1 + d.z * c1);
    let r = sqrt(max(0.0, x3));
    let z_v = vec3f(cos(a2) * r, sin(a2) * r, sqrt(max(0.0, 1.0 - x3)));
    return v - 2.0 * dot(z_v, v) * z_v;
}

fn pg_sample_prev_probe_grid(world_pos: vec3f, n: vec3f, S: f32, use_reloc: bool) -> vec4f {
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

    for (var dz: u32 = 0u; dz < 2u; dz = dz + 1u) {
        let wz = select(1.0 - f.z, f.z, dz == 1u);
        for (var dy: u32 = 0u; dy < 2u; dy = dy + 1u) {
            let wy = select(1.0 - f.y, f.y, dy == 1u);
            for (var dx: u32 = 0u; dx < 2u; dx = dx + 1u) {
                let wx = select(1.0 - f.x, f.x, dx == 1u);
                let p_coord = vec3f(f32(i0.x + dx), f32(i0.y + dy), f32(i0.z + dz)) / grid_steps;
                let pr = PREV_PROBE_GRID[(i0.x + dx) + (i0.y + dy) * GRID_X + (i0.z + dz) * GRID_X * GRID_Y];
                let probe_pos = mix(gmin, gmax, p_coord) + select(vec3f(0.0), pr.reloc.xyz, use_reloc);
                if (pr.probe_info.w > 0.5 && pr.probe_info.x > 0.5) {
                    let to_probe = probe_pos - biased_pos;
                    let dist = length(to_probe);
                    var dir_w = 1.0;
                    var cheb_w = 1.0;
                    if (dist > 1e-4) {
                        let wrap = clamp((dot(to_probe / dist, n) + 1.0) * 0.5, 0.0, 1.0);
                        dir_w = wrap * wrap + 0.14;
                        let mean_d = pr.probe_info.y;
                        let mean_d2 = pr.probe_info.z;
                        if (dist > mean_d) {
                            let variance = max(abs(mean_d2 - mean_d * mean_d), cell_min * cell_min * 0.55);
                            let diff_d = dist - mean_d;
                            let cheb = variance / (variance + diff_d * diff_d);
                            cheb_w = max(0.03, mix(cheb, cheb * cheb, 0.35));
                        }
                    }
                    let w = max(1e-5, wx * wy * wz * dir_w * cheb_w);
                    accum += pg_eval_prev_sh(pr, n) * w;
                    wsum += w;
                }
            }
        }
    }
    if (wsum > 1e-4) {
        return vec4f(accum / wsum, 1.0);
    }
    return vec4f(0.0);
}

fn pg_ambient_at_point(p: vec3f, world_p: vec3f, n: vec3f, S: f32, use_reloc: bool) -> vec3f {
    let w0 = U.wall_min.xyz;
    let w1 = U.wall_max.xyz;
    let prev_sh = pg_sample_prev_probe_grid(world_p, n, S, use_reloc);
    if (U.show_room == 0u || p.x < w0.x || p.x > w1.x || p.y < w0.y || p.y > w1.y || p.z < w0.z || p.z > w1.z) {
        if (prev_sh.w > 0.5) {
            return prev_sh.xyz;
        }
        let ibl_on = (U.taa_flags & 64u) != 0u;
        let env = select(get_sky_light(n), sample_ibl_env(n, 0.72), ibl_on);
        return select(vec3f(0.0), env * 0.45, U.scene < 0.5 || U.show_room == 0u);
    }
    let ws = max(w1 - w0, vec3f(0.1, 0.08, 0.1));
    let pr = clamp((p - w0) / ws, vec3f(0.02), vec3f(0.98));
    let cp = vec3f(pr.x, pr.y * 0.5, pr.z);
    var acc = vec3f(0.0);
    var wsum = 0.0;

    let w_floor = max(0.0, -n.y);
    if (w_floor > 0.01) {
        acc += pg_irradiance_at_uv(cp.xz, vec2f(0.0, 0.0), vec2f(256.0)) * surf_mat(0) * w_floor;
        wsum += w_floor;
    }
    let w_ceil = max(0.0, n.y);
    if (w_ceil > 0.01) {
        acc += pg_irradiance_at_uv(cp.xz, vec2f(256.0, 0.0), vec2f(256.0)) * surf_mat(1) * w_ceil;
        wsum += w_ceil;
    }
    let w_xm = max(0.0, -n.x);
    if (w_xm > 0.01) {
        acc += pg_irradiance_at_uv(cp.yz, vec2f(512.0, 0.0), vec2f(128.0, 256.0)) * surf_mat(2) * w_xm;
        wsum += w_xm;
    }
    let w_xp = max(0.0, n.x);
    if (w_xp > 0.01) {
        acc += pg_irradiance_at_uv(cp.yz, vec2f(640.0, 0.0), vec2f(128.0, 256.0)) * surf_mat(3) * w_xp;
        wsum += w_xp;
    }
    let w_zm = max(0.0, -n.z);
    if (w_zm > 0.01) {
        acc += pg_irradiance_at_uv(cp.yx, vec2f(768.0, 0.0), vec2f(128.0, 256.0)) * surf_mat(4) * w_zm;
        wsum += w_zm;
    }
    let w_zp = max(0.0, n.z);
    if (w_zp > 0.01) {
        acc += pg_irradiance_at_uv(cp.yx, vec2f(896.0, 0.0), vec2f(128.0, 256.0)) * surf_mat(5) * w_zp;
        wsum += w_zp;
    }
    let wall_amb = acc / max(wsum, 0.001);
    if (prev_sh.w > 0.5) {
        return mix(wall_amb, prev_sh.xyz, 0.25);
    }
    return wall_amb;
}

fn pg_direct_sun(pos: vec3f, n: vec3f, sun_dir: vec3f, sun_light: vec3f, max_d: f32) -> vec3f {
    if (U.show_room == 0u && dot(n, sun_dir) > 0.0) {
        if (!trace_any_hit(pos, sun_dir, max_d, U.anim_time, false)) {
            return sun_light * dot(n, sun_dir);
        }
    }
    return vec3f(0.0);
}

@compute @workgroup_size(64, 1, 1)
fn probe_grid_main(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let total = GRID_X * GRID_Y * GRID_Z;
    if (idx >= total) {
        return;
    }

    let S = max(U.room_scale, 0.25);
    let ix = idx % GRID_X;
    let iy = (idx / GRID_X) % GRID_Y;
    let iz = idx / (GRID_X * GRID_Y);

    let w0 = U.wall_min.xyz;
    let w1 = U.wall_max.xyz;
    let ws = max(w1 - w0, vec3f(0.1, 0.08, 0.1));
    let gmin = U.rad_min.xyz;
    let gmax = max(U.rad_max.xyz, gmin + vec3f(0.05 * S));
    let grid_steps = vec3f(f32(GRID_X - 1u), f32(GRID_Y - 1u), f32(GRID_Z - 1u));
    let cell_size = (gmax - gmin) / grid_steps;
    let min_cell = max(0.02 * S, min(cell_size.x, min(cell_size.y, cell_size.z)));
    let max_reloc = cell_size * 0.38;

    let frac = vec3f(f32(ix), f32(iy), f32(iz)) / grid_steps;
    let base_p = mix(gmin, gmax, frac);

    let is_legacy = false;
    let pass_idx = u32(max(0.0, U.ssao_params.z)) + PG_PASS.x;
    let has_prev = pass_idx > 0u;

    var reloc_offset = vec3f(0.0);
    var accum_n = 0.0;
    var prev_probe = ProbeSh(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
    var prev_ready = false;
    if (has_prev) {
        prev_probe = PREV_PROBE_GRID[idx];
        if (prev_probe.probe_info.w > 0.5) {
            reloc_offset = clamp(prev_probe.reloc.xyz, -max_reloc, max_reloc);
            accum_n = prev_probe.reloc.w;
            prev_ready = true;
        }
    }

    let p = select(base_p + reloc_offset, base_p, is_legacy);

    var num_samples: u32 = 48u;
    if (U.quality == 0u) {
        num_samples = 24u;
    } else if (U.quality == 2u) {
        num_samples = 96u;
    } else if (U.quality >= 3u) {
        num_samples = 144u;
    }

    let sun_dir = get_sun_direction(U.anim_time);
    let sun_light = get_sun_light(U.anim_time);
    let is_swarm = i32(U.scene + 0.5) == 1;
    let max_d = 10000.0 * S;
    let max_rec_d = max(length(gmax - gmin) * 0.25, 0.25 * S);

    var sh0 = vec3f(0.0);
    var sh1_x = vec3f(0.0);
    var sh1_y = vec3f(0.0);
    var sh1_z = vec3f(0.0);
    var sum_d = 0.0;
    var sum_d2 = 0.0;
    var close_obj_hits: u32 = 0u;
    var backface_hits: u32 = 0u;

    var closest_bf_t: f32 = 1e20;
    var closest_bf_dir = vec3f(0.0);
    var closest_ff_t: f32 = 1e20;
    var closest_ff_n = vec3f(0.0);
    var farthest_ff_t: f32 = 0.0;
    var farthest_ff_dir = vec3f(0.0);

    let rot_pass = select(pass_idx, 0u, is_legacy);

    for (var k: u32 = 0u; k < num_samples; k = k + 1u) {
        let fk = f32(k) + 0.5;
        let y = 1.0 - (2.0 * fk) / f32(num_samples);
        let r = sqrt(max(0.0, 1.0 - y * y));
        let phi = fk * GOLDEN_ANGLE;
        let base_dir = vec3f(cos(phi) * r, y, sin(phi) * r);
        let dir = normalize(pg_rot_dir(base_dir, rot_pass));

        let h = trace_ray(p, dir, max_d, U.anim_time, false);
        var L = vec3f(0.0);
        var d_rec = max_rec_d;

        if (h.n.x < -1.5) {
            L = select(get_sky_light(dir), sample_ibl_env(dir, 0.55), (U.taa_flags & 64u) != 0u);
            if (max_rec_d > farthest_ff_t) {
                farthest_ff_t = max_rec_d;
                farthest_ff_dir = dir;
            }
        } else {
            d_rec = min(h.t, max_rec_d);
            if (h.mat_type == MAT_EMISSIVE) {
                if (!is_swarm) {
                    L = h.c;
                }
            } else if (h.mat_type == MAT_ROOM) {
                if (dot(h.n, dir) < 0.0) {
                    let hp = p + dir * h.t + h.n * (0.001 * S);
                    L = (pg_irradiance_at(h) + pg_direct_sun(hp, h.n, sun_dir, sun_light, max_d) + eval_lights(hp, h.n, false)) * h.c;
                    if (h.t < closest_ff_t) {
                        closest_ff_t = h.t;
                        closest_ff_n = h.n;
                    }
                    if (h.t > farthest_ff_t) {
                        farthest_ff_t = h.t;
                        farthest_ff_dir = dir;
                    }
                } else {
                    backface_hits = backface_hits + 1u;
                    d_rec = min(h.t, 0.01 * S);
                    if (h.t < closest_bf_t) {
                        closest_bf_t = h.t;
                        closest_bf_dir = dir;
                    }
                }
            } else if (h.mat_type == MAT_OBJECT_DIFFUSE || h.mat_type == MAT_MIRROR) {
                if (h.t < 0.03 * S) {
                    close_obj_hits = close_obj_hits + 1u;
                }
                if (dot(h.n, dir) > 0.0) {
                    backface_hits = backface_hits + 1u;
                    d_rec = min(h.t, 0.01 * S);
                    if (h.t < closest_bf_t) {
                        closest_bf_t = h.t;
                        closest_bf_dir = dir;
                    }
                } else {
                    if (h.t < closest_ff_t) {
                        closest_ff_t = h.t;
                        closest_ff_n = h.n;
                    }
                    if (h.t > farthest_ff_t) {
                        farthest_ff_t = h.t;
                        farthest_ff_dir = dir;
                    }
                    if (h.mat_type == MAT_OBJECT_DIFFUSE) {
                        let hp = p + dir * h.t + h.n * (0.002 * min(S, 2.0));
                        let diffuse_albedo = h.c * (1.0 - h.pbr.x);
                        L = (pg_ambient_at_point(hp / S, hp, h.n, S, !is_legacy) + pg_direct_sun(hp, h.n, sun_dir, sun_light, max_d) + eval_lights(hp, h.n, false)) * diffuse_albedo + h.emissive_c;
                    }
                }
            }
        }

        sh0 += L;
        sh1_x += L * dir.x;
        sh1_y += L * dir.y;
        sh1_z += L * dir.z;
        sum_d += d_rec;
        sum_d2 += d_rec * d_rec;
    }

    let inv_n = 1.0 / f32(num_samples);
    sh0 *= inv_n;
    sh1_x *= 2.0 * inv_n;
    sh1_y *= 2.0 * inv_n;
    sh1_z *= 2.0 * inv_n;
    var mean_d = sum_d * inv_n;
    var mean_d2 = sum_d2 * inv_n;

    if (is_swarm) {
        let r_sph = 0.035 * S;
        let swarm_center = w0 + ws * 0.5;
        for (var i: i32 = 0; i < 9; i = i + 1) {
            let fi = f32(i);
            let ph = fi * 2.3999632;
            let center = (swarm_center + vec3f(
                0.34 * ws.x * sin(U.anim_time * 0.7 + ph),
                0.34 * ws.y * sin(U.anim_time * 1.1 + ph * 1.7),
                0.34 * ws.z * cos(U.anim_time * 0.7 + ph))) * S;
            let to_c = center - p;
            let dist = length(to_c);
            if (dist > 1e-4) {
                let sdir = to_c / dist;
                let max_occ = max(0.001, dist - r_sph - 0.002 * S);
                if (!trace_any_hit(p, sdir, max_occ, U.anim_time, false)) {
                    let sin_a = min(1.0, r_sph / dist);
                    let cos_a = sqrt(max(0.0, 1.0 - sin_a * sin_a));
                    let frac_sphere = 0.5 * (1.0 - cos_a);
                    let col = palette(fi / 9.0) * 5.0 * frac_sphere;
                    sh0 += col;
                    sh1_x += col * 2.0 * sdir.x;
                    sh1_y += col * 2.0 * sdir.y;
                    sh1_z += col * 2.0 * sdir.z;
                }
            }
        }
    }

    var next_reloc = vec3f(0.0);
    var moved = false;
    if (!is_legacy) {
        next_reloc = reloc_offset;
        if (backface_hits > num_samples / 5u && closest_bf_t < 1e19) {
            let use_far = farthest_ff_t > 0.08 * S;
            let escape_dir = select(normalize(closest_bf_dir), farthest_ff_dir, use_far);
            let step_len = clamp(
                select(closest_bf_t + 0.12 * min_cell, 0.35 * min_cell, use_far),
                0.05 * min_cell,
                0.45 * min_cell,
            );
            let cand_reloc = clamp(reloc_offset + escape_dir * step_len, -max_reloc, max_reloc);
            if (length(cand_reloc - reloc_offset) > 1e-4 * S) {
                next_reloc = cand_reloc;
                moved = true;
            }
        } else if (closest_ff_t < 0.22 * min_cell && dot(closest_ff_n, closest_ff_n) > 0.5) {
            let cand_reloc = clamp(
                reloc_offset + normalize(closest_ff_n) * ((0.24 * min_cell - closest_ff_t) * 0.65),
                -max_reloc,
                max_reloc,
            );
            if (length(cand_reloc - reloc_offset) > 1e-4 * S) {
                next_reloc = cand_reloc;
                moved = true;
            }
        }
    }

    var valid = select(1.0, 0.0, backface_hits > (num_samples / 4u) || (!moved && close_obj_hits > (num_samples / 2u)));

    var cur_sh_r = vec4f(sh0.x, sh1_x.x, sh1_y.x, sh1_z.x);
    var cur_sh_g = vec4f(sh0.y, sh1_x.y, sh1_y.y, sh1_z.y);
    var cur_sh_b = vec4f(sh0.z, sh1_x.z, sh1_y.z, sh1_z.z);
    var out_n = 1.0;

    if (!is_legacy && prev_ready) {
        let prev_n = select(accum_n, min(accum_n, 2.0), moved);
        out_n = min(prev_n + 1.0, 24.0);
        let alpha = select(max(1.0 / out_n, 0.16), 0.5, moved);
        if (prev_probe.probe_info.x > 0.5 && valid > 0.5) {
            cur_sh_r = mix(prev_probe.sh_r, cur_sh_r, alpha);
            cur_sh_g = mix(prev_probe.sh_g, cur_sh_g, alpha);
            cur_sh_b = mix(prev_probe.sh_b, cur_sh_b, alpha);
            mean_d = mix(prev_probe.probe_info.y, mean_d, alpha);
            mean_d2 = mix(prev_probe.probe_info.z, mean_d2, alpha);
        }
    }

    PROBE_GRID_OUT[idx] = ProbeSh(
        cur_sh_r,
        cur_sh_g,
        cur_sh_b,
        vec4f(valid, mean_d, mean_d2, 1.0),
        vec4f(next_reloc, out_n),
    );
}
