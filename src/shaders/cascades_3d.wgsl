// True 4-level 3D Radiance Cascades (c = 3 -> 2 -> 1 -> 0) + L1 SH projection into PROBE_GRID.
// Level 0: 24x12x24 (6912 probes) x 4x4   (16 bins)   = 110,592 entries, offset 0
// Level 1: 12x6x12  (864 probes)  x 8x8   (64 bins)   =  55,296 entries, offset 110592
// Level 2: 6x3x6    (108 probes)  x 16x16 (256 bins)  =  27,648 entries, offset 165888
// Level 3: 3x2x3    (18 probes)   x 32x32 (1024 bins) =  18,432 entries, offset 193536
// Total RC3D_DATA entries: 211,968 vec4f. RC3D_LOCAL entries: 110,592 vec4f.

const RC3D_LOCAL_OFFSET: u32 = 211968u;

@group(1) @binding(0) var<storage, read_write> RC3D_DATA: array<vec4f>;
@group(1) @binding(1) var<storage, read_write> PROBE_GRID_OUT: array<ProbeSh>;
@group(1) @binding(2) var<storage, read> PREV_PROBE_GRID: array<ProbeSh>;
@group(1) @binding(3) var<uniform> RC3D_LEVEL: vec4u;
@group(1) @binding(4) var<uniform> RC3D_PASS: vec4u;

struct Rc3dLevelInfo {
    grid: vec3u,
    oct_res: u32,
    bins: u32,
    offset: u32,
    total_texels: u32,
}

fn rc3d_level(c: u32) -> Rc3dLevelInfo {
    if (c == 0u) {
        return Rc3dLevelInfo(vec3u(24u, 12u, 24u), 4u, 16u, 0u, 110592u);
    }
    if (c == 1u) {
        return Rc3dLevelInfo(vec3u(12u, 6u, 12u), 8u, 64u, 110592u, 55296u);
    }
    if (c == 2u) {
        return Rc3dLevelInfo(vec3u(6u, 3u, 6u), 16u, 256u, 165888u, 27648u);
    }
    return Rc3dLevelInfo(vec3u(3u, 2u, 3u), 32u, 1024u, 193536u, 18432u);
}

fn rc3d_oct_decode(uv: vec2f) -> vec3f {
    var n = vec3f(uv.x, uv.y, 1.0 - abs(uv.x) - abs(uv.y));
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, n.x >= 0.0);
        let sy = select(-1.0, 1.0, n.y >= 0.0);
        let nx = (1.0 - abs(n.y)) * sx;
        let ny = (1.0 - abs(n.x)) * sy;
        n.x = nx;
        n.y = ny;
    }
    return normalize(n);
}

fn rc3d_oct_jacobian(uv: vec2f) -> f32 {
    let p_oct = vec3f(uv.x, uv.y, 1.0 - abs(uv.x) - abs(uv.y));
    let r = max(length(p_oct), 0.25);
    return 1.0 / (r * r * r);
}

fn rc3d_hash2(seed_a: u32, seed_b: u32) -> vec2f {
    var h1 = seed_a * 747796405u + 2891336453u;
    h1 = ((h1 >> ((h1 >> 28u) + 4u)) ^ h1) * 277803737u;
    h1 = (h1 >> 22u) ^ h1;
    var h2 = seed_b * 1597334677u + 3812015801u;
    h2 = ((h2 >> ((h2 >> 28u) + 4u)) ^ h2) * 277803737u;
    h2 = (h2 >> 22u) ^ h2;
    return vec2f(f32(h1 & 65535u), f32(h2 & 65535u)) * (1.0 / 65536.0);
}

fn rc3d_r2_jitter(idx: u32, salt_a: u32, salt_b: u32) -> vec2f {
    let r2 = vec2f(fract(f32(idx) * 0.7548776662), fract(f32(idx) * 0.5698402909));
    let spatial = rc3d_hash2(salt_a, salt_b);
    return (fract(r2 + spatial) - 0.5) * 0.70;
}

fn rc3d_interval_max(c: u32, r0: f32, S: f32) -> f32 {
    if (c == 0u) { return r0; }
    if (c == 1u) { return r0 * 2.8; }
    if (c == 2u) { return r0 * 7.5; }
    return 10000.0 * S;
}

fn rc3d_eval_prev_sh(p: ProbeSh, n: vec3f) -> vec3f {
    let r = max(0.0, p.sh_r.x + p.sh_r.y * n.x + p.sh_r.z * n.y + p.sh_r.w * n.z);
    let g = max(0.0, p.sh_g.x + p.sh_g.y * n.x + p.sh_g.z * n.y + p.sh_g.w * n.z);
    let b = max(0.0, p.sh_b.x + p.sh_b.y * n.x + p.sh_b.z * n.y + p.sh_b.w * n.z);
    return vec3f(r, g, b);
}

fn rc3d_sample_prev_sh(world_pos: vec3f, n: vec3f, S: f32, has_prev: bool) -> vec3f {
    if (!has_prev) {
        return vec3f(0.0);
    }
    let gmin = U.rad_min.xyz;
    let gmax = max(U.rad_max.xyz, gmin + vec3f(0.05 * S));
    let span = gmax - gmin;
    let biased_pos = clamp(world_pos + n * (0.04 * S), gmin, gmax);
    let grid_steps = vec3f(f32(GRID_X - 1u), f32(GRID_Y - 1u), f32(GRID_Z - 1u));
    let gcoord = ((biased_pos - gmin) / span) * grid_steps;
    let i0 = vec3u(clamp(floor(gcoord), vec3f(0.0), vec3f(f32(GRID_X - 2u), f32(GRID_Y - 2u), f32(GRID_Z - 2u))));
    let f = clamp(gcoord - vec3f(i0), vec3f(0.0), vec3f(1.0));
    let cell_min = max(0.025 * S, min(span.x / f32(GRID_X - 1u), min(span.y / f32(GRID_Y - 1u), span.z / f32(GRID_Z - 1u))) * 0.50);

    let rw0 = U.wall_min.xyz * S;
    let rw1 = U.wall_max.xyz * S;
    let hit_in_room = all(world_pos >= rw0) && all(world_pos <= rw1);
    let check_room = U.show_room != 0u;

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
                let probe_pos = mix(gmin, gmax, p_coord) + pr.reloc.xyz;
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
                    if (check_room) {
                        let probe_in_room = all(probe_pos >= rw0) && all(probe_pos <= rw1);
                        if (hit_in_room != probe_in_room) {
                            cheb_w *= 0.04;
                        }
                    }
                    let w = max(1e-5, wx * wy * wz * dir_w * cheb_w);
                    accum += rc3d_eval_prev_sh(pr, n) * w;
                    wsum += w;
                }
            }
        }
    }
    if (wsum > 1e-4) {
        return accum / wsum;
    }
    return vec3f(0.0);
}

fn rc3d_direct_sun(pos: vec3f, n: vec3f, sun_dir: vec3f, sun_light: vec3f, max_d: f32) -> vec3f {
    if (U.show_room == 0u && dot(n, sun_dir) > 0.0) {
        if (!trace_any_hit(pos, sun_dir, max_d, U.anim_time, false)) {
            return sun_light * dot(n, sun_dir);
        }
    }
    return vec3f(0.0);
}

fn rc3d_merge_parent(
    c: u32,
    p_c: vec3f,
    dir: vec3f,
    ox: u32,
    oy: u32,
    gmin: vec3f,
    gmax: vec3f,
    span: vec3f,
    r0: f32,
    S: f32,
) -> vec4f {
    let nxt = rc3d_level(c + 1u);
    let nxt_steps = vec3f(f32(nxt.grid.x - 1u), f32(nxt.grid.y - 1u), f32(nxt.grid.z - 1u));
    let gcoord = clamp((p_c - gmin) / span, vec3f(0.0), vec3f(1.0)) * nxt_steps;
    let i0 = vec3u(clamp(floor(gcoord), vec3f(0.0), vec3f(f32(nxt.grid.x - 2u), f32(nxt.grid.y - 2u), f32(nxt.grid.z - 2u))));
    let f = clamp(gcoord - vec3f(i0), vec3f(0.0), vec3f(1.0));

    let rw0 = U.wall_min.xyz * S;
    let rw1 = U.wall_max.xyz * S;
    let p_in_room = all(p_c >= rw0) && all(p_c <= rw1);
    let check_room = U.show_room != 0u;

    var rad_sum = vec3f(0.0);
    var w_sum = 0.0;
    var hit_d_sum = 0.0;
    var hit_w_sum = 0.0;

    for (var dz: u32 = 0u; dz < 2u; dz = dz + 1u) {
        let wz = select(1.0 - f.z, f.z, dz == 1u);
        for (var dy: u32 = 0u; dy < 2u; dy = dy + 1u) {
            let wy = select(1.0 - f.y, f.y, dy == 1u);
            for (var dx: u32 = 0u; dx < 2u; dx = dx + 1u) {
                let wx = select(1.0 - f.x, f.x, dx == 1u);
                let qx = i0.x + dx;
                let qy = i0.y + dy;
                let qz = i0.z + dz;
                let q_frac = vec3f(f32(qx), f32(qy), f32(qz)) / nxt_steps;
                let q_pos = mix(gmin, gmax, q_frac);
                let q_probe_idx = qx + qy * nxt.grid.x + qz * nxt.grid.x * nxt.grid.y;

                var w_probe = wx * wy * wz;
                if (check_room) {
                    let q_in_room = all(q_pos >= rw0) && all(q_pos <= rw1);
                    if (p_in_room != q_in_room) {
                        w_probe *= 0.02;
                    }
                }
                if (w_probe <= 1e-6) {
                    continue;
                }

                let q_base = nxt.offset + q_probe_idx * nxt.bins;
                let d_shift = dot(q_pos - p_c, dir);

                for (var sy: u32 = 0u; sy < 2u; sy = sy + 1u) {
                    let cy = oy * 2u + sy;
                    for (var sx: u32 = 0u; sx < 2u; sx = sx + 1u) {
                        let cx = ox * 2u + sx;
                        let child = RC3D_DATA[q_base + cx + cy * nxt.oct_res];
                        if (child.w < -1.5) {
                            // Child ray struck a backface; exclude from merge to prevent leak.
                            continue;
                        }
                        if (child.w >= 0.0) {
                            let d_along = d_shift + child.w;
                            if (d_along < -0.25 * r0) {
                                // Geometry lies behind p_c relative to q_pos; skip parallax leak.
                                continue;
                            }
                            let w_sub = w_probe * 0.25;
                            rad_sum += child.xyz * w_sub;
                            w_sum += w_sub;
                            hit_d_sum += max(0.0, d_along) * w_sub;
                            hit_w_sum += w_sub;
                        } else {
                            // Sky miss (-1.0)
                            let w_sub = w_probe * 0.25;
                            rad_sum += child.xyz * w_sub;
                            w_sum += w_sub;
                        }
                    }
                }
            }
        }
    }

    if (w_sum > 1e-5) {
        let out_rad = rad_sum / w_sum;
        let out_d = select(-1.0, hit_d_sum / hit_w_sum, hit_w_sum > 0.5 * w_sum);
        return vec4f(out_rad, out_d);
    }
    return vec4f(0.0, 0.0, 0.0, -1.0);
}

@compute @workgroup_size(64, 1, 1)
fn cascade3d_main(@builtin(global_invocation_id) gid: vec3u) {
    let c = RC3D_LEVEL.x;
    let lvl = rc3d_level(c);
    let tid = gid.x;
    if (tid >= lvl.total_texels) {
        return;
    }

    let probe_idx = tid / lvl.bins;
    let bin_idx = tid % lvl.bins;
    let ox = bin_idx % lvl.oct_res;
    let oy = bin_idx / lvl.oct_res;

    let ix = probe_idx % lvl.grid.x;
    let iy = (probe_idx / lvl.grid.x) % lvl.grid.y;
    let iz = probe_idx / (lvl.grid.x * lvl.grid.y);

    let S = max(U.room_scale, 0.25);
    let gmin = U.rad_min.xyz;
    let gmax = max(U.rad_max.xyz, gmin + vec3f(0.05 * S));
    let span = gmax - gmin;
    let cell0 = span / vec3f(f32(GRID_X - 1u), f32(GRID_Y - 1u), f32(GRID_Z - 1u));
    let max_reloc0 = cell0 * 0.38;

    let grid_steps = vec3f(f32(lvl.grid.x - 1u), f32(lvl.grid.y - 1u), f32(lvl.grid.z - 1u));
    let frac_c = vec3f(f32(ix), f32(iy), f32(iz)) / grid_steps;
    let base_p = mix(gmin, gmax, frac_c);

    let pass_idx = u32(max(0.0, U.ssao_params.z)) + RC3D_PASS.x;
    let has_prev = pass_idx > 0u;

    var reloc_off = vec3f(0.0);
    if (c == 0u && has_prev) {
        let prev_p = PREV_PROBE_GRID[probe_idx];
        if (prev_p.probe_info.w > 0.5) {
            reloc_off = clamp(prev_p.reloc.xyz, -max_reloc0, max_reloc0);
        }
    }
    let p = base_p + reloc_off;

    let vol_diag = length(span);
    let r0 = max(0.015 * S, min(length(cell0) * 1.15, vol_diag * 0.14));
    let t_max = rc3d_interval_max(c, r0, S);
    let max_d = 10000.0 * S;

    var num_samples: u32 = 1u;
    if (U.quality == 2u && c <= 1u) {
        num_samples = 2u;
    } else if (U.quality >= 3u) {
        if (c == 0u) {
            num_samples = 4u;
        } else if (c == 1u) {
            num_samples = 2u;
        }
    }

    let sun_dir = get_sun_direction(U.anim_time);
    let sun_light = get_sun_light(U.anim_time);
    let is_swarm = i32(U.scene + 0.5) == 1;
    let ibl_on = (U.taa_flags & 64u) != 0u;

    var sum_rad = vec3f(0.0);
    var valid_count: u32 = 0u;
    var sum_hit_d = 0.0;
    var hit_d_count: u32 = 0u;

    var ff_count: u32 = 0u;
    var bf_count: u32 = 0u;
    var sum_ff_n = vec3f(0.0);
    var min_ff_t: f32 = 1e20;
    var best_bf_t: f32 = 1e20;
    var best_bf_dir = vec3f(0.0);

    for (var sk: u32 = 0u; sk < num_samples; sk = sk + 1u) {
        let base_jit = rc3d_r2_jitter(pass_idx * 4u + sk, tid + c * 977u, probe_idx + sk * 131u);
        var sub_off = base_jit;
        if (num_samples == 2u) {
            sub_off = vec2f(f32(sk) - 0.5, 0.0) * 0.45 + base_jit * 0.60;
        } else if (num_samples == 4u) {
            let sx = f32(sk & 1u) - 0.5;
            let sy = f32((sk >> 1u) & 1u) - 0.5;
            sub_off = vec2f(sx, sy) * 0.50 + base_jit * 0.45;
        }
        let oct_uv = ((vec2f(f32(ox), f32(oy)) + 0.5 + sub_off) / f32(lvl.oct_res)) * 2.0 - 1.0;
        let dir = rc3d_oct_decode(oct_uv);

        let h = trace_ray(p, dir, t_max, U.anim_time, false);
        if (h.n.x >= -1.5) {
            if (h.mat_type == MAT_EMISSIVE) {
                let L = select(h.c, vec3f(0.0), is_swarm);
                sum_rad += L;
                valid_count = valid_count + 1u;
                sum_hit_d += h.t;
                hit_d_count = hit_d_count + 1u;
                ff_count = ff_count + 1u;
                sum_ff_n += h.n;
                if (h.t < min_ff_t) {
                    min_ff_t = h.t;
                }
            } else if (dot(h.n, dir) > 0.0) {
                bf_count = bf_count + 1u;
                if (h.t < best_bf_t) {
                    best_bf_t = h.t;
                    best_bf_dir = dir;
                }
            } else {
                var L = vec3f(0.0);
                if (h.mat_type == MAT_ROOM) {
                    let hp = p + dir * h.t + h.n * (0.001 * S);
                    let bounce = rc3d_sample_prev_sh(hp, h.n, S, has_prev);
                    L = (bounce + rc3d_direct_sun(hp, h.n, sun_dir, sun_light, max_d) + eval_lights(hp, h.n, false)) * h.c;
                } else if (h.mat_type == MAT_OBJECT_DIFFUSE) {
                    let hp = p + dir * h.t + h.n * (0.002 * min(S, 2.0));
                    let diff_alb = h.c * (1.0 - h.pbr.x);
                    let bounce = rc3d_sample_prev_sh(hp, h.n, S, has_prev);
                    L = (bounce + rc3d_direct_sun(hp, h.n, sun_dir, sun_light, max_d) + eval_lights(hp, h.n, false)) * diff_alb + h.emissive_c;
                }
                sum_rad += L;
                valid_count = valid_count + 1u;
                sum_hit_d += h.t;
                hit_d_count = hit_d_count + 1u;
                ff_count = ff_count + 1u;
                sum_ff_n += h.n;
                if (h.t < min_ff_t) {
                    min_ff_t = h.t;
                }
            }
        } else {
            if (c == 3u) {
                let env_L = select(get_sky_light(dir), sample_ibl_env(dir, 0.55), ibl_on);
                sum_rad += env_L;
                valid_count = valid_count + 1u;
            } else {
                let merged = rc3d_merge_parent(c, p, dir, ox, oy, gmin, gmax, span, r0, S);
                sum_rad += merged.xyz;
                valid_count = valid_count + 1u;
                if (merged.w >= 0.0) {
                    sum_hit_d += merged.w;
                    hit_d_count = hit_d_count + 1u;
                }
            }
        }
    }

    if (valid_count > 0u) {
        let out_rad = sum_rad / f32(valid_count);
        let out_d = select(-1.0, sum_hit_d / f32(hit_d_count), hit_d_count > 0u);
        RC3D_DATA[lvl.offset + tid] = vec4f(out_rad, out_d);
    } else {
        RC3D_DATA[lvl.offset + tid] = vec4f(0.0, 0.0, 0.0, -2.0);
    }

    if (c == 0u) {
        if (bf_count > 0u && ff_count == 0u && valid_count == 0u) {
            RC3D_DATA[RC3D_LOCAL_OFFSET + tid] = vec4f(best_bf_dir, -2.0 - best_bf_t);
        } else if (ff_count > 0u) {
            let n_len = length(sum_ff_n);
            let n_out = select(vec3f(0.0, 1.0, 0.0), sum_ff_n / n_len, n_len > 1e-5);
            RC3D_DATA[RC3D_LOCAL_OFFSET + tid] = vec4f(n_out, min_ff_t);
        } else if (bf_count > 0u && ff_count == 0u) {
            RC3D_DATA[RC3D_LOCAL_OFFSET + tid] = vec4f(best_bf_dir, -2.0 - best_bf_t);
        } else {
            RC3D_DATA[RC3D_LOCAL_OFFSET + tid] = vec4f(0.0, 0.0, 0.0, -1.0);
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn cascade3d_finalize(@builtin(global_invocation_id) gid: vec3u) {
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
    let span = gmax - gmin;
    let grid_steps = vec3f(f32(GRID_X - 1u), f32(GRID_Y - 1u), f32(GRID_Z - 1u));
    let cell_size = span / grid_steps;
    let min_cell = max(0.02 * S, min(cell_size.x, min(cell_size.y, cell_size.z)));
    let max_reloc = cell_size * 0.38;

    let frac = vec3f(f32(ix), f32(iy), f32(iz)) / grid_steps;
    let base_p = mix(gmin, gmax, frac);

    let pass_idx = u32(max(0.0, U.ssao_params.z)) + RC3D_PASS.x;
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

    let p = base_p + reloc_offset;
    let max_rec_d = max(length(span) * 0.25, 0.25 * S);
    let is_swarm = i32(U.scene + 0.5) == 1;

    var sh0 = vec3f(0.0);
    var sh1_x = vec3f(0.0);
    var sh1_y = vec3f(0.0);
    var sh1_z = vec3f(0.0);
    var sum_w = 0.0;
    var sum_d = 0.0;
    var sum_d2 = 0.0;
    var w_d_sum = 0.0;

    var close_obj_hits: u32 = 0u;
    var backface_hits: u32 = 0u;
    var closest_bf_t: f32 = 1e20;
    var closest_bf_dir = vec3f(0.0);
    var closest_ff_t: f32 = 1e20;
    var closest_ff_n = vec3f(0.0);
    var farthest_ff_t: f32 = 0.0;
    var farthest_ff_dir = vec3f(0.0);

    let base_bin = idx * 16u;
    for (var b: u32 = 0u; b < 16u; b = b + 1u) {
        let ox = b % 4u;
        let oy = b / 4u;
        let uv = ((vec2f(f32(ox), f32(oy)) + 0.5) / 4.0) * 2.0 - 1.0;
        let dir = rc3d_oct_decode(uv);
        let w_bin = rc3d_oct_jacobian(uv);

        let data = RC3D_DATA[base_bin + b];
        let loc = RC3D_DATA[RC3D_LOCAL_OFFSET + base_bin + b];

        var d_rec = max_rec_d;
        var L = data.xyz;
        if (loc.w <= -1.999) {
            backface_hits = backface_hits + 1u;
            let bf_t = -(loc.w + 2.0);
            d_rec = min(bf_t, 0.01 * S);
            L = vec3f(0.0);
            if (bf_t < closest_bf_t) {
                closest_bf_t = bf_t;
                closest_bf_dir = loc.xyz;
            }
        } else if (loc.w >= 0.0) {
            d_rec = min(loc.w, max_rec_d);
            if (loc.w < 0.03 * S) {
                close_obj_hits = close_obj_hits + 1u;
            }
            if (loc.w < closest_ff_t) {
                closest_ff_t = loc.w;
                closest_ff_n = loc.xyz;
            }
            if (loc.w > farthest_ff_t) {
                farthest_ff_t = loc.w;
                farthest_ff_dir = dir;
            }
        } else {
            // Local miss inside t1(0): check merged cascade distance in data.w
            if (data.w >= 0.0) {
                d_rec = min(data.w, max_rec_d);
                if (data.w > farthest_ff_t) {
                    farthest_ff_t = data.w;
                    farthest_ff_dir = dir;
                }
            } else {
                d_rec = max_rec_d;
                if (max_rec_d > farthest_ff_t) {
                    farthest_ff_t = max_rec_d;
                    farthest_ff_dir = dir;
                }
            }
        }

        sh0 += L * w_bin;
        sh1_x += L * (dir.x * w_bin);
        sh1_y += L * (dir.y * w_bin);
        sh1_z += L * (dir.z * w_bin);
        sum_w += w_bin;
        sum_d += d_rec * w_bin;
        sum_d2 += (d_rec * d_rec) * w_bin;
        w_d_sum += w_bin;
    }

    let inv_w = 1.0 / max(sum_w, 1e-5);
    sh0 *= inv_w;
    sh1_x *= 2.0 * inv_w;
    sh1_y *= 2.0 * inv_w;
    sh1_z *= 2.0 * inv_w;
    let inv_wd = 1.0 / max(w_d_sum, 1e-5);
    var mean_d = sum_d * inv_wd;
    var mean_d2 = sum_d2 * inv_wd;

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

    var next_reloc = reloc_offset;
    var moved = false;
    if (backface_hits > 3u && closest_bf_t < 1e19) {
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

    let valid = select(1.0, 0.0, backface_hits > 4u || (!moved && close_obj_hits > 8u));

    var cur_sh_r = vec4f(sh0.x, sh1_x.x, sh1_y.x, sh1_z.x);
    var cur_sh_g = vec4f(sh0.y, sh1_x.y, sh1_y.y, sh1_z.y);
    var cur_sh_b = vec4f(sh0.z, sh1_x.z, sh1_y.z, sh1_z.z);
    var out_n = 1.0;

    if (prev_ready) {
        let prev_n = select(accum_n, min(accum_n, 2.0), moved);
        out_n = min(prev_n + 1.0, 24.0);
        let alpha = select(max(1.0 / out_n, 0.18), 0.5, moved);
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
