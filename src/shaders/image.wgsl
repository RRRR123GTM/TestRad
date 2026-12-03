// Primary rays + cascade-0 irradiance + DDGI Chebyshev 3D SH probe grid + Cook-Torrance GGX PBR + Reflections.

@group(1) @binding(0) var cascade0_tex: texture_2d<f32>;
@group(1) @binding(1) var bilin: sampler;
@group(1) @binding(2) var<storage, read> PROBE_GRID: array<ProbeSh>;
@group(1) @binding(3) var gb_norm_tex: texture_2d<f32>;
@group(1) @binding(4) var gb_uv_tex: texture_2d<f32>;
@group(1) @binding(5) var gb_depth_tex: texture_2d<f32>;
@group(1) @binding(6) var ssao_tex: texture_2d<f32>;
@group(1) @binding(7) var vol_tex: texture_2d<f32>;
@group(1) @binding(8) var wall_atlas_tex: texture_2d<f32>;
@group(1) @binding(9) var proxy_atlas_tex: texture_2d<f32>;

const ATLAS_SIZE: vec2f = vec2f(1280.0, 256.0);

fn sample_c0(uv: vec2f) -> vec4f {
    return textureSampleLevel(cascade0_tex, bilin, uv / ATLAS_SIZE, 0.0);
}

fn irradiance_at(hit: Hit) -> vec3f {
    let suv = clamp(hit.uv * 128.0, vec2f(0.5), hit.res * 0.5 - 0.5) + hit.uvo;
    return sample_c0(suv).xyz +
           sample_c0(suv + vec2f(hit.res.x * 0.5, 0.0)).xyz +
           sample_c0(suv + vec2f(0.0, hit.res.y * 0.5)).xyz +
           sample_c0(suv + hit.res * 0.5).xyz;
}

fn direct_sun_visible(
    pos: vec3f,
    n: vec3f,
    sun_dir: vec3f,
    rand2: vec2f,
    soft_scale: f32,
    allow_ray_shadows: bool,
) -> bool {
    if (U.show_room == 0u && dot(n, sun_dir) > 0.0) {
        if (!allow_ray_shadows) {
            return true;
        }
        let sdir = sample_cone_dir(sun_dir, rand2, 0.022 * soft_scale);
        return !trace_any_hit_shadow(pos, sdir, 10000.0 * max(U.room_scale, 1.0), U.anim_time, true);
    }
    return false;
}

fn direct_sun_at(
    pos: vec3f,
    n: vec3f,
    sun_dir: vec3f,
    sun_light: vec3f,
    rand2: vec2f,
    soft_scale: f32,
    allow_ray_shadows: bool,
) -> vec3f {
    if (direct_sun_visible(pos, n, sun_dir, rand2, soft_scale, allow_ray_shadows)) {
        return sun_light * dot(n, sun_dir);
    }
    return vec3f(0.0);
}

fn eval_probe_sh(p: ProbeSh, n: vec3f) -> vec3f {
    let r = max(0.0, p.sh_r.x + p.sh_r.y * n.x + p.sh_r.z * n.y + p.sh_r.w * n.z);
    let g = max(0.0, p.sh_g.x + p.sh_g.y * n.x + p.sh_g.z * n.y + p.sh_g.w * n.z);
    let b = max(0.0, p.sh_b.x + p.sh_b.y * n.x + p.sh_b.z * n.y + p.sh_b.w * n.z);
    return vec3f(r, g, b);
}

fn probe_at(ix: u32, iy: u32, iz: u32) -> ProbeSh {
    return PROBE_GRID[ix + iy * GRID_X + iz * GRID_X * GRID_Y];
}

fn radiance_volume_weight(world_pos: vec3f, S: f32) -> f32 {
    let gmin = U.rad_min.xyz;
    let gmax = max(U.rad_max.xyz, gmin + vec3f(0.05 * S));
    let span = gmax - gmin;
    let d_out = length(max(vec3f(0.0), max(gmin - world_pos, world_pos - gmax)));
    let min_span = max(0.2 * S, min(span.x, min(span.y, span.z)));
    return 1.0 - smoothstep(0.04 * min_span, 0.22 * min_span, d_out);
}

struct ProbePair {
    diff: vec3f,
    spec: vec3f,
}

fn sample_probe_grid_pair(world_pos: vec3f, diff_dir: vec3f, spec_dir: vec3f, surface_n: vec3f) -> ProbePair {
    let S = max(U.room_scale, 0.25);
    let gmin = U.rad_min.xyz;
    let gmax = max(U.rad_max.xyz, gmin + vec3f(0.05 * S));
    let span = gmax - gmin;
    let biased_pos = clamp(world_pos + surface_n * (0.045 * S), gmin, gmax);
    let grid_steps = vec3f(f32(GRID_X - 1u), f32(GRID_Y - 1u), f32(GRID_Z - 1u));
    let gcoord = ((biased_pos - gmin) / span) * grid_steps;
    let i0 = vec3u(clamp(floor(gcoord), vec3f(0.0), vec3f(f32(GRID_X - 2u), f32(GRID_Y - 2u), f32(GRID_Z - 2u))));
    let f = clamp(gcoord - vec3f(i0), vec3f(0.0), vec3f(1.0));

    let cell_min = max(0.025 * S, min(span.x / f32(GRID_X - 1u), min(span.y / f32(GRID_Y - 1u), span.z / f32(GRID_Z - 1u))) * 0.50);
    let rw0 = U.wall_min.xyz * S;
    let rw1 = U.wall_max.xyz * S;
    let hit_in_room = all(world_pos >= rw0) && all(world_pos <= rw1);
    let check_room = U.show_room != 0u;
    let use_reloc = true;

    var accum_d = vec3f(0.0);
    var accum_s = vec3f(0.0);
    var wsum = 0.0;
    var fallback_d = vec3f(0.0);
    var fallback_s = vec3f(0.0);
    var fsum = 0.0;

    for (var dz: u32 = 0u; dz < 2u; dz = dz + 1u) {
        let wz = select(1.0 - f.z, f.z, dz == 1u);
        for (var dy: u32 = 0u; dy < 2u; dy = dy + 1u) {
            let wy = select(1.0 - f.y, f.y, dy == 1u);
            for (var dx: u32 = 0u; dx < 2u; dx = dx + 1u) {
                let wx = select(1.0 - f.x, f.x, dx == 1u);
                let p_coord = vec3f(f32(i0.x + dx), f32(i0.y + dy), f32(i0.z + dz)) / grid_steps;
                let pr = probe_at(i0.x + dx, i0.y + dy, i0.z + dz);
                let probe_pos = mix(gmin, gmax, p_coord) + select(vec3f(0.0), pr.reloc.xyz, use_reloc);

                let to_probe = probe_pos - biased_pos;
                let dist = length(to_probe);
                var dir_w = 1.0;
                var cheb_w = 1.0;

                if (dist > 1e-4) {
                    let wrap = clamp((dot(to_probe / dist, surface_n) + 1.0) * 0.5, 0.0, 1.0);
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

                if (check_room) {
                    let probe_in_room = all(probe_pos >= rw0) && all(probe_pos <= rw1);
                    if (hit_in_room != probe_in_room) {
                        cheb_w *= 0.08;
                    }
                }

                let w = max(1e-5, wx * wy * wz * dir_w * cheb_w);
                let val_d = eval_probe_sh(pr, diff_dir);
                let val_s = eval_probe_sh(pr, spec_dir);
                fallback_d += val_d * w;
                fallback_s += val_s * w;
                fsum += w;
                if (pr.probe_info.x > 0.5) {
                    accum_d += val_d * w;
                    accum_s += val_s * w;
                    wsum += w;
                }
            }
        }
    }

    if (wsum > 1e-4) {
        let inv_w = 1.0 / wsum;
        return ProbePair(accum_d * inv_w, accum_s * inv_w);
    }
    let inv_f = 1.0 / max(fsum, 1e-4);
    return ProbePair(fallback_d * inv_f, fallback_s * inv_f);
}

fn eval_debug_probe_heatmap(t_in: f32) -> vec3f {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3f(0.06, 0.08, 0.42);
    let c1 = vec3f(0.05, 0.72, 0.96);
    let c2 = vec3f(0.75, 0.95, 0.18);
    let c3 = vec3f(1.35, 0.52, 0.14);
    if (t < 0.333) {
        return mix(c0, c1, t * 3.0);
    } else if (t < 0.667) {
        return mix(c1, c2, (t - 0.333) * 3.0);
    }
    return mix(c2, c3, (t - 0.667) * 3.0);
}

fn eval_debug_probe_grid(p_pos: vec3f, p_dir: vec3f, max_t: f32, S: f32) -> vec4f {
    let gmin = U.rad_min.xyz;
    let gmax = max(U.rad_max.xyz, gmin + vec3f(0.05 * S));
    let span = gmax - gmin;
    let grid_steps = vec3f(f32(GRID_X - 1u), f32(GRID_Y - 1u), f32(GRID_Z - 1u));
    let cell_size = span / grid_steps;
    let min_step = min(cell_size.x, min(cell_size.y, cell_size.z));
    let probe_scale = clamp(select(1.0, U.ssao_params.y, U.ssao_params.y > 0.05), 0.2, 2.0);
    let radius = clamp(min_step * 0.23 * probe_scale, 1e-4, 0.47 * min_step);

    let box_min = gmin - 0.5 * cell_size;
    let box_max = gmax + 0.5 * cell_size;
    let idir = safe_inv(p_dir);
    let t1 = (box_min - p_pos) * idir;
    let t2 = (box_max - p_pos) * idir;
    let tmin_v = min(t1, t2);
    let tmax_v = max(t1, t2);
    let t_near = max(max(tmin_v.x, tmin_v.y), tmin_v.z);
    let t_far = min(min(tmax_v.x, tmax_v.y), tmax_v.z);

    let t_start = max(t_near, 0.001);
    let t_end = min(t_far, max_t);
    if (t_start >= t_end) {
        return vec4f(0.0, 0.0, 0.0, -1.0);
    }

    let entry = p_pos + p_dir * min(t_start + 1e-5 * S, 0.5 * (t_start + t_end));
    let rel = (entry - box_min) / cell_size;
    var ix = clamp(i32(floor(rel.x)), 0, i32(GRID_X) - 1);
    var iy = clamp(i32(floor(rel.y)), 0, i32(GRID_Y) - 1);
    var iz = clamp(i32(floor(rel.z)), 0, i32(GRID_Z) - 1);

    let sx = select(-1, 1, p_dir.x >= 0.0);
    let sy = select(-1, 1, p_dir.y >= 0.0);
    let sz = select(-1, 1, p_dir.z >= 0.0);

    let nx_b = box_min.x + f32(ix + select(0, 1, p_dir.x >= 0.0)) * cell_size.x;
    let ny_b = box_min.y + f32(iy + select(0, 1, p_dir.y >= 0.0)) * cell_size.y;
    let nz_b = box_min.z + f32(iz + select(0, 1, p_dir.z >= 0.0)) * cell_size.z;

    var t_max_x = select(1e30, (nx_b - p_pos.x) / p_dir.x, abs(p_dir.x) > 1e-8);
    var t_max_y = select(1e30, (ny_b - p_pos.y) / p_dir.y, abs(p_dir.y) > 1e-8);
    var t_max_z = select(1e30, (nz_b - p_pos.z) / p_dir.z, abs(p_dir.z) > 1e-8);

    let t_dx = select(1e30, abs(cell_size.x / p_dir.x), abs(p_dir.x) > 1e-8);
    let t_dy = select(1e30, abs(cell_size.y / p_dir.y), abs(p_dir.y) > 1e-8);
    let t_dz = select(1e30, abs(cell_size.z / p_dir.z), abs(p_dir.z) > 1e-8);

    let dbg_mode = (U.taa_flags >> 9u) & 3u;
    let hide_invalid = (U.taa_flags & 2048u) != 0u;
    let use_reloc = true;
    let max_rec_d = max(length(span) * 0.25, 0.25 * S);
    let light_dir = normalize(vec3f(0.42, 0.84, 0.35));
    let max_steps = i32(GRID_X + GRID_Y + GRID_Z) + 4;

    var best_t = t_end;
    var found_hit = false;
    var best_pos = vec3f(0.0);
    var best_probe = probe_at(0u, 0u, 0u);

    for (var dda_step: i32 = 0; dda_step < max_steps; dda_step = dda_step + 1) {
        if (use_reloc) {
            for (var oz: i32 = -1; oz <= 1; oz = oz + 1) {
                let cz = iz + oz;
                if (cz < 0 || cz >= i32(GRID_Z)) { continue; }
                for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
                    let cy = iy + oy;
                    if (cy < 0 || cy >= i32(GRID_Y)) { continue; }
                    for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
                        let cx = ix + ox;
                        if (cx < 0 || cx >= i32(GRID_X)) { continue; }
                        let pr = probe_at(u32(cx), u32(cy), u32(cz));
                        let is_valid = pr.probe_info.x > 0.5;
                        let has_data = pr.probe_info.w > 0.5;
                        if (!hide_invalid || (is_valid && has_data)) {
                            let probe_pos = gmin + vec3f(f32(cx), f32(cy), f32(cz)) * cell_size + pr.reloc.xyz;
                            let oc = p_pos - probe_pos;
                            let b = dot(oc, p_dir);
                            let c = dot(oc, oc) - radius * radius;
                            let disc = b * b - c;
                            if (disc > 0.0) {
                                let t_hit = -b - sqrt(disc);
                                if (t_hit > 0.001 && t_hit < best_t) {
                                    best_t = t_hit;
                                    best_pos = probe_pos;
                                    best_probe = pr;
                                    found_hit = true;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            let pr = probe_at(u32(ix), u32(iy), u32(iz));
            let is_valid = pr.probe_info.x > 0.5;
            let has_data = pr.probe_info.w > 0.5;
            if (!hide_invalid || (is_valid && has_data)) {
                let probe_pos = gmin + vec3f(f32(ix), f32(iy), f32(iz)) * cell_size;
                let oc = p_pos - probe_pos;
                let b = dot(oc, p_dir);
                let c = dot(oc, oc) - radius * radius;
                let disc = b * b - c;
                if (disc > 0.0) {
                    let t_hit = -b - sqrt(disc);
                    if (t_hit > 0.001 && t_hit < best_t) {
                        best_t = t_hit;
                        best_pos = probe_pos;
                        best_probe = pr;
                        found_hit = true;
                    }
                }
            }
        }

        if (t_max_x < t_max_y && t_max_x < t_max_z) {
            if (t_max_x > best_t) { break; }
            ix += sx;
            t_max_x += t_dx;
            if (ix < 0 || ix >= i32(GRID_X)) { break; }
        } else if (t_max_y < t_max_z) {
            if (t_max_y > best_t) { break; }
            iy += sy;
            t_max_y += t_dy;
            if (iy < 0 || iy >= i32(GRID_Y)) { break; }
        } else {
            if (t_max_z > best_t) { break; }
            iz += sz;
            t_max_z += t_dz;
            if (iz < 0 || iz >= i32(GRID_Z)) { break; }
        }
    }

    if (found_hit) {
        let is_valid = best_probe.probe_info.x > 0.5;
        let has_data = best_probe.probe_info.w > 0.5;
        let n = normalize((p_pos + p_dir * best_t) - best_pos);
        let ndotv = max(dot(n, -p_dir), 0.0);
        let rim = pow(1.0 - ndotv, 2.2);
        let shade = 0.35 + 0.65 * max(dot(n, light_dir), 0.0);
        var col = vec3f(0.0);

        if (dbg_mode == 1u) {
            if (!has_data) {
                col = vec3f(1.10, 0.65, 0.08) * shade;
            } else if (is_valid) {
                col = vec3f(0.10, 1.05, 0.30) * shade + vec3f(0.04, 0.14, 0.06) * rim;
            } else {
                col = vec3f(1.20, 0.12, 0.28) * shade + vec3f(0.28, 0.02, 0.10) * rim;
            }
        } else if (dbg_mode == 2u) {
            if (!has_data) {
                col = vec3f(0.35, 0.24, 0.08) * shade;
            } else {
                let hcol = eval_debug_probe_heatmap(best_probe.probe_info.y / max_rec_d);
                col = hcol * (0.42 + 0.58 * max(dot(n, light_dir), 0.0));
                if (!is_valid) {
                    col = col * 0.45 + vec3f(0.95, 0.08, 0.42) * rim;
                }
            }
        } else {
            if (!has_data) {
                col = vec3f(0.42, 0.28, 0.08) * (0.4 + 0.6 * rim);
            } else if (!is_valid) {
                col = vec3f(0.06, 0.01, 0.03) + vec3f(1.25, 0.10, 0.48) * rim;
            } else {
                col = eval_probe_sh(best_probe, n) + vec3f(0.012, 0.016, 0.022) * rim;
            }
        }
        return vec4f(col, best_t);
    }

    return vec4f(0.0, 0.0, 0.0, -1.0);
}

fn sample_wall_atlas_irrad(mesh_idx: i32, world_pos: vec3f, wn: vec3f) -> vec4f {
    let wall_faces = u32(round(max(0.0, U.ssao_params.w)));
    if (mesh_idx < 0 || u32(mesh_idx) >= U.mesh_count || wall_faces == 0u) {
        return vec4f(0.0);
    }
    let m = MESHES[u32(mesh_idx)];
    if (m.mesh_type != 2u || m.pbr_params.w < 0.5) {
        return vec4f(0.0);
    }
    let lp = rot_y_vec(world_pos - m.pos, -m.rot_y);
    if (is_wall_inner_reveal(lp, wn, m)) {
        return vec4f(0.0);
    }
    let fuv = box_face_uv_from_local(lp, m.dims);
    let tile_idx = u32(round(m.pbr_params.w)) - 1u + u32(clamp(fuv.z + 0.5, 0.0, 5.0));
    if (tile_idx >= wall_faces) {
        return vec4f(0.0);
    }
    let tc = tile_idx % WALL_ATLAS_COLS;
    let tr = tile_idx / WALL_ATLAS_COLS;
    let tile_origin = vec2f(f32(tc * WALL_TILE_SIZE), f32(tr * WALL_TILE_SIZE));
    let wall_atlas_size = vec2f(WALL_ATLAS_W, WALL_ATLAS_H);
    let half_t = f32(WALL_TILE_SIZE) * 0.5;
    let suv = clamp(fuv.xy * half_t, vec2f(0.5), vec2f(half_t - 0.5)) + tile_origin;
    let irrad = textureSampleLevel(wall_atlas_tex, bilin, suv / wall_atlas_size, 0.0).xyz +
                textureSampleLevel(wall_atlas_tex, bilin, (suv + vec2f(half_t, 0.0)) / wall_atlas_size, 0.0).xyz +
                textureSampleLevel(wall_atlas_tex, bilin, (suv + vec2f(0.0, half_t)) / wall_atlas_size, 0.0).xyz +
                textureSampleLevel(wall_atlas_tex, bilin, (suv + vec2f(half_t, half_t)) / wall_atlas_size, 0.0).xyz;
    return vec4f(irrad, 1.0);
}

fn sample_proxy_face(base_0based: u32, face_id: u32, face_uv: vec2f) -> vec3f {
    let tile_idx = base_0based + face_id;
    let tc = tile_idx % PROXY_ATLAS_COLS;
    let tr = tile_idx / PROXY_ATLAS_COLS;
    let tile_origin = vec2f(f32(tc * PROXY_TILE_SIZE), f32(tr * PROXY_TILE_SIZE));
    let pa_size = vec2f(PROXY_ATLAS_W, PROXY_ATLAS_H);
    let half_t = f32(PROXY_TILE_SIZE) * 0.5;
    let suv = clamp(face_uv * half_t, vec2f(0.5), vec2f(half_t - 0.5)) + tile_origin;
    return textureSampleLevel(proxy_atlas_tex, bilin, suv / pa_size, 0.0).xyz +
           textureSampleLevel(proxy_atlas_tex, bilin, (suv + vec2f(half_t, 0.0)) / pa_size, 0.0).xyz +
           textureSampleLevel(proxy_atlas_tex, bilin, (suv + vec2f(0.0, half_t)) / pa_size, 0.0).xyz +
           textureSampleLevel(proxy_atlas_tex, bilin, (suv + vec2f(half_t, half_t)) / pa_size, 0.0).xyz;
}

fn sample_proxy_atlas_irrad(mesh_idx: i32, world_pos: vec3f, wn: vec3f, S: f32) -> vec4f {
    if (mesh_idx < 0 || u32(mesh_idx) >= U.mesh_count) {
        return vec4f(0.0);
    }
    let m = MESHES[u32(mesh_idx)];
    if ((m.flags & FLAG_PROXY_BOX) == 0u || m.pbr_params.w < 0.5) {
        return vec4f(0.0);
    }
    let base_0based = u32(round(m.pbr_params.w)) - 1u;
    if (base_0based + 5u >= MAX_PROXY_SLOTS) {
        return vec4f(0.0);
    }
    let pb = proxy_box_bounds(m, S);
    let lp = rot_y_vec(world_pos - m.pos, -m.rot_y) - pb.center;
    let ln = normalize(rot_y_vec(wn, -m.rot_y));
    let q01 = clamp(lp / max(pb.he, vec3f(1e-4)) * 0.5 + 0.5, vec3f(0.0), vec3f(1.0));

    var acc = vec3f(0.0);
    var wsum = 0.0;
    let wxp = max(0.0, ln.x);
    if (wxp > 1e-4) { acc += sample_proxy_face(base_0based, 0u, q01.zy) * wxp; wsum += wxp; }
    let wxm = max(0.0, -ln.x);
    if (wxm > 1e-4) { acc += sample_proxy_face(base_0based, 1u, q01.zy) * wxm; wsum += wxm; }
    let wyp = max(0.0, ln.y);
    if (wyp > 1e-4) { acc += sample_proxy_face(base_0based, 2u, q01.xz) * wyp; wsum += wyp; }
    let wym = max(0.0, -ln.y);
    if (wym > 1e-4) { acc += sample_proxy_face(base_0based, 3u, q01.xz) * wym; wsum += wym; }
    let wzp = max(0.0, ln.z);
    if (wzp > 1e-4) { acc += sample_proxy_face(base_0based, 4u, q01.xy) * wzp; wsum += wzp; }
    let wzm = max(0.0, -ln.z);
    if (wzm > 1e-4) { acc += sample_proxy_face(base_0based, 5u, q01.xy) * wzm; wsum += wzm; }

    if (wsum > 1e-4) {
        return vec4f(acc / wsum, 1.0);
    }
    return vec4f(0.0);
}

fn compute_local_ao(pos: vec3f, n: vec3f, rand_phase: f32) -> f32 {
    if (U.quality == 0u) {
        return 1.0;
    }
    let S = max(U.room_scale, 0.25);
    let basis = tbn(n);
    let origin = pos + n * (0.004 * min(S, 2.0));
    let sin_t = 0.5;
    let cos_t = 0.8660254;
    var n_rays: i32 = 2;
    if (U.quality == 2u) {
        n_rays = 4;
    } else if (U.quality >= 3u) {
        n_rays = 6;
    }
    if ((U.taa_flags & 1u) != 0u) {
        n_rays = max(1, n_rays / 2);
    }
    let step_ang = (2.0 * PI) / f32(n_rays);
    var hits = 0.0;
    for (var i: i32 = 0; i < n_rays; i = i + 1) {
        let phi = (f32(i) + rand_phase) * step_ang;
        let ld = vec3f(cos(phi) * sin_t, sin(phi) * sin_t, cos_t);
        let wd = normalize(ld * basis);
        if (trace_any_hit(origin, wd, 0.06 * S, U.anim_time, true)) {
            hits += 1.0;
        }
    }
    return 1.0 - 0.45 * (hits / f32(n_rays));
}

fn resolve_gbuffer_hit(gb0: vec4f, gb1: vec4f, gb_t: f32, fallback_miss: Hit) -> Hit {
    let wn = normalize(gb0.xyz);
    let id_val = gb0.w;

    if (id_val > 0.5) {
        let enc_id = u32(round(id_val));
        if (enc_id > 0u && enc_id <= U.mesh_count) {
            var mh = resolve_mesh_hit(MESHES[enc_id - 1u], gb_t, wn, gb1.xy);
            mh.uvo.x = f32(enc_id - 1u);
            return mh;
        }
        return fallback_miss;
    }

    if (id_val <= -199.5) {
        let li = u32(round(-200.0 - id_val));
        if (li < U.light_count) {
            let lt = LIGHTS[li];
            let emit_col = lt.color * clamp(lt.intensity * 1.35, 1.5, 16.0);
            var face_col = emit_col;
            if (lt.light_type == LIGHT_RECT) {
                let is_emit_face = lt.shape.z > 0.5 || dot(wn, lt.dir) > 0.2;
                face_col = select(emit_col * 0.2, emit_col, is_emit_face);
                if (is_emit_face && lt.cos_inner >= 0.5) {
                    face_col *= eval_rect_texture(lt, gb1.xy, 0.0);
                }
            }
            return Hit(gb_t, vec2f(1.0), vec2f(-1.0), vec2f(-1.0), wn, face_col, MAT_EMISSIVE, vec2f(0.0), vec3f(0.0, 1.0, 0.0), face_col);
        }
        return fallback_miss;
    }

    if (id_val <= -99.5) {
        let fi = round(-100.0 - id_val);
        let col = palette(fi / 9.0) * 5.0;
        return Hit(gb_t, vec2f(1.0), vec2f(-1.0), vec2f(-1.0), wn, col, MAT_EMISSIVE, vec2f(0.0), vec3f(0.0, 1.0, 0.0), col);
    }

    if (id_val <= -8.5) {
        return Hit(gb_t, vec2f(1.0), vec2f(-1.0), vec2f(-1.0), wn, vec3f(0.0), MAT_OBJECT_DIFFUSE, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
    }

    if (id_val <= -0.5) {
        let face_id = u32(round(-id_val)) - 1u;
        let ruv = gb1.xy;
        switch face_id {
            case 0u: {
                return Hit(gb_t, ruv, vec2f(0.0, 0.0), vec2f(256.0), wn, surf_mat(0), MAT_ROOM, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
            case 1u: {
                let cm = surf_mat(1);
                let mt = select(MAT_ROOM, MAT_EMISSIVE, max(cm.x, max(cm.y, cm.z)) > 1.0);
                return Hit(gb_t, ruv, vec2f(256.0, 0.0), vec2f(256.0), wn, cm, mt, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
            case 2u: {
                let cm = surf_mat(2);
                let mt = select(MAT_ROOM, MAT_EMISSIVE, max(cm.x, max(cm.y, cm.z)) > 1.0);
                return Hit(gb_t, ruv, vec2f(512.0, 0.0), vec2f(128.0, 256.0), wn, cm, mt, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
            case 3u: {
                let cm = surf_mat(3);
                let mt = select(MAT_ROOM, MAT_EMISSIVE, max(cm.x, max(cm.y, cm.z)) > 1.0);
                return Hit(gb_t, ruv, vec2f(640.0, 0.0), vec2f(128.0, 256.0), wn, cm, mt, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
            case 4u: {
                let cm = surf_mat(4);
                let mt = select(MAT_ROOM, MAT_EMISSIVE, max(cm.x, max(cm.y, cm.z)) > 1.0);
                return Hit(gb_t, ruv, vec2f(768.0, 0.0), vec2f(128.0, 256.0), wn, cm, mt, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
            case 5u: {
                let cm = surf_mat(5);
                let mt = select(MAT_ROOM, MAT_EMISSIVE, max(cm.x, max(cm.y, cm.z)) > 1.0);
                return Hit(gb_t, ruv, vec2f(896.0, 0.0), vec2f(128.0, 256.0), wn, cm, mt, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
            case 6u: {
                return Hit(gb_t, ruv, vec2f(1024.0, 0.0), vec2f(128.0, 256.0), wn, surf_mat(6), MAT_ROOM, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
            default: {
                return Hit(gb_t, ruv, vec2f(1152.0, 0.0), vec2f(128.0, 256.0), wn, surf_mat(6), MAT_ROOM, vec2f(0.0), vec3f(0.0, 0.9, 0.0), vec3f(0.0));
            }
        }
    }

    return fallback_miss;
}

struct ShadeOut {
    color: vec3f,
    spec_env: vec3f,
}

fn shade_hit_base_ex(
    p_pos: vec3f,
    p_dir: vec3f,
    ray_hit: Hit,
    sun_dir: vec3f,
    sun_light: vec3f,
    rand2: vec2f,
    soft_scale: f32,
    ssao: f32,
    raster_only: bool,
    self_mesh_idx: i32,
) -> ShadeOut {
    if (ray_hit.mat_type == MAT_MIRROR && !raster_only) {
        return ShadeOut(vec3f(0.0), vec3f(0.0));
    }
    if (ray_hit.mat_type == MAT_EMISSIVE) {
        return ShadeOut(ray_hit.c, vec3f(0.0));
    }
    let S = max(U.room_scale, 0.25);
    let ssao_on = (U.taa_flags & 8u) != 0u;
    let allow_ray_shadows = !raster_only;
    let sun_max_d = 10000.0 * max(S, 1.0);
    let use_3d_cascades = (U.taa_flags & 524288u) != 0u;
    if (ray_hit.mat_type == MAT_OBJECT_DIFFUSE || (ray_hit.mat_type == MAT_MIRROR && raster_only)) {
        let hit_pos = p_pos + p_dir * ray_hit.t;
        let N = ray_hit.n;
        let hit_mi = select(self_mesh_idx, i32(round(ray_hit.uvo.x)), self_mesh_idx < 0);
        let wa = select(sample_wall_atlas_irrad(hit_mi, hit_pos, N), vec4f(0.0), use_3d_cascades);
        let pa = select(sample_proxy_atlas_irrad(hit_mi, hit_pos, N, S), vec4f(0.0), use_3d_cascades || wa.w > 0.5);
        let has_hi_res_gi = !use_3d_cascades && (wa.w > 0.5 || pa.w > 0.5);
        if (!use_3d_cascades && wa.w > 0.5 && ray_hit.mat_type == MAT_OBJECT_DIFFUSE && hit_mi >= 0 && u32(hit_mi) < U.mesh_count) {
            let wm = MESHES[u32(hit_mi)];
            if ((wm.flags & FLAG_PROXY_BOX) == 0u && wm.metallic <= 0.02 && ray_hit.pbr.y >= 0.60 && wm.pbr_params.y <= 0.02 && wm.tex_ids.z < 0) {
                let s_pos_w = hit_pos + N * (0.001 * S);
                let cap_ao_w = eval_capsule_ao(hit_pos, N, hit_mi);
                let wall_ao = select(1.0, ssao, ssao_on) * cap_ao_w;
                let indirect_w = wa.xyz * wall_ao;
                var direct_w = vec3f(0.0);
                if (raster_only) {
                    for (var li: u32 = 0u; li < U.light_count; li = li + 1u) {
                        let lc = eval_one_light_ex(li, s_pos_w, N, vec3f(0.0, 1.0, 0.0), vec3f(1.0), vec3f(0.0, 0.85, 0.0), false, true, rand2, soft_scale, false, hit_mi);
                        if (max(lc.x, max(lc.y, lc.z)) > 1e-6) {
                            let l_jit = fract(rand2 + vec2f(f32(li) * 0.37, f32(li) * 0.71));
                            let sf = sample_shadow_map(1u + li, s_pos_w, N, l_jit, soft_scale, 4);
                            direct_w += lc * sf;
                        }
                    }
                    if (U.show_room == 0u && dot(N, sun_dir) > 0.0) {
                        let sf = sample_shadow_map(0u, s_pos_w, N, rand2, soft_scale, 4);
                        let sun_cap = eval_capsule_shadow(s_pos_w, sun_dir, sun_max_d, hit_mi);
                        direct_w += sun_light * (dot(N, sun_dir) * sf * sun_cap);
                    }
                } else {
                    var sun_c = direct_sun_at(s_pos_w, N, sun_dir, sun_light, rand2, soft_scale, allow_ray_shadows);
                    if (max(sun_c.x, max(sun_c.y, sun_c.z)) > 1e-6) {
                        sun_c *= eval_capsule_shadow(s_pos_w, sun_dir, sun_max_d, hit_mi);
                    }
                    direct_w = sun_c + eval_lights_soft_opt_ex(s_pos_w, N, true, rand2, soft_scale, allow_ray_shadows, hit_mi);
                }
                direct_w *= select(1.0, mix(1.0, ssao, 0.16), ssao_on);
                return ShadeOut((indirect_w + direct_w) * ray_hit.c + ray_hit.emissive_c, vec3f(0.0));
            }
        }

        let V = -p_dir;
        let s_pos = hit_pos + N * (0.003 * min(S, 2.0));
        let cap_ao = eval_capsule_ao(hit_pos, N, self_mesh_idx);
        let ao = select(select(compute_local_ao(hit_pos, N, rand2.x), 1.0, raster_only), ssao, ssao_on) * cap_ao;
        let spec_ao = select(ao, mix(1.0, ao, 0.68), ssao_on) * mix(1.0, cap_ao, 0.65);

        let is_mirror_approx = ray_hit.mat_type == MAT_MIRROR;
        let albedo = ray_hit.c;
        let metallic = select(ray_hit.pbr.x, 1.0, is_mirror_approx);
        let roughness = select(clamp(ray_hit.pbr.y, 0.04, 1.0), 0.06, is_mirror_approx);
        let clearcoat = select(ray_hit.pbr.z, 0.0, is_mirror_approx);
        let eff_pbr = vec3f(metallic, roughness, clearcoat);

        let f0 = mix(vec3f(0.04), albedo, metallic);
        let ndotv = max(dot(N, V), 1e-4);
        let F_env = fresnel_schlick_roughness(ndotv, f0, roughness);
        let kD = (vec3f(1.0) - F_env) * (1.0 - metallic);

        let R = reflect(p_dir, N);
        let ibl_dir = normalize(mix(R, N, roughness * roughness * 0.65));
        let vol_w = radiance_volume_weight(hit_pos, S);
        let probes = sample_probe_grid_pair(hit_pos, N, ibl_dir, N);
        var probe_diff = probes.diff * ao;
        let probe_spec = probes.spec * spec_ao;
        let hi_irrad = select(wa.xyz, pa.xyz, pa.w > 0.5 && wa.w <= 0.5);
        if (has_hi_res_gi) {
            probe_diff = hi_irrad * ao;
        }
        let diff_w = select(vol_w, 1.0, has_hi_res_gi);
        let ibl_on = (U.taa_flags & 64u) != 0u;
        var sky_diff = get_sky_light(N) * 0.45 * ao;
        var sky_spec = get_sky_light(ibl_dir) * spec_ao;
        var indirect_diff = mix(sky_diff, probe_diff, diff_w);
        var spec_env_base = mix(sky_spec, probe_spec, vol_w);
        if (ibl_on) {
            let ibl_diff = sample_ibl_env(N, 0.92) * 0.45 * ao * U.ibl_params.w;
            let ibl_spec = sample_ibl_env(ibl_dir, roughness) * spec_ao;
            let spec_blend = vol_w * mix(0.68, 0.98, smoothstep(0.15, 0.70, roughness));
            indirect_diff = mix(ibl_diff, probe_diff, diff_w);
            spec_env_base = mix(ibl_spec, probe_spec, spec_blend);
        }

        let brdf_env = env_brdf_approx(f0, roughness, ndotv);
        var indirect = kD * albedo * indirect_diff + spec_env_base * brdf_env;

        if (clearcoat > 0.01) {
            let cc_F = 0.04 + 0.96 * pow(clamp(1.0 - ndotv, 0.0, 1.0), 5.0);
            indirect = indirect * (1.0 - 0.25 * clearcoat * cc_F) + spec_env_base * (cc_F * clearcoat);
        }

        var direct = vec3f(0.0);
        if (raster_only) {
            for (var li: u32 = 0u; li < U.light_count; li = li + 1u) {
                let lc = eval_one_light_ex(li, s_pos, N, V, albedo, eff_pbr, true, true, rand2, soft_scale, false, self_mesh_idx);
                if (max(lc.x, max(lc.y, lc.z)) > 1e-6) {
                    let l_jit = fract(rand2 + vec2f(f32(li) * 0.37, f32(li) * 0.71));
                    let sf = sample_shadow_map(1u + li, s_pos, N, l_jit, soft_scale, 4);
                    direct += lc * sf;
                }
            }
            if (U.show_room == 0u && dot(N, sun_dir) > 0.0) {
                let sf = sample_shadow_map(0u, s_pos, N, rand2, soft_scale, 4);
                let sun_cap = eval_capsule_shadow(s_pos, sun_dir, sun_max_d, self_mesh_idx);
                direct += sun_light * eval_pbr_direct(N, V, sun_dir, albedo, metallic, roughness, clearcoat) * (sf * sun_cap);
            }
        } else {
            direct = eval_lights_pbr_soft_opt_ex(s_pos, N, V, albedo, eff_pbr, true, rand2, soft_scale, allow_ray_shadows, self_mesh_idx);
            if (direct_sun_visible(s_pos, N, sun_dir, rand2, soft_scale, allow_ray_shadows)) {
                let sun_cap = eval_capsule_shadow(s_pos, sun_dir, sun_max_d, self_mesh_idx);
                direct += sun_light * eval_pbr_direct(N, V, sun_dir, albedo, metallic, roughness, clearcoat) * sun_cap;
            }
        }
        if (ssao_on) {
            direct *= mix(1.0, ssao, 0.12);
        }

        return ShadeOut(indirect + direct + ray_hit.emissive_c, spec_env_base);
    }

    // MAT_ROOM
    if (dot(ray_hit.n, p_dir) < 0.0) {
        let room_pos = p_pos + p_dir * ray_hit.t;
        let s_pos = room_pos + ray_hit.n * (0.001 * S);
        let cap_ao = eval_capsule_ao(room_pos, ray_hit.n, -1);
        let room_ao = select(1.0, ssao, ssao_on) * cap_ao;
        var indirect_base: vec3f;
        if (use_3d_cascades) {
            let probes_r = sample_probe_grid_pair(room_pos, ray_hit.n, ray_hit.n, ray_hit.n);
            let vol_w_r = radiance_volume_weight(room_pos, S);
            let ibl_on_r = (U.taa_flags & 64u) != 0u;
            let sky_r = select(get_sky_light(ray_hit.n) * 0.45, sample_ibl_env(ray_hit.n, 0.92) * 0.45 * U.ibl_params.w, ibl_on_r);
            indirect_base = mix(sky_r, probes_r.diff, vol_w_r);
        } else {
            indirect_base = irradiance_at(ray_hit);
        }
        let indirect = indirect_base * room_ao;
        var direct = vec3f(0.0);
        if (raster_only) {
            for (var li: u32 = 0u; li < U.light_count; li = li + 1u) {
                let lc = eval_one_light_ex(li, s_pos, ray_hit.n, vec3f(0.0, 1.0, 0.0), vec3f(1.0), vec3f(0.0, 0.85, 0.0), false, true, rand2, soft_scale, false, -1);
                if (max(lc.x, max(lc.y, lc.z)) > 1e-6) {
                    let l_jit = fract(rand2 + vec2f(f32(li) * 0.37, f32(li) * 0.71));
                    let sf = sample_shadow_map(1u + li, s_pos, ray_hit.n, l_jit, soft_scale, 4);
                    direct += lc * sf;
                }
            }
            if (U.show_room == 0u && dot(ray_hit.n, sun_dir) > 0.0) {
                let sf = sample_shadow_map(0u, s_pos, ray_hit.n, rand2, soft_scale, 4);
                let sun_cap = eval_capsule_shadow(s_pos, sun_dir, sun_max_d, -1);
                direct += sun_light * (dot(ray_hit.n, sun_dir) * sf * sun_cap);
            }
        } else {
            var sun_c = direct_sun_at(s_pos, ray_hit.n, sun_dir, sun_light, rand2, soft_scale, allow_ray_shadows);
            if (max(sun_c.x, max(sun_c.y, sun_c.z)) > 1e-6) {
                sun_c *= eval_capsule_shadow(s_pos, sun_dir, sun_max_d, -1);
            }
            direct = sun_c + eval_lights_soft_opt_ex(s_pos, ray_hit.n, true, rand2, soft_scale, allow_ray_shadows, -1);
        }
        direct *= select(1.0, mix(1.0, ssao, 0.16), ssao_on);
        return ShadeOut((indirect + direct) * ray_hit.c, vec3f(0.0));
    }
    return ShadeOut(vec3f(0.0), vec3f(0.0));
}

fn shade_hit_base(
    p_pos: vec3f,
    p_dir: vec3f,
    ray_hit: Hit,
    sun_dir: vec3f,
    sun_light: vec3f,
    rand2: vec2f,
    soft_scale: f32,
    ssao: f32,
) -> vec3f {
    return shade_hit_base_ex(p_pos, p_dir, ray_hit, sun_dir, sun_light, rand2, soft_scale, ssao, false, -1).color;
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    let uv = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let frag_coord = vec2f(pos.x + U.jitter_x, U.resolution.y - pos.y - U.jitter_y);
    let ires = 1.0 / U.resolution;
    let aspect = vec2f(U.resolution.x / U.resolution.y, 1.0);
    let S = max(U.room_scale, 0.25);

    let sun_dir = get_sun_direction(U.anim_time);
    let sun_light = get_sun_light(U.anim_time);
    let taa_on = (U.taa_flags & 1u) != 0u;
    let soft_scale = select(0.0, 1.0, (U.taa_flags & 2u) != 0u);
    let raster_only = (U.taa_flags & 32u) != 0u;
    let rand2 = select(vec2f(0.5, 0.5), rand2_spatiotemporal(pos.xy, U.frame_index), taa_on);

    var p_pos: vec3f;
    var p_dir: vec3f;

    if (U.camera_mode > 0.5) {
        let nt = CYCLETIME_OFFSET + U.anim_time * ICYCLETIME;
        let cycle_time = (nt - CYCLETIME_OFFSET) * 2.0;
        p_pos = vec3f(0.5, 0.2, 0.2 + (cos(cycle_time) * 0.5 + 0.5) * 0.6) * S;
        let sun_a = nt * 2.4;
        let p_eye_target = vec3f(sin(sun_a) * 0.5 + 0.5, 0.1, cos(sun_a) * 0.5 + 0.5) * S;
        let p_eye = normalize(p_eye_target - p_pos);
        p_dir = normalize(vec3f((frag_coord * ires * 2.0 - 1.0) * aspect, 1.0) * tbn(p_eye));
    } else {
        p_pos = U.cam_pos;
        let ndc = (frag_coord * ires * 2.0 - 1.0) * aspect;
        p_dir = normalize(ndc.x * U.cam_right + ndc.y * U.cam_up + U.cam_forward);
    }

    var color = vec3f(0.0);
    var out_t = -1.0;

    let max_coord = vec2i(max(vec2f(0.0), U.resolution - 1.0));
    let ipix = clamp(vec2i(pos.xy), vec2i(0), max_coord);
    let gb_t = textureLoad(gb_depth_tex, ipix, 0).x;

    var ray_hit = Hit(
        1000000.0 * S,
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

    var prim_mesh_idx: i32 = -1;
    if (raster_only) {
        if (gb_t > 0.0) {
            let gb0 = textureLoad(gb_norm_tex, ipix, 0);
            let gb1 = textureLoad(gb_uv_tex, ipix, 0);
            if (gb0.w > 0.5) {
                prim_mesh_idx = i32(round(gb0.w)) - 1;
            }
            ray_hit = resolve_gbuffer_hit(gb0, gb1, gb_t, ray_hit);
        }
    } else {
        let max_analytic_t = select(1000000.0 * S, gb_t, gb_t > 0.0);
        ray_hit = trace_ray_analytic(p_pos, p_dir, max_analytic_t, U.anim_time, true);
        if (ray_hit.n.x <= -15.0 && gb_t > 0.0) {
            let gb0 = textureLoad(gb_norm_tex, ipix, 0);
            let gb1 = textureLoad(gb_uv_tex, ipix, 0);
            if (gb0.w > 0.5) {
                prim_mesh_idx = i32(round(gb0.w)) - 1;
            }
            ray_hit = resolve_gbuffer_hit(gb0, gb1, gb_t, ray_hit);
        }

        // Check directly visible emissive light fixtures (Point orb, Rect softbox, Torus ring, Tube bar)
        let scene_t_limit = select(1000000.0 * S, ray_hit.t, ray_hit.n.x > -15.0);
        let fix_hit = trace_light_fixtures(p_pos, p_dir, scene_t_limit);
        if (fix_hit.n.x > -15.0) {
            ray_hit = fix_hit;
            prim_mesh_idx = -1;
        }
    }

    var vol_steps: i32 = 16;
    if (U.quality == 0u) {
        vol_steps = 10;
    } else if (U.quality == 2u) {
        vol_steps = 22;
    } else if (U.quality >= 3u) {
        vol_steps = 28;
    }

    let screen_uv = pos.xy * ires;
    let ssao_on = (U.taa_flags & 8u) != 0u;
    let vol_on = (U.taa_flags & 16u) != 0u;
    let prim_ssao = select(1.0, textureSampleLevel(ssao_tex, bilin, screen_uv, 0.0).x, ssao_on);

    if (ray_hit.n.x > -15.0) {
        out_t = min(ray_hit.t, 60000.0);
        if (ray_hit.mat_type == MAT_MIRROR && !raster_only) {
            let r_origin = p_pos + p_dir * ray_hit.t + ray_hit.n * (0.001 * min(S, 2.0));
            let r_dir = reflect(p_dir, ray_hit.n);
            var ray_hit2 = trace_ray(r_origin, r_dir, 1000000.0 * S, U.anim_time, true);
            let r_lim = select(1000000.0 * S, ray_hit2.t, ray_hit2.n.x > -15.0);
            let r_fix = trace_light_fixtures(r_origin, r_dir, r_lim);
            if (r_fix.n.x > -15.0) {
                ray_hit2 = r_fix;
            }
            if (ray_hit2.n.x > -15.0) {
                color = shade_hit_base(r_origin, r_dir, ray_hit2, sun_dir, sun_light, rand2, soft_scale, 1.0);
            } else {
                color = get_background_env(r_dir);
            }
            if (vol_on) {
                let r_vol = eval_volumetric(r_origin, r_dir, select(1000000.0 * S, ray_hit2.t, ray_hit2.n.x > -15.0), rand2.y, max(6, vol_steps / 3), true);
                color = (color * r_vol.w + r_vol.xyz);
            }
            color *= ray_hit.c;
        } else {
            let shaded = shade_hit_base_ex(p_pos, p_dir, ray_hit, sun_dir, sun_light, rand2, soft_scale, prim_ssao, raster_only, prim_mesh_idx);
            color = shaded.color;

            // Secondary glossy/metallic/clearcoat reflection bounce only in hybrid/raytraced mode
            if (!raster_only && ray_hit.mat_type == MAT_OBJECT_DIFFUSE && U.quality >= 1u) {
                let metallic = ray_hit.pbr.x;
                let roughness = clamp(ray_hit.pbr.y, 0.04, 1.0);
                let clearcoat = ray_hit.pbr.z;
                let do_refl = select(
                    roughness < 0.16 || clearcoat > 0.42,
                    roughness < 0.26 || clearcoat > 0.28,
                    U.quality >= 2u,
                );
                if (do_refl) {
                    let spec_sharp = smoothstep(0.28, 0.04, roughness);
                    let cc_sharp = clearcoat * 0.7;
                    let hit_pos = p_pos + p_dir * ray_hit.t;
                    let r_origin = hit_pos + ray_hit.n * (0.002 * min(S, 2.0));
                    var r_dir = reflect(p_dir, ray_hit.n);
                    if (taa_on && roughness > 0.06 && clearcoat < 0.2) {
                        r_dir = sample_cone_dir(r_dir, fract(rand2 + vec2f(0.41, 0.73)), roughness * roughness * 0.28);
                        if (dot(r_dir, ray_hit.n) < 0.02) {
                            r_dir = normalize(r_dir + ray_hit.n * (0.04 - dot(r_dir, ray_hit.n)));
                        }
                    }
                    var ray_hit2 = trace_ray(r_origin, r_dir, 1000000.0 * S, U.anim_time, true);
                    let r_lim = select(1000000.0 * S, ray_hit2.t, ray_hit2.n.x > -15.0);
                    let r_fix = trace_light_fixtures(r_origin, r_dir, r_lim);
                    if (r_fix.n.x > -15.0) {
                        ray_hit2 = r_fix;
                    }
                    var refl_rad = get_background_env(r_dir);
                    if (ray_hit2.n.x > -15.0) {
                        refl_rad = shade_hit_base(r_origin, r_dir, ray_hit2, sun_dir, sun_light, rand2, 0.0, 1.0);
                    }
                    let ndotv = max(dot(ray_hit.n, -p_dir), 1e-4);
                    let f0 = mix(vec3f(0.04), ray_hit.c, metallic);
                    let brdf_env = env_brdf_approx(f0, roughness, ndotv);
                    let cc_F = 0.04 + 0.96 * pow(clamp(1.0 - ndotv, 0.0, 1.0), 5.0);
                    let add_spec = brdf_env * spec_sharp + vec3f(cc_F * cc_sharp);
                    color += (refl_rad - shaded.spec_env) * add_spec;
                }
            }
        }
    } else {
        color = get_background_env(p_dir);
    }

    if (vol_on) {
        let vol = textureSampleLevel(vol_tex, bilin, screen_uv, 0.0);
        color = color * vol.w + vol.xyz;
    }

    if ((U.taa_flags & 256u) != 0u) {
        let scene_t_lim = select(1000000.0 * S, out_t, out_t > 0.0);
        let dbg_p = eval_debug_probe_grid(p_pos, p_dir, scene_t_lim, S);
        if (dbg_p.w > 0.0) {
            color = dbg_p.xyz;
            out_t = min(dbg_p.w, 60000.0);
        }
    }

    return vec4f(max(vec3f(0.0), color), out_t);
}
