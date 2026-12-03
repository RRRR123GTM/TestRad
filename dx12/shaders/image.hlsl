#include "common.hlsli"
#include "shadow_sample.hlsli"

Texture2D<float4> cascade0_tex : register(t0, space1);
StructuredBuffer<ProbeSh> PROBE_GRID : register(t1, space1);
Texture2D<float4> gb_norm_tex : register(t2, space1);
Texture2D<float4> gb_uv_tex : register(t3, space1);
Texture2D<float4> gb_depth_tex : register(t4, space1);
Texture2D<float4> ssao_tex : register(t5, space1);
Texture2D<float4> vol_tex : register(t6, space1);
Texture2D<float4> wall_atlas_tex : register(t7, space1);
Texture2D<float4> proxy_atlas_tex : register(t8, space1);

static const float2 ATLAS_SIZE = float2(1280.0, 256.0);

float4 sample_c0(float2 uv) {
    return cascade0_tex.SampleLevel(bilin, uv / ATLAS_SIZE, 0.0);
}

float3 irradiance_at(Hit hit) {
    float2 suv = clamp(hit.uv * 128.0, float2(0.5, 0.5), hit.res * 0.5 - 0.5) + hit.uvo;
    return sample_c0(suv).xyz +
           sample_c0(suv + float2(hit.res.x * 0.5, 0.0)).xyz +
           sample_c0(suv + float2(0.0, hit.res.y * 0.5)).xyz +
           sample_c0(suv + hit.res * 0.5).xyz;
}

bool direct_sun_visible(
    float3 pos,
    float3 n,
    float3 sun_dir,
    float2 rand2,
    float soft_scale,
    bool allow_ray_shadows
) {
    if (U_show_room == 0u && dot(n, sun_dir) > 0.0) {
        if (!allow_ray_shadows) {
            return true;
        }
        float3 sdir = sample_cone_dir(sun_dir, rand2, 0.022 * soft_scale);
        return !trace_any_hit_shadow(pos, sdir, 10000.0 * max(U_room_scale, 1.0), U_anim_time, true);
    }
    return false;
}

float3 direct_sun_at(
    float3 pos,
    float3 n,
    float3 sun_dir,
    float3 sun_light,
    float2 rand2,
    float soft_scale,
    bool allow_ray_shadows
) {
    if (direct_sun_visible(pos, n, sun_dir, rand2, soft_scale, allow_ray_shadows)) {
        return sun_light * dot(n, sun_dir);
    }
    return float3(0.0, 0.0, 0.0);
}

float3 eval_probe_sh(ProbeSh p, float3 n) {
    float r = max(0.0, p.sh_r.x + p.sh_r.y * n.x + p.sh_r.z * n.y + p.sh_r.w * n.z);
    float g = max(0.0, p.sh_g.x + p.sh_g.y * n.x + p.sh_g.z * n.y + p.sh_g.w * n.z);
    float b = max(0.0, p.sh_b.x + p.sh_b.y * n.x + p.sh_b.z * n.y + p.sh_b.w * n.z);
    return float3(r, g, b);
}

ProbeSh probe_at(uint ix, uint iy, uint iz) {
    return PROBE_GRID[ix + iy * GRID_X + iz * GRID_X * GRID_Y];
}

float radiance_volume_weight(float3 world_pos, float S) {
    float3 gmin = U_rad_min.xyz;
    float3 gmax = max(U_rad_max.xyz, gmin + float3(0.05 * S, 0.05 * S, 0.05 * S));
    float3 span = gmax - gmin;
    float d_out = length(max(float3(0.0, 0.0, 0.0), max(gmin - world_pos, world_pos - gmax)));
    float min_span = max(0.2 * S, min(span.x, min(span.y, span.z)));
    return 1.0 - smoothstep(0.04 * min_span, 0.22 * min_span, d_out);
}

struct ProbePair {
    float3 diff;
    float3 spec;
};

ProbePair sample_probe_grid_pair(float3 world_pos, float3 diff_dir, float3 spec_dir, float3 surface_n) {
    float S = max(U_room_scale, 0.25);
    float3 gmin = U_rad_min.xyz;
    float3 gmax = max(U_rad_max.xyz, gmin + float3(0.05 * S, 0.05 * S, 0.05 * S));
    float3 span = gmax - gmin;
    float3 biased_pos = clamp(world_pos + surface_n * (0.045 * S), gmin, gmax);
    float3 grid_steps = float3(float(GRID_X - 1u), float(GRID_Y - 1u), float(GRID_Z - 1u));
    float3 gcoord = ((biased_pos - gmin) / span) * grid_steps;
    uint3 i0 = uint3(clamp(floor(gcoord), float3(0.0, 0.0, 0.0), float3(float(GRID_X - 2u), float(GRID_Y - 2u), float(GRID_Z - 2u))));
    float3 f = clamp(gcoord - float3(i0), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));

    float cell_min = max(0.025 * S, min(span.x / float(GRID_X - 1u), min(span.y / float(GRID_Y - 1u), span.z / float(GRID_Z - 1u))) * 0.50);
    float3 rw0 = U_wall_min.xyz * S;
    float3 rw1 = U_wall_max.xyz * S;
    bool hit_in_room = all(world_pos >= rw0) && all(world_pos <= rw1);
    bool check_room = U_show_room != 0u;
    bool use_reloc = true;

    float3 accum_d = float3(0.0, 0.0, 0.0);
    float3 accum_s = float3(0.0, 0.0, 0.0);
    float wsum = 0.0;
    float3 fallback_d = float3(0.0, 0.0, 0.0);
    float3 fallback_s = float3(0.0, 0.0, 0.0);
    float fsum = 0.0;

    for (uint dz = 0u; dz < 2u; dz = dz + 1u) {
        float wz = (dz == 1u) ? f.z : (1.0 - f.z);
        for (uint dy = 0u; dy < 2u; dy = dy + 1u) {
            float wy = (dy == 1u) ? f.y : (1.0 - f.y);
            for (uint dx = 0u; dx < 2u; dx = dx + 1u) {
                float wx = (dx == 1u) ? f.x : (1.0 - f.x);
                float3 p_coord = float3(float(i0.x + dx), float(i0.y + dy), float(i0.z + dz)) / grid_steps;
                ProbeSh pr = probe_at(i0.x + dx, i0.y + dy, i0.z + dz);
                float3 probe_pos = lerp(gmin, gmax, p_coord) + (use_reloc ? pr.reloc.xyz : float3(0.0, 0.0, 0.0));

                float3 to_probe = probe_pos - biased_pos;
                float dist = length(to_probe);
                float dir_w = 1.0;
                float cheb_w = 1.0;

                if (dist > 1e-4) {
                    float wrap = clamp((dot(to_probe / dist, surface_n) + 1.0) * 0.5, 0.0, 1.0);
                    dir_w = wrap * wrap + 0.16;

                    if (pr.probe_info.w > 0.5) {
                        float mean_d = pr.probe_info.y;
                        float mean_d2 = pr.probe_info.z;
                        if (dist > mean_d) {
                            float variance = max(abs(mean_d2 - mean_d * mean_d), cell_min * cell_min * 0.55);
                            float diff_d = dist - mean_d;
                            float cheb = variance / (variance + diff_d * diff_d);
                            cheb_w = max(0.04, lerp(cheb, cheb * cheb, 0.35));
                        }
                    }
                }

                if (check_room) {
                    bool probe_in_room = all(probe_pos >= rw0) && all(probe_pos <= rw1);
                    if (hit_in_room != probe_in_room) {
                        cheb_w *= 0.08;
                    }
                }

                float w = max(1e-5, wx * wy * wz * dir_w * cheb_w);
                float3 val_d = eval_probe_sh(pr, diff_dir);
                float3 val_s = eval_probe_sh(pr, spec_dir);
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

    ProbePair res;
    if (wsum > 1e-4) {
        float inv_w = 1.0 / wsum;
        res.diff = accum_d * inv_w;
        res.spec = accum_s * inv_w;
        return res;
    }
    float inv_f = 1.0 / max(fsum, 1e-4);
    res.diff = fallback_d * inv_f;
    res.spec = fallback_s * inv_f;
    return res;
}

float3 eval_debug_probe_heatmap(float t_in) {
    float t = clamp(t_in, 0.0, 1.0);
    float3 c0 = float3(0.06, 0.08, 0.42);
    float3 c1 = float3(0.05, 0.72, 0.96);
    float3 c2 = float3(0.75, 0.95, 0.18);
    float3 c3 = float3(1.35, 0.52, 0.14);
    if (t < 0.333) {
        return lerp(c0, c1, t * 3.0);
    } else if (t < 0.667) {
        return lerp(c1, c2, (t - 0.333) * 3.0);
    }
    return lerp(c2, c3, (t - 0.667) * 3.0);
}

float4 eval_debug_probe_grid(float3 p_pos, float3 p_dir, float max_t, float S) {
    float3 gmin = U_rad_min.xyz;
    float3 gmax = max(U_rad_max.xyz, gmin + float3(0.05 * S, 0.05 * S, 0.05 * S));
    float3 span = gmax - gmin;
    float3 grid_steps = float3(float(GRID_X - 1u), float(GRID_Y - 1u), float(GRID_Z - 1u));
    float3 cell_size = span / grid_steps;
    float min_step = min(cell_size.x, min(cell_size.y, cell_size.z));
    float probe_scale = clamp((U_ssao_params.y > 0.05) ? U_ssao_params.y : 1.0, 0.2, 2.0);
    float radius = clamp(min_step * 0.23 * probe_scale, 1e-4, 0.47 * min_step);

    float3 box_min = gmin - 0.5 * cell_size;
    float3 box_max = gmax + 0.5 * cell_size;
    float3 idir = safe_inv(p_dir);
    float3 t1 = (box_min - p_pos) * idir;
    float3 t2 = (box_max - p_pos) * idir;
    float3 tmin_v = min(t1, t2);
    float3 tmax_v = max(t1, t2);
    float t_near = max(max(tmin_v.x, tmin_v.y), tmin_v.z);
    float t_far = min(min(tmax_v.x, tmax_v.y), tmax_v.z);

    float t_start = max(t_near, 0.001);
    float t_end = min(t_far, max_t);
    if (t_start >= t_end) {
        return float4(0.0, 0.0, 0.0, -1.0);
    }

    float3 entry = p_pos + p_dir * min(t_start + 1e-5 * S, 0.5 * (t_start + t_end));
    float3 rel = (entry - box_min) / cell_size;
    int ix = clamp(int(floor(rel.x)), 0, int(GRID_X) - 1);
    int iy = clamp(int(floor(rel.y)), 0, int(GRID_Y) - 1);
    int iz = clamp(int(floor(rel.z)), 0, int(GRID_Z) - 1);

    int sx = (p_dir.x >= 0.0) ? 1 : -1;
    int sy = (p_dir.y >= 0.0) ? 1 : -1;
    int sz = (p_dir.z >= 0.0) ? 1 : -1;

    float nx_b = box_min.x + float(ix + ((p_dir.x >= 0.0) ? 1 : 0)) * cell_size.x;
    float ny_b = box_min.y + float(iy + ((p_dir.y >= 0.0) ? 1 : 0)) * cell_size.y;
    float nz_b = box_min.z + float(iz + ((p_dir.z >= 0.0) ? 1 : 0)) * cell_size.z;

    float t_max_x = (abs(p_dir.x) > 1e-8) ? ((nx_b - p_pos.x) / p_dir.x) : 1e30;
    float t_max_y = (abs(p_dir.y) > 1e-8) ? ((ny_b - p_pos.y) / p_dir.y) : 1e30;
    float t_max_z = (abs(p_dir.z) > 1e-8) ? ((nz_b - p_pos.z) / p_dir.z) : 1e30;

    float t_dx = (abs(p_dir.x) > 1e-8) ? abs(cell_size.x / p_dir.x) : 1e30;
    float t_dy = (abs(p_dir.y) > 1e-8) ? abs(cell_size.y / p_dir.y) : 1e30;
    float t_dz = (abs(p_dir.z) > 1e-8) ? abs(cell_size.z / p_dir.z) : 1e30;

    uint dbg_mode = (U_taa_flags >> 9u) & 3u;
    bool hide_invalid = (U_taa_flags & 2048u) != 0u;
    bool use_reloc = true;
    float max_rec_d = max(length(span) * 0.25, 0.25 * S);
    float3 light_dir = normalize(float3(0.42, 0.84, 0.35));
    int max_steps = int(GRID_X + GRID_Y + GRID_Z) + 4;

    float best_t = t_end;
    bool found_hit = false;
    float3 best_pos = float3(0.0, 0.0, 0.0);
    ProbeSh best_probe = probe_at(0u, 0u, 0u);

    for (int dda_step = 0; dda_step < max_steps; dda_step = dda_step + 1) {
        if (use_reloc) {
            for (int oz = -1; oz <= 1; oz = oz + 1) {
                int cz = iz + oz;
                if (cz < 0 || cz >= int(GRID_Z)) { continue; }
                for (int oy = -1; oy <= 1; oy = oy + 1) {
                    int cy = iy + oy;
                    if (cy < 0 || cy >= int(GRID_Y)) { continue; }
                    for (int ox = -1; ox <= 1; ox = ox + 1) {
                        int cx = ix + ox;
                        if (cx < 0 || cx >= int(GRID_X)) { continue; }
                        ProbeSh pr = probe_at(uint(cx), uint(cy), uint(cz));
                        bool is_valid = pr.probe_info.x > 0.5;
                        bool has_data = pr.probe_info.w > 0.5;
                        if (!hide_invalid || (is_valid && has_data)) {
                            float3 probe_pos = gmin + float3(float(cx), float(cy), float(cz)) * cell_size + pr.reloc.xyz;
                            float3 oc = p_pos - probe_pos;
                            float b = dot(oc, p_dir);
                            float c = dot(oc, oc) - radius * radius;
                            float disc = b * b - c;
                            if (disc > 0.0) {
                                float t_hit = -b - sqrt(disc);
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
            ProbeSh pr = probe_at(uint(ix), uint(iy), uint(iz));
            bool is_valid = pr.probe_info.x > 0.5;
            bool has_data = pr.probe_info.w > 0.5;
            if (!hide_invalid || (is_valid && has_data)) {
                float3 probe_pos = gmin + float3(float(ix), float(iy), float(iz)) * cell_size;
                float3 oc = p_pos - probe_pos;
                float b = dot(oc, p_dir);
                float c = dot(oc, oc) - radius * radius;
                float disc = b * b - c;
                if (disc > 0.0) {
                    float t_hit = -b - sqrt(disc);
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
            if (ix < 0 || ix >= int(GRID_X)) { break; }
        } else if (t_max_y < t_max_z) {
            if (t_max_y > best_t) { break; }
            iy += sy;
            t_max_y += t_dy;
            if (iy < 0 || iy >= int(GRID_Y)) { break; }
        } else {
            if (t_max_z > best_t) { break; }
            iz += sz;
            t_max_z += t_dz;
            if (iz < 0 || iz >= int(GRID_Z)) { break; }
        }
    }

    if (found_hit) {
        bool is_valid = best_probe.probe_info.x > 0.5;
        bool has_data = best_probe.probe_info.w > 0.5;
        float3 n = normalize((p_pos + p_dir * best_t) - best_pos);
        float ndotv = max(dot(n, -p_dir), 0.0);
        float rim = pow(1.0 - ndotv, 2.2);
        float shade = 0.35 + 0.65 * max(dot(n, light_dir), 0.0);
        float3 col = float3(0.0, 0.0, 0.0);

        if (dbg_mode == 1u) {
            if (!has_data) {
                col = float3(1.10, 0.65, 0.08) * shade;
            } else if (is_valid) {
                col = float3(0.10, 1.05, 0.30) * shade + float3(0.04, 0.14, 0.06) * rim;
            } else {
                col = float3(1.20, 0.12, 0.28) * shade + float3(0.28, 0.02, 0.10) * rim;
            }
        } else if (dbg_mode == 2u) {
            if (!has_data) {
                col = float3(0.35, 0.24, 0.08) * shade;
            } else {
                float3 hcol = eval_debug_probe_heatmap(best_probe.probe_info.y / max_rec_d);
                col = hcol * (0.42 + 0.58 * max(dot(n, light_dir), 0.0));
                if (!is_valid) {
                    col = col * 0.45 + float3(0.95, 0.08, 0.42) * rim;
                }
            }
        } else {
            if (!has_data) {
                col = float3(0.42, 0.28, 0.08) * (0.4 + 0.6 * rim);
            } else if (!is_valid) {
                col = float3(0.06, 0.01, 0.03) + float3(1.25, 0.10, 0.48) * rim;
            } else {
                col = eval_probe_sh(best_probe, n) + float3(0.012, 0.016, 0.022) * rim;
            }
        }
        return float4(col, best_t);
    }

    return float4(0.0, 0.0, 0.0, -1.0);
}

float4 sample_wall_atlas_irrad(int mesh_idx, float3 world_pos, float3 wn) {
    uint wall_faces = uint(round(max(0.0, U_ssao_params.w)));
    if (mesh_idx < 0 || uint(mesh_idx) >= U_mesh_count || wall_faces == 0u) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    MeshGpu m = MESHES[uint(mesh_idx)];
    if (m.mesh_type != 2u || m.pbr_params.w < 0.5) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    float3 lp = rot_y_vec(world_pos - m.pos, -m.rot_y);
    if (is_wall_inner_reveal(lp, wn, m)) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    float3 fuv = box_face_uv_from_local(lp, m.dims);
    uint tile_idx = uint(round(m.pbr_params.w)) - 1u + uint(clamp(fuv.z + 0.5, 0.0, 5.0));
    if (tile_idx >= wall_faces) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    uint tc = tile_idx % WALL_ATLAS_COLS;
    uint tr = tile_idx / WALL_ATLAS_COLS;
    float2 tile_origin = float2(float(tc * WALL_TILE_SIZE), float(tr * WALL_TILE_SIZE));
    float2 wall_atlas_size = float2(WALL_ATLAS_W, WALL_ATLAS_H);
    float half_t = float(WALL_TILE_SIZE) * 0.5;
    float2 suv = clamp(fuv.xy * half_t, float2(0.5, 0.5), float2(half_t - 0.5, half_t - 0.5)) + tile_origin;
    float3 irrad = wall_atlas_tex.SampleLevel(bilin, suv / wall_atlas_size, 0.0).xyz +
                   wall_atlas_tex.SampleLevel(bilin, (suv + float2(half_t, 0.0)) / wall_atlas_size, 0.0).xyz +
                   wall_atlas_tex.SampleLevel(bilin, (suv + float2(0.0, half_t)) / wall_atlas_size, 0.0).xyz +
                   wall_atlas_tex.SampleLevel(bilin, (suv + float2(half_t, half_t)) / wall_atlas_size, 0.0).xyz;
    return float4(irrad, 1.0);
}

float3 sample_proxy_face(uint base_0based, uint face_id, float2 face_uv) {
    uint tile_idx = base_0based + face_id;
    uint tc = tile_idx % PROXY_ATLAS_COLS;
    uint tr = tile_idx / PROXY_ATLAS_COLS;
    float2 tile_origin = float2(float(tc * PROXY_TILE_SIZE), float(tr * PROXY_TILE_SIZE));
    float2 pa_size = float2(PROXY_ATLAS_W, PROXY_ATLAS_H);
    float half_t = float(PROXY_TILE_SIZE) * 0.5;
    float2 suv = clamp(face_uv * half_t, float2(0.5, 0.5), float2(half_t - 0.5, half_t - 0.5)) + tile_origin;
    return proxy_atlas_tex.SampleLevel(bilin, suv / pa_size, 0.0).xyz +
           proxy_atlas_tex.SampleLevel(bilin, (suv + float2(half_t, 0.0)) / pa_size, 0.0).xyz +
           proxy_atlas_tex.SampleLevel(bilin, (suv + float2(0.0, half_t)) / pa_size, 0.0).xyz +
           proxy_atlas_tex.SampleLevel(bilin, (suv + float2(half_t, half_t)) / pa_size, 0.0).xyz;
}

float4 sample_proxy_atlas_irrad(int mesh_idx, float3 world_pos, float3 wn, float S) {
    if (mesh_idx < 0 || uint(mesh_idx) >= U_mesh_count) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    MeshGpu m = MESHES[uint(mesh_idx)];
    if ((m.flags & FLAG_PROXY_BOX) == 0u || m.pbr_params.w < 0.5) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    uint base_0based = uint(round(m.pbr_params.w)) - 1u;
    if (base_0based + 5u >= MAX_PROXY_SLOTS) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    ProxyBoxBounds pb = proxy_box_bounds(m, S);
    float3 lp = rot_y_vec(world_pos - m.pos, -m.rot_y) - pb.center;
    float3 ln = normalize(rot_y_vec(wn, -m.rot_y));
    float3 q01 = clamp(lp / max(pb.he, float3(1e-4, 1e-4, 1e-4)) * 0.5 + 0.5, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));

    float3 acc = float3(0.0, 0.0, 0.0);
    float wsum = 0.0;
    float wxp = max(0.0, ln.x);
    if (wxp > 1e-4) { acc += sample_proxy_face(base_0based, 0u, q01.zy) * wxp; wsum += wxp; }
    float wxm = max(0.0, -ln.x);
    if (wxm > 1e-4) { acc += sample_proxy_face(base_0based, 1u, q01.zy) * wxm; wsum += wxm; }
    float wyp = max(0.0, ln.y);
    if (wyp > 1e-4) { acc += sample_proxy_face(base_0based, 2u, q01.xz) * wyp; wsum += wyp; }
    float wym = max(0.0, -ln.y);
    if (wym > 1e-4) { acc += sample_proxy_face(base_0based, 3u, q01.xz) * wym; wsum += wym; }
    float wzp = max(0.0, ln.z);
    if (wzp > 1e-4) { acc += sample_proxy_face(base_0based, 4u, q01.xy) * wzp; wsum += wzp; }
    float wzm = max(0.0, -ln.z);
    if (wzm > 1e-4) { acc += sample_proxy_face(base_0based, 5u, q01.xy) * wzm; wsum += wzm; }

    if (wsum > 1e-4) {
        return float4(acc / wsum, 1.0);
    }
    return float4(0.0, 0.0, 0.0, 0.0);
}

float compute_local_ao(float3 pos, float3 n, float rand_phase) {
    if (U_quality == 0u) {
        return 1.0;
    }
    float S = max(U_room_scale, 0.25);
    float3x3 basis = tbn(n);
    float3 origin = pos + n * (0.004 * min(S, 2.0));
    float sin_t = 0.5;
    float cos_t = 0.8660254;
    int n_rays = 2;
    if (U_quality == 2u) {
        n_rays = 4;
    } else if (U_quality >= 3u) {
        n_rays = 6;
    }
    if ((U_taa_flags & 1u) != 0u) {
        n_rays = max(1, n_rays / 2);
    }
    float step_ang = (2.0 * PI) / float(n_rays);
    float hits = 0.0;
    for (int i = 0; i < n_rays; i = i + 1) {
        float phi = (float(i) + rand_phase) * step_ang;
        float3 ld = float3(cos(phi) * sin_t, sin(phi) * sin_t, cos_t);
        float3 wd = normalize(mul(ld, basis));
        if (trace_any_hit(origin, wd, 0.06 * S, U_anim_time, true)) {
            hits += 1.0;
        }
    }
    return 1.0 - 0.45 * (hits / float(n_rays));
}

Hit resolve_gbuffer_hit(float4 gb0, float4 gb1, float gb_t, Hit fallback_miss) {
    float3 wn = normalize(gb0.xyz);
    float id_val = gb0.w;

    if (id_val > 0.5) {
        uint enc_id = uint(round(id_val));
        if (enc_id > 0u && enc_id <= U_mesh_count) {
            Hit mh = resolve_mesh_hit(MESHES[enc_id - 1u], gb_t, wn, gb1.xy);
            mh.uvo.x = float(enc_id - 1u);
            return mh;
        }
        return fallback_miss;
    }

    if (id_val <= -199.5) {
        uint li = uint(round(-200.0 - id_val));
        if (li < U_light_count) {
            LightGpu lt = LIGHTS[li];
            float3 emit_col = lt.color * clamp(lt.intensity * 1.35, 1.5, 16.0);
            float3 face_col = emit_col;
            if (lt.light_type == LIGHT_RECT) {
                bool is_emit_face = (lt.shape.z > 0.5 || dot(wn, lt.dir) > 0.2);
                face_col = is_emit_face ? emit_col : (emit_col * 0.2);
                if (is_emit_face && lt.cos_inner >= 0.5) {
                    face_col *= eval_rect_texture(lt, gb1.xy, 0.0);
                }
            }
            return make_hit(gb_t, float2(1.0, 1.0), float2(-1.0, -1.0), float2(-1.0, -1.0), wn, face_col, MAT_EMISSIVE, float2(0.0, 0.0), float3(0.0, 1.0, 0.0), face_col);
        }
        return fallback_miss;
    }

    if (id_val <= -99.5) {
        float fi = round(-100.0 - id_val);
        float3 col = palette(fi / 9.0) * 5.0;
        return make_hit(gb_t, float2(1.0, 1.0), float2(-1.0, -1.0), float2(-1.0, -1.0), wn, col, MAT_EMISSIVE, float2(0.0, 0.0), float3(0.0, 1.0, 0.0), col);
    }

    if (id_val <= -8.5) {
        return make_hit(gb_t, float2(1.0, 1.0), float2(-1.0, -1.0), float2(-1.0, -1.0), wn, float3(0.0, 0.0, 0.0), MAT_OBJECT_DIFFUSE, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
    }

    if (id_val <= -0.5) {
        uint face_id = uint(round(-id_val)) - 1u;
        float2 ruv = gb1.xy;
        switch (face_id) {
            case 0u: {
                return make_hit(gb_t, ruv, float2(0.0, 0.0), float2(256.0, 256.0), wn, surf_mat(0), MAT_ROOM, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }
            case 1u: {
                float3 cm = surf_mat(1);
                uint mt = (max(cm.x, max(cm.y, cm.z)) > 1.0) ? MAT_EMISSIVE : MAT_ROOM;
                return make_hit(gb_t, ruv, float2(256.0, 0.0), float2(256.0, 256.0), wn, cm, mt, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }
            case 2u: {
                float3 cm = surf_mat(2);
                uint mt = (max(cm.x, max(cm.y, cm.z)) > 1.0) ? MAT_EMISSIVE : MAT_ROOM;
                return make_hit(gb_t, ruv, float2(512.0, 0.0), float2(128.0, 256.0), wn, cm, mt, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }
            case 3u: {
                float3 cm = surf_mat(3);
                uint mt = (max(cm.x, max(cm.y, cm.z)) > 1.0) ? MAT_EMISSIVE : MAT_ROOM;
                return make_hit(gb_t, ruv, float2(640.0, 0.0), float2(128.0, 256.0), wn, cm, mt, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }
            case 4u: {
                float3 cm = surf_mat(4);
                uint mt = (max(cm.x, max(cm.y, cm.z)) > 1.0) ? MAT_EMISSIVE : MAT_ROOM;
                return make_hit(gb_t, ruv, float2(768.0, 0.0), float2(128.0, 256.0), wn, cm, mt, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }
            case 5u: {
                float3 cm = surf_mat(5);
                uint mt = (max(cm.x, max(cm.y, cm.z)) > 1.0) ? MAT_EMISSIVE : MAT_ROOM;
                return make_hit(gb_t, ruv, float2(896.0, 0.0), float2(128.0, 256.0), wn, cm, mt, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }
            case 6u: {
                return make_hit(gb_t, ruv, float2(1024.0, 0.0), float2(128.0, 256.0), wn, surf_mat(6), MAT_ROOM, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }
            default: {
                return make_hit(gb_t, ruv, float2(1152.0, 0.0), float2(128.0, 256.0), wn, surf_mat(6), MAT_ROOM, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }
        }
    }

    return fallback_miss;
}

struct ShadeOut {
    float3 color;
    float3 spec_env;
};

ShadeOut make_shade_out(float3 c, float3 s) {
    ShadeOut o;
    o.color = c;
    o.spec_env = s;
    return o;
}

ShadeOut shade_hit_base_ex(
    float3 p_pos,
    float3 p_dir,
    Hit ray_hit,
    float3 sun_dir,
    float3 sun_light,
    float2 rand2,
    float soft_scale,
    float ssao,
    bool raster_only,
    int self_mesh_idx
) {
    if (ray_hit.mat_type == MAT_MIRROR && !raster_only) {
        return make_shade_out(float3(0.0, 0.0, 0.0), float3(0.0, 0.0, 0.0));
    }
    if (ray_hit.mat_type == MAT_EMISSIVE) {
        return make_shade_out(ray_hit.c, float3(0.0, 0.0, 0.0));
    }
    float S = max(U_room_scale, 0.25);
    bool ssao_on = (U_taa_flags & 8u) != 0u;
    bool allow_ray_shadows = !raster_only;
    float sun_max_d = 10000.0 * max(S, 1.0);
    bool use_3d_cascades = (U_taa_flags & 524288u) != 0u;
    if (ray_hit.mat_type == MAT_OBJECT_DIFFUSE || (ray_hit.mat_type == MAT_MIRROR && raster_only)) {
        float3 hit_pos = p_pos + p_dir * ray_hit.t;
        float3 N = ray_hit.n;
        int hit_mi = (self_mesh_idx < 0) ? int(round(ray_hit.uvo.x)) : self_mesh_idx;
        float4 wa = use_3d_cascades ? float4(0.0, 0.0, 0.0, 0.0) : sample_wall_atlas_irrad(hit_mi, hit_pos, N);
        float4 pa = (use_3d_cascades || wa.w > 0.5) ? float4(0.0, 0.0, 0.0, 0.0) : sample_proxy_atlas_irrad(hit_mi, hit_pos, N, S);
        bool has_hi_res_gi = !use_3d_cascades && (wa.w > 0.5 || pa.w > 0.5);
        if (!use_3d_cascades && wa.w > 0.5 && ray_hit.mat_type == MAT_OBJECT_DIFFUSE && hit_mi >= 0 && uint(hit_mi) < U_mesh_count) {
            MeshGpu wm = MESHES[uint(hit_mi)];
            if ((wm.flags & FLAG_PROXY_BOX) == 0u && wm.metallic <= 0.02 && ray_hit.pbr.y >= 0.60 && wm.pbr_params.y <= 0.02 && wm.tex_ids.z < 0) {
                float3 s_pos_w = hit_pos + N * (0.001 * S);
                float cap_ao_w = eval_capsule_ao(hit_pos, N, hit_mi);
                float wall_ao = (ssao_on ? ssao : 1.0) * cap_ao_w;
                float3 indirect_w = wa.xyz * wall_ao;
                float3 direct_w = float3(0.0, 0.0, 0.0);
                if (raster_only) {
                    for (uint li = 0u; li < U_light_count; li = li + 1u) {
                        float3 lc = eval_one_light_ex(li, s_pos_w, N, float3(0.0, 1.0, 0.0), float3(1.0, 1.0, 1.0), float3(0.0, 0.85, 0.0), false, true, rand2, soft_scale, false, hit_mi);
                        if (max(lc.x, max(lc.y, lc.z)) > 1e-6) {
                            float2 l_jit = frac(rand2 + float2(float(li) * 0.37, float(li) * 0.71));
                            float sf = sample_shadow_map(1u + li, s_pos_w, N, l_jit, soft_scale, 4);
                            direct_w += lc * sf;
                        }
                    }
                    if (U_show_room == 0u && dot(N, sun_dir) > 0.0) {
                        float sf = sample_shadow_map(0u, s_pos_w, N, rand2, soft_scale, 4);
                        float sun_cap = eval_capsule_shadow(s_pos_w, sun_dir, sun_max_d, hit_mi);
                        direct_w += sun_light * (dot(N, sun_dir) * sf * sun_cap);
                    }
                } else {
                    float3 sun_c = direct_sun_at(s_pos_w, N, sun_dir, sun_light, rand2, soft_scale, allow_ray_shadows);
                    if (max(sun_c.x, max(sun_c.y, sun_c.z)) > 1e-6) {
                        sun_c *= eval_capsule_shadow(s_pos_w, sun_dir, sun_max_d, hit_mi);
                    }
                    direct_w = sun_c + eval_lights_soft_opt_ex(s_pos_w, N, true, rand2, soft_scale, allow_ray_shadows, hit_mi);
                }
                direct_w *= ssao_on ? lerp(1.0, ssao, 0.16) : 1.0;
                return make_shade_out((indirect_w + direct_w) * ray_hit.c + ray_hit.emissive_c, float3(0.0, 0.0, 0.0));
            }
        }

        float3 V = -p_dir;
        float3 s_pos = hit_pos + N * (0.003 * min(S, 2.0));
        float cap_ao = eval_capsule_ao(hit_pos, N, self_mesh_idx);
        float ao = (ssao_on ? ssao : (raster_only ? 1.0 : compute_local_ao(hit_pos, N, rand2.x))) * cap_ao;
        float spec_ao = (ssao_on ? lerp(1.0, ao, 0.68) : ao) * lerp(1.0, cap_ao, 0.65);

        bool is_mirror_approx = ray_hit.mat_type == MAT_MIRROR;
        float3 albedo = ray_hit.c;
        float metallic = is_mirror_approx ? 1.0 : ray_hit.pbr.x;
        float roughness = is_mirror_approx ? 0.06 : clamp(ray_hit.pbr.y, 0.04, 1.0);
        float clearcoat = is_mirror_approx ? 0.0 : ray_hit.pbr.z;
        float3 eff_pbr = float3(metallic, roughness, clearcoat);

        float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
        float ndotv = max(dot(N, V), 1e-4);
        float3 F_env = fresnel_schlick_roughness(ndotv, f0, roughness);
        float3 kD = (float3(1.0, 1.0, 1.0) - F_env) * (1.0 - metallic);

        float3 R = reflect(p_dir, N);
        float3 ibl_dir = normalize(lerp(R, N, roughness * roughness * 0.65));
        float vol_w = radiance_volume_weight(hit_pos, S);
        ProbePair probes = sample_probe_grid_pair(hit_pos, N, ibl_dir, N);
        float3 probe_diff = probes.diff * ao;
        float3 probe_spec = probes.spec * spec_ao;
        float3 hi_irrad = (pa.w > 0.5 && wa.w <= 0.5) ? pa.xyz : wa.xyz;
        if (has_hi_res_gi) {
            probe_diff = hi_irrad * ao;
        }
        float diff_w = has_hi_res_gi ? 1.0 : vol_w;
        bool ibl_on = (U_taa_flags & 64u) != 0u;
        float3 sky_diff = get_sky_light(N) * 0.45 * ao;
        float3 sky_spec = get_sky_light(ibl_dir) * spec_ao;
        float3 indirect_diff = lerp(sky_diff, probe_diff, diff_w);
        float3 spec_env_base = lerp(sky_spec, probe_spec, vol_w);
        if (ibl_on) {
            float3 ibl_diff = sample_ibl_env(N, 0.92) * 0.45 * ao * U_ibl_params.w;
            float3 ibl_spec = sample_ibl_env(ibl_dir, roughness) * spec_ao;
            float spec_blend = vol_w * lerp(0.68, 0.98, smoothstep(0.15, 0.70, roughness));
            indirect_diff = lerp(ibl_diff, probe_diff, diff_w);
            spec_env_base = lerp(ibl_spec, probe_spec, spec_blend);
        }

        float3 brdf_env = env_brdf_approx(f0, roughness, ndotv);
        float3 indirect = kD * albedo * indirect_diff + spec_env_base * brdf_env;

        if (clearcoat > 0.01) {
            float cc_F = 0.04 + 0.96 * pow(clamp(1.0 - ndotv, 0.0, 1.0), 5.0);
            indirect = indirect * (1.0 - 0.25 * clearcoat * cc_F) + spec_env_base * (cc_F * clearcoat);
        }

        float3 direct = float3(0.0, 0.0, 0.0);
        if (raster_only) {
            for (uint li = 0u; li < U_light_count; li = li + 1u) {
                float3 lc = eval_one_light_ex(li, s_pos, N, V, albedo, eff_pbr, true, true, rand2, soft_scale, false, self_mesh_idx);
                if (max(lc.x, max(lc.y, lc.z)) > 1e-6) {
                    float2 l_jit = frac(rand2 + float2(float(li) * 0.37, float(li) * 0.71));
                    float sf = sample_shadow_map(1u + li, s_pos, N, l_jit, soft_scale, 4);
                    direct += lc * sf;
                }
            }
            if (U_show_room == 0u && dot(N, sun_dir) > 0.0) {
                float sf = sample_shadow_map(0u, s_pos, N, rand2, soft_scale, 4);
                float sun_cap = eval_capsule_shadow(s_pos, sun_dir, sun_max_d, self_mesh_idx);
                direct += sun_light * eval_pbr_direct(N, V, sun_dir, albedo, metallic, roughness, clearcoat) * (sf * sun_cap);
            }
        } else {
            direct = eval_lights_pbr_soft_opt_ex(s_pos, N, V, albedo, eff_pbr, true, rand2, soft_scale, allow_ray_shadows, self_mesh_idx);
            if (direct_sun_visible(s_pos, N, sun_dir, rand2, soft_scale, allow_ray_shadows)) {
                float sun_cap = eval_capsule_shadow(s_pos, sun_dir, sun_max_d, self_mesh_idx);
                direct += sun_light * eval_pbr_direct(N, V, sun_dir, albedo, metallic, roughness, clearcoat) * sun_cap;
            }
        }
        if (ssao_on) {
            direct *= lerp(1.0, ssao, 0.12);
        }

        return make_shade_out(indirect + direct + ray_hit.emissive_c, spec_env_base);
    }

    // MAT_ROOM
    if (dot(ray_hit.n, p_dir) < 0.0) {
        float3 room_pos = p_pos + p_dir * ray_hit.t;
        float3 s_pos = room_pos + ray_hit.n * (0.001 * S);
        float cap_ao = eval_capsule_ao(room_pos, ray_hit.n, -1);
        float room_ao = (ssao_on ? ssao : 1.0) * cap_ao;
        float3 indirect_base;
        if (use_3d_cascades) {
            ProbePair probes_r = sample_probe_grid_pair(room_pos, ray_hit.n, ray_hit.n, ray_hit.n);
            float vol_w_r = radiance_volume_weight(room_pos, S);
            bool ibl_on_r = (U_taa_flags & 64u) != 0u;
            float3 sky_r = ibl_on_r ? (sample_ibl_env(ray_hit.n, 0.92) * 0.45 * U_ibl_params.w) : (get_sky_light(ray_hit.n) * 0.45);
            indirect_base = lerp(sky_r, probes_r.diff, vol_w_r);
        } else {
            indirect_base = irradiance_at(ray_hit);
        }
        float3 indirect = indirect_base * room_ao;
        float3 direct = float3(0.0, 0.0, 0.0);
        if (raster_only) {
            for (uint li = 0u; li < U_light_count; li = li + 1u) {
                float3 lc = eval_one_light_ex(li, s_pos, ray_hit.n, float3(0.0, 1.0, 0.0), float3(1.0, 1.0, 1.0), float3(0.0, 0.85, 0.0), false, true, rand2, soft_scale, false, -1);
                if (max(lc.x, max(lc.y, lc.z)) > 1e-6) {
                    float2 l_jit = frac(rand2 + float2(float(li) * 0.37, float(li) * 0.71));
                    float sf = sample_shadow_map(1u + li, s_pos, ray_hit.n, l_jit, soft_scale, 4);
                    direct += lc * sf;
                }
            }
            if (U_show_room == 0u && dot(ray_hit.n, sun_dir) > 0.0) {
                float sf = sample_shadow_map(0u, s_pos, ray_hit.n, rand2, soft_scale, 4);
                float sun_cap = eval_capsule_shadow(s_pos, sun_dir, sun_max_d, -1);
                direct += sun_light * (dot(ray_hit.n, sun_dir) * sf * sun_cap);
            }
        } else {
            float3 sun_c = direct_sun_at(s_pos, ray_hit.n, sun_dir, sun_light, rand2, soft_scale, allow_ray_shadows);
            if (max(sun_c.x, max(sun_c.y, sun_c.z)) > 1e-6) {
                sun_c *= eval_capsule_shadow(s_pos, sun_dir, sun_max_d, -1);
            }
            direct = sun_c + eval_lights_soft_opt_ex(s_pos, ray_hit.n, true, rand2, soft_scale, allow_ray_shadows, -1);
        }
        direct *= ssao_on ? lerp(1.0, ssao, 0.16) : 1.0;
        return make_shade_out((indirect + direct) * ray_hit.c, float3(0.0, 0.0, 0.0));
    }
    return make_shade_out(float3(0.0, 0.0, 0.0), float3(0.0, 0.0, 0.0));
}

float3 shade_hit_base(
    float3 p_pos,
    float3 p_dir,
    Hit ray_hit,
    float3 sun_dir,
    float3 sun_light,
    float2 rand2,
    float soft_scale,
    float ssao
) {
    return shade_hit_base_ex(p_pos, p_dir, ray_hit, sun_dir, sun_light, rand2, soft_scale, ssao, false, -1).color;
}

float4 vs_main(uint vi : SV_VertexID) : SV_Position {
    float2 uv = float2(float((vi << 1u) & 2u), float(vi & 2u));
    return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

float4 fs_main(float4 pos : SV_Position) : SV_Target0 {
    float2 frag_coord = float2(pos.x + U_jitter_x, U_resolution.y - pos.y - U_jitter_y);
    float2 ires = 1.0 / U_resolution;
    float2 aspect = float2(U_resolution.x / U_resolution.y, 1.0);
    float S = max(U_room_scale, 0.25);

    float3 sun_dir = get_sun_direction(U_anim_time);
    float3 sun_light = get_sun_light(U_anim_time);
    bool taa_on = (U_taa_flags & 1u) != 0u;
    float soft_scale = ((U_taa_flags & 2u) != 0u) ? 1.0 : 0.0;
    bool raster_only = (U_taa_flags & 32u) != 0u;
    float2 rand2 = taa_on ? rand2_spatiotemporal(pos.xy, U_frame_index) : float2(0.5, 0.5);

    float3 p_pos;
    float3 p_dir;

    if (U_camera_mode > 0.5) {
        float nt = CYCLETIME_OFFSET + U_anim_time * ICYCLETIME;
        float cycle_time = (nt - CYCLETIME_OFFSET) * 2.0;
        p_pos = float3(0.5, 0.2, 0.2 + (cos(cycle_time) * 0.5 + 0.5) * 0.6) * S;
        float sun_a = nt * 2.4;
        float3 p_eye_target = float3(sin(sun_a) * 0.5 + 0.5, 0.1, cos(sun_a) * 0.5 + 0.5) * S;
        float3 p_eye = normalize(p_eye_target - p_pos);
        p_dir = normalize(mul(float3((frag_coord * ires * 2.0 - 1.0) * aspect, 1.0), tbn(p_eye)));
    } else {
        p_pos = U_cam_pos;
        float2 ndc = (frag_coord * ires * 2.0 - 1.0) * aspect;
        p_dir = normalize(ndc.x * U_cam_right + ndc.y * U_cam_up + U_cam_forward);
    }

    float3 color = float3(0.0, 0.0, 0.0);
    float out_t = -1.0;

    int2 max_coord = int2(max(float2(0.0, 0.0), U_resolution - 1.0));
    int2 ipix = clamp(int2(pos.xy), int2(0, 0), max_coord);
    float gb_t = gb_depth_tex.Load(int3(ipix, 0)).x;

    Hit ray_hit = make_hit(
        1000000.0 * S,
        float2(-1.0, -1.0),
        float2(-1.0, -1.0),
        float2(-1.0, -1.0),
        float3(-20.0, -20.0, -20.0),
        float3(-1.0, -1.0, -1.0),
        MAT_ROOM,
        float2(0.0, 0.0),
        float3(0.0, 0.85, 0.0),
        float3(0.0, 0.0, 0.0)
    );

    int prim_mesh_idx = -1;
    if (raster_only) {
        if (gb_t > 0.0) {
            float4 gb0 = gb_norm_tex.Load(int3(ipix, 0));
            float4 gb1 = gb_uv_tex.Load(int3(ipix, 0));
            if (gb0.w > 0.5) {
                prim_mesh_idx = int(round(gb0.w)) - 1;
            }
            ray_hit = resolve_gbuffer_hit(gb0, gb1, gb_t, ray_hit);
        }
    } else {
        float max_analytic_t = (gb_t > 0.0) ? gb_t : (1000000.0 * S);
        ray_hit = trace_ray_analytic(p_pos, p_dir, max_analytic_t, U_anim_time, true);
        if (ray_hit.n.x <= -15.0 && gb_t > 0.0) {
            float4 gb0 = gb_norm_tex.Load(int3(ipix, 0));
            float4 gb1 = gb_uv_tex.Load(int3(ipix, 0));
            if (gb0.w > 0.5) {
                prim_mesh_idx = int(round(gb0.w)) - 1;
            }
            ray_hit = resolve_gbuffer_hit(gb0, gb1, gb_t, ray_hit);
        }

        float scene_t_limit = (ray_hit.n.x > -15.0) ? ray_hit.t : (1000000.0 * S);
        Hit fix_hit = trace_light_fixtures(p_pos, p_dir, scene_t_limit);
        if (fix_hit.n.x > -15.0) {
            ray_hit = fix_hit;
            prim_mesh_idx = -1;
        }
    }

    int vol_steps = 16;
    if (U_quality == 0u) {
        vol_steps = 10;
    } else if (U_quality == 2u) {
        vol_steps = 22;
    } else if (U_quality >= 3u) {
        vol_steps = 28;
    }

    float2 screen_uv = pos.xy * ires;
    bool ssao_on = (U_taa_flags & 8u) != 0u;
    bool vol_on = (U_taa_flags & 16u) != 0u;
    float prim_ssao = ssao_on ? ssao_tex.SampleLevel(bilin, screen_uv, 0.0).x : 1.0;

    if (ray_hit.n.x > -15.0) {
        out_t = min(ray_hit.t, 60000.0);
        if (ray_hit.mat_type == MAT_MIRROR && !raster_only) {
            float3 r_origin = p_pos + p_dir * ray_hit.t + ray_hit.n * (0.001 * min(S, 2.0));
            float3 r_dir = reflect(p_dir, ray_hit.n);
            Hit ray_hit2 = trace_ray(r_origin, r_dir, 1000000.0 * S, U_anim_time, true);
            float r_lim = (ray_hit2.n.x > -15.0) ? ray_hit2.t : (1000000.0 * S);
            Hit r_fix = trace_light_fixtures(r_origin, r_dir, r_lim);
            if (r_fix.n.x > -15.0) {
                ray_hit2 = r_fix;
            }
            if (ray_hit2.n.x > -15.0) {
                color = shade_hit_base(r_origin, r_dir, ray_hit2, sun_dir, sun_light, rand2, soft_scale, 1.0);
            } else {
                color = get_background_env(r_dir);
            }
            if (vol_on) {
                float r_max_t = (ray_hit2.n.x > -15.0) ? ray_hit2.t : (1000000.0 * S);
                float4 r_vol = eval_volumetric(r_origin, r_dir, r_max_t, rand2.y, max(6, vol_steps / 3), true);
                color = color * r_vol.w + r_vol.xyz;
            }
            color *= ray_hit.c;
        } else {
            ShadeOut shaded = shade_hit_base_ex(p_pos, p_dir, ray_hit, sun_dir, sun_light, rand2, soft_scale, prim_ssao, raster_only, prim_mesh_idx);
            color = shaded.color;

            if (!raster_only && ray_hit.mat_type == MAT_OBJECT_DIFFUSE && U_quality >= 1u) {
                float metallic = ray_hit.pbr.x;
                float roughness = clamp(ray_hit.pbr.y, 0.04, 1.0);
                float clearcoat = ray_hit.pbr.z;
                bool do_refl = (U_quality >= 2u) ? (roughness < 0.26 || clearcoat > 0.28) : (roughness < 0.16 || clearcoat > 0.42);
                if (do_refl) {
                    float spec_sharp = smoothstep(0.28, 0.04, roughness);
                    float cc_sharp = clearcoat * 0.7;
                    float3 hit_pos = p_pos + p_dir * ray_hit.t;
                    float3 r_origin = hit_pos + ray_hit.n * (0.002 * min(S, 2.0));
                    float3 r_dir = reflect(p_dir, ray_hit.n);
                    if (taa_on && roughness > 0.06 && clearcoat < 0.2) {
                        r_dir = sample_cone_dir(r_dir, frac(rand2 + float2(0.41, 0.73)), roughness * roughness * 0.28);
                        if (dot(r_dir, ray_hit.n) < 0.02) {
                            r_dir = normalize(r_dir + ray_hit.n * (0.04 - dot(r_dir, ray_hit.n)));
                        }
                    }
                    Hit ray_hit2 = trace_ray(r_origin, r_dir, 1000000.0 * S, U_anim_time, true);
                    float r_lim = (ray_hit2.n.x > -15.0) ? ray_hit2.t : (1000000.0 * S);
                    Hit r_fix = trace_light_fixtures(r_origin, r_dir, r_lim);
                    if (r_fix.n.x > -15.0) {
                        ray_hit2 = r_fix;
                    }
                    float3 refl_rad = get_background_env(r_dir);
                    if (ray_hit2.n.x > -15.0) {
                        refl_rad = shade_hit_base(r_origin, r_dir, ray_hit2, sun_dir, sun_light, rand2, 0.0, 1.0);
                    }
                    float ndotv = max(dot(ray_hit.n, -p_dir), 1e-4);
                    float3 f0 = lerp(float3(0.04, 0.04, 0.04), ray_hit.c, metallic);
                    float3 brdf_env = env_brdf_approx(f0, roughness, ndotv);
                    float cc_F = 0.04 + 0.96 * pow(clamp(1.0 - ndotv, 0.0, 1.0), 5.0);
                    float3 add_spec = brdf_env * spec_sharp + float3(cc_F * cc_sharp, cc_F * cc_sharp, cc_F * cc_sharp);
                    color += (refl_rad - shaded.spec_env) * add_spec;
                }
            }
        }
    } else {
        color = get_background_env(p_dir);
    }

    if (vol_on) {
        float4 vol = vol_tex.SampleLevel(bilin, screen_uv, 0.0);
        color = color * vol.w + vol.xyz;
    }

    if ((U_taa_flags & 256u) != 0u) {
        float scene_t_lim = (out_t > 0.0) ? out_t : (1000000.0 * S);
        float4 dbg_p = eval_debug_probe_grid(p_pos, p_dir, scene_t_lim, S);
        if (dbg_p.w > 0.0) {
            color = dbg_p.xyz;
            out_t = min(dbg_p.w, 60000.0);
        }
    }

    return float4(max(float3(0.0, 0.0, 0.0), color), out_t);
}
