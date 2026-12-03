#include "common.hlsli"

cbuffer ProbePassCB : register(b0, space1) {
    uint PG_PASS_OFFSET;
    uint PG_PAD0;
};

Texture2D<float4> cascade0_tex : register(t0, space1);
StructuredBuffer<ProbeSh> PREV_PROBE_GRID : register(t1, space1);
RWStructuredBuffer<ProbeSh> PROBE_GRID_OUT : register(u0, space1);

static const float2 ATLAS_SIZE = float2(1280.0, 256.0);
static const float GOLDEN_ANGLE = 2.39996323;

float4 pg_sample_c0(float2 uv) {
    return cascade0_tex.SampleLevel(bilin, uv / ATLAS_SIZE, 0.0);
}

float3 pg_irradiance_at_uv(float2 hit_uv, float2 hit_uvo, float2 hit_res) {
    float2 suv = clamp(hit_uv * 128.0, float2(0.5, 0.5), hit_res * 0.5 - 0.5) + hit_uvo;
    return pg_sample_c0(suv).xyz +
           pg_sample_c0(suv + float2(hit_res.x * 0.5, 0.0)).xyz +
           pg_sample_c0(suv + float2(0.0, hit_res.y * 0.5)).xyz +
           pg_sample_c0(suv + hit_res * 0.5).xyz;
}

float3 pg_irradiance_at(Hit hit) {
    return pg_irradiance_at_uv(hit.uv, hit.uvo, hit.res);
}

float3 pg_eval_prev_sh(ProbeSh p, float3 n) {
    float r = max(0.0, p.sh_r.x + p.sh_r.y * n.x + p.sh_r.z * n.y + p.sh_r.w * n.z);
    float g = max(0.0, p.sh_g.x + p.sh_g.y * n.x + p.sh_g.z * n.y + p.sh_g.w * n.z);
    float b = max(0.0, p.sh_b.x + p.sh_b.y * n.x + p.sh_b.z * n.y + p.sh_b.w * n.z);
    return float3(r, g, b);
}

float3 pg_rot_dir(float3 d, uint pass_idx) {
    if (pass_idx == 0u) {
        return d;
    }
    float fp = float(pass_idx);
    float a1 = 2.0 * PI * frac(fp * 0.61803399);
    float a2 = 2.0 * PI * frac(fp * 0.32471796);
    float x3 = frac(fp * 0.22074408);
    float c1 = cos(a1);
    float s1 = sin(a1);
    float3 v = float3(d.x * c1 - d.z * s1, d.y, d.x * s1 + d.z * c1);
    float r = sqrt(max(0.0, x3));
    float3 z_v = float3(cos(a2) * r, sin(a2) * r, sqrt(max(0.0, 1.0 - x3)));
    return v - 2.0 * dot(z_v, v) * z_v;
}

float4 pg_sample_prev_probe_grid(float3 world_pos, float3 n, float S, bool use_reloc) {
    float3 gmin = U_rad_min.xyz;
    float3 gmax = max(U_rad_max.xyz, gmin + float3(0.05 * S, 0.05 * S, 0.05 * S));
    float3 span = gmax - gmin;
    float3 biased_pos = clamp(world_pos + n * (0.04 * S), gmin, gmax);
    float3 grid_steps = float3(float(GRID_X - 1u), float(GRID_Y - 1u), float(GRID_Z - 1u));
    float3 gcoord = ((biased_pos - gmin) / span) * grid_steps;
    uint3 i0 = uint3(clamp(floor(gcoord), float3(0.0, 0.0, 0.0), float3(float(GRID_X - 2u), float(GRID_Y - 2u), float(GRID_Z - 2u))));
    float3 f = clamp(gcoord - float3(i0), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float cell_min = max(0.025 * S, min(span.x / float(GRID_X - 1u), min(span.y / float(GRID_Y - 1u), span.z / float(GRID_Z - 1u))) * 0.50);

    float3 accum = float3(0.0, 0.0, 0.0);
    float wsum = 0.0;

    for (uint dz = 0u; dz < 2u; dz = dz + 1u) {
        float wz = (dz == 1u) ? f.z : (1.0 - f.z);
        for (uint dy = 0u; dy < 2u; dy = dy + 1u) {
            float wy = (dy == 1u) ? f.y : (1.0 - f.y);
            for (uint dx = 0u; dx < 2u; dx = dx + 1u) {
                float wx = (dx == 1u) ? f.x : (1.0 - f.x);
                float3 p_coord = float3(float(i0.x + dx), float(i0.y + dy), float(i0.z + dz)) / grid_steps;
                ProbeSh pr = PREV_PROBE_GRID[(i0.x + dx) + (i0.y + dy) * GRID_X + (i0.z + dz) * GRID_X * GRID_Y];
                float3 probe_pos = lerp(gmin, gmax, p_coord) + (use_reloc ? pr.reloc.xyz : float3(0.0, 0.0, 0.0));
                if (pr.probe_info.w > 0.5 && pr.probe_info.x > 0.5) {
                    float3 to_probe = probe_pos - biased_pos;
                    float dist = length(to_probe);
                    float dir_w = 1.0;
                    float cheb_w = 1.0;
                    if (dist > 1e-4) {
                        float wrap = clamp((dot(to_probe / dist, n) + 1.0) * 0.5, 0.0, 1.0);
                        dir_w = wrap * wrap + 0.14;
                        float mean_d = pr.probe_info.y;
                        float mean_d2 = pr.probe_info.z;
                        if (dist > mean_d) {
                            float variance = max(abs(mean_d2 - mean_d * mean_d), cell_min * cell_min * 0.55);
                            float diff_d = dist - mean_d;
                            float cheb = variance / (variance + diff_d * diff_d);
                            cheb_w = max(0.03, lerp(cheb, cheb * cheb, 0.35));
                        }
                    }
                    float w = max(1e-5, wx * wy * wz * dir_w * cheb_w);
                    accum += pg_eval_prev_sh(pr, n) * w;
                    wsum += w;
                }
            }
        }
    }
    if (wsum > 1e-4) {
        return float4(accum / wsum, 1.0);
    }
    return float4(0.0, 0.0, 0.0, 0.0);
}

float3 pg_ambient_at_point(float3 p, float3 world_p, float3 n, float S, bool use_reloc) {
    float3 w0 = U_wall_min.xyz;
    float3 w1 = U_wall_max.xyz;
    float4 prev_sh = pg_sample_prev_probe_grid(world_p, n, S, use_reloc);
    if (U_show_room == 0u || p.x < w0.x || p.x > w1.x || p.y < w0.y || p.y > w1.y || p.z < w0.z || p.z > w1.z) {
        if (prev_sh.w > 0.5) {
            return prev_sh.xyz;
        }
        bool ibl_on = (U_taa_flags & 64u) != 0u;
        float3 env = ibl_on ? sample_ibl_env(n, 0.72) : get_sky_light(n);
        return (U_scene < 0.5 || U_show_room == 0u) ? (env * 0.45) : float3(0.0, 0.0, 0.0);
    }
    float3 ws = max(w1 - w0, float3(0.1, 0.08, 0.1));
    float3 pr = clamp((p - w0) / ws, float3(0.02, 0.02, 0.02), float3(0.98, 0.98, 0.98));
    float3 cp = float3(pr.x, pr.y * 0.5, pr.z);
    float3 acc = float3(0.0, 0.0, 0.0);
    float wsum = 0.0;

    float w_floor = max(0.0, -n.y);
    if (w_floor > 0.01) {
        acc += pg_irradiance_at_uv(cp.xz, float2(0.0, 0.0), float2(256.0, 256.0)) * surf_mat(0) * w_floor;
        wsum += w_floor;
    }
    float w_ceil = max(0.0, n.y);
    if (w_ceil > 0.01) {
        acc += pg_irradiance_at_uv(cp.xz, float2(256.0, 0.0), float2(256.0, 256.0)) * surf_mat(1) * w_ceil;
        wsum += w_ceil;
    }
    float w_xm = max(0.0, -n.x);
    if (w_xm > 0.01) {
        acc += pg_irradiance_at_uv(cp.yz, float2(512.0, 0.0), float2(128.0, 256.0)) * surf_mat(2) * w_xm;
        wsum += w_xm;
    }
    float w_xp = max(0.0, n.x);
    if (w_xp > 0.01) {
        acc += pg_irradiance_at_uv(cp.yz, float2(640.0, 0.0), float2(128.0, 256.0)) * surf_mat(3) * w_xp;
        wsum += w_xp;
    }
    float w_zm = max(0.0, -n.z);
    if (w_zm > 0.01) {
        acc += pg_irradiance_at_uv(cp.yx, float2(768.0, 0.0), float2(128.0, 256.0)) * surf_mat(4) * w_zm;
        wsum += w_zm;
    }
    float w_zp = max(0.0, n.z);
    if (w_zp > 0.01) {
        acc += pg_irradiance_at_uv(cp.yx, float2(896.0, 0.0), float2(128.0, 256.0)) * surf_mat(5) * w_zp;
        wsum += w_zp;
    }
    float3 wall_amb = acc / max(wsum, 0.001);
    if (prev_sh.w > 0.5) {
        return lerp(wall_amb, prev_sh.xyz, 0.25);
    }
    return wall_amb;
}

float3 pg_direct_sun(float3 pos, float3 n, float3 sun_dir, float3 sun_light, float max_d) {
    if (U_show_room == 0u && dot(n, sun_dir) > 0.0) {
        if (!trace_any_hit(pos, sun_dir, max_d, U_anim_time, false)) {
            return sun_light * dot(n, sun_dir);
        }
    }
    return float3(0.0, 0.0, 0.0);
}

[numthreads(64, 1, 1)]
void probe_grid_main(uint3 gid : SV_DispatchThreadID) {
    uint idx = gid.x;
    uint total = GRID_X * GRID_Y * GRID_Z;
    if (idx >= total) {
        return;
    }

    float S = max(U_room_scale, 0.25);
    uint ix = idx % GRID_X;
    uint iy = (idx / GRID_X) % GRID_Y;
    uint iz = idx / (GRID_X * GRID_Y);

    float3 w0 = U_wall_min.xyz;
    float3 w1 = U_wall_max.xyz;
    float3 ws = max(w1 - w0, float3(0.1, 0.08, 0.1));
    float3 gmin = U_rad_min.xyz;
    float3 gmax = max(U_rad_max.xyz, gmin + float3(0.05 * S, 0.05 * S, 0.05 * S));
    float3 grid_steps = float3(float(GRID_X - 1u), float(GRID_Y - 1u), float(GRID_Z - 1u));
    float3 cell_size = (gmax - gmin) / grid_steps;
    float min_cell = max(0.02 * S, min(cell_size.x, min(cell_size.y, cell_size.z)));
    float3 max_reloc = cell_size * 0.38;

    float3 frac_v = float3(float(ix), float(iy), float(iz)) / grid_steps;
    float3 base_p = lerp(gmin, gmax, frac_v);

    bool is_legacy = false;
    uint pass_idx = uint(max(0.0, U_ssao_params.z)) + PG_PASS_OFFSET;
    bool has_prev = (pass_idx > 0u);

    float3 reloc_offset = float3(0.0, 0.0, 0.0);
    float accum_n = 0.0;
    ProbeSh prev_probe;
    prev_probe.sh_r = float4(0.0, 0.0, 0.0, 0.0);
    prev_probe.sh_g = float4(0.0, 0.0, 0.0, 0.0);
    prev_probe.sh_b = float4(0.0, 0.0, 0.0, 0.0);
    prev_probe.probe_info = float4(0.0, 0.0, 0.0, 0.0);
    prev_probe.reloc = float4(0.0, 0.0, 0.0, 0.0);
    bool prev_ready = false;

    if (has_prev) {
        prev_probe = PREV_PROBE_GRID[idx];
        if (prev_probe.probe_info.w > 0.5) {
            reloc_offset = clamp(prev_probe.reloc.xyz, -max_reloc, max_reloc);
            accum_n = prev_probe.reloc.w;
            prev_ready = true;
        }
    }

    float3 p = is_legacy ? base_p : (base_p + reloc_offset);

    uint num_samples = 48u;
    if (U_quality == 0u) {
        num_samples = 24u;
    } else if (U_quality == 2u) {
        num_samples = 96u;
    } else if (U_quality >= 3u) {
        num_samples = 144u;
    }

    float3 sun_dir = get_sun_direction(U_anim_time);
    float3 sun_light = get_sun_light(U_anim_time);
    bool is_swarm = int(U_scene + 0.5) == 1;
    float max_d = 10000.0 * S;
    float max_rec_d = max(length(gmax - gmin) * 0.25, 0.25 * S);

    float3 sh0 = float3(0.0, 0.0, 0.0);
    float3 sh1_x = float3(0.0, 0.0, 0.0);
    float3 sh1_y = float3(0.0, 0.0, 0.0);
    float3 sh1_z = float3(0.0, 0.0, 0.0);
    float sum_d = 0.0;
    float sum_d2 = 0.0;
    uint close_obj_hits = 0u;
    uint backface_hits = 0u;

    float closest_bf_t = 1e20;
    float3 closest_bf_dir = float3(0.0, 0.0, 0.0);
    float closest_ff_t = 1e20;
    float3 closest_ff_n = float3(0.0, 0.0, 0.0);
    float farthest_ff_t = 0.0;
    float3 farthest_ff_dir = float3(0.0, 0.0, 0.0);

    uint rot_pass = is_legacy ? 0u : pass_idx;

    for (uint k = 0u; k < num_samples; k = k + 1u) {
        float fk = float(k) + 0.5;
        float y = 1.0 - (2.0 * fk) / float(num_samples);
        float r = sqrt(max(0.0, 1.0 - y * y));
        float phi = fk * GOLDEN_ANGLE;
        float3 base_dir = float3(cos(phi) * r, y, sin(phi) * r);
        float3 dir = normalize(pg_rot_dir(base_dir, rot_pass));

        Hit h = trace_ray(p, dir, max_d, U_anim_time, false);
        float3 L = float3(0.0, 0.0, 0.0);
        float d_rec = max_rec_d;

        if (h.n.x < -1.5) {
            L = ((U_taa_flags & 64u) != 0u) ? sample_ibl_env(dir, 0.55) : get_sky_light(dir);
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
                    float3 hp = p + dir * h.t + h.n * (0.001 * S);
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
                        float3 hp = p + dir * h.t + h.n * (0.002 * min(S, 2.0));
                        float3 diffuse_albedo = h.c * (1.0 - h.pbr.x);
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

    float inv_n = 1.0 / float(num_samples);
    sh0 *= inv_n;
    sh1_x *= 2.0 * inv_n;
    sh1_y *= 2.0 * inv_n;
    sh1_z *= 2.0 * inv_n;
    float mean_d = sum_d * inv_n;
    float mean_d2 = sum_d2 * inv_n;

    if (is_swarm) {
        float r_sph = 0.035 * S;
        float3 swarm_center = w0 + ws * 0.5;
        for (int i = 0; i < 9; i = i + 1) {
            float fi = float(i);
            float ph = fi * 2.3999632;
            float3 center = (swarm_center + float3(
                0.34 * ws.x * sin(U_anim_time * 0.7 + ph),
                0.34 * ws.y * sin(U_anim_time * 1.1 + ph * 1.7),
                0.34 * ws.z * cos(U_anim_time * 0.7 + ph))) * S;
            float3 to_c = center - p;
            float dist = length(to_c);
            if (dist > 1e-4) {
                float3 sdir = to_c / dist;
                float max_occ = max(0.001, dist - r_sph - 0.002 * S);
                if (!trace_any_hit(p, sdir, max_occ, U_anim_time, false)) {
                    float sin_a = min(1.0, r_sph / dist);
                    float cos_a = sqrt(max(0.0, 1.0 - sin_a * sin_a));
                    float frac_sphere = 0.5 * (1.0 - cos_a);
                    float3 col = palette(fi / 9.0) * 5.0 * frac_sphere;
                    sh0 += col;
                    sh1_x += col * 2.0 * sdir.x;
                    sh1_y += col * 2.0 * sdir.y;
                    sh1_z += col * 2.0 * sdir.z;
                }
            }
        }
    }

    float3 next_reloc = float3(0.0, 0.0, 0.0);
    bool moved = false;
    if (!is_legacy) {
        next_reloc = reloc_offset;
        if (backface_hits > num_samples / 5u && closest_bf_t < 1e19) {
            bool use_far = farthest_ff_t > 0.08 * S;
            float3 escape_dir = use_far ? farthest_ff_dir : normalize(closest_bf_dir);
            float step_len = clamp(
                use_far ? (0.35 * min_cell) : (closest_bf_t + 0.12 * min_cell),
                0.05 * min_cell,
                0.45 * min_cell
            );
            float3 cand_reloc = clamp(reloc_offset + escape_dir * step_len, -max_reloc, max_reloc);
            if (length(cand_reloc - reloc_offset) > 1e-4 * S) {
                next_reloc = cand_reloc;
                moved = true;
            }
        } else if (closest_ff_t < 0.22 * min_cell && dot(closest_ff_n, closest_ff_n) > 0.5) {
            float3 cand_reloc = clamp(
                reloc_offset + normalize(closest_ff_n) * ((0.24 * min_cell - closest_ff_t) * 0.65),
                -max_reloc,
                max_reloc
            );
            if (length(cand_reloc - reloc_offset) > 1e-4 * S) {
                next_reloc = cand_reloc;
                moved = true;
            }
        }
    }

    float valid = (backface_hits > (num_samples / 4u) || (!moved && close_obj_hits > (num_samples / 2u))) ? 0.0 : 1.0;

    float4 cur_sh_r = float4(sh0.x, sh1_x.x, sh1_y.x, sh1_z.x);
    float4 cur_sh_g = float4(sh0.y, sh1_x.y, sh1_y.y, sh1_z.y);
    float4 cur_sh_b = float4(sh0.z, sh1_x.z, sh1_y.z, sh1_z.z);
    float out_n = 1.0;

    if (!is_legacy && prev_ready) {
        float prev_n = moved ? min(accum_n, 2.0) : accum_n;
        out_n = min(prev_n + 1.0, 24.0);
        float alpha = moved ? 0.5 : max(1.0 / out_n, 0.16);
        if (prev_probe.probe_info.x > 0.5 && valid > 0.5) {
            cur_sh_r = lerp(prev_probe.sh_r, cur_sh_r, alpha);
            cur_sh_g = lerp(prev_probe.sh_g, cur_sh_g, alpha);
            cur_sh_b = lerp(prev_probe.sh_b, cur_sh_b, alpha);
            mean_d = lerp(prev_probe.probe_info.y, mean_d, alpha);
            mean_d2 = lerp(prev_probe.probe_info.z, mean_d2, alpha);
        }
    }

    ProbeSh out_sh;
    out_sh.sh_r = cur_sh_r;
    out_sh.sh_g = cur_sh_g;
    out_sh.sh_b = cur_sh_b;
    out_sh.probe_info = float4(valid, mean_d, mean_d2, 1.0);
    out_sh.reloc = float4(next_reloc, out_n);
    PROBE_GRID_OUT[idx] = out_sh;
}
