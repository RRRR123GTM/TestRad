#include "common.hlsli"

cbuffer Rc3dPassCB : register(b0, space1) {
    uint RC3D_LEVEL_IDX;
    uint RC3D_PASS_OFFSET;
    uint RC3D_PAD0;
    uint RC3D_PAD1;
};

#ifdef FINALIZE_PASS
StructuredBuffer<ProbeSh> PREV_PROBE_GRID : register(t0, space1);
StructuredBuffer<float4> RC3D_DATA : register(t1, space1);
StructuredBuffer<float4> RC3D_LOCAL : register(t2, space1);
RWStructuredBuffer<ProbeSh> PROBE_GRID_OUT : register(u0, space1);
#else
StructuredBuffer<ProbeSh> PREV_PROBE_GRID : register(t0, space1);
RWStructuredBuffer<float4> RC3D_DATA : register(u0, space1);
RWStructuredBuffer<float4> RC3D_LOCAL : register(u1, space1);
#endif

struct Rc3dLevelInfo {
    uint3 grid;
    uint oct_res;
    uint bins;
    uint offset;
    uint total_texels;
};

Rc3dLevelInfo rc3d_level(uint c) {
    Rc3dLevelInfo o;
    if (c == 0u) {
        o.grid = uint3(24u, 12u, 24u);
        o.oct_res = 4u;
        o.bins = 16u;
        o.offset = 0u;
        o.total_texels = 110592u;
        return o;
    }
    if (c == 1u) {
        o.grid = uint3(12u, 6u, 12u);
        o.oct_res = 8u;
        o.bins = 64u;
        o.offset = 110592u;
        o.total_texels = 55296u;
        return o;
    }
    if (c == 2u) {
        o.grid = uint3(6u, 3u, 6u);
        o.oct_res = 16u;
        o.bins = 256u;
        o.offset = 165888u;
        o.total_texels = 27648u;
        return o;
    }
    o.grid = uint3(3u, 2u, 3u);
    o.oct_res = 32u;
    o.bins = 1024u;
    o.offset = 193536u;
    o.total_texels = 18432u;
    return o;
}

float3 rc3d_oct_decode(float2 uv) {
    float3 n = float3(uv.x, uv.y, 1.0 - abs(uv.x) - abs(uv.y));
    if (n.z < 0.0) {
        float sx = (n.x >= 0.0) ? 1.0 : -1.0;
        float sy = (n.y >= 0.0) ? 1.0 : -1.0;
        float nx = (1.0 - abs(n.y)) * sx;
        float ny = (1.0 - abs(n.x)) * sy;
        n.x = nx;
        n.y = ny;
    }
    return normalize(n);
}

float rc3d_oct_jacobian(float2 uv) {
    float3 p_oct = float3(uv.x, uv.y, 1.0 - abs(uv.x) - abs(uv.y));
    float r = max(length(p_oct), 0.25);
    return 1.0 / (r * r * r);
}

float2 rc3d_hash2(uint seed_a, uint seed_b) {
    uint h1 = seed_a * 747796405u + 2891336453u;
    h1 = ((h1 >> ((h1 >> 28u) + 4u)) ^ h1) * 277803737u;
    h1 = (h1 >> 22u) ^ h1;
    uint h2 = seed_b * 1597334677u + 3812015801u;
    h2 = ((h2 >> ((h2 >> 28u) + 4u)) ^ h2) * 277803737u;
    h2 = (h2 >> 22u) ^ h2;
    return float2(float(h1 & 65535u), float(h2 & 65535u)) * (1.0 / 65536.0);
}

float2 rc3d_r2_jitter(uint idx, uint salt_a, uint salt_b) {
    float2 r2 = float2(frac(float(idx) * 0.7548776662), frac(float(idx) * 0.5698402909));
    float2 spatial = rc3d_hash2(salt_a, salt_b);
    return (frac(r2 + spatial) - 0.5) * 0.70;
}

float rc3d_interval_max(uint c, float r0, float S) {
    if (c == 0u) return r0;
    if (c == 1u) return r0 * 2.8;
    if (c == 2u) return r0 * 7.5;
    return 10000.0 * S;
}

float3 rc3d_eval_prev_sh(ProbeSh p, float3 n) {
    float r = max(0.0, p.sh_r.x + p.sh_r.y * n.x + p.sh_r.z * n.y + p.sh_r.w * n.z);
    float g = max(0.0, p.sh_g.x + p.sh_g.y * n.x + p.sh_g.z * n.y + p.sh_g.w * n.z);
    float b = max(0.0, p.sh_b.x + p.sh_b.y * n.x + p.sh_b.z * n.y + p.sh_b.w * n.z);
    return float3(r, g, b);
}

float3 rc3d_sample_prev_sh(float3 world_pos, float3 n, float S, bool has_prev) {
    if (!has_prev) {
        return float3(0.0, 0.0, 0.0);
    }
    float3 gmin = U_rad_min.xyz;
    float3 gmax = max(U_rad_max.xyz, gmin + float3(0.05 * S, 0.05 * S, 0.05 * S));
    float3 span = gmax - gmin;
    float3 biased_pos = clamp(world_pos + n * (0.04 * S), gmin, gmax);
    float3 grid_steps = float3(float(GRID_X - 1u), float(GRID_Y - 1u), float(GRID_Z - 1u));
    float3 gcoord = ((biased_pos - gmin) / span) * grid_steps;
    uint3 i0 = uint3(clamp(floor(gcoord), float3(0.0, 0.0, 0.0), float3(float(GRID_X - 2u), float(GRID_Y - 2u), float(GRID_Z - 2u))));
    float3 f = clamp(gcoord - float3(i0), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float cell_min = max(0.025 * S, min(span.x / float(GRID_X - 1u), min(span.y / float(GRID_Y - 1u), span.z / float(GRID_Z - 1u))) * 0.50);

    float3 rw0 = U_wall_min.xyz * S;
    float3 rw1 = U_wall_max.xyz * S;
    bool hit_in_room = all(world_pos >= rw0) && all(world_pos <= rw1);
    bool check_room = U_show_room != 0u;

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
                float3 probe_pos = lerp(gmin, gmax, p_coord) + pr.reloc.xyz;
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
                    if (check_room) {
                        bool probe_in_room = all(probe_pos >= rw0) && all(probe_pos <= rw1);
                        if (hit_in_room != probe_in_room) {
                            cheb_w *= 0.04;
                        }
                    }
                    float w = max(1e-5, wx * wy * wz * dir_w * cheb_w);
                    accum += rc3d_eval_prev_sh(pr, n) * w;
                    wsum += w;
                }
            }
        }
    }
    if (wsum > 1e-4) {
        return accum / wsum;
    }
    return float3(0.0, 0.0, 0.0);
}

float3 rc3d_direct_sun(float3 pos, float3 n, float3 sun_dir, float3 sun_light, float max_d) {
    if (U_show_room == 0u && dot(n, sun_dir) > 0.0) {
        if (!trace_any_hit(pos, sun_dir, max_d, U_anim_time, false)) {
            return sun_light * dot(n, sun_dir);
        }
    }
    return float3(0.0, 0.0, 0.0);
}

#ifndef FINALIZE_PASS
float4 rc3d_merge_parent(
    uint c,
    float3 p_c,
    float3 dir,
    uint ox,
    uint oy,
    float3 gmin,
    float3 gmax,
    float3 span,
    float r0,
    float S
) {
    Rc3dLevelInfo nxt = rc3d_level(c + 1u);
    float3 nxt_steps = float3(float(nxt.grid.x - 1u), float(nxt.grid.y - 1u), float(nxt.grid.z - 1u));
    float3 gcoord = clamp((p_c - gmin) / span, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)) * nxt_steps;
    uint3 i0 = uint3(clamp(floor(gcoord), float3(0.0, 0.0, 0.0), float3(float(nxt.grid.x - 2u), float(nxt.grid.y - 2u), float(nxt.grid.z - 2u))));
    float3 f = clamp(gcoord - float3(i0), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));

    float3 rw0 = U_wall_min.xyz * S;
    float3 rw1 = U_wall_max.xyz * S;
    bool p_in_room = all(p_c >= rw0) && all(p_c <= rw1);
    bool check_room = U_show_room != 0u;

    float3 rad_sum = float3(0.0, 0.0, 0.0);
    float w_sum = 0.0;
    float hit_d_sum = 0.0;
    float hit_w_sum = 0.0;

    for (uint dz = 0u; dz < 2u; dz = dz + 1u) {
        float wz = (dz == 1u) ? f.z : (1.0 - f.z);
        for (uint dy = 0u; dy < 2u; dy = dy + 1u) {
            float wy = (dy == 1u) ? f.y : (1.0 - f.y);
            for (uint dx = 0u; dx < 2u; dx = dx + 1u) {
                float wx = (dx == 1u) ? f.x : (1.0 - f.x);
                uint qx = i0.x + dx;
                uint qy = i0.y + dy;
                uint qz = i0.z + dz;
                float3 q_frac = float3(float(qx), float(qy), float(qz)) / nxt_steps;
                float3 q_pos = lerp(gmin, gmax, q_frac);
                uint q_probe_idx = qx + qy * nxt.grid.x + qz * nxt.grid.x * nxt.grid.y;

                float w_probe = wx * wy * wz;
                if (check_room) {
                    bool q_in_room = all(q_pos >= rw0) && all(q_pos <= rw1);
                    if (p_in_room != q_in_room) {
                        w_probe *= 0.02;
                    }
                }
                if (w_probe <= 1e-6) {
                    continue;
                }

                uint q_base = nxt.offset + q_probe_idx * nxt.bins;
                float d_shift = dot(q_pos - p_c, dir);

                for (uint sy = 0u; sy < 2u; sy = sy + 1u) {
                    uint cy = oy * 2u + sy;
                    for (uint sx = 0u; sx < 2u; sx = sx + 1u) {
                        uint cx = ox * 2u + sx;
                        float4 child = RC3D_DATA[q_base + cx + cy * nxt.oct_res];
                        if (child.w < -1.5) {
                            continue;
                        }
                        if (child.w >= 0.0) {
                            float d_along = d_shift + child.w;
                            if (d_along < -0.25 * r0) {
                                continue;
                            }
                            float w_sub = w_probe * 0.25;
                            rad_sum += child.xyz * w_sub;
                            w_sum += w_sub;
                            hit_d_sum += max(0.0, d_along) * w_sub;
                            hit_w_sum += w_sub;
                        } else {
                            float w_sub = w_probe * 0.25;
                            rad_sum += child.xyz * w_sub;
                            w_sum += w_sub;
                        }
                    }
                }
            }
        }
    }

    if (w_sum > 1e-5) {
        float3 out_rad = rad_sum / w_sum;
        float out_d = (hit_w_sum > 0.5 * w_sum) ? (hit_d_sum / hit_w_sum) : -1.0;
        return float4(out_rad, out_d);
    }
    return float4(0.0, 0.0, 0.0, -1.0);
}

[numthreads(64, 1, 1)]
void cascade3d_main(uint3 gid : SV_DispatchThreadID) {
    uint c = RC3D_LEVEL_IDX;
    Rc3dLevelInfo lvl = rc3d_level(c);
    uint tid = gid.x;
    if (tid >= lvl.total_texels) {
        return;
    }

    uint probe_idx = tid / lvl.bins;
    uint bin_idx = tid % lvl.bins;
    uint ox = bin_idx % lvl.oct_res;
    uint oy = bin_idx / lvl.oct_res;

    uint ix = probe_idx % lvl.grid.x;
    uint iy = (probe_idx / lvl.grid.x) % lvl.grid.y;
    uint iz = probe_idx / (lvl.grid.x * lvl.grid.y);

    float S = max(U_room_scale, 0.25);
    float3 gmin = U_rad_min.xyz;
    float3 gmax = max(U_rad_max.xyz, gmin + float3(0.05 * S, 0.05 * S, 0.05 * S));
    float3 span = gmax - gmin;
    float3 cell0 = span / float3(float(GRID_X - 1u), float(GRID_Y - 1u), float(GRID_Z - 1u));
    float3 max_reloc0 = cell0 * 0.38;

    float3 grid_steps = float3(float(lvl.grid.x - 1u), float(lvl.grid.y - 1u), float(lvl.grid.z - 1u));
    float3 frac_c = float3(float(ix), float(iy), float(iz)) / grid_steps;
    float3 base_p = lerp(gmin, gmax, frac_c);

    uint pass_idx = uint(max(0.0, U_ssao_params.z)) + RC3D_PASS_OFFSET;
    bool has_prev = pass_idx > 0u;

    float3 reloc_off = float3(0.0, 0.0, 0.0);
    if (c == 0u && has_prev) {
        ProbeSh prev_p = PREV_PROBE_GRID[probe_idx];
        if (prev_p.probe_info.w > 0.5) {
            reloc_off = clamp(prev_p.reloc.xyz, -max_reloc0, max_reloc0);
        }
    }
    float3 p = base_p + reloc_off;

    float vol_diag = length(span);
    float r0 = max(0.015 * S, min(length(cell0) * 1.15, vol_diag * 0.14));
    float t_max = rc3d_interval_max(c, r0, S);
    float max_d = 10000.0 * S;

    uint num_samples = 1u;
    if (U_quality == 2u && c <= 1u) {
        num_samples = 2u;
    } else if (U_quality >= 3u) {
        if (c == 0u) {
            num_samples = 4u;
        } else if (c == 1u) {
            num_samples = 2u;
        }
    }

    float3 sun_dir = get_sun_direction(U_anim_time);
    float3 sun_light = get_sun_light(U_anim_time);
    bool is_swarm = int(U_scene + 0.5) == 1;
    bool ibl_on = (U_taa_flags & 64u) != 0u;

    float3 sum_rad = float3(0.0, 0.0, 0.0);
    uint valid_count = 0u;
    float sum_hit_d = 0.0;
    uint hit_d_count = 0u;

    uint ff_count = 0u;
    uint bf_count = 0u;
    float3 sum_ff_n = float3(0.0, 0.0, 0.0);
    float min_ff_t = 1e20;
    float best_bf_t = 1e20;
    float3 best_bf_dir = float3(0.0, 0.0, 0.0);

    for (uint sk = 0u; sk < num_samples; sk = sk + 1u) {
        float2 base_jit = rc3d_r2_jitter(pass_idx * 4u + sk, tid + c * 977u, probe_idx + sk * 131u);
        float2 sub_off = base_jit;
        if (num_samples == 2u) {
            sub_off = float2(float(sk) - 0.5, 0.0) * 0.45 + base_jit * 0.60;
        } else if (num_samples == 4u) {
            float sx = float(sk & 1u) - 0.5;
            float sy = float((sk >> 1u) & 1u) - 0.5;
            sub_off = float2(sx, sy) * 0.50 + base_jit * 0.45;
        }
        float2 oct_uv = ((float2(float(ox), float(oy)) + 0.5 + sub_off) / float(lvl.oct_res)) * 2.0 - 1.0;
        float3 dir = rc3d_oct_decode(oct_uv);

        Hit h = trace_ray(p, dir, t_max, U_anim_time, false);
        if (h.n.x >= -1.5) {
            if (h.mat_type == MAT_EMISSIVE) {
                float3 L = is_swarm ? float3(0.0, 0.0, 0.0) : h.c;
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
                float3 L = float3(0.0, 0.0, 0.0);
                if (h.mat_type == MAT_ROOM) {
                    float3 hp = p + dir * h.t + h.n * (0.001 * S);
                    float3 bounce = rc3d_sample_prev_sh(hp, h.n, S, has_prev);
                    L = (bounce + rc3d_direct_sun(hp, h.n, sun_dir, sun_light, max_d) + eval_lights(hp, h.n, false)) * h.c;
                } else if (h.mat_type == MAT_OBJECT_DIFFUSE) {
                    float3 hp = p + dir * h.t + h.n * (0.002 * min(S, 2.0));
                    float3 diff_alb = h.c * (1.0 - h.pbr.x);
                    float3 bounce = rc3d_sample_prev_sh(hp, h.n, S, has_prev);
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
                float3 env_L = ibl_on ? sample_ibl_env(dir, 0.55) : get_sky_light(dir);
                sum_rad += env_L;
                valid_count = valid_count + 1u;
            } else {
                float4 merged = rc3d_merge_parent(c, p, dir, ox, oy, gmin, gmax, span, r0, S);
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
        float3 out_rad = sum_rad / float(valid_count);
        float out_d = (hit_d_count > 0u) ? (sum_hit_d / float(hit_d_count)) : -1.0;
        RC3D_DATA[lvl.offset + tid] = float4(out_rad, out_d);
    } else {
        RC3D_DATA[lvl.offset + tid] = float4(0.0, 0.0, 0.0, -2.0);
    }

    if (c == 0u) {
        if (bf_count > 0u && ff_count == 0u && valid_count == 0u) {
            RC3D_LOCAL[tid] = float4(best_bf_dir, -2.0 - best_bf_t);
        } else if (ff_count > 0u) {
            float n_len = length(sum_ff_n);
            float3 n_out = (n_len > 1e-5) ? (sum_ff_n / n_len) : float3(0.0, 1.0, 0.0);
            RC3D_LOCAL[tid] = float4(n_out, min_ff_t);
        } else if (bf_count > 0u && ff_count == 0u) {
            RC3D_LOCAL[tid] = float4(best_bf_dir, -2.0 - best_bf_t);
        } else {
            RC3D_LOCAL[tid] = float4(0.0, 0.0, 0.0, -1.0);
        }
    }
}
#endif

#ifdef FINALIZE_PASS
[numthreads(64, 1, 1)]
void cascade3d_finalize(uint3 gid : SV_DispatchThreadID) {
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
    float3 span = gmax - gmin;
    float3 grid_steps = float3(float(GRID_X - 1u), float(GRID_Y - 1u), float(GRID_Z - 1u));
    float3 cell_size = span / grid_steps;
    float min_cell = max(0.02 * S, min(cell_size.x, min(cell_size.y, cell_size.z)));
    float3 max_reloc = cell_size * 0.38;

    float3 frac_v = float3(float(ix), float(iy), float(iz)) / grid_steps;
    float3 base_p = lerp(gmin, gmax, frac_v);

    uint pass_idx = uint(max(0.0, U_ssao_params.z)) + RC3D_PASS_OFFSET;
    bool has_prev = pass_idx > 0u;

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

    float3 p = base_p + reloc_offset;
    float max_rec_d = max(length(span) * 0.25, 0.25 * S);
    bool is_swarm = int(U_scene + 0.5) == 1;

    float3 sh0 = float3(0.0, 0.0, 0.0);
    float3 sh1_x = float3(0.0, 0.0, 0.0);
    float3 sh1_y = float3(0.0, 0.0, 0.0);
    float3 sh1_z = float3(0.0, 0.0, 0.0);
    float sum_w = 0.0;
    float sum_d = 0.0;
    float sum_d2 = 0.0;
    float w_d_sum = 0.0;

    uint close_obj_hits = 0u;
    uint backface_hits = 0u;
    float closest_bf_t = 1e20;
    float3 closest_bf_dir = float3(0.0, 0.0, 0.0);
    float closest_ff_t = 1e20;
    float3 closest_ff_n = float3(0.0, 0.0, 0.0);
    float farthest_ff_t = 0.0;
    float3 farthest_ff_dir = float3(0.0, 0.0, 0.0);

    uint base_bin = idx * 16u;
    for (uint b = 0u; b < 16u; b = b + 1u) {
        uint ox = b % 4u;
        uint oy = b / 4u;
        float2 uv = ((float2(float(ox), float(oy)) + 0.5) / 4.0) * 2.0 - 1.0;
        float3 dir = rc3d_oct_decode(uv);
        float w_bin = rc3d_oct_jacobian(uv);

        float4 data = RC3D_DATA[base_bin + b];
        float4 loc = RC3D_LOCAL[base_bin + b];

        float d_rec = max_rec_d;
        float3 L = data.xyz;
        if (loc.w <= -1.999) {
            backface_hits = backface_hits + 1u;
            float bf_t = -(loc.w + 2.0);
            d_rec = min(bf_t, 0.01 * S);
            L = float3(0.0, 0.0, 0.0);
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

    float inv_w = 1.0 / max(sum_w, 1e-5);
    sh0 *= inv_w;
    sh1_x *= 2.0 * inv_w;
    sh1_y *= 2.0 * inv_w;
    sh1_z *= 2.0 * inv_w;
    float inv_wd = 1.0 / max(w_d_sum, 1e-5);
    float mean_d = sum_d * inv_wd;
    float mean_d2 = sum_d2 * inv_wd;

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

    float3 next_reloc = reloc_offset;
    bool moved = false;
    if (backface_hits > 3u && closest_bf_t < 1e19) {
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

    float valid = (backface_hits > 4u || (!moved && close_obj_hits > 8u)) ? 0.0 : 1.0;

    float4 cur_sh_r = float4(sh0.x, sh1_x.x, sh1_y.x, sh1_z.x);
    float4 cur_sh_g = float4(sh0.y, sh1_x.y, sh1_y.y, sh1_z.y);
    float4 cur_sh_b = float4(sh0.z, sh1_x.z, sh1_y.z, sh1_z.z);
    float out_n = 1.0;

    if (prev_ready) {
        float prev_n = moved ? min(accum_n, 2.0) : accum_n;
        out_n = min(prev_n + 1.0, 24.0);
        float alpha = moved ? 0.5 : max(1.0 / out_n, 0.18);
        if (prev_probe.probe_info.x > 0.5 && valid > 0.5) {
            cur_sh_r = lerp(prev_probe.sh_r, cur_sh_r, alpha);
            cur_sh_g = lerp(prev_probe.sh_g, cur_sh_g, alpha);
            cur_sh_b = lerp(prev_probe.sh_b, cur_sh_b, alpha);
            mean_d = lerp(prev_probe.probe_info.y, mean_d, alpha);
            mean_d2 = lerp(prev_probe.probe_info.z, mean_d2, alpha);
        }
    }

    ProbeSh out_p;
    out_p.sh_r = cur_sh_r;
    out_p.sh_g = cur_sh_g;
    out_p.sh_b = cur_sh_b;
    out_p.probe_info = float4(valid, mean_d, mean_d2, 1.0);
    out_p.reloc = float4(next_reloc, out_n);
    PROBE_GRID_OUT[idx] = out_p;
}
#endif
