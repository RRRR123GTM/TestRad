#include "common.hlsli"

Texture2D<float4> curr_tex : register(t0, space1);
Texture2D<float4> hist_tex : register(t1, space1);

struct TaaOut {
    float4 display : SV_Target0;
    float4 history : SV_Target1;
};

float luma_hdr(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float3 compress_hdr(float3 c) {
    float3 x = max(c, float3(0.0, 0.0, 0.0));
    return x / (1.0 + luma_hdr(x));
}

float3 uncompress_hdr(float3 c) {
    float3 x = max(c, float3(0.0, 0.0, 0.0));
    return x / max(1.0 - luma_hdr(x), 0.02);
}

float4 debug_box_hit_contrib(
    float3 hp,
    float t_h,
    float3 bmin,
    float3 bmax,
    float scene_t,
    float S,
    float3 edge_col,
    bool draw_grid
) {
    float3 de = min(abs(hp - bmin), abs(bmax - hp));
    float min_de = min(de.x, min(de.y, de.z));
    float max_de = max(de.x, max(de.y, de.z));
    float edge_d = de.x + de.y + de.z - min_de - max_de;

    float px_w = t_h * (2.6 / max(U_resolution.y, 1.0));
    float edge_a = 1.0 - smoothstep(px_w * 0.45, px_w * 1.15, edge_d);

    float grid_a = 0.0;
    if (draw_grid) {
        float3 span = max(bmax - bmin, float3(1e-4, 1e-4, 1e-4));
        float3 u_norm = clamp((hp - bmin) / span, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
        float3 steps = float3(float(GRID_X - 1u), float(GRID_Y - 1u), float(GRID_Z - 1u));
        float3 step_w = span / steps;
        float gx = abs(frac(u_norm.x * steps.x + 0.5) - 0.5) * step_w.x;
        float gy = abs(frac(u_norm.y * steps.y + 0.5) - 0.5) * step_w.y;
        float gz = abs(frac(u_norm.z * steps.z + 0.5) - 0.5) * step_w.z;
        float grid_d = min(gx, gy);
        if (de.x <= de.y && de.x <= de.z) {
            grid_d = min(gy, gz);
        } else if (de.y <= de.z) {
            grid_d = min(gx, gz);
        }
        float gpx = t_h * (1.5 / max(U_resolution.y, 1.0));
        grid_a = 1.0 - smoothstep(gpx * 0.35, gpx * 1.0, grid_d);
    }

    bool occluded = t_h > scene_t + 0.004 * S;
    float dash_coord = (hp.x + hp.y + hp.z) / max(0.035 * S, 1e-4);
    float dash = occluded ? step(0.45, frac(dash_coord)) : 1.0;
    float occ_mul = occluded ? 0.32 : 1.0;

    float a = max(edge_a * 0.94, grid_a * 0.24) * dash * occ_mul;
    if (!occluded && draw_grid) {
        a = max(a, 0.03);
    }
    float3 tint = (edge_a > 0.3) ? (edge_col * 0.85 + 0.15) : edge_col;
    return float4(tint, clamp(a, 0.0, 0.96));
}

float3 overlay_cascade_bounds(
    float3 col_in,
    float3 p_pos,
    float3 p_dir,
    float scene_t,
    float S
) {
    float3 w0 = U_wall_min.xyz;
    float3 w1 = U_wall_max.xyz;
    float3 env_min = w0 * S;
    float3 env_max = w1 * S;
    float3 gmin = U_rad_min.xyz;
    float3 gmax = max(U_rad_max.xyz, gmin + float3(0.05 * S, 0.05 * S, 0.05 * S));

    float3 idir = safe_inv(p_dir);

    float3 e1 = (env_min - p_pos) * idir;
    float3 e2 = (env_max - p_pos) * idir;
    float3 emin_v = min(e1, e2);
    float3 emax_v = max(e1, e2);
    float env_near = max(max(emin_v.x, emin_v.y), emin_v.z);
    float env_far = min(min(emax_v.x, emax_v.y), emax_v.z);

    float3 g1 = (gmin - p_pos) * idir;
    float3 g2 = (gmax - p_pos) * idir;
    float3 gmin_v = min(g1, g2);
    float3 gmax_v = max(g1, g2);
    float probe_near = max(max(gmin_v.x, gmin_v.y), gmin_v.z);
    float probe_far = min(min(gmax_v.x, gmax_v.y), gmax_v.z);

    bool has_room = U_show_room != 0u;
    float3 env_col = float3(1.0, 0.72, 0.18);
    float3 probe_col = float3(0.15, 0.88, 1.0);

    float ht[4];
    float4 hc[4];
    uint n_hits = 0u;

    if (has_room && env_far >= env_near && env_far > 0.001) {
        ht[n_hits] = env_far;
        hc[n_hits] = debug_box_hit_contrib(p_pos + p_dir * env_far, env_far, env_min, env_max, scene_t, S, env_col, false);
        n_hits += 1u;
    }
    if (has_room && env_far >= env_near && env_near > 0.001 && abs(env_far - env_near) > 1e-4) {
        ht[n_hits] = env_near;
        hc[n_hits] = debug_box_hit_contrib(p_pos + p_dir * env_near, env_near, env_min, env_max, scene_t, S, env_col, false);
        n_hits += 1u;
    }
    if (probe_far >= probe_near && probe_far > 0.001) {
        ht[n_hits] = probe_far;
        hc[n_hits] = debug_box_hit_contrib(p_pos + p_dir * probe_far, probe_far, gmin, gmax, scene_t, S, probe_col, true);
        n_hits += 1u;
    }
    if (probe_far >= probe_near && probe_near > 0.001 && abs(probe_far - probe_near) > 1e-4) {
        ht[n_hits] = probe_near;
        hc[n_hits] = debug_box_hit_contrib(p_pos + p_dir * probe_near, probe_near, gmin, gmax, scene_t, S, probe_col, true);
        n_hits += 1u;
    }

    for (uint i = 0u; i < n_hits; i += 1u) {
        for (uint j = i + 1u; j < n_hits; j += 1u) {
            if (ht[j] > ht[i]) {
                float tmp_t = ht[i];
                ht[i] = ht[j];
                ht[j] = tmp_t;
                float4 tmp_c = hc[i];
                hc[i] = hc[j];
                hc[j] = tmp_c;
            }
        }
    }

    float3 out_c = col_in;
    for (uint k = 0u; k < n_hits; k += 1u) {
        out_c = lerp(out_c, hc[k].xyz, hc[k].w);
    }
    return out_c;
}

float4 vs_main(uint vi : SV_VertexID) : SV_Position {
    float2 uv = float2(float((vi << 1u) & 2u), float(vi & 2u));
    return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

TaaOut fs_main(float4 pos : SV_Position) {
    float2 ires = 1.0 / U_resolution;
    float2 aspect = float2(U_resolution.x / U_resolution.y, 1.0);
    float S = max(U_room_scale, 0.25);

    int2 max_coord = int2(max(float2(0.0, 0.0), U_resolution - 1.0));
    int2 ipix = clamp(int2(pos.xy), int2(0, 0), max_coord);
    float4 curr = curr_tex.Load(int3(ipix, 0));
    float3 curr_c = max(curr.xyz, float3(0.0, 0.0, 0.0));
    float curr_t = curr.w;

    float2 u_frag = float2(pos.x, U_resolution.y - pos.y);
    float3 p_pos;
    float3 p_dir;
    float3 prev_pos;
    float3 prev_right;
    float3 prev_up;
    float3 prev_forward;

    if (U_camera_mode > 0.5) {
        float nt = CYCLETIME_OFFSET + U_anim_time * ICYCLETIME;
        float cycle_time = (nt - CYCLETIME_OFFSET) * 2.0;
        p_pos = float3(0.5, 0.2, 0.2 + (cos(cycle_time) * 0.5 + 0.5) * 0.6) * S;
        float sun_a = nt * 2.4;
        float3 p_eye_target = float3(sin(sun_a) * 0.5 + 0.5, 0.1, cos(sun_a) * 0.5 + 0.5) * S;
        float3 p_eye = normalize(p_eye_target - p_pos);
        p_dir = normalize(mul(float3((u_frag * ires * 2.0 - 1.0) * aspect, 1.0), tbn(p_eye)));

        float p_nt = CYCLETIME_OFFSET + U_rad_min.w * ICYCLETIME;
        float p_ct = (p_nt - CYCLETIME_OFFSET) * 2.0;
        prev_pos = float3(0.5, 0.2, 0.2 + (cos(p_ct) * 0.5 + 0.5) * 0.6) * S;
        float p_sa = p_nt * 2.4;
        float3 p_tgt = float3(sin(p_sa) * 0.5 + 0.5, 0.1, cos(p_sa) * 0.5 + 0.5) * S;
        prev_forward = normalize(p_tgt - prev_pos);
        float3x3 ptbn = tbn(prev_forward);
        prev_right = ptbn[0];
        prev_up = ptbn[1];
    } else {
        p_pos = U_cam_pos;
        float2 ndc = (u_frag * ires * 2.0 - 1.0) * aspect;
        p_dir = normalize(ndc.x * U_cam_right + ndc.y * U_cam_up + U_cam_forward);

        prev_pos = U_prev_cam_pos;
        prev_right = U_prev_cam_right;
        prev_up = U_prev_cam_up;
        prev_forward = U_prev_cam_forward;
    }

    float3 blended = curr_c;
    bool taa_on = (U_taa_flags & 1u) != 0u;
    if (taa_on && U_rad_max.w > 0.5) {
        float3 rel;
        if (curr_t > 0.0) {
            rel = (p_pos + p_dir * curr_t) - prev_pos;
        } else {
            rel = p_dir;
        }
        float pz = dot(rel, prev_forward);
        if (pz > 1e-4) {
            float px = dot(rel, prev_right) / pz;
            float py = dot(rel, prev_up) / pz;
            float2 prev_ndc = float2(px, py) / aspect;
            float2 prev_uv = float2(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);

            if (prev_uv.x >= 0.001 && prev_uv.x <= 0.999 && prev_uv.y >= 0.001 && prev_uv.y <= 0.999) {
                float3 m1 = float3(0.0, 0.0, 0.0);
                float3 m2 = float3(0.0, 0.0, 0.0);
                for (int dy = -1; dy <= 1; dy += 1) {
                    for (int dx = -1; dx <= 1; dx += 1) {
                        int2 sc = clamp(ipix + int2(dx, dy), int2(0, 0), max_coord);
                        float3 c_s = compress_hdr(curr_tex.Load(int3(sc, 0)).xyz);
                        m1 += c_s;
                        m2 += c_s * c_s;
                    }
                }
                float3 mu = m1 / 9.0;
                float3 sigma = sqrt(max(m2 / 9.0 - mu * mu, float3(0.0, 0.0, 0.0)));
                float3 box_min = mu - sigma * 1.35;
                float3 box_max = mu + sigma * 1.35;

                float4 hist = hist_tex.SampleLevel(bilin, prev_uv, 0.0);
                float3 hist_comp = clamp(compress_hdr(hist.xyz), box_min, box_max);
                float3 curr_comp = compress_hdr(curr_c);

                float expected_prev_t = length(rel);
                bool depth_ok = (curr_t < 0.0 && hist.w < 0.0) ||
                                (curr_t > 0.0 && hist.w > 0.0 && abs(hist.w - expected_prev_t) <= max(0.03 * S, 0.05 * expected_prev_t));
                float alpha = depth_ok ? clamp(U_taa_blend, 0.05, 1.0) : 0.55;
                blended = uncompress_hdr(lerp(hist_comp, curr_comp, alpha));
            }
        }
    }

    float3 out_col = aces_film(max(float3(0.0, 0.0, 0.0), blended));
    if (U_wall_max.w > 0.5) {
        float scene_t = (curr_t > 0.0) ? curr_t : 1e30;
        out_col = overlay_cascade_bounds(out_col, p_pos, p_dir, scene_t, S);
    }

    TaaOut o;
    o.display = float4(out_col, 1.0);
    o.history = float4(blended, curr_t);
    return o;
}
