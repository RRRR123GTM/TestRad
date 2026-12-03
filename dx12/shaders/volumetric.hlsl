#include "common.hlsli"
#include "shadow_sample.hlsli"

Texture2D<float4> scene_depth_tex : register(t0, space1);

float4 vs_main(uint vi : SV_VertexID) : SV_Position {
    float2 uv = float2(float((vi << 1u) & 2u), float(vi & 2u));
    return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

float4 eval_volumetric_raster(
    float3 ro,
    float3 rd,
    float max_ray_t,
    float rand_u,
    int steps_per_light
) {
    float density = U_vol_params.x;
    if (density <= 1e-4 || U_light_count == 0u || steps_per_light <= 0) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    float S = max(U_room_scale, 0.25);
    float max_vol_t = min(max_ray_t, max(0.5 * S, U_vol_params.z));
    if (max_vol_t <= 1e-4) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    float sigma_t = density * 0.28 / S;
    float total_trans = exp(-sigma_t * max_vol_t);
    float g = clamp(U_vol_params.y, -0.4, 0.92);
    float vol_gain = (density * U_vol_params.w) / S;

    float3 inscatter = float3(0.0, 0.0, 0.0);

    for (uint i = 0u; i < U_light_count; i = i + 1u) {
        LightGpu lt = LIGHTS[i];
        if (lt.enabled == 0u || lt.intensity <= 0.0) { continue; }
        float jit = frac(rand_u + float(i) * 0.381966);

        if (lt.light_type == LIGHT_DIRECTIONAL) {
            float3 L = -lt.dir;
            float phase = phase_hg(dot(rd, L), g) * (4.0 * PI);
            float dt = max_vol_t / float(steps_per_light);
            for (int k = 0; k < steps_per_light; k = k + 1) {
                float t = (float(k) + jit) * dt;
                float3 sp = ro + rd * t;
                float vis = 1.0;
                if (lt.cast_shadows != 0u) {
                    vis = sample_shadow_map(1u + i, sp, float3(0.0, 0.0, 0.0), float2(0.5, 0.5), 0.0, 1);
                    vis *= eval_capsule_shadow(sp, L, 10000.0 * max(S, 1.0), -1);
                }
                inscatter += lt.color * (lt.intensity * 0.28 * phase * exp(-sigma_t * t) * vol_gain * dt * vis);
            }
            continue;
        }

        float shape_pad = (lt.light_type >= LIGHT_RECT) ? (lt.shape.x + lt.shape.y) : 0.0;
        float bound_r = lt.range + shape_pad;
        float3 oc = ro - lt.pos;
        float b_dot = dot(oc, rd);
        float c_val = dot(oc, oc) - bound_r * bound_r;
        float disc = b_dot * b_dot - c_val;
        if (disc <= 0.0) { continue; }
        float sq = sqrt(disc);
        float t_a = max(0.0, -b_dot - sq);
        float t_b = min(max_vol_t, -b_dot + sq);
        if (t_b <= t_a + 1e-4) { continue; }

        float delta = dot(lt.pos - ro, rd);
        float D = max(length(lt.pos - (ro + rd * delta)), 0.015 * S);
        float theta_a = atan2(t_a - delta, D);
        float theta_b = atan2(t_b - delta, D);
        float theta_span = theta_b - theta_a;
        if (theta_span <= 1e-5) { continue; }
        float d_theta = theta_span / float(steps_per_light);

        bool is_oriented = lt.light_type >= LIGHT_RECT;
        float3x3 b_mat = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
        if (is_oriented) {
            b_mat = light_basis(lt.dir);
        }

        for (int k = 0; k < steps_per_light; k = k + 1) {
            float u = (float(k) + jit) / float(steps_per_light);
            float theta = theta_a + theta_span * u;
            float t = delta + D * tan(theta);
            float3 sp = ro + rd * t;

            float3 target_p = lt.pos;
            float emit_w = 1.0;
            float2 rect_uv = float2(0.5, 0.5);

            if (lt.light_type == LIGHT_RECT) {
                float3 rel = sp - lt.pos;
                float lx = clamp(dot(rel, b_mat[0]), -lt.shape.x, lt.shape.x);
                float ly = clamp(dot(rel, b_mat[1]), -lt.shape.y, lt.shape.y);
                target_p = lt.pos + b_mat[0] * lx + b_mat[1] * ly;
                rect_uv = float2(lx / max(2.0 * lt.shape.x, 1e-4) + 0.5, 0.5 - ly / max(2.0 * lt.shape.y, 1e-4));
            } else if (lt.light_type == LIGHT_TORUS) {
                float3 rel = sp - lt.pos;
                float px = dot(rel, b_mat[0]);
                float py = dot(rel, b_mat[1]);
                float plen = length(float2(px, py));
                float3 r_dir = (plen > 1e-5) ? ((b_mat[0] * px + b_mat[1] * py) / plen) : b_mat[0];
                target_p = lt.pos + r_dir * lt.shape.x;
            } else if (lt.light_type == LIGHT_TUBE) {
                float proj = clamp(dot(sp - lt.pos, b_mat[0]), -lt.shape.x, lt.shape.x);
                target_p = lt.pos + b_mat[0] * proj;
            }

            float3 to_l = target_p - sp;
            float dist2 = dot(to_l, to_l);
            if (dist2 < 1e-7 || dist2 > lt.range * lt.range) { continue; }
            float dist = sqrt(dist2);
            float3 L = to_l / dist;

            float3 proj_col = float3(1.0, 1.0, 1.0);
            if (lt.light_type == LIGHT_SPOT) {
                float cos_theta = dot(-L, lt.dir);
                emit_w = smoothstep(lt.cos_outer, lt.cos_inner, cos_theta);
                if (emit_w <= 0.0) { continue; }
                proj_col = eval_spot_projector(lt, sp);
            } else if (lt.light_type == LIGHT_RECT) {
                float emit_cos = dot(b_mat[2], -L);
                emit_w = (lt.shape.z > 0.5) ? abs(emit_cos) : max(0.0, emit_cos);
                if (emit_w <= 1e-4) { continue; }
                emit_w *= clamp(0.75 + 1.35 * sqrt(lt.shape.x * lt.shape.y) / S, 0.75, 2.2);
                proj_col = eval_rect_texture(lt, rect_uv, clamp(dist / max(lt.range * 1.4, 1e-4), 0.02, 0.25));
            } else if (lt.light_type == LIGHT_TUBE) {
                emit_w = clamp(0.8 + lt.shape.x / S, 0.8, 2.0);
            }

            float vis = 1.0;
            if (lt.cast_shadows != 0u) {
                vis = sample_shadow_map(1u + i, sp, float3(0.0, 0.0, 0.0), float2(0.5, 0.5), 0.0, 1);
                if (vis <= 0.001) { continue; }
                vis *= eval_capsule_shadow(sp, L, max(0.001, dist - 0.004 * S), -1);
                if (vis <= 0.001) { continue; }
            }

            float ratio = dist / lt.range;
            float win = max(0.0, 1.0 - ratio * ratio);
            float atten = (win * win) / (dist2 + 0.04);
            float cos_c = max(cos(theta), 1e-3);
            float step_dt = (D / (cos_c * cos_c)) * d_theta;
            float phase = phase_hg(dot(rd, L), g) * (4.0 * PI);

            inscatter += lt.color * proj_col * (lt.intensity * 0.42 * emit_w * atten * phase * exp(-sigma_t * t) * vol_gain * step_dt * vis);
        }
    }

    return float4(inscatter, total_trans);
}

float4 fs_main(float4 pos : SV_Position) : SV_Target0 {
    int2 full_max = int2(max(float2(0.0, 0.0), U_resolution - 1.0));
    int2 full_ipix = clamp(int2(pos.xy) * 2, int2(0, 0), full_max);
    float2 full_pos = float2(full_ipix) + 0.5;

    float S = max(U_room_scale, 0.25);
    float2 ires = 1.0 / max(U_resolution, float2(1.0, 1.0));
    float2 aspect = float2(U_resolution.x / max(U_resolution.y, 1.0), 1.0);
    CamBasis cam = get_cam_basis();

    float2 frag_coord = float2(full_pos.x + U_jitter_x, U_resolution.y - full_pos.y - U_jitter_y);
    float2 ndc = (frag_coord * ires * 2.0 - 1.0) * aspect;
    float3 p_dir = normalize(ndc.x * cam.right + ndc.y * cam.up + cam.forward);

    bool raster_only = (U_taa_flags & 32u) != 0u;
    float scene_t = scene_depth_tex.Load(int3(full_ipix, 0)).x;
    float prim_t = (scene_t > 0.0) ? scene_t : (1000000.0 * S);
    if (!raster_only) {
        Hit fix_hit = trace_light_fixtures(cam.pos, p_dir, prim_t);
        if (fix_hit.n.x > -15.0) {
            prim_t = fix_hit.t;
        }
    }

    bool taa_on = (U_taa_flags & 1u) != 0u;
    float rand_u = taa_on ? ign_noise(pos.xy, U_frame_index) : 0.5;

    int vol_steps = 16;
    if (U_quality == 0u) {
        vol_steps = 10;
    } else if (U_quality == 2u) {
        vol_steps = 22;
    } else if (U_quality >= 3u) {
        vol_steps = 28;
    }

    if (raster_only) {
        return eval_volumetric_raster(cam.pos, p_dir, prim_t, rand_u, vol_steps);
    }
    return eval_volumetric_opt(cam.pos, p_dir, prim_t, rand_u, vol_steps, true, true);
}
