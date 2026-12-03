#include "common.hlsli"

Texture2D<float4> scene_norm_tex : register(t0, space1);
Texture2D<float4> scene_depth_tex : register(t1, space1);

float4 vs_main(uint vi : SV_VertexID) : SV_Position {
    float2 uv = float2(float((vi << 1u) & 2u), float(vi & 2u));
    return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

float4 fs_main(float4 pos : SV_Position) : SV_Target0 {
    int2 full_max = int2(max(float2(0.0, 0.0), U_resolution - 1.0));
    int2 half_ipix = int2(pos.xy);
    int2 ipix = clamp(half_ipix * 2, int2(0, 0), full_max);
    float2 full_pos = float2(ipix) + 0.5;

    float center_t = scene_depth_tex.Load(int3(ipix, 0)).x;
    if (center_t <= 0.0) {
        return float4(1.0, 1.0, 1.0, 1.0);
    }

    float4 norm_s = scene_norm_tex.Load(int3(ipix, 0));
    if (norm_s.w < 0.5) {
        return float4(1.0, 1.0, 1.0, 1.0);
    }
    float3 N = normalize(norm_s.xyz);

    float S = max(U_room_scale, 0.25);
    float2 ires = 1.0 / max(U_resolution, float2(1.0, 1.0));
    float aspect_x = U_resolution.x / max(U_resolution.y, 1.0);
    float2 aspect = float2(aspect_x, 1.0);
    CamBasis cam = get_cam_basis();

    float2 frag_coord = float2(full_pos.x + U_jitter_x, U_resolution.y - full_pos.y - U_jitter_y);
    float2 ndc = (frag_coord * ires * 2.0 - 1.0) * aspect;
    float3 p_dir = normalize(ndc.x * cam.right + ndc.y * cam.up + cam.forward);
    float3 wp = cam.pos + p_dir * center_t;

    float radius = clamp(center_t * 0.13, 0.018 * S, 0.115 * S);
    bool taa_on = (U_taa_flags & 1u) != 0u;
    float frame_seed = taa_on ? U_frame_index : 0.0;
    float2 rand2 = rand2_spatiotemporal(pos.xy, frame_seed);
    float phi_off = rand2.x * (2.0 * PI);

    int n_samples = 10;
    if (U_quality == 0u) {
        n_samples = 6;
    } else if (U_quality == 2u) {
        n_samples = 14;
    } else if (U_quality >= 3u) {
        n_samples = 20;
    }

    float3x3 basis = tbn(N);
    float occ_sum = 0.0;

    for (int k = 0; k < n_samples; k = k + 1) {
        float jit = frac(rand2.y + float(k) * 0.6180339887);
        float fk = (float(k) + jit) / float(n_samples);
        float cos_t = sqrt(1.0 - fk * 0.88);
        float sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
        float ang = phi_off + float(k) * 2.39996323;
        float3 local_d = float3(cos(ang) * sin_t, sin(ang) * sin_t, cos_t);
        float3 sample_d = normalize(mul(local_d, basis));

        float r_frac = 0.14 + 0.86 * fk * fk;
        float3 sample_wp = wp + N * (0.002 * S) + sample_d * (radius * r_frac);

        float3 s_rel = sample_wp - cam.pos;
        float s_cz = dot(s_rel, cam.forward);
        if (s_cz <= 1e-4) { continue; }

        float s_ndc_x = (dot(s_rel, cam.right) / s_cz) / aspect_x;
        float s_ndc_y = dot(s_rel, cam.up) / s_cz;
        float s_px = (s_ndc_x * 0.5 + 0.5) * U_resolution.x - U_jitter_x;
        float s_py = (0.5 - s_ndc_y * 0.5) * U_resolution.y - U_jitter_y;
        if (s_px < 0.0 || s_px >= U_resolution.x || s_py < 0.0 || s_py >= U_resolution.y) {
            continue;
        }

        int2 s_ipix = clamp(int2(floor(float2(s_px, s_py))), int2(0, 0), full_max);
        float occ_t = scene_depth_tex.Load(int3(s_ipix, 0)).x;
        if (occ_t <= 0.0) { continue; }

        float2 occ_fc = float2(
            float(s_ipix.x) + 0.5 + U_jitter_x,
            U_resolution.y - (float(s_ipix.y) + 0.5) - U_jitter_y
        );
        float2 occ_ndc = (occ_fc * ires * 2.0 - 1.0) * aspect;
        float3 occ_dir = normalize(occ_ndc.x * cam.right + occ_ndc.y * cam.up + cam.forward);
        float3 occ_wp = cam.pos + occ_dir * occ_t;

        float3 v_occ = occ_wp - wp;
        float dist_occ = length(v_occ);
        if (dist_occ <= 1e-5 || dist_occ > radius * 1.25) { continue; }

        float cos_h = dot(N, v_occ) / dist_occ;
        float angle_occ = smoothstep(0.12, 0.72, cos_h);
        float dist_falloff = 1.0 - smoothstep(0.12 * radius, 1.25 * radius, dist_occ);
        occ_sum += angle_occ * dist_falloff;
    }

    float occ_frac = clamp(occ_sum / float(n_samples), 0.0, 1.0);
    float ao_base = clamp(1.0 - occ_frac * 1.25, 0.08, 1.0);
    float strength = max(U_ssao_params.x, 0.0);
    float ao = clamp(1.0 - (1.0 - ao_base) * strength, 0.06, 1.0);
    return float4(ao, ao, ao, 1.0);
}
