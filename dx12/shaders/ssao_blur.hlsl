#include "common.hlsli"

Texture2D<float4> ao_in_tex : register(t0, space1);
Texture2D<float4> scene_norm_tex : register(t1, space1);
Texture2D<float4> scene_depth_tex : register(t2, space1);

float4 vs_main(uint vi : SV_VertexID) : SV_Position {
    float2 uv = float2(float((vi << 1u) & 2u), float(vi & 2u));
    return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

float4 run_bilateral_blur(float4 pos, int2 step_dir) {
    uint hw, hh;
    ao_in_tex.GetDimensions(hw, hh);
    int2 half_dim = int2(int(hw), int(hh));
    int2 half_max = max(half_dim - int2(1, 1), int2(0, 0));
    int2 full_max = int2(max(float2(0.0, 0.0), U_resolution - 1.0));

    int2 ipix = clamp(int2(pos.xy), int2(0, 0), half_max);
    int2 full_ipix = clamp(ipix * 2, int2(0, 0), full_max);

    float c_ao = ao_in_tex.Load(int3(ipix, 0)).x;
    float c_t = scene_depth_tex.Load(int3(full_ipix, 0)).x;
    if (c_t <= 0.0) {
        return float4(1.0, 1.0, 1.0, 1.0);
    }

    float4 c_n4 = scene_norm_tex.Load(int3(full_ipix, 0));
    if (c_n4.w < 0.5) {
        return float4(c_ao, c_ao, c_ao, c_ao);
    }
    float3 c_n = normalize(c_n4.xyz);

    float S = max(U_room_scale, 0.25);
    float sigma_d = max(0.015 * S, c_t * 0.03);
    float inv_2sig2 = 0.5 / (sigma_d * sigma_d);

    float sum_ao = c_ao;
    float sum_w = 1.0;

    for (int k = -3; k <= 3; k = k + 1) {
        if (k == 0) { continue; }
        int2 spix = clamp(ipix + step_dir * k, int2(0, 0), half_max);
        int2 s_full = clamp(spix * 2, int2(0, 0), full_max);
        float s_t = scene_depth_tex.Load(int3(s_full, 0)).x;
        if (s_t <= 0.0) { continue; }
        float4 s_n4 = scene_norm_tex.Load(int3(s_full, 0));
        if (s_n4.w < 0.5) { continue; }

        float fk = float(k);
        float w_spatial = exp(-(fk * fk) / 6.0);
        float dt = s_t - c_t;
        float w_depth = exp(-(dt * dt) * inv_2sig2);
        float w_norm = pow(max(dot(c_n, normalize(s_n4.xyz)), 0.0), 16.0);
        float w = w_spatial * w_depth * w_norm;

        sum_ao += ao_in_tex.Load(int3(spix, 0)).x * w;
        sum_w += w;
    }

    float ao = clamp(sum_ao / max(sum_w, 1e-5), 0.0, 1.0);
    return float4(ao, ao, ao, 1.0);
}

float4 fs_blur_h(float4 pos : SV_Position) : SV_Target0 {
    return run_bilateral_blur(pos, int2(1, 0));
}

float4 fs_blur_v(float4 pos : SV_Position) : SV_Target0 {
    return run_bilateral_blur(pos, int2(0, 1));
}
