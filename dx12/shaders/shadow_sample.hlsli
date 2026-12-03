struct ShadowLightGpu {
    uint slice_start;
    uint slice_count; // 0 = no shadow, 1 = spot/dir, 6 = omni cube
    uint light_type;
    uint pad0;
    float3 origin;
    float pad1;
};

struct ShadowSliceGpu {
    float4x4 view_proj;
    float4 params;       // x = depth_bias, y = texel_world_factor, z = inv_shadow_res, w = is_ortho
    float4 dir_to_light; // xyz = normalized direction to light (for ortho)
};

StructuredBuffer<ShadowLightGpu> SHADOW_LIGHTS : register(t0, space2);
StructuredBuffer<ShadowSliceGpu> SHADOW_SLICES : register(t1, space2);
Texture2DArray<float> shadow_tex : register(t2, space2);

float sample_shadow_map(
    uint shadow_idx,
    float3 world_pos,
    float3 n,
    float2 rand2,
    float soft_scale,
    int pcf_taps
) {
    uint num_lights, stride_l;
    SHADOW_LIGHTS.GetDimensions(num_lights, stride_l);
    if (shadow_idx >= num_lights) {
        return 1.0;
    }
    ShadowLightGpu sl = SHADOW_LIGHTS[shadow_idx];
    if (sl.slice_count == 0u) {
        return 1.0;
    }

    uint slice_idx = sl.slice_start;
    if (sl.slice_count == 6u) {
        float3 rel = world_pos - sl.origin;
        float ax = abs(rel.x);
        float ay = abs(rel.y);
        float az = abs(rel.z);
        uint face = 4u;
        if (ax >= ay && ax >= az) {
            face = (rel.x >= 0.0) ? 0u : 1u;
        } else if (ay >= ax && ay >= az) {
            face = (rel.y >= 0.0) ? 2u : 3u;
        } else {
            face = (rel.z >= 0.0) ? 4u : 5u;
        }
        slice_idx = sl.slice_start + face;
    }

    uint num_slices, stride_s;
    SHADOW_SLICES.GetDimensions(num_slices, stride_s);
    if (slice_idx >= num_slices) {
        return 1.0;
    }
    ShadowSliceGpu sd = SHADOW_SLICES[slice_idx];

    float3 diff_l = sl.origin - world_pos;
    float diff_len = length(diff_l);
    float3 to_l_persp = (diff_len > 1e-5) ? (diff_l / max(diff_len, 1e-5)) : float3(0.0, 1.0, 0.0);
    float3 to_l = (sd.params.w > 0.5) ? sd.dir_to_light.xyz : to_l_persp;

    float n_len = length(n);
    float3 sample_pos = world_pos;
    float slope = 0.0;
    if (n_len > 0.1) {
        float3 nn = n / n_len;
        float n_dot_l = clamp(dot(nn, to_l), 0.0, 1.0);
        slope = 1.0 - n_dot_l;
        float texel_w = sd.params.y * ((sd.params.w > 0.5) ? 1.0 : max(diff_len, 0.02));
        sample_pos = world_pos + nn * (texel_w * (0.9 + 1.6 * slope));
    }

    float4 clip = mul(sd.view_proj, float4(sample_pos, 1.0));
    if (clip.w <= 1e-5) {
        return 1.0;
    }
    float3 ndc = clip.xyz / clip.w;
    if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }

    float2 base_uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    float cmp_z = clamp(ndc.z - sd.params.x * (1.0 + 1.2 * slope), 0.0, 0.99999);
    float inv_res = sd.params.z;
    float2 min_uv = float2(inv_res * 0.5, inv_res * 0.5);
    float2 max_uv = float2(1.0 - inv_res * 0.5, 1.0 - inv_res * 0.5);
    float f_slice = float(slice_idx);

    if (pcf_taps <= 1) {
        float2 uvc = clamp(base_uv, min_uv, max_uv);
        return shadow_tex.SampleCmpLevelZero(shadow_sampler, float3(uvc, f_slice), cmp_z);
    }

    float ang = rand2.x * (2.0 * PI);
    float ca = cos(ang);
    float sa = sin(ang);
    float rad = (1.1 + 1.45 * soft_scale) * inv_res;
    float2 o0 = float2(-0.326, -0.406);
    float2 o1 = float2(-0.840,  0.074);
    float2 o2 = float2( 0.696,  0.457);
    float2 o3 = float2( 0.507, -0.713);
    float2 r0 = float2(o0.x * ca - o0.y * sa, o0.x * sa + o0.y * ca) * rad;
    float2 r1 = float2(o1.x * ca - o1.y * sa, o1.x * sa + o1.y * ca) * rad;
    float2 r2 = float2(o2.x * ca - o2.y * sa, o2.x * sa + o2.y * ca) * rad;
    float2 r3 = float2(o3.x * ca - o3.y * sa, o3.x * sa + o3.y * ca) * rad;

    float sum = 0.0;
    sum += shadow_tex.SampleCmpLevelZero(shadow_sampler, float3(clamp(base_uv + r0, min_uv, max_uv), f_slice), cmp_z);
    sum += shadow_tex.SampleCmpLevelZero(shadow_sampler, float3(clamp(base_uv + r1, min_uv, max_uv), f_slice), cmp_z);
    sum += shadow_tex.SampleCmpLevelZero(shadow_sampler, float3(clamp(base_uv + r2, min_uv, max_uv), f_slice), cmp_z);
    sum += shadow_tex.SampleCmpLevelZero(shadow_sampler, float3(clamp(base_uv + r3, min_uv, max_uv), f_slice), cmp_z);
    return sum * 0.25;
}
