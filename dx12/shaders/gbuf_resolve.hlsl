#include "common.hlsli"

Texture2D<float4> gb_norm_tex : register(t0, space1);
Texture2D<float4> gb_depth_tex : register(t1, space1);

struct GbufResolveOut {
    float4 scene_norm : SV_Target0;
    float4 scene_depth : SV_Target1;
};

float4 vs_main(uint vi : SV_VertexID) : SV_Position {
    float2 uv = float2(float((vi << 1u) & 2u), float(vi & 2u));
    return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

GbufResolveOut fs_main(float4 pos : SV_Position) {
    float2 ires = 1.0 / max(U_resolution, float2(1.0, 1.0));
    float2 aspect = float2(U_resolution.x / max(U_resolution.y, 1.0), 1.0);
    float S = max(U_room_scale, 0.25);

    CamBasis cam = get_cam_basis();
    float2 frag_coord = float2(pos.x + U_jitter_x, U_resolution.y - pos.y - U_jitter_y);
    float2 ndc = (frag_coord * ires * 2.0 - 1.0) * aspect;
    float3 p_dir = normalize(ndc.x * cam.right + ndc.y * cam.up + cam.forward);

    int2 max_coord = int2(max(float2(0.0, 0.0), U_resolution - 1.0));
    int2 ipix = clamp(int2(pos.xy), int2(0, 0), max_coord);
    float gb_t = gb_depth_tex.Load(int3(ipix, 0)).x;

    GbufResolveOut o;
    if ((U_taa_flags & 32u) == 0u) {
        float max_analytic_t = (gb_t > 0.0) ? gb_t : (1000000.0 * S);
        Hit ray_hit = trace_ray_analytic(cam.pos, p_dir, max_analytic_t, U_anim_time, true);
        if (ray_hit.n.x > -15.0) {
            float nlen = length(ray_hit.n);
            float3 wn = (nlen > 1e-5) ? (ray_hit.n / max(nlen, 1e-6)) : float3(0.0, 1.0, 0.0);
            o.scene_norm = float4(wn, 1.0);
            o.scene_depth = float4(ray_hit.t, 0.0, 0.0, 0.0);
            return o;
        }
    }

    if (gb_t > 0.0) {
        float3 gb_n = gb_norm_tex.Load(int3(ipix, 0)).xyz;
        float nlen = length(gb_n);
        float3 wn = (nlen > 1e-5) ? (gb_n / max(nlen, 1e-6)) : float3(0.0, 1.0, 0.0);
        o.scene_norm = float4(wn, 1.0);
        o.scene_depth = float4(gb_t, 0.0, 0.0, 0.0);
        return o;
    }

    o.scene_norm = float4(0.0, 0.0, 0.0, 0.0);
    o.scene_depth = float4(-1.0, 0.0, 0.0, 0.0);
    return o;
}
