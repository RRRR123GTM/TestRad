// Shared rasterized shadow-map sampling helpers for image.wgsl and volumetric.wgsl (@group(2)).

struct ShadowLightGpu {
    slice_start: u32,
    slice_count: u32, // 0 = no shadow, 1 = spot/dir, 6 = omni cube
    light_type: u32,
    pad0: u32,
    origin: vec3f,
    pad1: f32,
}

struct ShadowSliceGpu {
    view_proj: mat4x4f,
    params: vec4f,       // x = depth_bias, y = texel_world_factor, z = inv_shadow_res, w = is_ortho
    dir_to_light: vec4f, // xyz = normalized direction to light (for ortho)
}

@group(2) @binding(0) var<storage, read> SHADOW_LIGHTS: array<ShadowLightGpu>;
@group(2) @binding(1) var<storage, read> SHADOW_SLICES: array<ShadowSliceGpu>;
@group(2) @binding(2) var shadow_tex: texture_depth_2d_array;
@group(2) @binding(3) var shadow_sampler: sampler_comparison;

fn sample_shadow_map(
    shadow_idx: u32,
    world_pos: vec3f,
    n: vec3f,
    rand2: vec2f,
    soft_scale: f32,
    pcf_taps: i32,
) -> f32 {
    if (shadow_idx >= arrayLength(&SHADOW_LIGHTS)) {
        return 1.0;
    }
    let sl = SHADOW_LIGHTS[shadow_idx];
    if (sl.slice_count == 0u) {
        return 1.0;
    }

    var slice_idx = sl.slice_start;
    if (sl.slice_count == 6u) {
        let rel = world_pos - sl.origin;
        let ax = abs(rel.x);
        let ay = abs(rel.y);
        let az = abs(rel.z);
        var face: u32 = 4u;
        if (ax >= ay && ax >= az) {
            face = select(1u, 0u, rel.x >= 0.0);
        } else if (ay >= ax && ay >= az) {
            face = select(3u, 2u, rel.y >= 0.0);
        } else {
            face = select(5u, 4u, rel.z >= 0.0);
        }
        slice_idx = sl.slice_start + face;
    }

    if (slice_idx >= arrayLength(&SHADOW_SLICES)) {
        return 1.0;
    }
    let sd = SHADOW_SLICES[slice_idx];

    let diff_l = sl.origin - world_pos;
    let diff_len = length(diff_l);
    let to_l_persp = select(vec3f(0.0, 1.0, 0.0), diff_l / max(diff_len, 1e-5), diff_len > 1e-5);
    let to_l = select(to_l_persp, sd.dir_to_light.xyz, sd.params.w > 0.5);

    let n_len = length(n);
    var sample_pos = world_pos;
    var slope = 0.0;
    if (n_len > 0.1) {
        let nn = n / n_len;
        let n_dot_l = clamp(dot(nn, to_l), 0.0, 1.0);
        slope = 1.0 - n_dot_l;
        let texel_w = sd.params.y * select(max(diff_len, 0.02), 1.0, sd.params.w > 0.5);
        sample_pos = world_pos + nn * (texel_w * (0.9 + 1.6 * slope));
    }

    let clip = sd.view_proj * vec4f(sample_pos, 1.0);
    if (clip.w <= 1e-5) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }

    let base_uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let cmp_z = clamp(ndc.z - sd.params.x * (1.0 + 1.2 * slope), 0.0, 0.99999);
    let inv_res = sd.params.z;
    let min_uv = vec2f(inv_res * 0.5);
    let max_uv = vec2f(1.0 - inv_res * 0.5);

    if (pcf_taps <= 1) {
        let uvc = clamp(base_uv, min_uv, max_uv);
        return textureSampleCompareLevel(shadow_tex, shadow_sampler, uvc, slice_idx, cmp_z);
    }

    let ang = rand2.x * (2.0 * PI);
    let ca = cos(ang);
    let sa = sin(ang);
    let rad = (1.1 + 1.45 * soft_scale) * inv_res;
    let o0 = vec2f(-0.326, -0.406);
    let o1 = vec2f(-0.840,  0.074);
    let o2 = vec2f( 0.696,  0.457);
    let o3 = vec2f( 0.507, -0.713);
    let r0 = vec2f(o0.x * ca - o0.y * sa, o0.x * sa + o0.y * ca) * rad;
    let r1 = vec2f(o1.x * ca - o1.y * sa, o1.x * sa + o1.y * ca) * rad;
    let r2 = vec2f(o2.x * ca - o2.y * sa, o2.x * sa + o2.y * ca) * rad;
    let r3 = vec2f(o3.x * ca - o3.y * sa, o3.x * sa + o3.y * ca) * rad;

    var sum = 0.0;
    sum += textureSampleCompareLevel(shadow_tex, shadow_sampler, clamp(base_uv + r0, min_uv, max_uv), slice_idx, cmp_z);
    sum += textureSampleCompareLevel(shadow_tex, shadow_sampler, clamp(base_uv + r1, min_uv, max_uv), slice_idx, cmp_z);
    sum += textureSampleCompareLevel(shadow_tex, shadow_sampler, clamp(base_uv + r2, min_uv, max_uv), slice_idx, cmp_z);
    sum += textureSampleCompareLevel(shadow_tex, shadow_sampler, clamp(base_uv + r3, min_uv, max_uv), slice_idx, cmp_z);
    return sum * 0.25;
}
