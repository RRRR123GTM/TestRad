// Half-resolution separable edge-preserving bilateral blur for SSAO (depth + normal aware).

@group(1) @binding(0) var ao_in_tex: texture_2d<f32>;
@group(1) @binding(1) var scene_norm_tex: texture_2d<f32>;
@group(1) @binding(2) var scene_depth_tex: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    let uv = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}

fn run_bilateral_blur(pos: vec4f, step_dir: vec2i) -> vec4f {
    let half_dim = vec2i(textureDimensions(ao_in_tex));
    let half_max = max(half_dim - vec2i(1), vec2i(0));
    let full_max = vec2i(max(vec2f(0.0), U.resolution - 1.0));

    let ipix = clamp(vec2i(pos.xy), vec2i(0), half_max);
    let full_ipix = clamp(ipix * 2, vec2i(0), full_max);

    let c_ao = textureLoad(ao_in_tex, ipix, 0).x;
    let c_t = textureLoad(scene_depth_tex, full_ipix, 0).x;
    if (c_t <= 0.0) {
        return vec4f(1.0);
    }

    let c_n4 = textureLoad(scene_norm_tex, full_ipix, 0);
    if (c_n4.w < 0.5) {
        return vec4f(c_ao);
    }
    let c_n = normalize(c_n4.xyz);

    let S = max(U.room_scale, 0.25);
    let sigma_d = max(0.015 * S, c_t * 0.03);
    let inv_2sig2 = 0.5 / (sigma_d * sigma_d);

    var sum_ao = c_ao;
    var sum_w = 1.0;

    for (var k: i32 = -3; k <= 3; k = k + 1) {
        if (k == 0) { continue; }
        let spix = clamp(ipix + step_dir * k, vec2i(0), half_max);
        let s_full = clamp(spix * 2, vec2i(0), full_max);
        let s_t = textureLoad(scene_depth_tex, s_full, 0).x;
        if (s_t <= 0.0) { continue; }
        let s_n4 = textureLoad(scene_norm_tex, s_full, 0);
        if (s_n4.w < 0.5) { continue; }

        let fk = f32(k);
        let w_spatial = exp(-(fk * fk) / 6.0);
        let dt = s_t - c_t;
        let w_depth = exp(-(dt * dt) * inv_2sig2);
        let w_norm = pow(max(dot(c_n, normalize(s_n4.xyz)), 0.0), 16.0);
        let w = w_spatial * w_depth * w_norm;

        sum_ao += textureLoad(ao_in_tex, spix, 0).x * w;
        sum_w += w;
    }

    let ao = clamp(sum_ao / max(sum_w, 1e-5), 0.0, 1.0);
    return vec4f(ao, ao, ao, 1.0);
}

@fragment
fn fs_blur_h(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    return run_bilateral_blur(pos, vec2i(1, 0));
}

@fragment
fn fs_blur_v(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    return run_bilateral_blur(pos, vec2i(0, 1));
}
