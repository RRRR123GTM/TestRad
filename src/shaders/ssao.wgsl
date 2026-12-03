// Half-resolution Screen-Space Ambient Occlusion (SSAO) over the full-scene primary G-Buffer.
// Uses stratified world-space hemisphere sampling with spatiotemporal IGN rotation
// and horizon/distance rejection to avoid silhouette halos and curved-mesh acne.

@group(1) @binding(0) var scene_norm_tex: texture_2d<f32>;
@group(1) @binding(1) var scene_depth_tex: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    let uv = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let full_max = vec2i(max(vec2f(0.0), U.resolution - 1.0));
    let half_ipix = vec2i(pos.xy);
    let ipix = clamp(half_ipix * 2, vec2i(0), full_max);
    let full_pos = vec2f(ipix) + 0.5;

    let center_t = textureLoad(scene_depth_tex, ipix, 0).x;
    if (center_t <= 0.0) {
        return vec4f(1.0);
    }

    let norm_s = textureLoad(scene_norm_tex, ipix, 0);
    if (norm_s.w < 0.5) {
        return vec4f(1.0);
    }
    let N = normalize(norm_s.xyz);

    let S = max(U.room_scale, 0.25);
    let ires = 1.0 / max(U.resolution, vec2f(1.0));
    let aspect_x = U.resolution.x / max(U.resolution.y, 1.0);
    let aspect = vec2f(aspect_x, 1.0);
    let cam = get_cam_basis();

    let frag_coord = vec2f(full_pos.x + U.jitter_x, U.resolution.y - full_pos.y - U.jitter_y);
    let ndc = (frag_coord * ires * 2.0 - 1.0) * aspect;
    let p_dir = normalize(ndc.x * cam.right + ndc.y * cam.up + cam.forward);
    let wp = cam.pos + p_dir * center_t;

    let radius = clamp(center_t * 0.13, 0.018 * S, 0.115 * S);
    let taa_on = (U.taa_flags & 1u) != 0u;
    let frame_seed = select(0.0, U.frame_index, taa_on);
    let rand2 = rand2_spatiotemporal(pos.xy, frame_seed);
    let phi_off = rand2.x * (2.0 * PI);

    var n_samples: i32 = 10;
    if (U.quality == 0u) {
        n_samples = 6;
    } else if (U.quality == 2u) {
        n_samples = 14;
    } else if (U.quality >= 3u) {
        n_samples = 20;
    }

    let basis = tbn(N);
    var occ_sum = 0.0;

    for (var k: i32 = 0; k < n_samples; k = k + 1) {
        let jit = fract(rand2.y + f32(k) * 0.6180339887);
        let fk = (f32(k) + jit) / f32(n_samples);
        let cos_t = sqrt(1.0 - fk * 0.88);
        let sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
        let ang = phi_off + f32(k) * 2.39996323;
        let local_d = vec3f(cos(ang) * sin_t, sin(ang) * sin_t, cos_t);
        let sample_d = normalize(local_d * basis);

        let r_frac = 0.14 + 0.86 * fk * fk;
        let sample_wp = wp + N * (0.002 * S) + sample_d * (radius * r_frac);

        let s_rel = sample_wp - cam.pos;
        let s_cz = dot(s_rel, cam.forward);
        if (s_cz <= 1e-4) { continue; }

        let s_ndc_x = (dot(s_rel, cam.right) / s_cz) / aspect_x;
        let s_ndc_y = dot(s_rel, cam.up) / s_cz;
        let s_px = (s_ndc_x * 0.5 + 0.5) * U.resolution.x - U.jitter_x;
        let s_py = (0.5 - s_ndc_y * 0.5) * U.resolution.y - U.jitter_y;
        if (s_px < 0.0 || s_px >= U.resolution.x || s_py < 0.0 || s_py >= U.resolution.y) {
            continue;
        }

        let s_ipix = clamp(vec2i(floor(vec2f(s_px, s_py))), vec2i(0), full_max);
        let occ_t = textureLoad(scene_depth_tex, s_ipix, 0).x;
        if (occ_t <= 0.0) { continue; }

        let occ_fc = vec2f(
            f32(s_ipix.x) + 0.5 + U.jitter_x,
            U.resolution.y - (f32(s_ipix.y) + 0.5) - U.jitter_y,
        );
        let occ_ndc = (occ_fc * ires * 2.0 - 1.0) * aspect;
        let occ_dir = normalize(occ_ndc.x * cam.right + occ_ndc.y * cam.up + cam.forward);
        let occ_wp = cam.pos + occ_dir * occ_t;

        let v_occ = occ_wp - wp;
        let dist_occ = length(v_occ);
        if (dist_occ <= 1e-5 || dist_occ > radius * 1.25) { continue; }

        let cos_h = dot(N, v_occ) / dist_occ;
        let angle_occ = smoothstep(0.12, 0.72, cos_h);
        let dist_falloff = 1.0 - smoothstep(0.12 * radius, 1.25 * radius, dist_occ);
        occ_sum += angle_occ * dist_falloff;
    }

    let occ_frac = clamp(occ_sum / f32(n_samples), 0.0, 1.0);
    let ao_base = clamp(1.0 - occ_frac * 1.25, 0.08, 1.0);
    let strength = max(U.ssao_params.x, 0.0);
    let ao = clamp(1.0 - (1.0 - ao_base) * strength, 0.06, 1.0);
    return vec4f(ao, ao, ao, 1.0);
}
