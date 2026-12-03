// Resolves full-scene primary world normal and Euclidean ray distance by merging
// the rasterized triangle G-Buffer with analytic room/sphere/box primary rays.

@group(1) @binding(0) var gb_norm_tex: texture_2d<f32>;
@group(1) @binding(1) var gb_depth_tex: texture_2d<f32>;

struct GbufResolveOut {
    @location(0) scene_norm: vec4f,  // xyz = world normal, w = 1.0 when valid hit else 0.0
    @location(1) scene_depth: vec4f, // x = Euclidean ray distance t (-1.0 when sky)
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    let uv = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4f) -> GbufResolveOut {
    let ires = 1.0 / max(U.resolution, vec2f(1.0));
    let aspect = vec2f(U.resolution.x / max(U.resolution.y, 1.0), 1.0);
    let S = max(U.room_scale, 0.25);

    let cam = get_cam_basis();
    let frag_coord = vec2f(pos.x + U.jitter_x, U.resolution.y - pos.y - U.jitter_y);
    let ndc = (frag_coord * ires * 2.0 - 1.0) * aspect;
    let p_dir = normalize(ndc.x * cam.right + ndc.y * cam.up + cam.forward);

    let max_coord = vec2i(max(vec2f(0.0), U.resolution - 1.0));
    let ipix = clamp(vec2i(pos.xy), vec2i(0), max_coord);
    let gb_t = textureLoad(gb_depth_tex, ipix, 0).x;

    if ((U.taa_flags & 32u) == 0u) {
        let max_analytic_t = select(1000000.0 * S, gb_t, gb_t > 0.0);
        let ray_hit = trace_ray_analytic(cam.pos, p_dir, max_analytic_t, U.anim_time, true);
        if (ray_hit.n.x > -15.0) {
            let nlen = length(ray_hit.n);
            let wn = select(vec3f(0.0, 1.0, 0.0), ray_hit.n / max(nlen, 1e-6), nlen > 1e-5);
            return GbufResolveOut(vec4f(wn, 1.0), vec4f(ray_hit.t, 0.0, 0.0, 0.0));
        }
    }

    if (gb_t > 0.0) {
        let gb_n = textureLoad(gb_norm_tex, ipix, 0).xyz;
        let nlen = length(gb_n);
        let wn = select(vec3f(0.0, 1.0, 0.0), gb_n / max(nlen, 1e-6), nlen > 1e-5);
        return GbufResolveOut(vec4f(wn, 1.0), vec4f(gb_t, 0.0, 0.0, 0.0));
    }

    return GbufResolveOut(vec4f(0.0), vec4f(-1.0, 0.0, 0.0, 0.0));
}
