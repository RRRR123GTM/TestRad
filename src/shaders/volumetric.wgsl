// Half-resolution volumetric single-scattering pass over the resolved primary scene depth.
// Offloads 4x volumetric BVH shadow ray marching out of the full-res image shader.

@group(1) @binding(0) var scene_depth_tex: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    let uv = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}

fn eval_volumetric_raster(
    ro: vec3f,
    rd: vec3f,
    max_ray_t: f32,
    rand_u: f32,
    steps_per_light: i32,
) -> vec4f {
    let density = U.vol_params.x;
    if (density <= 1e-4 || U.light_count == 0u || steps_per_light <= 0) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    let S = max(U.room_scale, 0.25);
    let max_vol_t = min(max_ray_t, max(0.5 * S, U.vol_params.z));
    if (max_vol_t <= 1e-4) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    let sigma_t = density * 0.28 / S;
    let total_trans = exp(-sigma_t * max_vol_t);
    let g = clamp(U.vol_params.y, -0.4, 0.92);
    let vol_gain = (density * U.vol_params.w) / S;

    var inscatter = vec3f(0.0);

    for (var i: u32 = 0u; i < U.light_count; i = i + 1u) {
        let lt = LIGHTS[i];
        if (lt.enabled == 0u || lt.intensity <= 0.0) { continue; }
        let jit = fract(rand_u + f32(i) * 0.381966);

        if (lt.light_type == LIGHT_DIRECTIONAL) {
            let L = -lt.dir;
            let phase = phase_hg(dot(rd, L), g) * (4.0 * PI);
            let dt = max_vol_t / f32(steps_per_light);
            for (var k: i32 = 0; k < steps_per_light; k = k + 1) {
                let t = (f32(k) + jit) * dt;
                let sp = ro + rd * t;
                var vis = 1.0;
                if (lt.cast_shadows != 0u) {
                    vis = sample_shadow_map(1u + i, sp, vec3f(0.0), vec2f(0.5), 0.0, 1);
                    vis *= eval_capsule_shadow(sp, L, 10000.0 * max(S, 1.0), -1);
                }
                inscatter += lt.color * (lt.intensity * 0.28 * phase * exp(-sigma_t * t) * vol_gain * dt * vis);
            }
            continue;
        }

        let shape_pad = select(0.0, lt.shape.x + lt.shape.y, lt.light_type >= LIGHT_RECT);
        let bound_r = lt.range + shape_pad;
        let oc = ro - lt.pos;
        let b_dot = dot(oc, rd);
        let c_val = dot(oc, oc) - bound_r * bound_r;
        let disc = b_dot * b_dot - c_val;
        if (disc <= 0.0) { continue; }
        let sq = sqrt(disc);
        let t_a = max(0.0, -b_dot - sq);
        let t_b = min(max_vol_t, -b_dot + sq);
        if (t_b <= t_a + 1e-4) { continue; }

        let delta = dot(lt.pos - ro, rd);
        let D = max(length(lt.pos - (ro + rd * delta)), 0.015 * S);
        let theta_a = atan2(t_a - delta, D);
        let theta_b = atan2(t_b - delta, D);
        let theta_span = theta_b - theta_a;
        if (theta_span <= 1e-5) { continue; }
        let d_theta = theta_span / f32(steps_per_light);

        let is_oriented = lt.light_type >= LIGHT_RECT;
        var b_mat = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
        if (is_oriented) {
            b_mat = light_basis(lt.dir);
        }

        for (var k: i32 = 0; k < steps_per_light; k = k + 1) {
            let u = (f32(k) + jit) / f32(steps_per_light);
            let theta = theta_a + theta_span * u;
            let t = delta + D * tan(theta);
            let sp = ro + rd * t;

            var target_p = lt.pos;
            var emit_w = 1.0;
            var rect_uv = vec2f(0.5);

            if (lt.light_type == LIGHT_RECT) {
                let rel = sp - lt.pos;
                let lx = clamp(dot(rel, b_mat[0]), -lt.shape.x, lt.shape.x);
                let ly = clamp(dot(rel, b_mat[1]), -lt.shape.y, lt.shape.y);
                target_p = lt.pos + b_mat[0] * lx + b_mat[1] * ly;
                rect_uv = vec2f(lx / max(2.0 * lt.shape.x, 1e-4) + 0.5, 0.5 - ly / max(2.0 * lt.shape.y, 1e-4));
            } else if (lt.light_type == LIGHT_TORUS) {
                let rel = sp - lt.pos;
                let px = dot(rel, b_mat[0]);
                let py = dot(rel, b_mat[1]);
                let plen = length(vec2f(px, py));
                let r_dir = select(b_mat[0], (b_mat[0] * px + b_mat[1] * py) / plen, plen > 1e-5);
                target_p = lt.pos + r_dir * lt.shape.x;
            } else if (lt.light_type == LIGHT_TUBE) {
                let proj = clamp(dot(sp - lt.pos, b_mat[0]), -lt.shape.x, lt.shape.x);
                target_p = lt.pos + b_mat[0] * proj;
            }

            let to_l = target_p - sp;
            let dist2 = dot(to_l, to_l);
            if (dist2 < 1e-7 || dist2 > lt.range * lt.range) { continue; }
            let dist = sqrt(dist2);
            let L = to_l / dist;

            var proj_col = vec3f(1.0);
            if (lt.light_type == LIGHT_SPOT) {
                let cos_theta = dot(-L, lt.dir);
                emit_w = smoothstep(lt.cos_outer, lt.cos_inner, cos_theta);
                if (emit_w <= 0.0) { continue; }
                proj_col = eval_spot_projector(lt, sp);
            } else if (lt.light_type == LIGHT_RECT) {
                let emit_cos = dot(b_mat[2], -L);
                emit_w = select(max(0.0, emit_cos), abs(emit_cos), lt.shape.z > 0.5);
                if (emit_w <= 1e-4) { continue; }
                emit_w *= clamp(0.75 + 1.35 * sqrt(lt.shape.x * lt.shape.y) / S, 0.75, 2.2);
                proj_col = eval_rect_texture(lt, rect_uv, clamp(dist / max(lt.range * 1.4, 1e-4), 0.02, 0.25));
            } else if (lt.light_type == LIGHT_TUBE) {
                emit_w = clamp(0.8 + lt.shape.x / S, 0.8, 2.0);
            }

            var vis = 1.0;
            if (lt.cast_shadows != 0u) {
                vis = sample_shadow_map(1u + i, sp, vec3f(0.0), vec2f(0.5), 0.0, 1);
                if (vis <= 0.001) { continue; }
                vis *= eval_capsule_shadow(sp, L, max(0.001, dist - 0.004 * S), -1);
                if (vis <= 0.001) { continue; }
            }

            let ratio = dist / lt.range;
            let win = max(0.0, 1.0 - ratio * ratio);
            let atten = (win * win) / (dist2 + 0.04);
            let cos_c = max(cos(theta), 1e-3);
            let step_dt = (D / (cos_c * cos_c)) * d_theta;
            let phase = phase_hg(dot(rd, L), g) * (4.0 * PI);

            inscatter += lt.color * proj_col * (lt.intensity * 0.42 * emit_w * atten * phase * exp(-sigma_t * t) * vol_gain * step_dt * vis);
        }
    }

    return vec4f(inscatter, total_trans);
}

@fragment
fn fs_main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let full_max = vec2i(max(vec2f(0.0), U.resolution - 1.0));
    let full_ipix = clamp(vec2i(pos.xy) * 2, vec2i(0), full_max);
    let full_pos = vec2f(full_ipix) + 0.5;

    let S = max(U.room_scale, 0.25);
    let ires = 1.0 / max(U.resolution, vec2f(1.0));
    let aspect = vec2f(U.resolution.x / max(U.resolution.y, 1.0), 1.0);
    let cam = get_cam_basis();

    let frag_coord = vec2f(full_pos.x + U.jitter_x, U.resolution.y - full_pos.y - U.jitter_y);
    let ndc = (frag_coord * ires * 2.0 - 1.0) * aspect;
    let p_dir = normalize(ndc.x * cam.right + ndc.y * cam.up + cam.forward);

    let raster_only = (U.taa_flags & 32u) != 0u;
    let scene_t = textureLoad(scene_depth_tex, full_ipix, 0).x;
    var prim_t = select(1000000.0 * S, scene_t, scene_t > 0.0);
    if (!raster_only) {
        let fix_hit = trace_light_fixtures(cam.pos, p_dir, prim_t);
        if (fix_hit.n.x > -15.0) {
            prim_t = fix_hit.t;
        }
    }

    let taa_on = (U.taa_flags & 1u) != 0u;
    let rand_u = select(0.5, ign_noise(pos.xy, U.frame_index), taa_on);

    var vol_steps: i32 = 16;
    if (U.quality == 0u) {
        vol_steps = 10;
    } else if (U.quality == 2u) {
        vol_steps = 22;
    } else if (U.quality >= 3u) {
        vol_steps = 28;
    }

    if (raster_only) {
        return eval_volumetric_raster(cam.pos, p_dir, prim_t, rand_u, vol_steps);
    }
    return eval_volumetric_opt(cam.pos, p_dir, prim_t, rand_u, vol_steps, true, true);
}
