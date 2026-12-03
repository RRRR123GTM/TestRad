// Temporal Anti-Aliasing & Variance-Clamped Accumulation + ACES Tonemap + Debug Bounds Overlay.

@group(1) @binding(0) var curr_tex: texture_2d<f32>;
@group(1) @binding(1) var hist_tex: texture_2d<f32>;
@group(1) @binding(2) var bilin: sampler;

struct TaaOut {
    @location(0) display: vec4f,
    @location(1) history: vec4f,
}

fn luma_hdr(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn compress_hdr(c: vec3f) -> vec3f {
    let x = max(c, vec3f(0.0));
    return x / (1.0 + luma_hdr(x));
}

fn uncompress_hdr(c: vec3f) -> vec3f {
    let x = max(c, vec3f(0.0));
    return x / max(1.0 - luma_hdr(x), 0.02);
}

fn debug_box_hit_contrib(
    hp: vec3f,
    t_h: f32,
    bmin: vec3f,
    bmax: vec3f,
    scene_t: f32,
    S: f32,
    edge_col: vec3f,
    draw_grid: bool,
) -> vec4f {
    let de = min(abs(hp - bmin), abs(bmax - hp));
    let min_de = min(de.x, min(de.y, de.z));
    let max_de = max(de.x, max(de.y, de.z));
    let edge_d = de.x + de.y + de.z - min_de - max_de;

    let px_w = t_h * (2.6 / max(U.resolution.y, 1.0));
    let edge_a = 1.0 - smoothstep(px_w * 0.45, px_w * 1.15, edge_d);

    var grid_a = 0.0;
    if (draw_grid) {
        let span = max(bmax - bmin, vec3f(1e-4));
        let u_norm = clamp((hp - bmin) / span, vec3f(0.0), vec3f(1.0));
        let steps = vec3f(f32(GRID_X - 1u), f32(GRID_Y - 1u), f32(GRID_Z - 1u));
        let step_w = span / steps;
        let gx = abs(fract(u_norm.x * steps.x + 0.5) - 0.5) * step_w.x;
        let gy = abs(fract(u_norm.y * steps.y + 0.5) - 0.5) * step_w.y;
        let gz = abs(fract(u_norm.z * steps.z + 0.5) - 0.5) * step_w.z;
        var grid_d = min(gx, gy);
        if (de.x <= de.y && de.x <= de.z) {
            grid_d = min(gy, gz);
        } else if (de.y <= de.z) {
            grid_d = min(gx, gz);
        }
        let gpx = t_h * (1.5 / max(U.resolution.y, 1.0));
        grid_a = 1.0 - smoothstep(gpx * 0.35, gpx * 1.0, grid_d);
    }

    let occluded = t_h > scene_t + 0.004 * S;
    let dash_coord = (hp.x + hp.y + hp.z) / max(0.035 * S, 1e-4);
    let dash = select(1.0, step(0.45, fract(dash_coord)), occluded);
    let occ_mul = select(1.0, 0.32, occluded);

    var a = max(edge_a * 0.94, grid_a * 0.24) * dash * occ_mul;
    if (!occluded && draw_grid) {
        a = max(a, 0.03);
    }
    let tint = select(edge_col, edge_col * 0.85 + vec3f(0.15), edge_a > 0.3);
    return vec4f(tint, clamp(a, 0.0, 0.96));
}

fn overlay_cascade_bounds(
    col_in: vec3f,
    p_pos: vec3f,
    p_dir: vec3f,
    scene_t: f32,
    S: f32,
) -> vec3f {
    let w0 = U.wall_min.xyz;
    let w1 = U.wall_max.xyz;
    let env_min = w0 * S;
    let env_max = w1 * S;
    let gmin = U.rad_min.xyz;
    let gmax = max(U.rad_max.xyz, gmin + vec3f(0.05 * S));

    let idir = safe_inv(p_dir);

    let e1 = (env_min - p_pos) * idir;
    let e2 = (env_max - p_pos) * idir;
    let emin_v = min(e1, e2);
    let emax_v = max(e1, e2);
    let env_near = max(max(emin_v.x, emin_v.y), emin_v.z);
    let env_far = min(min(emax_v.x, emax_v.y), emax_v.z);

    let g1 = (gmin - p_pos) * idir;
    let g2 = (gmax - p_pos) * idir;
    let gmin_v = min(g1, g2);
    let gmax_v = max(g1, g2);
    let probe_near = max(max(gmin_v.x, gmin_v.y), gmin_v.z);
    let probe_far = min(min(gmax_v.x, gmax_v.y), gmax_v.z);

    let has_room = U.show_room != 0u;
    let env_col = vec3f(1.0, 0.72, 0.18);
    let probe_col = vec3f(0.15, 0.88, 1.0);

    var ht: array<f32, 4>;
    var hc: array<vec4f, 4>;
    var n_hits: u32 = 0u;

    if (has_room && env_far >= env_near && env_far > 0.001) {
        ht[n_hits] = env_far;
        hc[n_hits] = debug_box_hit_contrib(p_pos + p_dir * env_far, env_far, env_min, env_max, scene_t, S, env_col, false);
        n_hits += 1u;
    }
    if (has_room && env_far >= env_near && env_near > 0.001 && abs(env_far - env_near) > 1e-4) {
        ht[n_hits] = env_near;
        hc[n_hits] = debug_box_hit_contrib(p_pos + p_dir * env_near, env_near, env_min, env_max, scene_t, S, env_col, false);
        n_hits += 1u;
    }
    if (probe_far >= probe_near && probe_far > 0.001) {
        ht[n_hits] = probe_far;
        hc[n_hits] = debug_box_hit_contrib(p_pos + p_dir * probe_far, probe_far, gmin, gmax, scene_t, S, probe_col, true);
        n_hits += 1u;
    }
    if (probe_far >= probe_near && probe_near > 0.001 && abs(probe_far - probe_near) > 1e-4) {
        ht[n_hits] = probe_near;
        hc[n_hits] = debug_box_hit_contrib(p_pos + p_dir * probe_near, probe_near, gmin, gmax, scene_t, S, probe_col, true);
        n_hits += 1u;
    }

    for (var i: u32 = 0u; i < n_hits; i += 1u) {
        for (var j: u32 = i + 1u; j < n_hits; j += 1u) {
            if (ht[j] > ht[i]) {
                let tmp_t = ht[i];
                ht[i] = ht[j];
                ht[j] = tmp_t;
                let tmp_c = hc[i];
                hc[i] = hc[j];
                hc[j] = tmp_c;
            }
        }
    }

    var out = col_in;
    for (var i: u32 = 0u; i < n_hits; i += 1u) {
        out = mix(out, hc[i].xyz, hc[i].w);
    }
    return out;
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    let uv = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4f) -> TaaOut {
    let ires = 1.0 / U.resolution;
    let aspect = vec2f(U.resolution.x / U.resolution.y, 1.0);
    let S = max(U.room_scale, 0.25);

    let max_coord = vec2i(max(vec2f(0.0), U.resolution - 1.0));
    let ipix = clamp(vec2i(pos.xy), vec2i(0), max_coord);
    let curr = textureLoad(curr_tex, ipix, 0);
    let curr_c = max(curr.xyz, vec3f(0.0));
    let curr_t = curr.w;

    // Reconstruct unjittered pixel-center ray so stationary TAA history samples exact pixel centers
    let u_frag = vec2f(pos.x, U.resolution.y - pos.y);
    var p_pos: vec3f;
    var p_dir: vec3f;
    var prev_pos: vec3f;
    var prev_right: vec3f;
    var prev_up: vec3f;
    var prev_forward: vec3f;

    if (U.camera_mode > 0.5) {
        let nt = CYCLETIME_OFFSET + U.anim_time * ICYCLETIME;
        let cycle_time = (nt - CYCLETIME_OFFSET) * 2.0;
        p_pos = vec3f(0.5, 0.2, 0.2 + (cos(cycle_time) * 0.5 + 0.5) * 0.6) * S;
        let sun_a = nt * 2.4;
        let p_eye_target = vec3f(sin(sun_a) * 0.5 + 0.5, 0.1, cos(sun_a) * 0.5 + 0.5) * S;
        let p_eye = normalize(p_eye_target - p_pos);
        p_dir = normalize(vec3f((u_frag * ires * 2.0 - 1.0) * aspect, 1.0) * tbn(p_eye));

        let p_nt = CYCLETIME_OFFSET + U.rad_min.w * ICYCLETIME;
        let p_ct = (p_nt - CYCLETIME_OFFSET) * 2.0;
        prev_pos = vec3f(0.5, 0.2, 0.2 + (cos(p_ct) * 0.5 + 0.5) * 0.6) * S;
        let p_sa = p_nt * 2.4;
        let p_tgt = vec3f(sin(p_sa) * 0.5 + 0.5, 0.1, cos(p_sa) * 0.5 + 0.5) * S;
        prev_forward = normalize(p_tgt - prev_pos);
        let ptbn = tbn(prev_forward);
        // Columns of tbn(n) were rows (nb, nt, n), so basis vectors are rows:
        prev_right = vec3f(ptbn[0].x, ptbn[1].x, ptbn[2].x);
        prev_up = vec3f(ptbn[0].y, ptbn[1].y, ptbn[2].y);
    } else {
        p_pos = U.cam_pos;
        let ndc = (u_frag * ires * 2.0 - 1.0) * aspect;
        p_dir = normalize(ndc.x * U.cam_right + ndc.y * U.cam_up + U.cam_forward);

        prev_pos = U.prev_cam_pos;
        prev_right = U.prev_cam_right;
        prev_up = U.prev_cam_up;
        prev_forward = U.prev_cam_forward;
    }

    var blended = curr_c;
    let taa_on = (U.taa_flags & 1u) != 0u;
    if (taa_on && U.rad_max.w > 0.5) {
        var rel: vec3f;
        if (curr_t > 0.0) {
            rel = (p_pos + p_dir * curr_t) - prev_pos;
        } else {
            rel = p_dir;
        }
        let pz = dot(rel, prev_forward);
        if (pz > 1e-4) {
            let px = dot(rel, prev_right) / pz;
            let py = dot(rel, prev_up) / pz;
            let prev_ndc = vec2f(px, py) / aspect;
            let prev_uv = vec2f(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);

            if (prev_uv.x >= 0.001 && prev_uv.x <= 0.999 && prev_uv.y >= 0.001 && prev_uv.y <= 0.999) {
                var m1 = vec3f(0.0);
                var m2 = vec3f(0.0);
                for (var dy: i32 = -1; dy <= 1; dy += 1) {
                    for (var dx: i32 = -1; dx <= 1; dx += 1) {
                        let sc = clamp(ipix + vec2i(dx, dy), vec2i(0), max_coord);
                        let c_s = compress_hdr(textureLoad(curr_tex, sc, 0).xyz);
                        m1 += c_s;
                        m2 += c_s * c_s;
                    }
                }
                let mu = m1 / 9.0;
                let sigma = sqrt(max(m2 / 9.0 - mu * mu, vec3f(0.0)));
                let box_min = mu - sigma * 1.35;
                let box_max = mu + sigma * 1.35;

                let hist = textureSampleLevel(hist_tex, bilin, prev_uv, 0.0);
                let hist_comp = clamp(compress_hdr(hist.xyz), box_min, box_max);
                let curr_comp = compress_hdr(curr_c);

                let expected_prev_t = length(rel);
                let depth_ok = (curr_t < 0.0 && hist.w < 0.0) ||
                               (curr_t > 0.0 && hist.w > 0.0 && abs(hist.w - expected_prev_t) <= max(0.03 * S, 0.05 * expected_prev_t));
                let alpha = select(0.55, clamp(U.taa_blend, 0.05, 1.0), depth_ok);
                blended = uncompress_hdr(mix(hist_comp, curr_comp, alpha));
            }
        }
    }

    var out_col = aces_film(max(vec3f(0.0), blended));
    if (U.wall_max.w > 0.5) {
        let scene_t = select(1e30, curr_t, curr_t > 0.0);
        out_col = overlay_cascade_bounds(out_col, p_pos, p_dir, scene_t, S);
    }

    // FINAL_DISPLAY_ENCODE
    let display_col = out_col;
    return TaaOut(vec4f(display_col, 1.0), vec4f(blended, curr_t));
}
