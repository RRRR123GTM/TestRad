#include "common.hlsli"

cbuffer CascadeCB : register(b0, space1) {
    uint C_cascade;
    uint3 C_pad;
};

RWTexture2D<float4> out_tex : register(u0, space1);
Texture2D<float4> parent_tex : register(t0, space1);
Texture2D<float4> prev_c0_tex : register(t1, space1);
Texture2D<float4> prev_wall_c0_tex : register(t2, space1);

static const float2 ATLAS_SIZE = float2(1280.0, 256.0);

float4 load_parent(float2 uv) {
    return parent_tex.Load(int3(int2(uv), 0));
}

float4 sample_prev_c0(float2 uv) {
    return prev_c0_tex.SampleLevel(bilin, uv / ATLAS_SIZE, 0.0);
}

float3 prev_c0_irradiance(float2 hit_uv, float2 hit_uvo, float2 hit_res) {
    float2 suv = clamp(hit_uv * 128.0, float2(0.5, 0.5), hit_res * 0.5 - 0.5) + hit_uvo;
    return sample_prev_c0(suv).xyz +
           sample_prev_c0(suv + float2(hit_res.x * 0.5, 0.0)).xyz +
           sample_prev_c0(suv + float2(0.0, hit_res.y * 0.5)).xyz +
           sample_prev_c0(suv + hit_res * 0.5).xyz;
}

float4 prev_wall_c0_irradiance(float3 world_hit_pos, float3 wn, MeshGpu m) {
    uint base_1based = uint(round(m.pbr_params.w));
    if (base_1based == 0u) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    float3 lp = rot_y_vec(world_hit_pos - m.pos, -m.rot_y);
    if (is_wall_inner_reveal(lp, wn, m)) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    float3 fuv = box_face_uv_from_local(lp, m.dims);
    uint tile_slot = (base_1based - 1u) + uint(clamp(fuv.z + 0.5, 0.0, 5.0));
    float col_idx = float(tile_slot % WALL_ATLAS_COLS);
    float row_idx = float(tile_slot / WALL_ATLAS_COLS);
    float2 tile_origin = float2(col_idx, row_idx) * float(WALL_TILE_SIZE);
    float2 wall_atlas_size = float2(WALL_ATLAS_W, WALL_ATLAS_H);
    float half_t = float(WALL_TILE_SIZE) * 0.5;
    float2 suv = clamp(fuv.xy * half_t, float2(0.5, 0.5), float2(half_t - 0.5, half_t - 0.5)) + tile_origin;
    float3 irrad = prev_wall_c0_tex.SampleLevel(bilin, suv / wall_atlas_size, 0.0).xyz +
                   prev_wall_c0_tex.SampleLevel(bilin, (suv + float2(half_t, 0.0)) / wall_atlas_size, 0.0).xyz +
                   prev_wall_c0_tex.SampleLevel(bilin, (suv + float2(0.0, half_t)) / wall_atlas_size, 0.0).xyz +
                   prev_wall_c0_tex.SampleLevel(bilin, (suv + float2(half_t, half_t)) / wall_atlas_size, 0.0).xyz;
    return float4(irrad, 1.0);
}

float3 sample_prev_c0_at_point(float3 p, float3 n) {
    float3 w0 = U_wall_min.xyz;
    float3 w1 = U_wall_max.xyz;
    if (p.x < w0.x || p.x > w1.x || p.y < w0.y || p.y > w1.y || p.z < w0.z || p.z > w1.z) {
        float3 env = ((U_taa_flags & 64u) != 0u) ? sample_ibl_env(n, 0.65) : get_sky_light(n);
        return (U_scene < 0.5 || U_show_room == 0u) ? (env * 0.45) : float3(0.0, 0.0, 0.0);
    }
    float3 ws = max(w1 - w0, float3(0.1, 0.08, 0.1));
    float3 pr = clamp((p - w0) / ws, float3(0.02, 0.02, 0.02), float3(0.98, 0.98, 0.98));
    float3 cp = float3(pr.x, pr.y * 0.5, pr.z);
    float3 acc = float3(0.0, 0.0, 0.0);
    float wsum = 0.0;

    float w_floor = max(0.0, -n.y);
    if (w_floor > 0.01) {
        acc += prev_c0_irradiance(cp.xz, float2(0.0, 0.0), float2(256.0, 256.0)) * surf_mat(0) * w_floor;
        wsum += w_floor;
    }
    float w_ceil = max(0.0, n.y);
    if (w_ceil > 0.01) {
        acc += prev_c0_irradiance(cp.xz, float2(256.0, 0.0), float2(256.0, 256.0)) * surf_mat(1) * w_ceil;
        wsum += w_ceil;
    }
    float w_xm = max(0.0, -n.x);
    if (w_xm > 0.01) {
        acc += prev_c0_irradiance(cp.yz, float2(512.0, 0.0), float2(128.0, 256.0)) * surf_mat(2) * w_xm;
        wsum += w_xm;
    }
    float w_xp = max(0.0, n.x);
    if (w_xp > 0.01) {
        acc += prev_c0_irradiance(cp.yz, float2(640.0, 0.0), float2(128.0, 256.0)) * surf_mat(3) * w_xp;
        wsum += w_xp;
    }
    float w_zm = max(0.0, -n.z);
    if (w_zm > 0.01) {
        acc += prev_c0_irradiance(cp.yx, float2(768.0, 0.0), float2(128.0, 256.0)) * surf_mat(4) * w_zm;
        wsum += w_zm;
    }
    float w_zp = max(0.0, n.z);
    if (w_zp > 0.01) {
        acc += prev_c0_irradiance(cp.yx, float2(896.0, 0.0), float2(128.0, 256.0)) * surf_mat(5) * w_zp;
        wsum += w_zp;
    }
    return acc / max(wsum, 0.001);
}

struct Surface {
    float3 tan;
    float3 bit;
    float3 nor;
    float3 pos;
    float2 res;
    float2 span;
    float  x0;
};

Surface make_surface(float3 tan, float3 bit, float3 nor, float3 pos, float2 res, float2 span, float x0) {
    Surface s;
    s.tan = tan;
    s.bit = bit;
    s.nor = nor;
    s.pos = pos;
    s.res = res;
    s.span = span;
    s.x0 = x0;
    return s;
}

Surface surface_at(float x) {
    float3 w0 = U_wall_min.xyz;
    float3 w1 = U_wall_max.xyz;
    float3 ws = max(w1 - w0, float3(0.1, 0.08, 0.1));
    float iz = U_wall_min.w;
    float iz0 = iz - 0.03 - 1.0 / 256.0;
    float iz1 = iz + 0.03 - 1.0 / 256.0;

    if (x < 256.0) {
        return make_surface(float3(1.0, 0.0, 0.0), float3(0.0, 0.0, 1.0), float3(0.0, 1.0, 0.0), w0, float2(256.0, 256.0), ws.xz, 0.0);
    } else if (x < 512.0) {
        return make_surface(float3(1.0, 0.0, 0.0), float3(0.0, 0.0, 1.0), float3(0.0, -1.0, 0.0), float3(w0.x, w1.y, w0.z), float2(256.0, 256.0), ws.xz, 256.0);
    } else if (x < 640.0) {
        return make_surface(float3(0.0, 1.0, 0.0), float3(0.0, 0.0, 1.0), float3(1.0, 0.0, 0.0), w0, float2(128.0, 256.0), float2(ws.y * 2.0, ws.z), 512.0);
    } else if (x < 768.0) {
        return make_surface(float3(0.0, 1.0, 0.0), float3(0.0, 0.0, 1.0), float3(-1.0, 0.0, 0.0), float3(w1.x, w0.y, w0.z), float2(128.0, 256.0), float2(ws.y * 2.0, ws.z), 640.0);
    } else if (x < 896.0) {
        return make_surface(float3(0.0, 1.0, 0.0), float3(1.0, 0.0, 0.0), float3(0.0, 0.0, 1.0), w0, float2(128.0, 256.0), float2(ws.y * 2.0, ws.x), 768.0);
    } else if (x < 1024.0) {
        return make_surface(float3(0.0, 1.0, 0.0), float3(1.0, 0.0, 0.0), float3(0.0, 0.0, -1.0), float3(w0.x, w0.y, w1.z), float2(128.0, 256.0), float2(ws.y * 2.0, ws.x), 896.0);
    } else if (x < 1152.0) {
        return make_surface(float3(0.0, 1.0, 0.0), float3(1.0, 0.0, 0.0), float3(0.0, 0.0, -1.0), float3(w0.x, w0.y, iz0), float2(128.0, 256.0), float2(ws.y * 2.0, ws.x), 1024.0);
    }
    return make_surface(float3(0.0, 1.0, 0.0), float3(1.0, 0.0, 0.0), float3(0.0, 0.0, 1.0), float3(w0.x, w0.y, iz1), float2(128.0, 256.0), float2(ws.y * 2.0, ws.x), 1152.0);
}

float4 weighted_sample(
    float2 luvo, float2 luvd, float2 luvp, float2 uvo, float3 probe_pos,
    float3 g_tan, float3 g_bit, float3 g_pos, float2 g_span, float l_probe_size, float room_scale
) {
    float3 last_probe_pos = g_pos * room_scale +
                            g_tan * (luvp.x * l_probe_size * room_scale * g_span.x / 256.0) +
                            g_bit * (luvp.y * l_probe_size * room_scale * g_span.y / 256.0);
    float3 rel_vec = probe_pos - last_probe_pos;
    float theta = (l_probe_size * 0.5 - 0.5) / (l_probe_size * 0.5) * PI * 0.5;
    float phi = atan2(-dot(rel_vec, g_tan), -dot(rel_vec, g_bit));
    float phi_i = floor((phi / PI * 0.5 + 0.5) * (4.0 + 8.0 * (l_probe_size * 0.5 - 1.0))) + 0.5;
    float2 phi_uv;
    float phi_len = l_probe_size - 1.0;
    if (phi_i < phi_len) {
        phi_uv = float2(l_probe_size - 0.5, l_probe_size - phi_i);
    } else if (phi_i < phi_len * 2.0) {
        phi_uv = float2(l_probe_size - (phi_i - phi_len), 0.5);
    } else if (phi_i < phi_len * 3.0) {
        phi_uv = float2(0.5, phi_i - phi_len * 2.0);
    } else {
        phi_uv = float2(phi_i - phi_len * 3.0, l_probe_size - 0.5);
    }
    float l_probe_ray_dist = load_parent(luvo + floor(phi_uv) * uvo + luvp).w;
    if (l_probe_ray_dist < -0.5 || length(rel_vec) < l_probe_ray_dist * cos(PI * 0.5 - theta) + 0.01 * room_scale) {
        float2 luv = luvo + luvd + clamp(luvp, float2(0.5, 0.5), uvo - 0.5);
        return float4(load_parent(luv).xyz + load_parent(luv + float2(uvo.x, 0.0)).xyz +
                      load_parent(luv + float2(0.0, uvo.y)).xyz + load_parent(luv + uvo).xyz, 1.0);
    }
    return float4(0.0, 0.0, 0.0, 0.0);
}

uint studio_face_mask_idx(float x) {
    if (x < 256.0) { return 0u; }
    if (x < 512.0) { return 1u; }
    if (x < 640.0) { return 2u; }
    if (x < 768.0) { return 3u; }
    if (x < 896.0) { return 4u; }
    if (x < 1024.0) { return 5u; }
    return 6u;
}

[numthreads(8, 8, 1)]
void cascade_main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 1280u || gid.y >= 256u) {
        return;
    }
    float2 UV = float2(gid.xy) + 0.5;
    if (U_show_room == 0u || !studio_face_visible(studio_face_mask_idx(UV.x))) {
        out_tex[gid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float S = max(U_room_scale, 0.25);
    Surface s = surface_at(UV.x);
    float2 mod_uv = float2(UV.x - s.x0, UV.y);

    float probe_cascade = float(C_cascade);
    float probe_size = exp2(probe_cascade + 1.0);
    float2 probe_positions = s.res / probe_size;

    float3 probe_pos = s.pos * S +
                       fmod(mod_uv.x, probe_positions.x) * (probe_size * S * s.span.x / 256.0) * s.tan +
                       fmod(mod_uv.y, probe_positions.y) * (probe_size * S * s.span.y / 256.0) * s.bit;
    float2 probe_uv = floor(mod_uv / probe_positions) + 0.5;
    float2 probe_rel = probe_uv - probe_size * 0.5;
    float probe_thetai = max(abs(probe_rel.x), abs(probe_rel.y));
    float probe_theta = probe_thetai / probe_size * PI_TYPO;

    float probe_phi = 0.0;
    if (probe_rel.x + 0.5 > probe_thetai && probe_rel.y - 0.5 > -probe_thetai) {
        probe_phi = probe_rel.x - probe_rel.y;
    } else if (probe_rel.y - 0.5 < -probe_thetai && probe_rel.x - 0.5 > -probe_thetai) {
        probe_phi = probe_thetai * 2.0 - probe_rel.y - probe_rel.x;
    } else if (probe_rel.x - 0.5 < -probe_thetai && probe_rel.y + 0.5 < probe_thetai) {
        probe_phi = probe_thetai * 4.0 - probe_rel.x + probe_rel.y;
    } else if (probe_rel.y + 0.5 > probe_thetai && probe_rel.x + 0.5 < probe_thetai) {
        probe_phi = probe_thetai * 8.0 - (probe_rel.y - probe_rel.x);
    }
    probe_phi = probe_phi * PI * 2.0 / (4.0 + 8.0 * floor(probe_thetai));

    float3 local_dir = float3(float2(sin(probe_phi), cos(probe_phi)) * sin(probe_theta), cos(probe_theta));
    float3 probe_dir = local_dir.x * s.tan + local_dir.y * s.bit + local_dir.z * s.nor;

    float max_span = max(s.span.x, s.span.y);
    float t_interval = ((1.0 / 64.0) * probe_size * 2.0) * S * max(1.0, max_span);
    if (probe_cascade > 4.5) {
        t_interval = 10000.0 * S;
    }
    bool do_lights = (U_quality >= 2u) || (U_quality == 1u && C_cascade <= 3u) || (C_cascade <= 2u);

    float4 output = float4(0.0, 0.0, 0.0, 0.0);
    float3 ray_origin = probe_pos + s.nor * (0.001 * S);
    Hit ray_hit = trace_ray(ray_origin, probe_dir, t_interval, U_anim_time, false);
    if (ray_hit.n.x > -1.5) {
        output.w = ray_hit.t;
        if (ray_hit.mat_type == MAT_MIRROR) {
            // Reflective: nothing
        } else if (ray_hit.mat_type == MAT_EMISSIVE) {
            output = float4(output.xyz + ray_hit.c, output.w);
        } else if (ray_hit.mat_type == MAT_OBJECT_DIFFUSE) {
            if (dot(ray_hit.n, probe_dir) < 0.0) {
                float3 s_nor = ray_hit.n;
                float3 hp = ray_origin + probe_dir * ray_hit.t;
                float3 s_pos = hp + s_nor * (0.0015 * min(S, 2.0));
                float3 col = float3(0.0, 0.0, 0.0);
                bool sampled_wall = false;
                int hit_mi = int(round(ray_hit.uvo.x));
                if (hit_mi >= 0 && hit_mi < int(U_mesh_count)) {
                    MeshGpu hm = MESHES[uint(hit_mi)];
                    if (hm.mesh_type == 2u && hm.pbr_params.w > 0.5) {
                        float4 wa_prev = prev_wall_c0_irradiance(hp, s_nor, hm);
                        if (wa_prev.w > 0.5) {
                            col = wa_prev.xyz;
                            sampled_wall = true;
                        }
                    }
                }
                if (!sampled_wall) {
                    col = sample_prev_c0_at_point(s_pos / S, s_nor);
                }
                if (do_lights) {
                    col += eval_lights(s_pos, s_nor, false);
                }
                float3 diffuse_albedo = ray_hit.c * (1.0 - ray_hit.pbr.x);
                output = float4(col * diffuse_albedo + ray_hit.emissive_c, output.w);
            }
        } else {
            if (dot(ray_hit.n, probe_dir) < 0.0) {
                float3 col = prev_c0_irradiance(ray_hit.uv, ray_hit.uvo, ray_hit.res);
                float3 s_nor = ray_hit.n;
                float3 s_pos = ray_origin + probe_dir * ray_hit.t + s_nor * (0.001 * S);
                if (do_lights) {
                    col += eval_lights(s_pos, s_nor, false);
                }
                output = float4(col * ray_hit.c, output.w);
            }
        }
    } else {
        float3 env = ((U_taa_flags & 64u) != 0u) ? sample_ibl_env(probe_dir, 0.55) : get_sky_light(probe_dir);
        output = float4(env, -1.0);
    }

    float3 rgb = output.xyz * (cos(probe_theta - PI / probe_size) - cos(probe_theta + PI / probe_size)) /
                 (4.0 + 8.0 * floor(probe_thetai));
    rgb *= cos(probe_theta);

    if (C_cascade < 5u) {
        float interp_min_dist = ((1.0 / 256.0) * probe_size * 1.5) * S * max(1.0, max_span);
        float interp_max_interval = interp_min_dist;
        if (C_cascade == 0u) {
            interp_min_dist = 0.0;
            interp_max_interval *= 2.0;
        }
        float l = 1.0 - clamp((ray_hit.t - interp_min_dist) / interp_max_interval, 0.0, 1.0);

        float2 uvo = probe_positions * 0.5;
        float2 lp_uv_origin = float2(s.x0, 0.0);
        float2 lp_uv_dirs = floor(mod_uv / probe_positions) * probe_positions;
        float2 lp_uv_pos = clamp(fmod(mod_uv, probe_positions) * 0.5, float2(0.5, 0.5), uvo - 0.5);
        float2 f_puv = frac(lp_uv_pos - 0.5);
        float2 fl_puv = floor(lp_uv_pos - 0.5) + 0.5;

        float4 s0 = weighted_sample(lp_uv_origin, lp_uv_dirs, fl_puv, uvo, probe_pos, s.tan, s.bit, s.pos, s.span, probe_size * 2.0, S);
        float4 s1 = weighted_sample(lp_uv_origin, lp_uv_dirs, fl_puv + float2(1.0, 0.0), uvo, probe_pos, s.tan, s.bit, s.pos, s.span, probe_size * 2.0, S);
        float4 s2 = weighted_sample(lp_uv_origin, lp_uv_dirs, fl_puv + float2(0.0, 1.0), uvo, probe_pos, s.tan, s.bit, s.pos, s.span, probe_size * 2.0, S);
        float4 s3 = weighted_sample(lp_uv_origin, lp_uv_dirs, fl_puv + float2(1.0, 1.0), uvo, probe_pos, s.tan, s.bit, s.pos, s.span, probe_size * 2.0, S);

        float3 last_output = lerp(lerp(s0.xyz, s1.xyz, f_puv.x), lerp(s2.xyz, s3.xyz, f_puv.x), f_puv.y) /
                             max(0.01, lerp(lerp(s0.w, s1.w, f_puv.x), lerp(s2.w, s3.w, f_puv.x), f_puv.y));
        rgb = rgb * l + last_output * (1.0 - l);
    }

    out_tex[gid.xy] = float4(rgb, output.w);
}
