#include "common.hlsli"

cbuffer ProxyCascadeCB : register(b0, space1) {
    uint C_cascade;
    uint PA_FACE_COUNT;
    uint PA_PAD0;
    uint PA_PAD1;
};

Texture2D<float4> proxy_parent_tex : register(t0, space1);
Texture2D<float4> prev_proxy_c0_tex : register(t1, space1);
Texture2D<float4> room_c0_tex : register(t2, space1);
Texture2D<float4> wall_c0_tex : register(t3, space1);
StructuredBuffer<ProbeSh> PROBE_GRID : register(t4, space1);
StructuredBuffer<uint> PROXY_FACES : register(t5, space1);
RWTexture2D<float4> proxy_out : register(u0, space1);

static const float2 PA_ROOM_ATLAS_SIZE = float2(1280.0, 256.0);
static const float PROXY_TILE_RES = 64.0;

float4 pa_load_parent(float2 uv) {
    return proxy_parent_tex.Load(int3(int2(uv), 0));
}

float4 pa_sample_room_c0(float2 uv) {
    return room_c0_tex.SampleLevel(bilin, uv / PA_ROOM_ATLAS_SIZE, 0.0);
}

float3 pa_room_irradiance_at(Hit hit) {
    float2 suv = clamp(hit.uv * 128.0, float2(0.5, 0.5), hit.res * 0.5 - 0.5) + hit.uvo;
    return pa_sample_room_c0(suv).xyz +
           pa_sample_room_c0(suv + float2(hit.res.x * 0.5, 0.0)).xyz +
           pa_sample_room_c0(suv + float2(0.0, hit.res.y * 0.5)).xyz +
           pa_sample_room_c0(suv + hit.res * 0.5).xyz;
}

float4 pa_wall_c0_irradiance(float3 world_hit_pos, float3 wn, MeshGpu m) {
    uint base_1based = uint(round(m.pbr_params.w));
    if (base_1based == 0u || (m.flags & FLAG_PROXY_BOX) != 0u) {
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
    float3 irrad = wall_c0_tex.SampleLevel(bilin, suv / wall_atlas_size, 0.0).xyz +
                   wall_c0_tex.SampleLevel(bilin, (suv + float2(half_t, 0.0)) / wall_atlas_size, 0.0).xyz +
                   wall_c0_tex.SampleLevel(bilin, (suv + float2(0.0, half_t)) / wall_atlas_size, 0.0).xyz +
                   wall_c0_tex.SampleLevel(bilin, (suv + float2(half_t, half_t)) / wall_atlas_size, 0.0).xyz;
    return float4(irrad, 1.0);
}

float3 pa_sample_prev_proxy_face(uint base_0based, uint face_id, float2 face_uv) {
    uint tile_idx = base_0based + face_id;
    uint tc = tile_idx % PROXY_ATLAS_COLS;
    uint tr = tile_idx / PROXY_ATLAS_COLS;
    float2 tile_origin = float2(float(tc * PROXY_TILE_SIZE), float(tr * PROXY_TILE_SIZE));
    float2 pa_size = float2(PROXY_ATLAS_W, PROXY_ATLAS_H);
    float half_t = float(PROXY_TILE_SIZE) * 0.5;
    float2 suv = clamp(face_uv * half_t, float2(0.5, 0.5), float2(half_t - 0.5, half_t - 0.5)) + tile_origin;
    return prev_proxy_c0_tex.SampleLevel(bilin, suv / pa_size, 0.0).xyz +
           prev_proxy_c0_tex.SampleLevel(bilin, (suv + float2(half_t, 0.0)) / pa_size, 0.0).xyz +
           prev_proxy_c0_tex.SampleLevel(bilin, (suv + float2(0.0, half_t)) / pa_size, 0.0).xyz +
           prev_proxy_c0_tex.SampleLevel(bilin, (suv + float2(half_t, half_t)) / pa_size, 0.0).xyz;
}

float4 pa_prev_proxy_irradiance(float3 world_hit_pos, float3 wn, MeshGpu m, float S) {
    if ((m.flags & FLAG_PROXY_BOX) == 0u || m.pbr_params.w < 0.5) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    uint base_0based = uint(round(m.pbr_params.w)) - 1u;
    if (base_0based + 5u >= MAX_PROXY_SLOTS) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    ProxyBoxBounds pb = proxy_box_bounds(m, S);
    float3 lp = rot_y_vec(world_hit_pos - m.pos, -m.rot_y) - pb.center;
    float3 ln = normalize(rot_y_vec(wn, -m.rot_y));
    float3 q01 = clamp(lp / max(pb.he, float3(1e-4, 1e-4, 1e-4)) * 0.5 + 0.5, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));

    float3 acc = float3(0.0, 0.0, 0.0);
    float wsum = 0.0;
    float wxp = max(0.0, ln.x);
    if (wxp > 1e-4) { acc += pa_sample_prev_proxy_face(base_0based, 0u, q01.zy) * wxp; wsum += wxp; }
    float wxm = max(0.0, -ln.x);
    if (wxm > 1e-4) { acc += pa_sample_prev_proxy_face(base_0based, 1u, q01.zy) * wxm; wsum += wxm; }
    float wyp = max(0.0, ln.y);
    if (wyp > 1e-4) { acc += pa_sample_prev_proxy_face(base_0based, 2u, q01.xz) * wyp; wsum += wyp; }
    float wym = max(0.0, -ln.y);
    if (wym > 1e-4) { acc += pa_sample_prev_proxy_face(base_0based, 3u, q01.xz) * wym; wsum += wym; }
    float wzp = max(0.0, ln.z);
    if (wzp > 1e-4) { acc += pa_sample_prev_proxy_face(base_0based, 4u, q01.xy) * wzp; wsum += wzp; }
    float wzm = max(0.0, -ln.z);
    if (wzm > 1e-4) { acc += pa_sample_prev_proxy_face(base_0based, 5u, q01.xy) * wzm; wsum += wzm; }

    if (wsum > 1e-4) {
        return float4(acc / wsum, 1.0);
    }
    return float4(0.0, 0.0, 0.0, 0.0);
}

float3 pa_eval_probe_sh(ProbeSh p, float3 n) {
    float r = max(0.0, p.sh_r.x + p.sh_r.y * n.x + p.sh_r.z * n.y + p.sh_r.w * n.z);
    float g = max(0.0, p.sh_g.x + p.sh_g.y * n.x + p.sh_g.z * n.y + p.sh_g.w * n.z);
    float b = max(0.0, p.sh_b.x + p.sh_b.y * n.x + p.sh_b.z * n.y + p.sh_b.w * n.z);
    return float3(r, g, b);
}

float3 pa_sample_probe_grid(float3 world_pos, float3 n, float S) {
    float3 gmin = U_rad_min.xyz;
    float3 gmax = max(U_rad_max.xyz, gmin + float3(0.05 * S, 0.05 * S, 0.05 * S));
    float3 span = gmax - gmin;
    float3 biased_pos = clamp(world_pos + n * (0.04 * S), gmin, gmax);
    float3 grid_steps = float3(float(GRID_X - 1u), float(GRID_Y - 1u), float(GRID_Z - 1u));
    float3 gcoord = ((biased_pos - gmin) / span) * grid_steps;
    uint3 i0 = uint3(clamp(floor(gcoord), float3(0.0, 0.0, 0.0), float3(float(GRID_X - 2u), float(GRID_Y - 2u), float(GRID_Z - 2u))));
    float3 f = clamp(gcoord - float3(i0), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float cell_min = max(0.025 * S, min(span.x / float(GRID_X - 1u), min(span.y / float(GRID_Y - 1u), span.z / float(GRID_Z - 1u))) * 0.50);

    float3 accum = float3(0.0, 0.0, 0.0);
    float wsum = 0.0;
    float3 f_acc = float3(0.0, 0.0, 0.0);
    float f_sum = 0.0;

    for (uint dz = 0u; dz < 2u; dz++) {
        float wz = (dz == 1u) ? f.z : (1.0 - f.z);
        for (uint dy = 0u; dy < 2u; dy++) {
            float wy = (dy == 1u) ? f.y : (1.0 - f.y);
            for (uint dx = 0u; dx < 2u; dx++) {
                float wx = (dx == 1u) ? f.x : (1.0 - f.x);
                float3 p_coord = float3(float(i0.x + dx), float(i0.y + dy), float(i0.z + dz)) / grid_steps;
                ProbeSh pr = PROBE_GRID[(i0.x + dx) + (i0.y + dy) * GRID_X + (i0.z + dz) * GRID_X * GRID_Y];
                float3 probe_pos = lerp(gmin, gmax, p_coord) + pr.reloc.xyz;
                float3 to_probe = probe_pos - biased_pos;
                float dist = length(to_probe);
                float dir_w = 1.0;
                float cheb_w = 1.0;
                if (dist > 1e-4) {
                    float wrap = clamp((dot(to_probe / dist, n) + 1.0) * 0.5, 0.0, 1.0);
                    dir_w = wrap * wrap + 0.16;
                    if (pr.probe_info.w > 0.5) {
                        float mean_d = pr.probe_info.y;
                        float mean_d2 = pr.probe_info.z;
                        if (dist > mean_d) {
                            float variance = max(abs(mean_d2 - mean_d * mean_d), cell_min * cell_min * 0.55);
                            float diff_d = dist - mean_d;
                            float cheb = variance / (variance + diff_d * diff_d);
                            cheb_w = max(0.04, lerp(cheb, cheb * cheb, 0.35));
                        }
                    }
                }
                float w = max(1e-5, wx * wy * wz * dir_w * cheb_w);
                float3 v = pa_eval_probe_sh(pr, n);
                f_acc += v * w;
                f_sum += w;
                if (pr.probe_info.x > 0.5 && pr.probe_info.w > 0.5) {
                    accum += v * w;
                    wsum += w;
                }
            }
        }
    }
    if (wsum > 1e-4) {
        return accum / wsum;
    }
    if (f_sum > 1e-4) {
        return f_acc / f_sum;
    }
    bool ibl_on = (U_taa_flags & 64u) != 0u;
    float3 env = ibl_on ? sample_ibl_env(n, 0.72) : get_sky_light(n);
    return (U_scene < 0.5 || U_show_room == 0u) ? (env * 0.45) : float3(0.0, 0.0, 0.0);
}

struct ProxyFaceBasis {
    float3 tan;
    float3 bit;
    float3 nor;
    float3 orig;
    float2 span;
};

ProxyFaceBasis proxy_face_basis(MeshGpu m, ProxyBoxBounds pb, uint face_id) {
    float lx = max(pb.he.x, 1e-4);
    float ly = max(pb.he.y, 1e-4);
    float lz = max(pb.he.z, 1e-4);

    float3 lorig = float3(0.0, 0.0, 0.0);
    float3 ltan = float3(1.0, 0.0, 0.0);
    float3 lbit = float3(0.0, 1.0, 0.0);
    float3 lnor = float3(0.0, 0.0, 1.0);
    float2 span = float2(2.0 * lx, 2.0 * ly);

    if (face_id == 0u) {
        lorig = pb.center + float3(lx, -ly, -lz);
        ltan = float3(0.0, 0.0, 1.0);
        lbit = float3(0.0, 1.0, 0.0);
        lnor = float3(1.0, 0.0, 0.0);
        span = float2(2.0 * lz, 2.0 * ly);
    } else if (face_id == 1u) {
        lorig = pb.center + float3(-lx, -ly, -lz);
        ltan = float3(0.0, 0.0, 1.0);
        lbit = float3(0.0, 1.0, 0.0);
        lnor = float3(-1.0, 0.0, 0.0);
        span = float2(2.0 * lz, 2.0 * ly);
    } else if (face_id == 2u) {
        lorig = pb.center + float3(-lx, ly, -lz);
        ltan = float3(1.0, 0.0, 0.0);
        lbit = float3(0.0, 0.0, 1.0);
        lnor = float3(0.0, 1.0, 0.0);
        span = float2(2.0 * lx, 2.0 * lz);
    } else if (face_id == 3u) {
        lorig = pb.center + float3(-lx, -ly, -lz);
        ltan = float3(1.0, 0.0, 0.0);
        lbit = float3(0.0, 0.0, 1.0);
        lnor = float3(0.0, -1.0, 0.0);
        span = float2(2.0 * lx, 2.0 * lz);
    } else if (face_id == 4u) {
        lorig = pb.center + float3(-lx, -ly, lz);
        ltan = float3(1.0, 0.0, 0.0);
        lbit = float3(0.0, 1.0, 0.0);
        lnor = float3(0.0, 0.0, 1.0);
        span = float2(2.0 * lx, 2.0 * ly);
    } else {
        lorig = pb.center + float3(-lx, -ly, -lz);
        ltan = float3(1.0, 0.0, 0.0);
        lbit = float3(0.0, 1.0, 0.0);
        lnor = float3(0.0, 0.0, -1.0);
        span = float2(2.0 * lx, 2.0 * ly);
    }

    ProxyFaceBasis b;
    b.orig = m.pos + rot_y_vec(lorig, m.rot_y);
    b.tan = normalize(rot_y_vec(ltan, m.rot_y));
    b.bit = normalize(rot_y_vec(lbit, m.rot_y));
    b.nor = normalize(rot_y_vec(lnor, m.rot_y));
    b.span = span;
    return b;
}

float4 pa_weighted_sample(
    float2 luvo,
    float2 luvd,
    float2 luvp,
    float2 uvo,
    float3 probe_pos,
    float3 g_tan,
    float3 g_bit,
    float3 g_orig,
    float2 g_span,
    float l_probe_size,
    float S
) {
    float3 last_probe_pos = g_orig +
                            g_tan * (luvp.x * l_probe_size * g_span.x / PROXY_TILE_RES) +
                            g_bit * (luvp.y * l_probe_size * g_span.y / PROXY_TILE_RES);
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
    float l_probe_ray_dist = pa_load_parent(luvo + floor(phi_uv) * uvo + luvp).w;
    if (l_probe_ray_dist < -0.5 || length(rel_vec) < l_probe_ray_dist * cos(PI * 0.5 - theta) + 0.01 * S) {
        float2 luv = luvo + luvd + clamp(luvp, float2(0.5, 0.5), uvo - 0.5);
        return float4(
            pa_load_parent(luv).xyz +
            pa_load_parent(luv + float2(uvo.x, 0.0)).xyz +
            pa_load_parent(luv + float2(0.0, uvo.y)).xyz +
            pa_load_parent(luv + uvo).xyz,
            1.0
        );
    }
    return float4(0.0, 0.0, 0.0, 0.0);
}

[numthreads(8, 8, 1)]
void proxy_atlas_main(uint3 gid : SV_DispatchThreadID) {
    if (gid.z >= PA_FACE_COUNT || gid.x >= PROXY_TILE_SIZE || gid.y >= PROXY_TILE_SIZE) {
        return;
    }

    uint tile_idx = gid.z;
    uint packed = PROXY_FACES[tile_idx];
    uint mesh_idx = packed >> 3u;
    uint face_id = packed & 7u;
    uint tc = tile_idx % PROXY_ATLAS_COLS;
    uint tr = tile_idx / PROXY_ATLAS_COLS;
    float2 tile_origin = float2(float(tc * PROXY_TILE_SIZE), float(tr * PROXY_TILE_SIZE));
    int2 out_px = int2(int(tc * PROXY_TILE_SIZE + gid.x), int(tr * PROXY_TILE_SIZE + gid.y));

    if (mesh_idx >= U_mesh_count) {
        proxy_out[out_px] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    MeshGpu m = MESHES[mesh_idx];
    float S = max(U_room_scale, 0.25);
    ProxyBoxBounds pb = proxy_box_bounds(m, S);
    ProxyFaceBasis b = proxy_face_basis(m, pb, face_id);
    float2 mod_uv = float2(float(gid.x), float(gid.y)) + 0.5;

    float probe_cascade = float(C_cascade);
    float probe_size = exp2(probe_cascade + 1.0);
    float2 probe_positions = float2(PROXY_TILE_RES / probe_size, PROXY_TILE_RES / probe_size);

    float3 probe_pos = b.orig +
                       fmod(mod_uv.x, probe_positions.x) * (probe_size * b.span.x / PROXY_TILE_RES) * b.tan +
                       fmod(mod_uv.y, probe_positions.y) * (probe_size * b.span.y / PROXY_TILE_RES) * b.bit;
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

    float2 sc_phi = float2(sin(probe_phi), cos(probe_phi)) * sin(probe_theta);
    float3 local_dir = float3(sc_phi.x, sc_phi.y, cos(probe_theta));
    float3 probe_dir = local_dir.x * b.tan + local_dir.y * b.bit + local_dir.z * b.nor;

    float world_span = max(S, max(b.span.x, b.span.y));
    float t_interval = ((1.0 / 32.0) * probe_size * 2.0) * world_span;
    if (probe_cascade > 4.5) {
        t_interval = 10000.0 * S;
    }
    bool do_lights = (U_quality >= 2u) || (U_quality == 1u && C_cascade <= 3u) || (C_cascade <= 2u);
    float3 sun_dir = get_sun_direction(U_anim_time);
    float3 sun_light = get_sun_light(U_anim_time);
    float max_sun_d = 10000.0 * max(S, 1.0);

    float4 output = float4(0.0, 0.0, 0.0, 0.0);
    float3 ray_origin = probe_pos + b.nor * (0.002 * min(S, 2.0));
    if (U_show_room != 0u) {
        float3 rw0 = U_wall_min.xyz * S;
        float3 rw1 = U_wall_max.xyz * S;
        float3 wcenter = m.pos + rot_y_vec(pb.center, m.rot_y);
        if (all(wcenter >= rw0) && all(wcenter <= rw1)) {
            float eps = 0.002 * S;
            ray_origin = clamp(ray_origin, rw0 + float3(eps, eps, eps), rw1 - float3(eps, eps, eps));
        }
    }

    Hit ray_hit = trace_ray(ray_origin, probe_dir, t_interval, U_anim_time, false);
    if (ray_hit.n.x > -1.5) {
        output.w = ray_hit.t;
        if (ray_hit.mat_type == MAT_MIRROR) {
            // Mirror surface: blocker distance only
        } else if (ray_hit.mat_type == MAT_EMISSIVE) {
            output = float4(ray_hit.c, output.w);
        } else if (ray_hit.mat_type == MAT_OBJECT_DIFFUSE) {
            if (dot(ray_hit.n, probe_dir) < 0.0) {
                float3 s_nor = ray_hit.n;
                float3 hp = ray_origin + probe_dir * ray_hit.t;
                float3 s_pos = hp + s_nor * (0.002 * min(S, 2.0));
                float3 col = float3(0.0, 0.0, 0.0);
                bool sampled_hi = false;
                int hit_mi = int(round(ray_hit.uvo.x));
                if (hit_mi >= 0 && hit_mi < int(U_mesh_count)) {
                    MeshGpu hm = MESHES[uint(hit_mi)];
                    if ((hm.flags & FLAG_PROXY_BOX) != 0u && hm.pbr_params.w > 0.5) {
                        float4 pa_prev = pa_prev_proxy_irradiance(hp, s_nor, hm, S);
                        if (pa_prev.w > 0.5) {
                            col = pa_prev.xyz;
                            sampled_hi = true;
                        }
                    } else if (hm.mesh_type == 2u && hm.pbr_params.w > 0.5) {
                        float4 wa_cur = pa_wall_c0_irradiance(hp, s_nor, hm);
                        if (wa_cur.w > 0.5) {
                            col = wa_cur.xyz;
                            sampled_hi = true;
                        }
                    }
                }
                if (!sampled_hi) {
                    col = pa_sample_probe_grid(s_pos, s_nor, S);
                }
                if (do_lights) {
                    col += eval_lights(s_pos, s_nor, false);
                    if (U_show_room == 0u && dot(s_nor, sun_dir) > 0.0) {
                        if (!trace_any_hit(s_pos, sun_dir, max_sun_d, U_anim_time, false)) {
                            col += sun_light * dot(s_nor, sun_dir);
                        }
                    }
                }
                float3 diffuse_albedo = ray_hit.c * (1.0 - ray_hit.pbr.x);
                output = float4(col * diffuse_albedo + ray_hit.emissive_c, output.w);
            }
        } else {
            if (dot(ray_hit.n, probe_dir) < 0.0) {
                float3 col = pa_room_irradiance_at(ray_hit);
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
        float interp_min_dist = ((1.0 / 128.0) * probe_size * 1.5) * world_span;
        float interp_max_interval = interp_min_dist;
        if (C_cascade == 0u) {
            interp_min_dist = 0.0;
            interp_max_interval *= 2.0;
        }
        float l = 1.0 - clamp((ray_hit.t - interp_min_dist) / interp_max_interval, 0.0, 1.0);

        float2 uvo = probe_positions * 0.5;
        float2 lp_uv_origin = tile_origin;
        float2 lp_uv_dirs = floor(mod_uv / probe_positions) * probe_positions;
        float2 lp_uv_pos = clamp(fmod(mod_uv, probe_positions) * 0.5, float2(0.5, 0.5), uvo - 0.5);
        float2 f_puv = frac(lp_uv_pos - 0.5);
        float2 fl_puv = floor(lp_uv_pos - 0.5) + 0.5;

        float4 s0 = pa_weighted_sample(lp_uv_origin, lp_uv_dirs, fl_puv, uvo, probe_pos, b.tan, b.bit, b.orig, b.span, probe_size * 2.0, S);
        float4 s1 = pa_weighted_sample(lp_uv_origin, lp_uv_dirs, fl_puv + float2(1.0, 0.0), uvo, probe_pos, b.tan, b.bit, b.orig, b.span, probe_size * 2.0, S);
        float4 s2 = pa_weighted_sample(lp_uv_origin, lp_uv_dirs, fl_puv + float2(0.0, 1.0), uvo, probe_pos, b.tan, b.bit, b.orig, b.span, probe_size * 2.0, S);
        float4 s3 = pa_weighted_sample(lp_uv_origin, lp_uv_dirs, fl_puv + float2(1.0, 1.0), uvo, probe_pos, b.tan, b.bit, b.orig, b.span, probe_size * 2.0, S);

        float3 last_output = lerp(lerp(s0.xyz, s1.xyz, f_puv.x), lerp(s2.xyz, s3.xyz, f_puv.x), f_puv.y) /
                             max(0.01, lerp(lerp(s0.w, s1.w, f_puv.x), lerp(s2.w, s3.w, f_puv.x), f_puv.y));
        rgb = rgb * l + last_output * (1.0 - l);
    }

    proxy_out[out_px] = float4(max(float3(0.0, 0.0, 0.0), rgb), output.w);
}
