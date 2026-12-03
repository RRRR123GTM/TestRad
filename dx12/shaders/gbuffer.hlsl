#include "common.hlsli"

cbuffer DrawInstCB : register(b1, space1) {
    uint U_base_instance;
};

struct GbVsOut {
    float4 clip_pos : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 local_norm : TEXCOORD1;
    float2 mesh_uv : TEXCOORD2;
    nointerpolation uint mesh_idx : TEXCOORD3;
};

struct GbOut {
    float4 norm_mesh : SV_Target0;
    float4 uv_pad : SV_Target1;
    float4 hit_dist : SV_Target2;
};

float4 gb_project(float3 wp, CamBasis cam) {
    float3 rel = wp - cam.pos;
    float cx = dot(rel, cam.right);
    float cy = dot(rel, cam.up);
    float cz = dot(rel, cam.forward);

    float aspect_x = U_resolution.x / max(U_resolution.y, 1.0);
    float2 jitter_ndc = float2(
        -2.0 * U_jitter_x / max(U_resolution.x, 1.0),
        2.0 * U_jitter_y / max(U_resolution.y, 1.0)
    );
    float S = max(U_room_scale, 0.25);
    float near_z = 0.001 * min(S, 1.0);
    float far_z = 5000.0 * max(S, 1.0);

    float2 clip_xy = float2(cx / aspect_x, cy) + jitter_ndc * cz;
    float clip_z = (far_z / (far_z - near_z)) * (cz - near_z);
    return float4(clip_xy, clip_z, cz);
}

GbVsOut gb_discard_vs(uint idx) {
    GbVsOut o;
    o.clip_pos = float4(0.0, 0.0, -2.0, 1.0);
    o.world_pos = float3(0.0, 0.0, 0.0);
    o.local_norm = float3(0.0, 1.0, 0.0);
    o.mesh_uv = float2(0.0, 0.0);
    o.mesh_idx = idx;
    return o;
}

void unit_cube_vertex(uint vid, out float3 out_p, out float3 out_n) {
    uint face = vid / 6u;
    uint corner_i = vid % 6u;
    float qx = -1.0;
    float qy = -1.0;
    if (corner_i == 1u || corner_i == 2u || corner_i == 4u) { qx = 1.0; }
    if (corner_i == 2u || corner_i == 4u || corner_i == 5u) { qy = 1.0; }

    switch (face) {
        case 0u: { out_p = float3(1.0, qy, qx); out_n = float3(1.0, 0.0, 0.0); break; }
        case 1u: { out_p = float3(-1.0, qy, -qx); out_n = float3(-1.0, 0.0, 0.0); break; }
        case 2u: { out_p = float3(qx, 1.0, qy); out_n = float3(0.0, 1.0, 0.0); break; }
        case 3u: { out_p = float3(qx, -1.0, -qy); out_n = float3(0.0, -1.0, 0.0); break; }
        case 4u: { out_p = float3(qx, qy, 1.0); out_n = float3(0.0, 0.0, 1.0); break; }
        default: { out_p = float3(-qx, qy, -1.0); out_n = float3(0.0, 0.0, -1.0); break; }
    }
}

float3 unit_sphere_vertex(uint vid, uint seg_u, uint seg_v) {
    uint quad_idx = vid / 6u;
    uint c_idx = vid % 6u;
    uint iu = quad_idx % seg_u;
    uint iv = quad_idx / seg_u;

    uint du = 0u;
    uint dv = 0u;
    if (c_idx == 1u || c_idx == 2u || c_idx == 4u) { du = 1u; }
    if (c_idx == 2u || c_idx == 4u || c_idx == 5u) { dv = 1u; }

    float u = float(iu + du) / float(seg_u);
    float v = float(iv + dv) / float(seg_v);
    float phi = u * (2.0 * PI);
    float theta = v * PI;
    float sin_t = sin(theta);
    return float3(cos(phi) * sin_t, cos(theta), sin(phi) * sin_t);
}

// --- 1. Triangle BVH Meshes ---

GbVsOut vs_main(uint vid : SV_VertexID, uint sv_inst : SV_InstanceID) {
    uint inst = U_base_instance + sv_inst;
    MeshGpu m = MESHES[inst];
    if ((m.flags & FLAG_VISIBLE) == 0u) {
        return gb_discard_vs(inst);
    }

    uint tri_idx = m.tri_offset + (vid / 3u);
    uint corner = vid % 3u;
    TriGpu tri = TRIS[tri_idx];

    float3 local_p = tri.v0.xyz;
    float3 local_n = tri.n0.xyz;
    float2 mesh_uv = float2(tri.v0.w, tri.e1.w);
    if (corner == 1u) {
        local_p = tri.v0.xyz + tri.e1.xyz;
        local_n = tri.n1.xyz;
        mesh_uv = float2(tri.e2.w, tri.n0.w);
    } else if (corner == 2u) {
        local_p = tri.v0.xyz + tri.e2.xyz;
        local_n = tri.n2.xyz;
        mesh_uv = float2(tri.n1.w, tri.n2.w);
    }

    if (length(local_n) <= 1e-5) {
        float3 face_n = cross(tri.e1.xyz, tri.e2.xyz);
        float flen = length(face_n);
        local_n = (flen > 1e-6) ? (face_n / max(flen, 1e-6)) : float3(0.0, 1.0, 0.0);
    } else {
        local_n = normalize(local_n);
    }

    float3 wp = rot_y_vec(local_p * m.scale, m.rot_y) + m.pos;
    CamBasis cam = get_cam_basis();

    GbVsOut o;
    o.clip_pos = gb_project(wp, cam);
    o.world_pos = wp;
    o.local_norm = local_n;
    o.mesh_uv = mesh_uv;
    o.mesh_idx = inst;
    return o;
}

GbOut fs_main(GbVsOut frag_in) {
    MeshGpu m = MESHES[frag_in.mesh_idx];
    float n_len = length(frag_in.local_norm);
    float3 n_local = (n_len > 1e-5) ? (frag_in.local_norm / max(n_len, 1e-6)) : float3(0.0, 1.0, 0.0);
    float3 wn = normalize(rot_y_vec(n_local, m.rot_y));

    CamBasis cam = get_cam_basis();
    float3 view_vec = frag_in.world_pos - cam.pos;
    if (dot(wn, view_vec) > 0.0) {
        wn = -wn;
    }
    float hit_t = length(view_vec);

    GbOut o;
    o.norm_mesh = float4(wn, float(frag_in.mesh_idx + 1u));
    o.uv_pad = float4(frag_in.mesh_uv, 0.0, 0.0);
    o.hit_dist = float4(hit_t, 0.0, 0.0, 0.0);
    return o;
}

// --- 2. Primitive Boxes / Standalone Walls (mesh_type == 2u) ---

GbVsOut vs_box(uint vid : SV_VertexID, uint sv_inst : SV_InstanceID) {
    uint inst = U_base_instance + sv_inst;
    MeshGpu m = MESHES[inst];
    if ((m.flags & FLAG_VISIBLE) == 0u) {
        return gb_discard_vs(inst);
    }
    float3 local_p = float3(0.0, 0.0, 0.0);
    float3 ln = float3(0.0, 1.0, 0.0);
    if (vid < 36u) {
        float3 cp;
        unit_cube_vertex(vid, cp, ln);
        local_p = cp * m.dims;
    } else {
        WallOpeningBounds ob = wall_opening_bounds(m.dims, m.flags);
        if (!ob.is_open || vid >= 60u) {
            return gb_discard_vs(inst);
        }
        uint sub = vid - 36u;
        uint quad = sub / 6u;
        uint ci = sub % 6u;
        float u01 = (ci == 1u || ci == 2u || ci == 4u) ? 1.0 : 0.0;
        float v01 = (ci == 2u || ci == 4u || ci == 5u) ? 1.0 : 0.0;
        float y_bot = clamp(ob.oy0, -m.dims.y, m.dims.y);
        float y_top = clamp(ob.oy1, -m.dims.y, m.dims.y);
        float z_pos = lerp(-m.dims.z, m.dims.z, u01);
        float z_v = lerp(-m.dims.z, m.dims.z, v01);
        float x_u = lerp(-ob.ox, ob.ox, u01);
        switch (quad) {
            case 0u: {
                local_p = float3(-ob.ox, lerp(y_bot, y_top, v01), z_pos);
                ln = float3(1.0, 0.0, 0.0);
                break;
            }
            case 1u: {
                local_p = float3(ob.ox, lerp(y_bot, y_top, v01), z_pos);
                ln = float3(-1.0, 0.0, 0.0);
                break;
            }
            case 2u: {
                local_p = float3(x_u, y_top, z_v);
                ln = float3(0.0, -1.0, 0.0);
                break;
            }
            default: {
                if (ob.oy0 <= -m.dims.y + 1e-4) {
                    return gb_discard_vs(inst);
                }
                local_p = float3(x_u, y_bot, z_v);
                ln = float3(0.0, 1.0, 0.0);
                break;
            }
        }
    }

    float3 q01 = clamp(local_p / max(m.dims, float3(1e-4, 1e-4, 1e-4)), float3(-1.0, -1.0, -1.0), float3(1.0, 1.0, 1.0)) * 0.5 + 0.5;
    float2 box_uv = q01.xy;
    if (abs(ln.x) > 0.5) {
        box_uv = q01.zy;
    } else if (abs(ln.y) > 0.5) {
        box_uv = q01.xz;
    }

    float3 wp = rot_y_vec(local_p, m.rot_y) + m.pos;
    CamBasis cam = get_cam_basis();

    GbVsOut o;
    o.clip_pos = gb_project(wp, cam);
    o.world_pos = wp;
    o.local_norm = ln;
    o.mesh_uv = box_uv;
    o.mesh_idx = inst;
    return o;
}

GbOut fs_box(GbVsOut frag_in) {
    MeshGpu m = MESHES[frag_in.mesh_idx];
    float3 lp = rot_y_vec(frag_in.world_pos - m.pos, -m.rot_y);
    if (wall_cutout_discard(lp, frag_in.local_norm, m.dims, m.flags)) {
        discard;
    }
    float n_len = length(frag_in.local_norm);
    float3 n_local = (n_len > 1e-5) ? (frag_in.local_norm / max(n_len, 1e-6)) : float3(0.0, 1.0, 0.0);
    float3 wn = normalize(rot_y_vec(n_local, m.rot_y));

    CamBasis cam = get_cam_basis();
    float3 view_vec = frag_in.world_pos - cam.pos;
    if (dot(wn, view_vec) > 0.0) {
        wn = -wn;
    }
    float hit_t = length(view_vec);

    GbOut o;
    o.norm_mesh = float4(wn, float(frag_in.mesh_idx + 1u));
    o.uv_pad = float4(frag_in.mesh_uv, 0.0, 0.0);
    o.hit_dist = float4(hit_t, 0.0, 0.0, 0.0);
    return o;
}

// --- 3. Primitive Spheres (mesh_type == 1u) ---

GbVsOut vs_sphere(uint vid : SV_VertexID, uint sv_inst : SV_InstanceID) {
    uint inst = U_base_instance + sv_inst;
    MeshGpu m = MESHES[inst];
    if ((m.flags & FLAG_VISIBLE) == 0u) {
        return gb_discard_vs(inst);
    }
    float3 ln = unit_sphere_vertex(vid, 24u, 16u);
    float3 wp = ln * m.scale + m.pos;
    CamBasis cam = get_cam_basis();

    GbVsOut o;
    o.clip_pos = gb_project(wp, cam);
    o.world_pos = wp;
    o.local_norm = ln;
    o.mesh_uv = float2(0.0, 0.0);
    o.mesh_idx = inst;
    return o;
}

GbOut fs_sphere(GbVsOut frag_in) {
    float n_len = length(frag_in.local_norm);
    float3 wn = (n_len > 1e-5) ? (frag_in.local_norm / max(n_len, 1e-6)) : float3(0.0, 1.0, 0.0);
    float2 sph_uv = float2(atan2(wn.z, wn.x) / (2.0 * PI) + 0.5, acos(clamp(wn.y, -1.0, 1.0)) / PI);

    CamBasis cam = get_cam_basis();
    float3 view_vec = frag_in.world_pos - cam.pos;
    if (dot(wn, view_vec) > 0.0) {
        wn = -wn;
    }
    float hit_t = length(view_vec);

    GbOut o;
    o.norm_mesh = float4(wn, float(frag_in.mesh_idx + 1u));
    o.uv_pad = float4(sph_uv, 0.0, 0.0);
    o.hit_dist = float4(hit_t, 0.0, 0.0, 0.0);
    return o;
}

// --- 4. Room Enclosure + Cutouts & Hole Rims (432 vertices) ---

GbVsOut vs_room(uint vid : SV_VertexID) {
    if (U_show_room == 0u) {
        return gb_discard_vs(0u);
    }
    float S = max(U_room_scale, 0.25);
    float3 w0 = U_wall_min.xyz;
    float3 w1 = U_wall_max.xyz;
    float3 ws = max(w1 - w0, float3(0.1, 0.08, 0.1));
    float iz = U_wall_min.w;
    float iz0 = iz - 0.03 - 1.0 / 256.0;
    float iz1 = iz + 0.03 - 1.0 / 256.0;

    float3 pn = float3(0.0, 0.0, 0.0);
    float3 wn = float3(0.0, 1.0, 0.0);
    float2 ruv = float2(0.0, 0.0);
    uint face_id = 0u;

    if (vid < 48u) {
        face_id = vid / 6u;
        uint ci = vid % 6u;
        float u = 0.0;
        float v = 0.0;
        if (ci == 1u || ci == 2u || ci == 4u) { u = 1.0; }
        if (ci == 2u || ci == 4u || ci == 5u) { v = 1.0; }

        switch (face_id) {
            case 0u: {
                pn = float3(w0.x + u * ws.x, w0.y, w0.z + v * ws.z);
                wn = float3(0.0, 1.0, 0.0);
                ruv = float2(u, v);
                break;
            }
            case 1u: {
                pn = float3(w0.x + u * ws.x, w1.y, w0.z + v * ws.z);
                wn = float3(0.0, -1.0, 0.0);
                ruv = float2(u, v);
                break;
            }
            case 2u: {
                pn = float3(w0.x, w0.y + u * ws.y, w0.z + v * ws.z);
                wn = float3(1.0, 0.0, 0.0);
                ruv = float2(u * 0.5, v);
                break;
            }
            case 3u: {
                pn = float3(w1.x, w0.y + u * ws.y, w0.z + v * ws.z);
                wn = float3(-1.0, 0.0, 0.0);
                ruv = float2(u * 0.5, v);
                break;
            }
            case 4u: {
                pn = float3(w0.x + v * ws.x, w0.y + u * ws.y, w0.z);
                wn = float3(0.0, 0.0, 1.0);
                ruv = float2(u * 0.5, v);
                break;
            }
            case 5u: {
                pn = float3(w0.x + v * ws.x, w0.y + u * ws.y, w1.z);
                wn = float3(0.0, 0.0, -1.0);
                ruv = float2(u * 0.5, v);
                break;
            }
            case 6u: {
                pn = float3(w0.x + v * ws.x, w0.y + u * ws.y, iz0);
                wn = float3(0.0, 0.0, -1.0);
                ruv = float2(u * 0.5, v);
                break;
            }
            default: {
                pn = float3(w0.x + v * ws.x, w0.y + u * ws.y, iz1);
                wn = float3(0.0, 0.0, 1.0);
                ruv = float2(u * 0.5, v);
                break;
            }
        }
    } else {
        face_id = 8u;
        uint cyl_v = vid - 48u;
        uint cyl_idx = cyl_v / 192u;
        uint local_v = cyl_v % 192u;
        uint seg = local_v / 6u;
        uint ci = local_v % 6u;

        uint ds = 0u;
        uint dz = 0u;
        if (ci == 1u || ci == 2u || ci == 4u) { ds = 1u; }
        if (ci == 2u || ci == 4u || ci == 5u) { dz = 1u; }

        float ang = (float(seg + ds) / 32.0) * (2.0 * PI);
        float r_scale = min(1.0, min(ws.x, ws.y * 2.0));
        float2 center_xy = float2(w0.x + 0.5 * ws.x, w0.y);
        float rad = 0.25 * r_scale;
        if (cyl_idx == 1u) {
            center_xy = float2(w0.x + 0.87 * ws.x, w0.y + 0.5 * ws.y);
            rad = 0.12 * r_scale;
        }
        float c_ang = cos(ang);
        float s_ang = sin(ang);
        float pz = (dz == 1u) ? iz1 : iz0;
        pn = float3(center_xy.x + c_ang * rad, center_xy.y + s_ang * rad, pz);
        wn = float3(-c_ang, -s_ang, 0.0);
        ruv = float2(1.0, 1.0);
    }

    if (!studio_face_visible(min(face_id, 6u))) {
        return gb_discard_vs(face_id);
    }
    float3 wp = pn * S;
    CamBasis cam = get_cam_basis();

    GbVsOut o;
    o.clip_pos = gb_project(wp, cam);
    o.world_pos = wp;
    o.local_norm = wn;
    o.mesh_uv = ruv;
    o.mesh_idx = face_id;
    return o;
}

GbOut fs_room(GbVsOut frag_in) {
    float S = max(U_room_scale, 0.25);
    float3 w0 = U_wall_min.xyz;
    float3 w1 = U_wall_max.xyz;
    float3 ws = max(w1 - w0, float3(0.1, 0.08, 0.1));
    float iz = U_wall_min.w;
    float3 pn = frag_in.world_pos / S;

    if (frag_in.mesh_idx < 6u) {
        if (df_intersection(pn, U_anim_time, w0, ws, w1.y, iz)) {
            discard;
        }
    } else if (frag_in.mesh_idx < 8u) {
        if (interior_intersection(pn, w0, ws)) {
            discard;
        }
    } else {
        if (pn.y < w0.y || pn.y > w1.y) {
            discard;
        }
    }

    float n_len = length(frag_in.local_norm);
    float3 wn = (n_len > 1e-5) ? (frag_in.local_norm / max(n_len, 1e-6)) : float3(0.0, 1.0, 0.0);
    CamBasis cam = get_cam_basis();
    float hit_t = length(frag_in.world_pos - cam.pos);

    GbOut o;
    o.norm_mesh = float4(wn, -(float(frag_in.mesh_idx) + 1.0));
    o.uv_pad = float4(frag_in.mesh_uv, 0.0, 0.0);
    o.hit_dist = float4(hit_t, 0.0, 0.0, 0.0);
    return o;
}

// --- 5. Scene 1 Swarm Orbs (16x12 sphere = 1152 vertices, 9 instances) ---

GbVsOut vs_swarm(uint vid : SV_VertexID, uint sv_inst : SV_InstanceID) {
    uint inst = U_base_instance + sv_inst;
    if (int(U_scene + 0.5) != 1 || inst >= 9u) {
        return gb_discard_vs(100u + inst);
    }
    float S = max(U_room_scale, 0.25);
    float3 w0 = U_wall_min.xyz;
    float3 w1 = U_wall_max.xyz;
    float3 ws = max(w1 - w0, float3(0.1, 0.08, 0.1));
    float3 swarm_center = w0 + ws * 0.5;
    float fi = float(inst);
    float ph = fi * 2.3999632;
    float3 center = (swarm_center + float3(
        0.34 * ws.x * sin(U_anim_time * 0.7 + ph),
        0.34 * ws.y * sin(U_anim_time * 1.1 + ph * 1.7),
        0.34 * ws.z * cos(U_anim_time * 0.7 + ph)
    )) * S;
    float3 ln = unit_sphere_vertex(vid, 16u, 12u);
    float3 wp = center + ln * (0.035 * S);
    CamBasis cam = get_cam_basis();

    GbVsOut o;
    o.clip_pos = gb_project(wp, cam);
    o.world_pos = wp;
    o.local_norm = ln;
    o.mesh_uv = float2(1.0, 1.0);
    o.mesh_idx = 100u + inst;
    return o;
}

// --- 6. Light Fixtures (1728 vertices, N instances) ---

GbVsOut vs_fixture(uint vid : SV_VertexID, uint sv_inst : SV_InstanceID) {
    uint inst = U_base_instance + sv_inst;
    if (inst >= U_light_count) {
        return gb_discard_vs(200u + inst);
    }
    LightGpu lt = LIGHTS[inst];
    if (lt.enabled == 0u || lt.intensity <= 0.0 || lt.shape.w < 0.5 || lt.light_type == LIGHT_DIRECTIONAL) {
        return gb_discard_vs(200u + inst);
    }

    float S = max(U_room_scale, 0.25);
    float3 lp = float3(0.0, 0.0, 0.0);
    float3 ln = float3(0.0, 1.0, 0.0);
    float3 wp = lt.pos;
    float3 wn = float3(0.0, 1.0, 0.0);
    float2 fuv = float2(1.0, 1.0);

    if (lt.light_type == LIGHT_POINT || lt.light_type == LIGHT_SPOT) {
        if (vid >= 1152u) { return gb_discard_vs(200u + inst); }
        float rad = max(0.008 * S, lt.shape.y);
        ln = unit_sphere_vertex(vid, 16u, 12u);
        wp = lt.pos + ln * rad;
        wn = ln;
    } else if (lt.light_type == LIGHT_RECT) {
        if (vid >= 36u) { return gb_discard_vs(200u + inst); }
        float3x3 b = light_basis(lt.dir);
        float thick = max(0.003 * S, min(lt.shape.x, lt.shape.y) * 0.06);
        float3 ext = float3(lt.shape.x, lt.shape.y, thick);
        float3 cp, cn;
        unit_cube_vertex(vid, cp, cn);
        lp = cp * ext;
        ln = cn;
        fuv = float2(cp.x * 0.5 + 0.5, 0.5 - cp.y * 0.5);
        wp = lt.pos + b[0] * lp.x + b[1] * lp.y + b[2] * lp.z;
        wn = normalize(b[0] * ln.x + b[1] * ln.y + b[2] * ln.z);
    } else if (lt.light_type == LIGHT_TORUS) {
        float3x3 b = light_basis(lt.dir);
        float maj_r = lt.shape.x;
        float min_r = lt.shape.y;
        uint quad_idx = vid / 6u;
        uint ci = vid % 6u;
        uint iu = quad_idx % 24u;
        uint iv = quad_idx / 24u;
        uint du = 0u;
        uint dv = 0u;
        if (ci == 1u || ci == 2u || ci == 4u) { du = 1u; }
        if (ci == 2u || ci == 4u || ci == 5u) { dv = 1u; }
        float phi = (float(iu + du) / 24.0) * (2.0 * PI);
        float theta = (float(iv + dv) / 12.0) * (2.0 * PI);
        float c_t = cos(theta);
        float s_t = sin(theta);
        float c_p = cos(phi);
        float s_p = sin(phi);
        float r_ring = maj_r + min_r * c_t;
        lp = float3(r_ring * c_p, r_ring * s_p, min_r * s_t);
        ln = float3(c_t * c_p, c_t * s_p, s_t);
        wp = lt.pos + b[0] * lp.x + b[1] * lp.y + b[2] * lp.z;
        wn = normalize(b[0] * ln.x + b[1] * ln.y + b[2] * ln.z);
    } else {
        if (vid >= 1440u) { return gb_discard_vs(200u + inst); }
        float3x3 b = light_basis(lt.dir);
        float hl = lt.shape.x;
        float tr = lt.shape.y;
        uint quad_idx = vid / 6u;
        uint ci = vid % 6u;
        uint iu = quad_idx % 20u;
        uint iv = quad_idx / 20u;
        uint du = 0u;
        uint dv = 0u;
        if (ci == 1u || ci == 2u || ci == 4u) { du = 1u; }
        if (ci == 2u || ci == 4u || ci == 5u) { dv = 1u; }
        float phi = (float(iu + du) / 20.0) * (2.0 * PI);
        uint ring = iv + dv;
        float ax_x = 0.0;
        float rad_yz = 0.0;
        float n_x = 0.0;
        float n_yz = 1.0;
        if (ring <= 4u) {
            float a = -0.5 * PI + (float(ring) / 4.0) * (0.5 * PI);
            n_x = sin(a);
            n_yz = cos(a);
            ax_x = -hl + tr * n_x;
            rad_yz = tr * n_yz;
        } else if (ring >= 8u) {
            float a = (float(ring - 8u) / 4.0) * (0.5 * PI);
            n_x = sin(a);
            n_yz = cos(a);
            ax_x = hl + tr * n_x;
            rad_yz = tr * n_yz;
        } else {
            float frac_r = float(ring - 4u) / 4.0;
            ax_x = lerp(-hl, hl, frac_r);
            rad_yz = tr;
            n_x = 0.0;
            n_yz = 1.0;
        }
        lp = float3(ax_x, rad_yz * cos(phi), rad_yz * sin(phi));
        ln = float3(n_x, n_yz * cos(phi), n_yz * sin(phi));
        wp = lt.pos + b[0] * lp.x + b[1] * lp.y + b[2] * lp.z;
        wn = normalize(b[0] * ln.x + b[1] * ln.y + b[2] * ln.z);
    }

    CamBasis cam = get_cam_basis();
    GbVsOut o;
    o.clip_pos = gb_project(wp, cam);
    o.world_pos = wp;
    o.local_norm = wn;
    o.mesh_uv = fuv;
    o.mesh_idx = 200u + inst;
    return o;
}

GbOut fs_emissive(GbVsOut frag_in) {
    float n_len = length(frag_in.local_norm);
    float3 wn = (n_len > 1e-5) ? (frag_in.local_norm / max(n_len, 1e-6)) : float3(0.0, 1.0, 0.0);
    CamBasis cam = get_cam_basis();
    float hit_t = length(frag_in.world_pos - cam.pos);

    GbOut o;
    o.norm_mesh = float4(wn, -float(frag_in.mesh_idx));
    o.uv_pad = float4(frag_in.mesh_uv, 0.0, 0.0);
    o.hit_dist = float4(hit_t, 0.0, 0.0, 0.0);
    return o;
}
