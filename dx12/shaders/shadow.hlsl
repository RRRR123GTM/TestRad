#include "common.hlsli"

cbuffer ShadowViewCB : register(b0, space1) {
    float4x4 S_VIEW;
};

cbuffer DrawInstCB : register(b1, space1) {
    uint U_base_instance;
};

void shadow_unit_cube_vn(uint vid, out float3 out_p, out float3 out_n) {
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

float3 shadow_unit_sphere_pos(uint vid, uint seg_u, uint seg_v) {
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

float4 vs_shadow_mesh(uint vid : SV_VertexID, uint sv_inst : SV_InstanceID) : SV_Position {
    uint inst = U_base_instance + sv_inst;
    MeshGpu m = MESHES[inst];
    if ((m.flags & (FLAG_VISIBLE | FLAG_CAPSULE_SHADOW)) != FLAG_VISIBLE) {
        return float4(0.0, 0.0, -2.0, 1.0);
    }
    uint tri_idx = m.tri_offset + (vid / 3u);
    uint corner = vid % 3u;
    TriGpu tri = TRIS[tri_idx];

    float3 lp = tri.v0.xyz;
    if (corner == 1u) {
        lp = tri.v0.xyz + tri.e1.xyz;
    } else if (corner == 2u) {
        lp = tri.v0.xyz + tri.e2.xyz;
    }

    float3 wp = rot_y_vec(lp * m.scale, m.rot_y) + m.pos;
    return mul(S_VIEW, float4(wp, 1.0));
}

struct ShadowBoxOut {
    float4 clip_pos : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 local_norm : TEXCOORD1;
    nointerpolation uint mesh_idx : TEXCOORD2;
};

ShadowBoxOut vs_shadow_box(uint vid : SV_VertexID, uint sv_inst : SV_InstanceID) {
    uint inst = U_base_instance + sv_inst;
    MeshGpu m = MESHES[inst];
    ShadowBoxOut o;
    if ((m.flags & FLAG_VISIBLE) == 0u) {
        o.clip_pos = float4(0.0, 0.0, -2.0, 1.0);
        o.world_pos = float3(0.0, 0.0, 0.0);
        o.local_norm = float3(0.0, 1.0, 0.0);
        o.mesh_idx = inst;
        return o;
    }
    float3 local_p = float3(0.0, 0.0, 0.0);
    float3 ln = float3(0.0, 1.0, 0.0);
    if (vid < 36u) {
        float3 cp;
        shadow_unit_cube_vn(vid, cp, ln);
        local_p = cp * m.dims;
    } else {
        WallOpeningBounds ob = wall_opening_bounds(m.dims, m.flags);
        if (!ob.is_open || vid >= 60u) {
            o.clip_pos = float4(0.0, 0.0, -2.0, 1.0);
            o.world_pos = float3(0.0, 0.0, 0.0);
            o.local_norm = float3(0.0, 1.0, 0.0);
            o.mesh_idx = inst;
            return o;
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
                    o.clip_pos = float4(0.0, 0.0, -2.0, 1.0);
                    o.world_pos = float3(0.0, 0.0, 0.0);
                    o.local_norm = float3(0.0, 1.0, 0.0);
                    o.mesh_idx = inst;
                    return o;
                }
                local_p = float3(x_u, y_bot, z_v);
                ln = float3(0.0, 1.0, 0.0);
                break;
            }
        }
    }
    float3 wp = rot_y_vec(local_p, m.rot_y) + m.pos;
    o.clip_pos = mul(S_VIEW, float4(wp, 1.0));
    o.world_pos = wp;
    o.local_norm = ln;
    o.mesh_idx = inst;
    return o;
}

void fs_shadow_box(ShadowBoxOut frag_in) {
    MeshGpu m = MESHES[frag_in.mesh_idx];
    float3 lp = rot_y_vec(frag_in.world_pos - m.pos, -m.rot_y);
    if (wall_cutout_discard(lp, frag_in.local_norm, m.dims, m.flags)) {
        discard;
    }
}

float4 vs_shadow_sphere(uint vid : SV_VertexID, uint sv_inst : SV_InstanceID) : SV_Position {
    uint inst = U_base_instance + sv_inst;
    MeshGpu m = MESHES[inst];
    if ((m.flags & FLAG_VISIBLE) == 0u) {
        return float4(0.0, 0.0, -2.0, 1.0);
    }
    float3 ln = shadow_unit_sphere_pos(vid, 24u, 16u);
    float3 wp = ln * m.scale + m.pos;
    return mul(S_VIEW, float4(wp, 1.0));
}

float4 vs_shadow_swarm(uint vid : SV_VertexID, uint sv_inst : SV_InstanceID) : SV_Position {
    uint inst = U_base_instance + sv_inst;
    if (int(U_scene + 0.5) != 1 || inst >= 9u) {
        return float4(0.0, 0.0, -2.0, 1.0);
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
    float3 ln = shadow_unit_sphere_pos(vid, 16u, 12u);
    float3 wp = center + ln * (0.035 * S);
    return mul(S_VIEW, float4(wp, 1.0));
}

struct ShadowRoomOut {
    float4 clip_pos : SV_Position;
    float3 world_pos : TEXCOORD0;
    nointerpolation uint face_id : TEXCOORD1;
};

ShadowRoomOut vs_shadow_room(uint vid : SV_VertexID) {
    ShadowRoomOut o;
    if (U_show_room == 0u) {
        o.clip_pos = float4(0.0, 0.0, -2.0, 1.0);
        o.world_pos = float3(0.0, 0.0, 0.0);
        o.face_id = 0u;
        return o;
    }
    float S = max(U_room_scale, 0.25);
    float3 w0 = U_wall_min.xyz;
    float3 w1 = U_wall_max.xyz;
    float3 ws = max(w1 - w0, float3(0.1, 0.08, 0.1));
    float iz = U_wall_min.w;
    float iz0 = iz - 0.03 - 1.0 / 256.0;
    float iz1 = iz + 0.03 - 1.0 / 256.0;

    float3 pn = float3(0.0, 0.0, 0.0);
    uint face_id = 0u;

    if (vid < 48u) {
        face_id = vid / 6u;
        uint ci = vid % 6u;
        float u = 0.0;
        float v = 0.0;
        if (ci == 1u || ci == 2u || ci == 4u) { u = 1.0; }
        if (ci == 2u || ci == 4u || ci == 5u) { v = 1.0; }

        switch (face_id) {
            case 0u: { pn = float3(w0.x + u * ws.x, w0.y, w0.z + v * ws.z); break; }
            case 1u: { pn = float3(w0.x + u * ws.x, w1.y, w0.z + v * ws.z); break; }
            case 2u: { pn = float3(w0.x, w0.y + u * ws.y, w0.z + v * ws.z); break; }
            case 3u: { pn = float3(w1.x, w0.y + u * ws.y, w0.z + v * ws.z); break; }
            case 4u: { pn = float3(w0.x + v * ws.x, w0.y + u * ws.y, w0.z); break; }
            case 5u: { pn = float3(w0.x + v * ws.x, w0.y + u * ws.y, w1.z); break; }
            case 6u: { pn = float3(w0.x + v * ws.x, w0.y + u * ws.y, iz0); break; }
            default: { pn = float3(w0.x + v * ws.x, w0.y + u * ws.y, iz1); break; }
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
        float pz = (dz == 1u) ? iz1 : iz0;
        pn = float3(center_xy.x + cos(ang) * rad, center_xy.y + sin(ang) * rad, pz);
    }

    if (!studio_face_visible(min(face_id, 6u))) {
        o.clip_pos = float4(0.0, 0.0, -2.0, 1.0);
        o.world_pos = float3(0.0, 0.0, 0.0);
        o.face_id = face_id;
        return o;
    }
    float3 wp = pn * S;
    o.clip_pos = mul(S_VIEW, float4(wp, 1.0));
    o.world_pos = wp;
    o.face_id = face_id;
    return o;
}

void fs_shadow_room(ShadowRoomOut frag_in) {
    float S = max(U_room_scale, 0.25);
    float3 w0 = U_wall_min.xyz;
    float3 w1 = U_wall_max.xyz;
    float3 ws = max(w1 - w0, float3(0.1, 0.08, 0.1));
    float iz = U_wall_min.w;
    float3 pn = frag_in.world_pos / S;

    if (frag_in.face_id < 6u) {
        if (df_intersection(pn, U_anim_time, w0, ws, w1.y, iz)) {
            discard;
        }
    } else if (frag_in.face_id < 8u) {
        if (interior_intersection(pn, w0, ws)) {
            discard;
        }
    } else {
        if (pn.y < w0.y || pn.y > w1.y) {
            discard;
        }
    }
}
