#pragma pack_matrix(column_major)

static const float ICYCLETIME = 1.0 / 5.0;
static const float CYCLETIME_OFFSET = 1.0;
static const float PI = 3.141592653;
static const float PI_TYPO = 3.14192653;

static const uint FLAG_EMISSIVE = 1u;
static const uint FLAG_MIRROR = 2u;
static const uint FLAG_EXCLUDE_RADIANCE = 4u;
static const uint FLAG_VISIBLE = 8u;
static const uint FLAG_CAPSULE_SHADOW = 16u;
static const uint FLAG_WALL_DOOR = 32u;
static const uint FLAG_WALL_WINDOW = 64u;
static const uint FLAG_PROXY_BOX = 128u;

static const uint MAT_ROOM = 0u;
static const uint MAT_OBJECT_DIFFUSE = 1u;
static const uint MAT_EMISSIVE = 2u;
static const uint MAT_MIRROR = 3u;

static const uint GRID_X = 24u;
static const uint GRID_Y = 12u;
static const uint GRID_Z = 24u;

static const uint WALL_TILE_SIZE = 128u;
static const uint WALL_ATLAS_COLS = 16u;
static const float WALL_ATLAS_W = 2048.0;
static const float WALL_ATLAS_H = 1536.0;

static const uint PROXY_TILE_SIZE = 64u;
static const uint PROXY_ATLAS_COLS = 24u;
static const float PROXY_ATLAS_W = 1536.0;
static const float PROXY_ATLAS_H = 1024.0;
static const uint MAX_PROXY_SLOTS = 384u;

static const uint LIGHT_SPOT = 0u;
static const uint LIGHT_POINT = 1u;
static const uint LIGHT_DIRECTIONAL = 2u;
static const uint LIGHT_RECT = 3u;
static const uint LIGHT_TORUS = 4u;
static const uint LIGHT_TUBE = 5u;

struct MeshGpu {
    float3 pos;
    float scale;
    float3 aabb_min;
    uint bvh_root;
    float3 aabb_max;
    uint mesh_type; // 0 = tri bvh, 1 = sphere, 2 = box/wall
    float3 color;
    uint flags;
    float emissive_power;
    float rot_y;
    float inv_scale;
    uint tri_offset;
    float3 dims;
    float metallic;
    float4 pbr_params; // x = roughness, y = clearcoat, z = ior, w = wall_tile_base (0 = none, >=1 = 1-based face slot)
    int4 tex_ids;      // x = albedo, y = metallicRoughness, z = normal, w = emissive (-1 = none)
};

struct BvhNodeGpu {
    float3 bmin;
    uint left_or_first;
    float3 bmax;
    uint tri_count;
};

struct TriGpu {
    float4 v0; // xyz = v0, w = uv0.x
    float4 e1; // xyz = e1, w = uv0.y
    float4 e2; // xyz = e2, w = uv1.x
    float4 n0; // xyz = n0, w = uv1.y
    float4 n1; // xyz = n1, w = uv2.x
    float4 n2; // xyz = n2, w = uv2.y
};

struct ProbeSh {
    float4 sh_r;
    float4 sh_g;
    float4 sh_b;
    float4 probe_info;
    float4 reloc;
};

struct LightGpu {
    float3 pos;
    float intensity;
    float3 dir;
    float cos_inner;
    float3 color;
    float cos_outer;
    float range;
    uint cast_shadows;
    uint enabled;
    uint light_type; // 0 = spot, 1 = point, 2 = directional, 3 = rect, 4 = torus, 5 = tube
    float4 shape;    // x = hx / R / hl, y = hy / tubeR, z = twoSided, w = showFixture
};

cbuffer UniformsCB : register(b0, space0) {
    float3 U_cam_pos;
    float  U_anim_time;
    float3 U_cam_right;
    float  U_camera_mode;
    float3 U_cam_up;
    uint   U_mesh_count;
    float3 U_cam_forward;
    int    U_selected_mesh;
    float2 U_resolution;
    float  U_frame_index;
    float  U_scene;
    float  U_room_scale;
    uint   U_light_count;
    uint   U_show_room;
    uint   U_quality;
    float4 U_wall_min;
    float4 U_wall_max;
    float4 U_rad_min;
    float4 U_rad_max;
    float3 U_prev_cam_pos;
    float  U_taa_blend;
    float3 U_prev_cam_right;
    float  U_jitter_x;
    float3 U_prev_cam_up;
    float  U_jitter_y;
    float3 U_prev_cam_forward;
    uint   U_taa_flags;      // bit 0..7 + bit 8 = debugProbeGrid, bit 9..10 = debugProbeMode, bit 11 = hideInvalid, bit 12..18 = studioMask, bit 19 = 3D Cascades GI
    float4 U_vol_params;
    float4 U_ssao_params;    // x = ssao_intensity, y = debug_probe_scale, z = gi_accum_base, w = wall_face_count
    float4 U_ibl_params;
};

struct CapsuleGpu {
    float4 a_rad;
    float4 b_soft;
    float4 cap_meta;
};

cbuffer CapsulesCB : register(b1, space0) {
    uint4 U_cap_header;
    CapsuleGpu CAPSULES[256];
    float4 U_cap_pad[15];
};

StructuredBuffer<MeshGpu> MESHES : register(t0, space0);
StructuredBuffer<BvhNodeGpu> BVH_NODES : register(t1, space0);
StructuredBuffer<TriGpu> TRIS : register(t2, space0);
StructuredBuffer<LightGpu> LIGHTS : register(t3, space0);
Texture2DArray<float4> PBR_TEX : register(t4, space0);
StructuredBuffer<BvhNodeGpu> TLAS_NODES : register(t5, space0);

SamplerState PBR_SAMPLER : register(s0, space0);
SamplerState bilin : register(s1, space0);
SamplerComparisonState shadow_sampler : register(s2, space0);

struct Hit {
    float t;
    float2 uv;
    float2 uvo;
    float2 res;
    float3 n;
    float3 c;
    uint mat_type;
    float2 mesh_uv;
    float3 pbr;
    float3 emissive_c;
};

Hit make_hit(
    float t, float2 uv, float2 uvo, float2 res,
    float3 n, float3 c, uint mat_type, float2 mesh_uv,
    float3 pbr, float3 emissive_c
) {
    Hit h;
    h.t = t;
    h.uv = uv;
    h.uvo = uvo;
    h.res = res;
    h.n = n;
    h.c = c;
    h.mat_type = mat_type;
    h.mesh_uv = mesh_uv;
    h.pbr = pbr;
    h.emissive_c = emissive_c;
    return h;
}

float2 rotate2(float2 p, float ang) {
    float c = cos(ang);
    float s = sin(ang);
    return float2(p.x * c - p.y * s, p.x * s + p.y * c);
}

float3 rot_y_vec(float3 v, float ang) {
    float c = cos(ang);
    float s = sin(ang);
    return float3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

float3 safe_inv(float3 d) {
    return float3(
        abs(d.x) > 1e-8 ? 1.0 / d.x : 1e8,
        abs(d.y) > 1e-8 ? 1.0 / d.y : 1e8,
        abs(d.z) > 1e-8 ? 1.0 / d.z : 1e8
    );
}

uint get_studio_mask() {
    return (U_taa_flags >> 12u) & 0x7fu;
}

bool studio_face_visible(uint idx) {
    return (get_studio_mask() & (1u << idx)) == 0u;
}

bool studio_any_hidden() {
    return get_studio_mask() != 0u;
}

float3 box_face_uv_from_local(float3 lp, float3 dims) {
    float3 sd = max(dims, float3(1e-4, 1e-4, 1e-4));
    float3 q = clamp(lp / sd, float3(-1.0, -1.0, -1.0), float3(1.0, 1.0, 1.0));
    float3 aq = abs(q);
    float3 lhit = q * 0.5 + 0.5;
    if (aq.x >= aq.y && aq.x >= aq.z) {
        uint face = (q.x >= 0.0) ? 0u : 1u;
        return float3(lhit.zy, float(face));
    }
    if (aq.y >= aq.z) {
        uint face = (q.y >= 0.0) ? 2u : 3u;
        return float3(lhit.xz, float(face));
    }
    uint face = (q.z >= 0.0) ? 4u : 5u;
    return float3(lhit.xy, float(face));
}

struct ProxyBoxBounds {
    float3 center;
    float3 he;
};

ProxyBoxBounds proxy_box_bounds(MeshGpu m, float S) {
    ProxyBoxBounds pb;
    if (m.mesh_type == 0u) {
        BvhNodeGpu root = BVH_NODES[m.bvh_root];
        float3 lmin = root.bmin * m.scale;
        float3 lmax = root.bmax * m.scale;
        pb.center = (lmin + lmax) * 0.5;
        pb.he = max((lmax - lmin) * 0.5, float3(0.004 * S, 0.004 * S, 0.004 * S)) + float3(0.002 * S, 0.002 * S, 0.002 * S);
        return pb;
    }
    if (m.mesh_type == 1u) {
        float r = max(m.scale, 0.004 * S) + 0.002 * S;
        pb.center = float3(0.0, 0.0, 0.0);
        pb.he = float3(r, r, r);
        return pb;
    }
    pb.center = float3(0.0, 0.0, 0.0);
    pb.he = max(m.dims, float3(1e-4, 1e-4, 1e-4));
    return pb;
}

float2 repeat2(float2 p, float n) {
    float ang = 2.0 * PI / n;
    float sector = floor(atan2(p.x, p.y) / ang + 0.5);
    return rotate2(p, sector * ang);
}

float dfbox2(float2 p, float2 b) {
    float2 d = abs(p - b * 0.5) - b * 0.5;
    return min(max(d.x, d.y), 0.0) + length(max(d, float2(0.0, 0.0)));
}

float3 get_sun_direction(float t) {
    float nt = CYCLETIME_OFFSET + t * ICYCLETIME;
    return normalize(float3(-sin(nt * 2.4), 1.0, -cos(nt * 2.4)));
}

float3 get_sky_light(float3 d) {
    if (U_scene > 0.5 && U_show_room != 0u && !studio_any_hidden()) { return float3(0.0, 0.0, 0.0); }
    float up = clamp(d.y, -1.0, 1.0);
    float3 zenith = float3(0.36, 0.58, 0.98);
    float3 horizon = float3(0.86, 0.88, 0.94);
    float3 ground = float3(0.28, 0.25, 0.22);
    float3 sky = lerp(horizon, zenith, pow(max(up, 0.0), 0.55));
    if (up < 0.0) {
        sky = lerp(horizon * 0.72, ground, pow(clamp(-up, 0.0, 1.0), 0.6));
    }
    if (U_scene < 0.5 && U_show_room != 0u) {
        return sky * 0.42;
    }
    float3 sun_dir = get_sun_direction(U_anim_time);
    float sun_cos = max(dot(normalize(d), sun_dir), 0.0);
    float mie = pow(sun_cos, 10.0) * 0.35 + pow(sun_cos, 96.0) * 1.4;
    sky += float3(1.0, 0.86, 0.62) * mie * smoothstep(-0.08, 0.25, up);
    return sky * 1.08;
}

float3 eval_procedural_ibl_sky(float3 d_in) {
    float3 d = normalize(d_in);
    float up = clamp(d.y, -1.0, 1.0);
    float3 zenith = float3(0.28, 0.50, 0.96);
    float3 horizon = float3(0.84, 0.87, 0.94);
    float3 ground = float3(0.22, 0.19, 0.17);
    float3 sky = lerp(horizon, zenith, pow(max(up, 0.0), 0.55));
    if (up < 0.0) {
        sky = lerp(horizon * 0.65, ground, pow(clamp(-up, 0.0, 1.0), 0.6));
    }
    float3 sun_dir = normalize(float3(0.55, 0.48, 0.68));
    float sun_cos = max(dot(d, sun_dir), 0.0);
    float mie = pow(sun_cos, 12.0) * 0.42 + pow(sun_cos, 96.0) * 2.1;
    sky += float3(1.0, 0.88, 0.65) * mie * smoothstep(-0.1, 0.25, up);
    return sky;
}

float3 sample_equirect_ibl_tap(float3 d_in, int layer) {
    float3 d = normalize(d_in);
    float phi = acos(clamp(d.y, -1.0, 1.0));
    float theta = atan2(d.z, d.x);
    float2 uv = float2(
        frac(theta / (2.0 * PI)),
        clamp(phi / PI, 0.5 / 512.0, 511.5 / 512.0)
    );
    float3 srgb = PBR_TEX.SampleLevel(PBR_SAMPLER, float3(uv, float(layer)), 0.0).rgb;
    float3 lin = pow(max(srgb, float3(0.0, 0.0, 0.0)), float3(2.2, 2.2, 2.2));
    float peak = max(lin.x, max(lin.y, lin.z));
    return lin * (1.0 + 1.15 * peak);
}

float3 sample_ibl_env(float3 dir_in, float roughness) {
    float3 d = normalize(rot_y_vec(dir_in, U_ibl_params.y));
    float intensity = max(0.0, U_ibl_params.x);
    if (intensity <= 1e-5) { return float3(0.0, 0.0, 0.0); }
    if (U_ibl_params.z < -0.5) {
        return eval_procedural_ibl_sky(d) * intensity;
    }
    int layer = int(round(U_ibl_params.z));
    if (roughness <= 0.08) {
        return sample_equirect_ibl_tap(d, layer) * intensity;
    }
    float3 up_ref = (abs(d.y) > 0.95) ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
    float3 tang = normalize(cross(up_ref, d));
    float3 bitang = cross(d, tang);
    float spread = clamp(roughness * roughness * 0.28, 0.0, 0.35);
    float3 acc = sample_equirect_ibl_tap(d, layer) * 0.36;
    acc += sample_equirect_ibl_tap(d + tang * spread, layer) * 0.16;
    acc += sample_equirect_ibl_tap(d - tang * spread, layer) * 0.16;
    acc += sample_equirect_ibl_tap(d + bitang * spread, layer) * 0.16;
    acc += sample_equirect_ibl_tap(d - bitang * spread, layer) * 0.16;
    return acc * intensity;
}

float3 get_background_env(float3 d) {
    if ((U_taa_flags & 64u) != 0u && (U_taa_flags & 128u) != 0u) {
        return sample_ibl_env(d, 0.02);
    }
    return get_sky_light(d);
}

float3 get_sun_light(float t) {
    if (U_show_room != 0u) { return float3(0.0, 0.0, 0.0); }
    return float3(1.0, 0.9, 0.65) * 2.5;
}

float3 palette(float t) {
    return 0.5 + 0.5 * cos(2.0 * PI * (float3(t, t, t) + float3(0.0, 0.33, 0.67)));
}

float3 surf_mat(int id) {
    int sc = int(U_scene + 0.5);
    float t = U_anim_time;
    if (sc == 1) {
        return float3(0.55, 0.55, 0.55);
    } else if (sc == 2) {
        switch (id) {
            case 1: return float3(3.0, 2.3, 1.5);
            case 2: return float3(0.95, 0.04, 0.04);
            case 3: return float3(0.04, 0.9, 0.1);
            case 4: return float3(0.06, 0.16, 1.0);
            default: return float3(0.55, 0.55, 0.55);
        }
    } else if (sc == 3) {
        if (id == 4) {
            return (0.7 + 0.3 * palette(t * 0.05)) * 5.5;
        }
        return float3(0.4, 0.4, 0.4);
    } else if (sc == 4) {
        float pulse = 0.35 + 0.65 * (0.5 + 0.5 * sin(t * 2.5));
        if (id == 2) { return palette(t * 0.15) * 7.0 * pulse; }
        if (id == 3) { return palette(t * 0.15 + 0.5) * 7.0 * pulse; }
        return float3(0.18, 0.18, 0.18);
    }
    switch (id) {
        case 2: return float3(0.9, 0.1, 0.1);
        case 3: return float3(0.05, 0.95, 0.1);
        case 6: return float3(0.99, 0.99, 0.99);
        default: return float3(0.9, 0.9, 0.9);
    }
}

bool interior_intersection(float3 p, float3 w0, float3 ws) {
    float r_scale = min(1.0, min(ws.x, ws.y * 2.0));
    if (length(p.xy - float2(w0.x + 0.5 * ws.x, w0.y)) < 0.25 * r_scale) { return true; }
    if (length(p.xy - float2(w0.x + 0.87 * ws.x, w0.y + 0.5 * ws.y)) < 0.12 * r_scale) { return true; }
    return false;
}

bool df_intersection(float3 p, float t, float3 w0, float3 ws, float y1, float iz) {
    if (U_scene > 0.5) { return false; }
    float nt = CYCLETIME_OFFSET + t * ICYCLETIME;
    float cx = w0.x + (0.21 + (sin(nt) * 0.5 + 0.5) * 0.58) * ws.x;
    float cz = w0.z + (0.21 + (cos(nt) * 0.5 + 0.5) * 0.58) * ws.z;
    float3 rp = p - float3(cx, y1, cz);
    float2 rep = repeat2(rp.xz, 8.0);
    float r = length(rp.xz);
    if (p.y > y1 - 0.01 && abs(p.z - iz) > 0.04 && r < 0.2 && abs(r - 0.1375) > 0.01 &&
        dfbox2(float2(rep.x + 0.01, rep.y - 0.015), float2(0.02, 0.3)) > 0.0) {
        return true;
    }
    return false;
}

float3 aquad(float3 p, float3 d, float3 v_tan, float3 v_bit, float3 v_nor, float2 p_size) {
    float nor_dot = dot(v_nor, d);
    float p_dot = dot(v_nor, p);
    if (sign(nor_dot * p_dot) < -0.5) {
        float t = -p_dot / nor_dot;
        float2 hit2 = float2(dot(p + d * t, v_tan), dot(p + d * t, v_bit));
        if (dfbox2(hit2, p_size) <= 0.0) { return float3(hit2, t); }
    }
    return float3(-1.0, -1.0, -1.0);
}

struct BoxHit {
    float2 near_far;
    float3 n;
};

BoxHit abox_normal(float3 origin, float3 idir, float3 bmin, float3 bmax) {
    float3 t_min = (bmin - origin) * idir;
    float3 t_max = (bmax - origin) * idir;
    float3 t1 = min(t_min, t_max);
    float3 t2 = max(t_min, t_max);
    float3 signdir = -(max(float3(0.0, 0.0, 0.0), sign(idir)) * 2.0 - 1.0);
    float3 n;
    if (t1.x > max(t1.y, t1.z)) {
        n = float3(signdir.x, 0.0, 0.0);
    } else if (t1.y > t1.z) {
        n = float3(0.0, signdir.y, 0.0);
    } else {
        n = float3(0.0, 0.0, signdir.z);
    }
    BoxHit bh;
    bh.near_far = float2(max(max(t1.x, t1.y), t1.z), min(min(t2.x, t2.y), t2.z));
    bh.n = n;
    return bh;
}

struct WallOpeningBounds {
    bool is_open;
    float ox;
    float oy0;
    float oy1;
};

WallOpeningBounds wall_opening_bounds(float3 dims, uint flags) {
    WallOpeningBounds res;
    res.is_open = false;
    res.ox = 0.0;
    res.oy0 = 0.0;
    res.oy1 = 0.0;
    uint open_mode = (flags >> 5u) & 3u;
    if (open_mode != 1u && open_mode != 2u) {
        return res;
    }
    float len = 2.0 * dims.x;
    float h = 2.0 * dims.y;
    float thick = 2.0 * dims.z;
    if (len < thick * 2.4 || h < 0.08) {
        return res;
    }
    float raw_half_w = (open_mode == 1u)
        ? min(dims.x * 0.54, max(dims.x * 0.20, dims.y * 0.48))
        : min(dims.x * 0.56, max(dims.x * 0.24, dims.y * 0.62));
    float margin_x = max(0.02 * dims.y, dims.z * 0.55);
    float ox = min(raw_half_w, dims.x - margin_x);
    if (ox <= 0.02 * dims.x) {
        return res;
    }
    res.is_open = true;
    res.ox = ox;
    if (open_mode == 1u) {
        float door_h = min(h * 0.80, max(h * 0.55, h - thick * 1.4));
        res.oy0 = -dims.y - max(0.001, dims.y * 0.01);
        res.oy1 = -dims.y + door_h;
    } else {
        res.oy0 = -dims.y + h * 0.34;
        res.oy1 = -dims.y + h * 0.78;
    }
    return res;
}

bool is_wall_inner_reveal(float3 lp, float3 wn, MeshGpu m) {
    if ((m.flags & (FLAG_WALL_DOOR | FLAG_WALL_WINDOW)) == 0u) {
        return false;
    }
    float3 ln = rot_y_vec(wn, -m.rot_y);
    return abs(lp.z) < m.dims.z * 0.98 &&
           ((abs(ln.x) > 0.5 && abs(lp.x) < m.dims.x * 0.95) ||
            (abs(ln.y) > 0.5 && abs(lp.y) < m.dims.y * 0.95));
}

bool wall_cutout_discard(float3 lp, float3 ln, float3 dims, uint flags) {
    WallOpeningBounds ob = wall_opening_bounds(dims, flags);
    if (!ob.is_open) {
        return false;
    }
    if (abs(ln.z) > 0.5) {
        return abs(lp.x) < ob.ox && lp.y > ob.oy0 && lp.y < ob.oy1;
    }
    if (ln.y < -0.5 && abs(lp.y + dims.y) < max(0.005, dims.y * 0.04)) {
        return ob.oy0 < -dims.y && abs(lp.x) < ob.ox;
    }
    return false;
}

BoxHit intersect_wall_box_csg(float3 lp, float3 ld, float3 dims, uint flags) {
    BoxHit miss;
    miss.near_far = float2(-1.0, -1.0);
    miss.n = float3(0.0, 0.0, 0.0);

    float3 idir = safe_inv(ld);
    BoxHit bh = abox_normal(lp, idir, -dims, dims);
    float t_near = bh.near_far.x;
    float t_far = bh.near_far.y;
    if (t_far <= max(t_near, 0.0) || t_far <= 1e-4) {
        return miss;
    }
    WallOpeningBounds ob = wall_opening_bounds(dims, flags);
    if (!ob.is_open) {
        if (t_near > 1e-4) {
            BoxHit ok;
            ok.near_far = float2(t_near, t_far);
            ok.n = bh.n;
            return ok;
        }
        return miss;
    }

    float hz_pad = dims.z + max(0.02, dims.z * 0.25);
    float3 h_min_v = (float3(-ob.ox, ob.oy0, -hz_pad) - lp) * idir;
    float3 h_max_v = (float3(ob.ox, ob.oy1, hz_pad) - lp) * idir;
    float3 h1 = min(h_min_v, h_max_v);
    float3 h2 = max(h_min_v, h_max_v);
    float h_near = max(max(h1.x, h1.y), h1.z);
    float h_far = min(min(h2.x, h2.y), h2.z);

    if (h_near >= h_far || h_far <= t_near || h_near >= t_far) {
        if (t_near > 1e-4) {
            BoxHit ok;
            ok.near_far = float2(t_near, t_far);
            ok.n = bh.n;
            return ok;
        }
        return miss;
    }
    if (t_near < h_near) {
        if (t_near > 1e-4) {
            BoxHit ok;
            ok.near_far = float2(t_near, h_near);
            ok.n = bh.n;
            return ok;
        }
        if (h_near > 1e-4) {
            return miss;
        }
    }
    if (h_far < t_far && h_far > 1e-4) {
        float3 signdir = -(max(float3(0.0, 0.0, 0.0), sign(idir)) * 2.0 - 1.0);
        float3 n_exit;
        if (h2.x < min(h2.y, h2.z)) {
            n_exit = float3(signdir.x, 0.0, 0.0);
        } else if (h2.y < h2.z) {
            n_exit = float3(0.0, signdir.y, 0.0);
        } else {
            n_exit = float3(0.0, 0.0, signdir.z);
        }
        BoxHit ok;
        ok.near_far = float2(h_far, t_far);
        ok.n = n_exit;
        return ok;
    }
    return miss;
}

float abox_fast(float3 origin, float3 idir, float3 bmin, float3 bmax, float max_t) {
    float3 t1 = (bmin - origin) * idir;
    float3 t2 = (bmax - origin) * idir;
    float3 tmin_v = min(t1, t2);
    float3 tmax_v = max(t1, t2);
    float tnear = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 0.0));
    float tfar = min(min(tmax_v.x, tmax_v.y), min(tmax_v.z, max_t));
    if (tfar >= tnear) { return tnear; }
    return 1e30;
}

float asphere(float3 p, float3 d, float r) {
    float a = dot(p, p) - r * r;
    float b = 2.0 * dot(p, d);
    float re = b * b * 0.25 - a;
    if (dot(p, d) < 0.0 && re > 0.0) {
        return -b * 0.5 - sqrt(re);
    }
    return -1.0;
}

float acyl_z(float3 p, float3 d, float r) {
    float dd = dot(d.xy, d.xy);
    if (dd < 1e-10) { return -1.0; }
    float a = (dot(p.xy, p.xy) - r * r) / dd;
    float b = 2.0 * dot(p.xy, d.xy) / dd;
    float re = b * b * 0.25 - a;
    if (re > 0.0) {
        return -b * 0.5 + sqrt(re);
    }
    return -1.0;
}

struct BvhHit {
    float t;
    float3 n;
    float2 uv;
};

BvhHit trace_bvh_closest(uint root, float3 lp, float3 ld, float max_t) {
    BvhHit res;
    res.t = max_t;
    res.n = float3(0.0, 0.0, 0.0);
    res.uv = float2(0.0, 0.0);
    bool hit_any = false;
    float3 lid = safe_inv(ld);

    uint stack[48];
    int sp = 0;

    BvhNodeGpu root_node = BVH_NODES[root];
    if (abox_fast(lp, lid, root_node.bmin, root_node.bmax, res.t) < 1e29) {
        stack[0] = root;
        sp = 1;
    }

    while (sp > 0) {
        sp = sp - 1;
        BvhNodeGpu node = BVH_NODES[stack[sp]];
        if (node.tri_count > 0u) {
            uint first = node.left_or_first;
            uint end = first + node.tri_count;
            for (uint ti = first; ti < end; ti = ti + 1u) {
                TriGpu tri = TRIS[ti];
                float3 pvec = cross(ld, tri.e2.xyz);
                float det = dot(tri.e1.xyz, pvec);
                if (abs(det) < 1e-7) { continue; }
                float inv_det = 1.0 / det;
                float3 tvec = lp - tri.v0.xyz;
                float u = dot(tvec, pvec) * inv_det;
                if (u < 0.0 || u > 1.0) { continue; }
                float3 qvec = cross(tvec, tri.e1.xyz);
                float v = dot(ld, qvec) * inv_det;
                if (v < 0.0 || u + v > 1.0) { continue; }
                float t = dot(tri.e2.xyz, qvec) * inv_det;
                if (t > 1e-5 && t < res.t) {
                    res.t = t;
                    float w0 = 1.0 - u - v;
                    float3 n_raw = tri.n0.xyz * w0 + tri.n1.xyz * u + tri.n2.xyz * v;
                    float n_len = length(n_raw);
                    float3 face_n = cross(tri.e1.xyz, tri.e2.xyz);
                    float f_len = length(face_n);
                    float3 n = (f_len > 1e-6) ? (face_n / max(f_len, 1e-6)) : float3(0.0, 1.0, 0.0);
                    if (n_len > 1e-5) {
                        n = n_raw / n_len;
                    }
                    if (dot(n, ld) > 0.0) { n = -n; }
                    res.n = n;

                    float2 uv0 = float2(tri.v0.w, tri.e1.w);
                    float2 uv1 = float2(tri.e2.w, tri.n0.w);
                    float2 uv2 = float2(tri.n1.w, tri.n2.w);
                    res.uv = uv0 * w0 + uv1 * u + uv2 * v;
                    hit_any = true;
                }
            }
        } else {
            uint lc = node.left_or_first;
            uint rc = lc + 1u;
            BvhNodeGpu ln = BVH_NODES[lc];
            BvhNodeGpu rn = BVH_NODES[rc];
            float tl = abox_fast(lp, lid, ln.bmin, ln.bmax, res.t);
            float tr = abox_fast(lp, lid, rn.bmin, rn.bmax, res.t);
            if (tl < 1e29 && tr < 1e29) {
                if (tl < tr) {
                    if (sp < 47) { stack[sp] = rc; sp = sp + 1; stack[sp] = lc; sp = sp + 1; }
                } else {
                    if (sp < 47) { stack[sp] = lc; sp = sp + 1; stack[sp] = rc; sp = sp + 1; }
                }
            } else if (tl < 1e29) {
                if (sp < 48) { stack[sp] = lc; sp = sp + 1; }
            } else if (tr < 1e29) {
                if (sp < 48) { stack[sp] = rc; sp = sp + 1; }
            }
        }
    }

    if (!hit_any) {
        res.t = -1.0;
    }
    return res;
}

bool trace_bvh_any(uint root, float3 lp, float3 ld, float max_t) {
    float3 lid = safe_inv(ld);
    uint stack[48];
    int sp = 0;

    BvhNodeGpu root_node = BVH_NODES[root];
    if (abox_fast(lp, lid, root_node.bmin, root_node.bmax, max_t) < 1e29) {
        stack[0] = root;
        sp = 1;
    }

    while (sp > 0) {
        sp = sp - 1;
        BvhNodeGpu node = BVH_NODES[stack[sp]];
        if (node.tri_count > 0u) {
            uint first = node.left_or_first;
            uint end = first + node.tri_count;
            for (uint ti = first; ti < end; ti = ti + 1u) {
                TriGpu tri = TRIS[ti];
                float3 pvec = cross(ld, tri.e2.xyz);
                float det = dot(tri.e1.xyz, pvec);
                if (abs(det) < 1e-7) { continue; }
                float inv_det = 1.0 / det;
                float3 tvec = lp - tri.v0.xyz;
                float u = dot(tvec, pvec) * inv_det;
                if (u < 0.0 || u > 1.0) { continue; }
                float3 qvec = cross(tvec, tri.e1.xyz);
                float v = dot(ld, qvec) * inv_det;
                if (v < 0.0 || u + v > 1.0) { continue; }
                float t = dot(tri.e2.xyz, qvec) * inv_det;
                if (t > 1e-5 && t < max_t) {
                    return true;
                }
            }
        } else {
            uint lc = node.left_or_first;
            uint rc = lc + 1u;
            BvhNodeGpu ln = BVH_NODES[lc];
            BvhNodeGpu rn = BVH_NODES[rc];
            float tl = abox_fast(lp, lid, ln.bmin, ln.bmax, max_t);
            float tr = abox_fast(lp, lid, rn.bmin, rn.bmax, max_t);
            if (tl < 1e29 && tr < 1e29) {
                if (tl < tr) {
                    if (sp < 47) { stack[sp] = rc; sp = sp + 1; stack[sp] = lc; sp = sp + 1; }
                } else {
                    if (sp < 47) { stack[sp] = lc; sp = sp + 1; stack[sp] = rc; sp = sp + 1; }
                }
            } else if (tl < 1e29) {
                if (sp < 48) { stack[sp] = lc; sp = sp + 1; }
            } else if (tr < 1e29) {
                if (sp < 48) { stack[sp] = rc; sp = sp + 1; }
            }
        }
    }
    return false;
}

// Rows are nb (tangent/right), nt (bitangent/up), n (normal/forward), matching WGSL row-vector mul(v, tbn(n)).
float3x3 tbn(float3 n) {
    float3 nb;
    float3 nt;
    if (abs(n.y) > 0.999) {
        nb = float3(1.0, 0.0, 0.0);
        nt = float3(0.0, 0.0, 1.0);
    } else {
        nb = normalize(cross(n, float3(0.0, 1.0, 0.0)));
        nt = normalize(cross(nb, n));
    }
    return float3x3(nb, nt, n);
}

struct CamBasis {
    float3 pos;
    float3 right;
    float3 up;
    float3 forward;
};

CamBasis get_cam_basis() {
    CamBasis cb;
    float S = max(U_room_scale, 0.25);
    if (U_camera_mode > 0.5) {
        float nt = CYCLETIME_OFFSET + U_anim_time * ICYCLETIME;
        float cycle_time = (nt - CYCLETIME_OFFSET) * 2.0;
        float3 pos = float3(0.5, 0.2, 0.2 + (cos(cycle_time) * 0.5 + 0.5) * 0.6) * S;
        float sun_a = nt * 2.4;
        float3 tgt = float3(sin(sun_a) * 0.5 + 0.5, 0.1, cos(sun_a) * 0.5 + 0.5) * S;
        float3 fwd = normalize(tgt - pos);
        float3x3 bt = tbn(fwd);
        cb.pos = pos;
        cb.right = bt[0];
        cb.up = bt[1];
        cb.forward = fwd;
        return cb;
    }
    cb.pos = U_cam_pos;
    cb.right = U_cam_right;
    cb.up = U_cam_up;
    cb.forward = U_cam_forward;
    return cb;
}

uint mesh_hit_mat_type(MeshGpu m) {
    if ((m.flags & FLAG_EMISSIVE) != 0u) { return MAT_EMISSIVE; }
    if ((m.flags & FLAG_MIRROR) != 0u) { return MAT_MIRROR; }
    return MAT_OBJECT_DIFFUSE;
}

Hit resolve_mesh_hit(MeshGpu m, float hit_t, float3 wn_in, float2 mesh_uv) {
    float3 wn = wn_in;
    float3 albedo = m.color;
    float metallic = m.metallic;
    float roughness = max(0.04, m.pbr_params.x);
    float clearcoat = m.pbr_params.y;
    float3 emissive_c = float3(0.0, 0.0, 0.0);

    if (m.tex_ids.x >= 0) {
        float3 srgb = PBR_TEX.SampleLevel(PBR_SAMPLER, float3(mesh_uv, float(m.tex_ids.x)), 0.0).xyz;
        albedo *= pow(max(srgb, float3(0.0, 0.0, 0.0)), float3(2.2, 2.2, 2.2));
    }
    if (m.tex_ids.y >= 0) {
        float4 mr = PBR_TEX.SampleLevel(PBR_SAMPLER, float3(mesh_uv, float(m.tex_ids.y)), 0.0);
        roughness = max(0.04, roughness * mr.g);
        metallic = clamp(metallic * mr.b, 0.0, 1.0);
    }
    if (m.tex_ids.z >= 0) {
        float3 nm = PBR_TEX.SampleLevel(PBR_SAMPLER, float3(mesh_uv, float(m.tex_ids.z)), 0.0).xyz * 2.0 - 1.0;
        float3 perturbed = normalize(mul(nm, tbn(wn)));
        if (dot(perturbed, wn) > 0.05) {
            wn = perturbed;
        }
    }
    if (m.tex_ids.w >= 0) {
        float3 esrgb = PBR_TEX.SampleLevel(PBR_SAMPLER, float3(mesh_uv, float(m.tex_ids.w)), 0.0).xyz;
        emissive_c = pow(max(esrgb, float3(0.0, 0.0, 0.0)), float3(2.2, 2.2, 2.2)) * m.emissive_power;
    }

    uint mt = mesh_hit_mat_type(m);
    if (mt == MAT_EMISSIVE) {
        albedo = m.color * m.emissive_power;
        emissive_c = albedo;
    }

    return make_hit(
        hit_t,
        float2(1.0, 1.0),
        float2(-1.0, -1.0),
        float2(-1.0, -1.0),
        wn,
        albedo,
        mt,
        mesh_uv,
        float3(metallic, roughness, clearcoat),
        emissive_c
    );
}

Hit trace_ray_internal(float3 p, float3 d, float maxt, float time, bool include_excluded, bool skip_bvh) {
    Hit info = make_hit(
        maxt,
        float2(-1.0, -1.0),
        float2(-1.0, -1.0),
        float2(-1.0, -1.0),
        float3(-20.0, -20.0, -20.0),
        float3(-1.0, -1.0, -1.0),
        MAT_ROOM,
        float2(0.0, 0.0),
        float3(0.0, 0.85, 0.0),
        float3(0.0, 0.0, 0.0)
    );
    float S = max(U_room_scale, 0.25);
    float3 pn = p / S;
    float3 uvt;
    float3 sp;
    float st;

    float3 w0 = U_wall_min.xyz;
    float3 w1 = U_wall_max.xyz;
    float3 ws = max(w1 - w0, float3(0.1, 0.08, 0.1));
    float iz = U_wall_min.w;
    float iz0 = iz - 0.03 - 1.0 / 256.0;
    float iz1 = iz + 0.03 - 1.0 / 256.0;

    if (U_show_room != 0u) {
        if (studio_face_visible(0u)) {
            uvt = aquad(pn - w0, d, float3(1.0, 0.0, 0.0), float3(0.0, 0.0, 1.0), float3(0.0, 1.0, 0.0), ws.xz);
            if (uvt.z > -0.5 && uvt.z * S < info.t && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) {
                info = make_hit(uvt.z * S, uvt.xy / ws.xz, float2(0.0, 0.0), float2(256.0, 256.0), float3(0.0, 1.0, 0.0), surf_mat(0), MAT_ROOM, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }
        }

        if (studio_face_visible(1u)) {
            uvt = aquad(pn - float3(w0.x, w1.y, w0.z), d, float3(1.0, 0.0, 0.0), float3(0.0, 0.0, 1.0), float3(0.0, 1.0, 0.0), ws.xz);
            if (uvt.z > -0.5 && uvt.z * S < info.t && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) {
                float3 cm = surf_mat(1);
                uint mt = (max(cm.x, max(cm.y, cm.z)) > 1.0) ? MAT_EMISSIVE : MAT_ROOM;
                info = make_hit(uvt.z * S, uvt.xy / ws.xz, float2(256.0, 0.0), float2(256.0, 256.0), float3(0.0, -1.0, 0.0), cm, mt, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }
        }

        if (studio_face_visible(2u)) {
            uvt = aquad(pn - w0, d, float3(0.0, 1.0, 0.0), float3(0.0, 0.0, 1.0), float3(1.0, 0.0, 0.0), ws.yz);
            if (uvt.z > -0.5 && uvt.z * S < info.t && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) {
                float3 cm = surf_mat(2);
                uint mt = (max(cm.x, max(cm.y, cm.z)) > 1.0) ? MAT_EMISSIVE : MAT_ROOM;
                info = make_hit(uvt.z * S, float2(uvt.x / (ws.y * 2.0), uvt.y / ws.z), float2(512.0, 0.0), float2(128.0, 256.0), float3(1.0, 0.0, 0.0), cm, mt, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }
        }

        if (studio_face_visible(3u)) {
            uvt = aquad(pn - float3(w1.x, w0.y, w0.z), d, float3(0.0, 1.0, 0.0), float3(0.0, 0.0, 1.0), float3(-1.0, 0.0, 0.0), ws.yz);
            if (uvt.z > -0.5 && uvt.z * S < info.t && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) {
                float3 cm = surf_mat(3);
                uint mt = (max(cm.x, max(cm.y, cm.z)) > 1.0) ? MAT_EMISSIVE : MAT_ROOM;
                info = make_hit(uvt.z * S, float2(uvt.x / (ws.y * 2.0), uvt.y / ws.z), float2(640.0, 0.0), float2(128.0, 256.0), float3(-1.0, 0.0, 0.0), cm, mt, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }
        }

        if (studio_face_visible(4u)) {
            uvt = aquad(pn - w0, d, float3(0.0, 1.0, 0.0), float3(1.0, 0.0, 0.0), float3(0.0, 0.0, -1.0), ws.yx);
            if (uvt.z > -0.5 && uvt.z * S < info.t && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) {
                float3 cm = surf_mat(4);
                uint mt = (max(cm.x, max(cm.y, cm.z)) > 1.0) ? MAT_EMISSIVE : MAT_ROOM;
                info = make_hit(uvt.z * S, float2(uvt.x / (ws.y * 2.0), uvt.y / ws.x), float2(768.0, 0.0), float2(128.0, 256.0), float3(0.0, 0.0, 1.0), cm, mt, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }
        }

        if (studio_face_visible(5u)) {
            uvt = aquad(pn - float3(w0.x, w0.y, w1.z), d, float3(0.0, 1.0, 0.0), float3(1.0, 0.0, 0.0), float3(0.0, 0.0, -1.0), ws.yx);
            if (uvt.z > -0.5 && uvt.z * S < info.t && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) {
                float3 cm = surf_mat(5);
                uint mt = (max(cm.x, max(cm.y, cm.z)) > 1.0) ? MAT_EMISSIVE : MAT_ROOM;
                info = make_hit(uvt.z * S, float2(uvt.x / (ws.y * 2.0), uvt.y / ws.x), float2(896.0, 0.0), float2(128.0, 256.0), float3(0.0, 0.0, -1.0), cm, mt, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }
        }

        if (studio_face_visible(6u)) {
            uvt = aquad(pn - float3(w0.x, w0.y, iz0), d, float3(0.0, 1.0, 0.0), float3(1.0, 0.0, 0.0), float3(0.0, 0.0, -1.0), ws.yx);
            if (uvt.z > -0.5 && uvt.z * S < info.t && !interior_intersection(pn + d * uvt.z, w0, ws)) {
                info = make_hit(uvt.z * S, float2(uvt.x / (ws.y * 2.0), uvt.y / ws.x), float2(1024.0, 0.0), float2(128.0, 256.0), float3(0.0, 0.0, -1.0), surf_mat(6), MAT_ROOM, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }

            uvt = aquad(pn - float3(w0.x, w0.y, iz1), d, float3(0.0, 1.0, 0.0), float3(1.0, 0.0, 0.0), float3(0.0, 0.0, -1.0), ws.yx);
            if (uvt.z > -0.5 && uvt.z * S < info.t && !interior_intersection(pn + d * uvt.z, w0, ws)) {
                info = make_hit(uvt.z * S, float2(uvt.x / (ws.y * 2.0), uvt.y / ws.x), float2(1152.0, 0.0), float2(128.0, 256.0), float3(0.0, 0.0, 1.0), surf_mat(6), MAT_ROOM, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }

            float r_scale = min(1.0, min(ws.x, ws.y * 2.0));
            sp = pn - float3(w0.x + 0.5 * ws.x, w0.y, 0.0);
            st = acyl_z(sp, d, 0.25 * r_scale);
            if (st > 0.0 && st * S < info.t && sp.z + d.z * st >= iz0 && sp.z + d.z * st <= iz1) {
                info = make_hit(st * S, float2(1.0, 1.0), float2(-1.0, -1.0), float2(-1.0, -1.0), float3(-normalize(sp.xy + d.xy * st), 0.0), float3(0.0, 0.0, 0.0), MAT_OBJECT_DIFFUSE, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }

            sp = pn - float3(w0.x + 0.87 * ws.x, w0.y + 0.5 * ws.y, 0.0);
            st = acyl_z(sp, d, 0.12 * r_scale);
            if (st > 0.0 && st * S < info.t && sp.z + d.z * st >= iz0 && sp.z + d.z * st <= iz1) {
                info = make_hit(st * S, float2(1.0, 1.0), float2(-1.0, -1.0), float2(-1.0, -1.0), float3(-normalize(sp.xy + d.xy * st), 0.0), float3(0.0, 0.0, 0.0), MAT_OBJECT_DIFFUSE, float2(0.0, 0.0), float3(0.0, 0.9, 0.0), float3(0.0, 0.0, 0.0));
            }
        }
    }

    if (int(U_scene + 0.5) == 1) {
        float3 swarm_center = w0 + ws * 0.5;
        for (int i = 0; i < 9; i = i + 1) {
            float fi = float(i);
            float ph = fi * 2.3999632;
            float3 center = swarm_center + float3(
                0.34 * ws.x * sin(time * 0.7 + ph),
                0.34 * ws.y * sin(time * 1.1 + ph * 1.7),
                0.34 * ws.z * cos(time * 0.7 + ph)
            );
            sp = pn - center;
            st = asphere(sp, d, 0.035);
            if (st > 0.0 && st * S < info.t) {
                float3 col = palette(fi / 9.0) * 5.0;
                info = make_hit(st * S, float2(1.0, 1.0), float2(-1.0, -1.0), float2(-1.0, -1.0), normalize(sp + d * st), col, MAT_EMISSIVE, float2(0.0, 0.0), float3(0.0, 1.0, 0.0), col);
            }
        }
    }

    if ((U_taa_flags & 4u) != 0u && U_mesh_count > 0u) {
        float3 idir = safe_inv(d);
        uint tlas_stack[48];
        int tsp = 0;

        BvhNodeGpu tlas_root = TLAS_NODES[0u];
        if (abox_fast(p, idir, tlas_root.bmin, tlas_root.bmax, info.t) < 1e29) {
            tlas_stack[0] = 0u;
            tsp = 1;
        }

        while (tsp > 0) {
            tsp = tsp - 1;
            BvhNodeGpu tnode = TLAS_NODES[tlas_stack[tsp]];
            if (tnode.tri_count > 0u) {
                if (abox_fast(p, idir, tnode.bmin, tnode.bmax, info.t) >= 1e29) { continue; }
                MeshGpu m = MESHES[tnode.left_or_first];
                if ((m.flags & FLAG_VISIBLE) == 0u) { continue; }
                if (!include_excluded && (m.flags & FLAG_EXCLUDE_RADIANCE) != 0u) { continue; }
                if (skip_bvh && m.mesh_type == 0u) { continue; }

                if (m.mesh_type == 1u) {
                    float3 rel = p - m.pos;
                    float hit_t = asphere(rel, d, m.scale);
                    if (hit_t > -0.5 && hit_t < info.t) {
                        float3 wn = normalize(rel + d * hit_t);
                        float2 sph_uv = float2(atan2(wn.z, wn.x) / (2.0 * PI) + 0.5, acos(clamp(wn.y, -1.0, 1.0)) / PI);
                        info = resolve_mesh_hit(m, hit_t, wn, sph_uv);
                        info.uvo.x = float(tnode.left_or_first);
                    }
                } else if (m.mesh_type == 2u) {
                    float3 lp = rot_y_vec(p - m.pos, -m.rot_y);
                    float3 ld = rot_y_vec(d, -m.rot_y);
                    BoxHit bh = intersect_wall_box_csg(lp, ld, m.dims, m.flags);
                    if (bh.near_far.x > 0.0 && bh.near_far.y > bh.near_far.x && bh.near_far.x < info.t) {
                        float3 lhit = (lp + ld * bh.near_far.x) / max(m.dims, float3(1e-4, 1e-4, 1e-4)) * 0.5 + 0.5;
                        float2 box_uv = lhit.xy;
                        if (abs(bh.n.x) > 0.5) {
                            box_uv = lhit.zy;
                        } else if (abs(bh.n.y) > 0.5) {
                            box_uv = lhit.xz;
                        }
                        float3 wn = normalize(rot_y_vec(bh.n, m.rot_y));
                        info = resolve_mesh_hit(m, bh.near_far.x, wn, box_uv);
                        info.uvo.x = float(tnode.left_or_first);
                    }
                } else {
                    float3 lp = rot_y_vec(p - m.pos, -m.rot_y) * m.inv_scale;
                    float3 ld = rot_y_vec(d, -m.rot_y) * m.inv_scale;
                    BvhHit bvh_hit = trace_bvh_closest(m.bvh_root, lp, ld, info.t);
                    if (bvh_hit.t > 0.0 && bvh_hit.t < info.t) {
                        float3 wn = normalize(rot_y_vec(bvh_hit.n, m.rot_y));
                        info = resolve_mesh_hit(m, bvh_hit.t, wn, bvh_hit.uv);
                        info.uvo.x = float(tnode.left_or_first);
                    }
                }
            } else {
                uint lc = tnode.left_or_first;
                uint rc = lc + 1u;
                BvhNodeGpu ln = TLAS_NODES[lc];
                BvhNodeGpu rn = TLAS_NODES[rc];
                float tl = abox_fast(p, idir, ln.bmin, ln.bmax, info.t);
                float tr = abox_fast(p, idir, rn.bmin, rn.bmax, info.t);
                if (tl < 1e29 && tr < 1e29) {
                    if (tl < tr) {
                        if (tsp < 47) { tlas_stack[tsp] = rc; tsp = tsp + 1; tlas_stack[tsp] = lc; tsp = tsp + 1; }
                    } else {
                        if (tsp < 47) { tlas_stack[tsp] = lc; tsp = tsp + 1; tlas_stack[tsp] = rc; tsp = tsp + 1; }
                    }
                } else if (tl < 1e29) {
                    if (tsp < 48) { tlas_stack[tsp] = lc; tsp = tsp + 1; }
                } else if (tr < 1e29) {
                    if (tsp < 48) { tlas_stack[tsp] = rc; tsp = tsp + 1; }
                }
            }
        }
    }

    return info;
}

Hit trace_ray(float3 p, float3 d, float maxt, float time, bool include_excluded) {
    return trace_ray_internal(p, d, maxt, time, include_excluded, false);
}

Hit trace_ray_analytic(float3 p, float3 d, float maxt, float time, bool include_excluded) {
    return trace_ray_internal(p, d, maxt, time, include_excluded, true);
}

bool trace_any_hit_impl(float3 p, float3 d, float maxt, float time, bool include_excluded, bool skip_capsule_casters) {
    float S = max(U_room_scale, 0.25);
    float3 pn = p / S;
    float maxt_n = maxt / S;
    float3 uvt;
    float3 sp;
    float st;

    float3 w0 = U_wall_min.xyz;
    float3 w1 = U_wall_max.xyz;
    float3 ws = max(w1 - w0, float3(0.1, 0.08, 0.1));
    float iz = U_wall_min.w;
    float iz0 = iz - 0.03 - 1.0 / 256.0;
    float iz1 = iz + 0.03 - 1.0 / 256.0;

    if (U_show_room != 0u) {
        if (studio_face_visible(0u)) {
            uvt = aquad(pn - w0, d, float3(1.0, 0.0, 0.0), float3(0.0, 0.0, 1.0), float3(0.0, 1.0, 0.0), ws.xz);
            if (uvt.z > -0.5 && uvt.z < maxt_n && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) { return true; }
        }

        if (studio_face_visible(1u)) {
            uvt = aquad(pn - float3(w0.x, w1.y, w0.z), d, float3(1.0, 0.0, 0.0), float3(0.0, 0.0, 1.0), float3(0.0, 1.0, 0.0), ws.xz);
            if (uvt.z > -0.5 && uvt.z < maxt_n && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) { return true; }
        }

        if (studio_face_visible(2u)) {
            uvt = aquad(pn - w0, d, float3(0.0, 1.0, 0.0), float3(0.0, 0.0, 1.0), float3(1.0, 0.0, 0.0), ws.yz);
            if (uvt.z > -0.5 && uvt.z < maxt_n && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) { return true; }
        }

        if (studio_face_visible(3u)) {
            uvt = aquad(pn - float3(w1.x, w0.y, w0.z), d, float3(0.0, 1.0, 0.0), float3(0.0, 0.0, 1.0), float3(-1.0, 0.0, 0.0), ws.yz);
            if (uvt.z > -0.5 && uvt.z < maxt_n && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) { return true; }
        }

        if (studio_face_visible(4u)) {
            uvt = aquad(pn - w0, d, float3(0.0, 1.0, 0.0), float3(1.0, 0.0, 0.0), float3(0.0, 0.0, -1.0), ws.yx);
            if (uvt.z > -0.5 && uvt.z < maxt_n && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) { return true; }
        }

        if (studio_face_visible(5u)) {
            uvt = aquad(pn - float3(w0.x, w0.y, w1.z), d, float3(0.0, 1.0, 0.0), float3(1.0, 0.0, 0.0), float3(0.0, 0.0, -1.0), ws.yx);
            if (uvt.z > -0.5 && uvt.z < maxt_n && !df_intersection(pn + d * uvt.z, time, w0, ws, w1.y, iz)) { return true; }
        }

        if (studio_face_visible(6u)) {
            uvt = aquad(pn - float3(w0.x, w0.y, iz0), d, float3(0.0, 1.0, 0.0), float3(1.0, 0.0, 0.0), float3(0.0, 0.0, -1.0), ws.yx);
            if (uvt.z > -0.5 && uvt.z < maxt_n && !interior_intersection(pn + d * uvt.z, w0, ws)) { return true; }

            uvt = aquad(pn - float3(w0.x, w0.y, iz1), d, float3(0.0, 1.0, 0.0), float3(1.0, 0.0, 0.0), float3(0.0, 0.0, -1.0), ws.yx);
            if (uvt.z > -0.5 && uvt.z < maxt_n && !interior_intersection(pn + d * uvt.z, w0, ws)) { return true; }

            float r_scale = min(1.0, min(ws.x, ws.y * 2.0));
            sp = pn - float3(w0.x + 0.5 * ws.x, w0.y, 0.0);
            st = acyl_z(sp, d, 0.25 * r_scale);
            if (st > 0.0 && st < maxt_n && sp.z + d.z * st >= iz0 && sp.z + d.z * st <= iz1) { return true; }

            sp = pn - float3(w0.x + 0.87 * ws.x, w0.y + 0.5 * ws.y, 0.0);
            st = acyl_z(sp, d, 0.12 * r_scale);
            if (st > 0.0 && st < maxt_n && sp.z + d.z * st >= iz0 && sp.z + d.z * st <= iz1) { return true; }
        }
    }

    if (int(U_scene + 0.5) == 1) {
        float3 swarm_center = w0 + ws * 0.5;
        for (int i = 0; i < 9; i = i + 1) {
            float fi = float(i);
            float ph = fi * 2.3999632;
            float3 center = swarm_center + float3(
                0.34 * ws.x * sin(time * 0.7 + ph),
                0.34 * ws.y * sin(time * 1.1 + ph * 1.7),
                0.34 * ws.z * cos(time * 0.7 + ph)
            );
            st = asphere(pn - center, d, 0.035);
            if (st > 0.0 && st < maxt_n) { return true; }
        }
    }

    if ((U_taa_flags & 4u) != 0u && U_mesh_count > 0u) {
        float3 idir = safe_inv(d);
        uint tlas_stack[48];
        int tsp = 0;

        BvhNodeGpu tlas_root = TLAS_NODES[0u];
        if (abox_fast(p, idir, tlas_root.bmin, tlas_root.bmax, maxt) < 1e29) {
            tlas_stack[0] = 0u;
            tsp = 1;
        }

        while (tsp > 0) {
            tsp = tsp - 1;
            BvhNodeGpu tnode = TLAS_NODES[tlas_stack[tsp]];
            if (tnode.tri_count > 0u) {
                MeshGpu m = MESHES[tnode.left_or_first];
                if ((m.flags & FLAG_VISIBLE) == 0u) { continue; }
                if (!include_excluded && (m.flags & FLAG_EXCLUDE_RADIANCE) != 0u) { continue; }
                if (skip_capsule_casters && (m.flags & FLAG_CAPSULE_SHADOW) != 0u) { continue; }

                if (m.mesh_type == 1u) {
                    float st_m = asphere(p - m.pos, d, m.scale);
                    if (st_m > -0.5 && st_m < maxt) { return true; }
                } else if (m.mesh_type == 2u) {
                    float3 lp = rot_y_vec(p - m.pos, -m.rot_y);
                    float3 ld = rot_y_vec(d, -m.rot_y);
                    BoxHit bh = intersect_wall_box_csg(lp, ld, m.dims, m.flags);
                    if (bh.near_far.x > 0.0 && bh.near_far.y > bh.near_far.x && bh.near_far.x < maxt) { return true; }
                } else {
                    float3 lp = rot_y_vec(p - m.pos, -m.rot_y) * m.inv_scale;
                    float3 ld = rot_y_vec(d, -m.rot_y) * m.inv_scale;
                    if (trace_bvh_any(m.bvh_root, lp, ld, maxt)) { return true; }
                }
            } else {
                uint lc = tnode.left_or_first;
                uint rc = lc + 1u;
                BvhNodeGpu ln = TLAS_NODES[lc];
                BvhNodeGpu rn = TLAS_NODES[rc];
                float tl = abox_fast(p, idir, ln.bmin, ln.bmax, maxt);
                float tr = abox_fast(p, idir, rn.bmin, rn.bmax, maxt);
                if (tl < 1e29 && tr < 1e29) {
                    if (tl < tr) {
                        if (tsp < 47) { tlas_stack[tsp] = rc; tsp = tsp + 1; tlas_stack[tsp] = lc; tsp = tsp + 1; }
                    } else {
                        if (tsp < 47) { tlas_stack[tsp] = lc; tsp = tsp + 1; tlas_stack[tsp] = rc; tsp = tsp + 1; }
                    }
                } else if (tl < 1e29) {
                    if (tsp < 48) { tlas_stack[tsp] = lc; tsp = tsp + 1; }
                } else if (tr < 1e29) {
                    if (tsp < 48) { tlas_stack[tsp] = rc; tsp = tsp + 1; }
                }
            }
        }
    }

    return false;
}

bool trace_any_hit(float3 p, float3 d, float maxt, float time, bool include_excluded) {
    return trace_any_hit_impl(p, d, maxt, time, include_excluded, false);
}

bool trace_any_hit_shadow(float3 p, float3 d, float maxt, float time, bool include_excluded) {
    return trace_any_hit_impl(p, d, maxt, time, include_excluded, true);
}

float eval_capsule_shadow(float3 ro, float3 rd, float max_t, int self_mesh_idx) {
    uint cap_count = min(U_cap_header.x, 256u);
    if (cap_count == 0u || max_t <= 1e-4) {
        return 1.0;
    }
    float vis = 1.0;
    for (uint k = 0u; k < cap_count; k = k + 1u) {
        CapsuleGpu c = CAPSULES[k];
        float3 A = c.a_rad.xyz;
        float r = c.a_rad.w;
        if (r <= 1e-5) { continue; }
        float3 B = c.b_soft.xyz;
        float soft = max(0.15, c.b_soft.w);
        int cm = int(round(c.cap_meta.x));
        float3 ab = B - A;
        float ab_len2 = dot(ab, ab);
        float s_seg = 0.0;
        if (ab_len2 > 1e-10) {
            float u_d = dot(ab, rd);
            float3 w0 = ro - A;
            float denom = ab_len2 - u_d * u_d;
            float t_ray = clamp(dot(A + ab * 0.5 - ro, rd), 0.0, max_t);
            if (abs(denom) > 1e-8) {
                t_ray = clamp((ab_len2 * (-dot(rd, w0)) + u_d * dot(ab, w0)) / denom, 0.0, max_t);
            }
            s_seg = clamp(dot((ro + rd * t_ray) - A, ab) / ab_len2, 0.0, 1.0);
            float t2 = clamp(dot((A + ab * s_seg) - ro, rd), 0.0, max_t);
            s_seg = clamp(dot((ro + rd * t2) - A, ab) / ab_len2, 0.0, 1.0);
        }
        float3 P_seg = A + ab * s_seg;
        if (self_mesh_idx >= 0 && cm == self_mesh_idx && length(ro - P_seg) < r * 1.15 + 0.015) {
            continue;
        }
        float3 v = P_seg - ro;
        float d_along = dot(v, rd);
        if (d_along <= 1e-4 || d_along >= max_t) {
            continue;
        }
        float perp = length(v - rd * d_along);
        float pen = max(0.025, 0.085 * soft) * d_along;
        float occ = 1.0 - smoothstep(max(0.0, r - pen * 0.35), r + pen, perp);
        vis = min(vis, 1.0 - occ * 0.96);
        if (vis <= 0.04) {
            return vis;
        }
    }
    return vis;
}

float eval_capsule_ao(float3 pos, float3 n, int self_mesh_idx) {
    uint cap_count = min(U_cap_header.x, 256u);
    if (cap_count == 0u) {
        return 1.0;
    }
    float max_occ = 0.0;
    for (uint k = 0u; k < cap_count; k = k + 1u) {
        CapsuleGpu c = CAPSULES[k];
        float3 A = c.a_rad.xyz;
        float r = c.a_rad.w;
        if (r <= 1e-5) { continue; }
        float3 B = c.b_soft.xyz;
        float soft = max(0.15, c.b_soft.w);
        int cm = int(round(c.cap_meta.x));
        float3 ab = B - A;
        float ab_len2 = dot(ab, ab);
        float s_seg = (ab_len2 > 1e-10) ? clamp(dot(pos - A, ab) / ab_len2, 0.0, 1.0) : 0.0;
        float3 P_seg = A + ab * s_seg;
        float3 vp = P_seg - pos;
        float dist = length(vp);
        if (self_mesh_idx >= 0 && cm == self_mesh_idx && dist < r * 1.15 + 0.015) {
            continue;
        }
        float max_range = r * (5.2 * max(0.4, soft));
        if (dist >= max_range || dist <= 1e-5) {
            continue;
        }
        float cos_n = clamp((dot(vp / dist, n) + 0.25) / 1.25, 0.0, 1.0);
        float sin_a = clamp(r / max(dist, r), 0.0, 1.0);
        float falloff = 1.0 - smoothstep(r * 1.05, max_range, dist);
        float cap_occ = clamp(sin_a * sin_a * cos_n * falloff * 1.35, 0.0, 0.68);
        max_occ = max(max_occ, cap_occ);
    }
    return 1.0 - max_occ * 0.88;
}

float distribution_ggx(float ndoth, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float ndoth2 = ndoth * ndoth;
    float denom = ndoth2 * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

float geometry_schlick_ggx(float ndotv, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-5);
}

float geometry_smith(float ndotv, float ndotl, float roughness) {
    return geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);
}

float3 fresnel_schlick(float cos_theta, float3 f0) {
    return f0 + (float3(1.0, 1.0, 1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

float3 fresnel_schlick_roughness(float cos_theta, float3 f0, float roughness) {
    float3 inv_r = float3(1.0 - roughness, 1.0 - roughness, 1.0 - roughness);
    return f0 + (max(inv_r, f0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

float3 env_brdf_approx(float3 f0, float roughness, float ndotv) {
    float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    float4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * ndotv)) * r.x + r.y;
    float2 ab = float2(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + ab.y;
}

float3 eval_pbr_direct(
    float3 N, float3 V, float3 L,
    float3 albedo, float metallic, float roughness, float clearcoat
) {
    float ndotl = max(dot(N, L), 0.0);
    if (ndotl <= 0.0) { return float3(0.0, 0.0, 0.0); }
    float ndotv = max(dot(N, V), 1e-4);
    float3 H = normalize(V + L);
    float ndoth = max(dot(N, H), 0.0);
    float vdoth = max(dot(V, H), 0.0);

    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 F = fresnel_schlick(vdoth, f0);
    float D = distribution_ggx(ndoth, roughness);
    float G = geometry_smith(ndotv, ndotl, roughness);

    float3 spec = (D * G * F) / max(4.0 * ndotv * ndotl, 0.001);
    float3 kD = (float3(1.0, 1.0, 1.0) - F) * (1.0 - metallic);

    float3 brdf = kD * albedo + spec * PI;
    if (clearcoat > 0.01) {
        float cc_rough = 0.08;
        float cc_D = distribution_ggx(ndoth, cc_rough);
        float cc_G = geometry_smith(ndotv, ndotl, cc_rough);
        float cc_F = 0.04 + 0.96 * pow(clamp(1.0 - vdoth, 0.0, 1.0), 5.0);
        float cc_spec = (cc_D * cc_G * cc_F) / max(4.0 * ndotv * ndotl, 0.001);
        brdf = brdf * (1.0 - 0.25 * clearcoat * cc_F) + float3(1.0, 1.0, 1.0) * (cc_spec * PI * clearcoat);
    }
    return brdf * ndotl;
}

float3x3 light_basis(float3 fwd_in) {
    float f_len = length(fwd_in);
    float3 f_ax = (f_len > 1e-6) ? (fwd_in / max(f_len, 1e-6)) : float3(0.0, 0.0, 1.0);
    float3 up_ref = (abs(f_ax.y) > 0.99) ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);
    float3 r_ax = normalize(cross(up_ref, f_ax));
    float3 u_ax = cross(f_ax, r_ax);
    return float3x3(r_ax, u_ax, f_ax);
}

float3 eval_spot_projector(LightGpu lt, float3 pos) {
    if (lt.light_type != LIGHT_SPOT || lt.shape.x < 0.5) {
        return float3(1.0, 1.0, 1.0);
    }
    float3x3 b = light_basis(lt.dir);
    float3 rel = pos - lt.pos;
    float z = dot(rel, b[2]);
    if (z <= 1e-4) {
        return float3(0.0, 0.0, 0.0);
    }
    float sin_o = sqrt(max(0.0, 1.0 - lt.cos_outer * lt.cos_outer));
    float tan_o = sin_o / max(lt.cos_outer, 1e-4);
    float2 proj_uv = float2(dot(rel, b[0]), -dot(rel, b[1])) / (2.0 * z * tan_o) + 0.5;
    float2 uv = clamp(proj_uv, float2(0.5 / 512.0, 0.5 / 512.0), float2(511.5 / 512.0, 511.5 / 512.0));
    float f_layer = float(int(round(lt.shape.x)));
    float3 srgb = PBR_TEX.SampleLevel(PBR_SAMPLER, float3(uv, f_layer), 0.0).rgb;
    return pow(max(srgb, float3(0.0, 0.0, 0.0)), float3(2.2, 2.2, 2.2));
}

float3 eval_rect_texture(LightGpu lt, float2 raw_uv, float blur_uv) {
    if (lt.light_type != LIGHT_RECT || lt.cos_inner < 0.5) {
        return float3(1.0, 1.0, 1.0);
    }
    float f_layer = float(int(round(lt.cos_inner)));
    float2 uv_min = float2(0.5 / 512.0, 0.5 / 512.0);
    float2 uv_max = float2(511.5 / 512.0, 511.5 / 512.0);
    float2 uv = clamp(raw_uv, uv_min, uv_max);
    float3 srgb = PBR_TEX.SampleLevel(PBR_SAMPLER, float3(uv, f_layer), 0.0).rgb;
    if (blur_uv > 1e-4) {
        float d = clamp(blur_uv, 0.0, 0.35);
        float3 c1 = PBR_TEX.SampleLevel(PBR_SAMPLER, float3(clamp(uv + float2(d, 0.0), uv_min, uv_max), f_layer), 0.0).rgb;
        float3 c2 = PBR_TEX.SampleLevel(PBR_SAMPLER, float3(clamp(uv - float2(d, 0.0), uv_min, uv_max), f_layer), 0.0).rgb;
        float3 c3 = PBR_TEX.SampleLevel(PBR_SAMPLER, float3(clamp(uv + float2(0.0, d), uv_min, uv_max), f_layer), 0.0).rgb;
        float3 c4 = PBR_TEX.SampleLevel(PBR_SAMPLER, float3(clamp(uv - float2(0.0, d), uv_min, uv_max), f_layer), 0.0).rgb;
        srgb = srgb * 0.4 + (c1 + c2 + c3 + c4) * 0.15;
    }
    return pow(max(srgb, float3(0.0, 0.0, 0.0)), float3(2.2, 2.2, 2.2));
}

Hit trace_light_fixtures(float3 p, float3 d, float max_t) {
    Hit best = make_hit(
        max_t,
        float2(-1.0, -1.0),
        float2(-1.0, -1.0),
        float2(-1.0, -1.0),
        float3(-20.0, -20.0, -20.0),
        float3(0.0, 0.0, 0.0),
        MAT_EMISSIVE,
        float2(0.0, 0.0),
        float3(0.0, 1.0, 0.0),
        float3(0.0, 0.0, 0.0)
    );
    float S = max(U_room_scale, 0.25);

    for (uint i = 0u; i < U_light_count; i = i + 1u) {
        LightGpu lt = LIGHTS[i];
        if (lt.enabled == 0u || lt.intensity <= 0.0 || lt.shape.w < 0.5) { continue; }
        float3 emit_col = lt.color * clamp(lt.intensity * 1.35, 1.5, 16.0);

        if (lt.light_type == LIGHT_POINT || lt.light_type == LIGHT_SPOT) {
            float rad = max(0.008 * S, lt.shape.y);
            float3 rel = p - lt.pos;
            float t = asphere(rel, d, rad);
            if (t > 1e-4 && t < best.t) {
                float3 n = normalize(rel + d * t);
                best = make_hit(t, float2(1.0, 1.0), float2(-1.0, -1.0), float2(-1.0, -1.0), n, emit_col, MAT_EMISSIVE, float2(0.0, 0.0), float3(0.0, 1.0, 0.0), emit_col);
            }
        } else if (lt.light_type == LIGHT_RECT) {
            float3x3 b = light_basis(lt.dir);
            float3 rel = p - lt.pos;
            float3 lp = float3(dot(rel, b[0]), dot(rel, b[1]), dot(rel, b[2]));
            float3 ld = float3(dot(d, b[0]), dot(d, b[1]), dot(d, b[2]));
            float thick = max(0.003 * S, min(lt.shape.x, lt.shape.y) * 0.06);
            float3 ext = float3(lt.shape.x, lt.shape.y, thick);
            BoxHit bh = abox_normal(lp, safe_inv(ld), -ext, ext);
            if (bh.near_far.x > 1e-4 && bh.near_far.y > bh.near_far.x && bh.near_far.x < best.t) {
                float3 wn = normalize(b[0] * bh.n.x + b[1] * bh.n.y + b[2] * bh.n.z);
                bool is_emit_face = (lt.shape.z > 0.5 || dot(wn, lt.dir) > 0.2);
                float3 face_col = is_emit_face ? emit_col : (emit_col * 0.2);
                if (is_emit_face && lt.cos_inner >= 0.5) {
                    float3 hit_lp = lp + ld * bh.near_far.x;
                    float2 rect_uv = float2(hit_lp.x / max(2.0 * lt.shape.x, 1e-4) + 0.5, 0.5 - hit_lp.y / max(2.0 * lt.shape.y, 1e-4));
                    face_col *= eval_rect_texture(lt, rect_uv, 0.0);
                }
                best = make_hit(bh.near_far.x, float2(1.0, 1.0), float2(-1.0, -1.0), float2(-1.0, -1.0), wn, face_col, MAT_EMISSIVE, float2(0.0, 0.0), float3(0.0, 1.0, 0.0), face_col);
            }
        } else if (lt.light_type == LIGHT_TORUS) {
            float3x3 b = light_basis(lt.dir);
            float3 rel = p - lt.pos;
            float3 lp = float3(dot(rel, b[0]), dot(rel, b[1]), dot(rel, b[2]));
            float3 ld = float3(dot(d, b[0]), dot(d, b[1]), dot(d, b[2]));
            float maj_r = lt.shape.x;
            float min_r = lt.shape.y;
            float3 ext = float3(maj_r + min_r + 0.002 * S, maj_r + min_r + 0.002 * S, min_r + 0.002 * S);
            BoxHit bh = abox_normal(lp, safe_inv(ld), -ext, ext);
            if (bh.near_far.y > max(0.0, bh.near_far.x) && bh.near_far.x < best.t) {
                float tm = max(1e-4, bh.near_far.x);
                float tmax = min(bh.near_far.y, best.t);
                bool hit_torus = false;
                for (int s = 0; s < 32; s = s + 1) {
                    if (tm >= tmax) { break; }
                    float3 q = lp + ld * tm;
                    float sd = length(float2(length(q.xy) - maj_r, q.z)) - min_r;
                    if (sd < 0.0008 * S) {
                        hit_torus = true;
                        break;
                    }
                    tm += max(sd * 0.9, 0.0006 * S);
                }
                if (hit_torus && tm < best.t) {
                    float3 q = lp + ld * tm;
                    float q_len = max(length(q.xy), 1e-6);
                    float3 ring_p = float3(q.xy * (maj_r / q_len), 0.0);
                    float3 ln = normalize(q - ring_p);
                    float3 wn = normalize(b[0] * ln.x + b[1] * ln.y + b[2] * ln.z);
                    best = make_hit(tm, float2(1.0, 1.0), float2(-1.0, -1.0), float2(-1.0, -1.0), wn, emit_col, MAT_EMISSIVE, float2(0.0, 0.0), float3(0.0, 1.0, 0.0), emit_col);
                }
            }
        } else if (lt.light_type == LIGHT_TUBE) {
            float3x3 b = light_basis(lt.dir);
            float3 rel = p - lt.pos;
            float3 lp = float3(dot(rel, b[0]), dot(rel, b[1]), dot(rel, b[2]));
            float3 ld = float3(dot(d, b[0]), dot(d, b[1]), dot(d, b[2]));
            float hl = lt.shape.x;
            float tr = lt.shape.y;
            float3 ext = float3(hl + tr + 0.002 * S, tr + 0.002 * S, tr + 0.002 * S);
            BoxHit bh = abox_normal(lp, safe_inv(ld), -ext, ext);
            if (bh.near_far.y > max(0.0, bh.near_far.x) && bh.near_far.x < best.t) {
                float tm = max(1e-4, bh.near_far.x);
                float tmax = min(bh.near_far.y, best.t);
                bool hit_tube = false;
                for (int s = 0; s < 24; s = s + 1) {
                    if (tm >= tmax) { break; }
                    float3 q = lp + ld * tm;
                    float3 seg_p = float3(clamp(q.x, -hl, hl), 0.0, 0.0);
                    float sd = length(q - seg_p) - tr;
                    if (sd < 0.0008 * S) {
                        hit_tube = true;
                        break;
                    }
                    tm += max(sd * 0.9, 0.0006 * S);
                }
                if (hit_tube && tm < best.t) {
                    float3 q = lp + ld * tm;
                    float3 ln = normalize(q - float3(clamp(q.x, -hl, hl), 0.0, 0.0));
                    float3 wn = normalize(b[0] * ln.x + b[1] * ln.y + b[2] * ln.z);
                    best = make_hit(tm, float2(1.0, 1.0), float2(-1.0, -1.0), float2(-1.0, -1.0), wn, emit_col, MAT_EMISSIVE, float2(0.0, 0.0), float3(0.0, 1.0, 0.0), emit_col);
                }
            }
        }
    }

    return best;
}

float ign_noise(float2 pix, float frame_idx) {
    float f = fmod(frame_idx, 64.0);
    float2 p = pix + float2(f * 5.588238, f * 5.588238);
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

float2 rand2_spatiotemporal(float2 pix, float frame_idx) {
    float u0 = ign_noise(pix, frame_idx);
    float u1 = ign_noise(pix + float2(17.0, 31.0), frame_idx + 11.0);
    return float2(u0, u1);
}

float3 sample_cone_dir(float3 axis, float2 u, float max_angle_rad) {
    if (max_angle_rad <= 1e-5) { return axis; }
    float r = sqrt(u.x) * tan(max_angle_rad);
    float phi = 2.0 * PI * u.y;
    float3 up = float3(0.0, 1.0, 0.0);
    if (abs(axis.y) > 0.99) {
        up = float3(1.0, 0.0, 0.0);
    }
    float3 tang = normalize(cross(up, axis));
    float3 bitang = cross(axis, tang);
    return normalize(axis + (tang * cos(phi) + bitang * sin(phi)) * r);
}

float3 eval_one_light_ex(
    uint i,
    float3 pos,
    float3 n,
    float3 v,
    float3 albedo,
    float3 pbr,
    bool use_pbr,
    bool include_excluded,
    float2 rand2,
    float soft_scale,
    bool allow_ray_shadows,
    int self_mesh_idx
) {
    float S = max(U_room_scale, 0.25);
    float max_dir_d = 10000.0 * max(S, 1.0);
    LightGpu lt = LIGHTS[i];
    if (lt.enabled == 0u || lt.intensity <= 0.0) { return float3(0.0, 0.0, 0.0); }
    float2 r_jit = frac(rand2 + float2(float(i) * 0.37, float(i) * 0.71));

    if (lt.light_type == LIGHT_DIRECTIONAL) {
        float3 L = -lt.dir;
        float ndotl = dot(n, L);
        if (ndotl <= 0.0) { return float3(0.0, 0.0, 0.0); }
        float cap_vis = 1.0;
        if (lt.cast_shadows != 0u) {
            if (allow_ray_shadows) {
                float3 sL = (soft_scale > 0.0) ? sample_cone_dir(L, r_jit, 0.022 * soft_scale) : L;
                if (trace_any_hit_shadow(pos, sL, max_dir_d, U_anim_time, include_excluded)) {
                    return float3(0.0, 0.0, 0.0);
                }
            }
            cap_vis = eval_capsule_shadow(pos, L, max_dir_d, self_mesh_idx);
            if (cap_vis <= 1e-4) { return float3(0.0, 0.0, 0.0); }
        }
        float3 brdf_n = use_pbr ? eval_pbr_direct(n, v, L, albedo, pbr.x, pbr.y, pbr.z) : float3(ndotl, ndotl, ndotl);
        return lt.color * (lt.intensity * cap_vis * brdf_n);
    }

    if (lt.light_type == LIGHT_SPOT || lt.light_type == LIGHT_POINT) {
        float3 to_l = lt.pos - pos;
        float dist2 = dot(to_l, to_l);
        if (dist2 < 1e-7 || dist2 > lt.range * lt.range) { return float3(0.0, 0.0, 0.0); }
        float dist = sqrt(dist2);
        float3 L = to_l / dist;
        float ndotl = dot(n, L);
        if (ndotl <= 0.0) { return float3(0.0, 0.0, 0.0); }

        float cone = 1.0;
        float3 proj_col = float3(1.0, 1.0, 1.0);
        if (lt.light_type == LIGHT_SPOT) {
            float cos_theta = dot(-L, lt.dir);
            cone = smoothstep(lt.cos_outer, lt.cos_inner, cos_theta);
            if (cone <= 0.0) { return float3(0.0, 0.0, 0.0); }
            proj_col = eval_spot_projector(lt, pos);
            if (max(proj_col.x, max(proj_col.y, proj_col.z)) <= 1e-4) { return float3(0.0, 0.0, 0.0); }
        }

        float ratio = dist / lt.range;
        float win = max(0.0, 1.0 - ratio * ratio);
        float atten = (win * win) / (dist2 + 0.04);
        float cap_vis = 1.0;
        if (lt.cast_shadows != 0u) {
            if (allow_ray_shadows) {
                float3 sL = L;
                if (soft_scale > 0.0) {
                    float light_rad = min(max(0.032 * S, lt.shape.y) * soft_scale, dist * 0.2);
                    sL = sample_cone_dir(L, r_jit, atan2(light_rad, dist));
                }
                if (trace_any_hit_shadow(pos, sL, max(0.001, dist - 0.004), U_anim_time, include_excluded)) {
                    return float3(0.0, 0.0, 0.0);
                }
            }
            cap_vis = eval_capsule_shadow(pos, L, max(0.001, dist - 0.004), self_mesh_idx);
            if (cap_vis <= 1e-4) { return float3(0.0, 0.0, 0.0); }
        }
        float3 brdf_n = use_pbr ? eval_pbr_direct(n, v, L, albedo, pbr.x, pbr.y, pbr.z) : float3(ndotl, ndotl, ndotl);
        return lt.color * proj_col * (lt.intensity * cone * atten * cap_vis * brdf_n);
    }

    if (lt.light_type == LIGHT_RECT) {
        float3x3 b = light_basis(lt.dir);
        float3 r_ax = b[0];
        float3 u_ax = b[1];
        float3 f_ax = b[2];
        float hx = lt.shape.x;
        float hy = lt.shape.y;
        bool two_sided = lt.shape.z > 0.5;

        float3 rel = pos - lt.pos;
        float lx = clamp(dot(rel, r_ax), -hx, hx);
        float ly = clamp(dot(rel, u_ax), -hy, hy);
        float3 close_p = lt.pos + r_ax * lx + u_ax * ly;

        float3 to_c = close_p - pos;
        float dist2 = dot(to_c, to_c);
        if (dist2 < 1e-7 || dist2 > lt.range * lt.range) { return float3(0.0, 0.0, 0.0); }
        float dist = sqrt(dist2);
        float3 L = to_c / dist;
        float ndotl = dot(n, L);
        if (ndotl <= 0.0) { return float3(0.0, 0.0, 0.0); }

        float emit_cos = dot(f_ax, -L);
        float emit_w = two_sided ? abs(emit_cos) : max(0.0, emit_cos);
        if (emit_w <= 1e-4) { return float3(0.0, 0.0, 0.0); }

        float cap_vis = 1.0;
        if (lt.cast_shadows != 0u) {
            if (allow_ray_shadows) {
                float3 sp = close_p;
                if (soft_scale > 0.0) {
                    float2 jitter_xy = (r_jit * 2.0 - 1.0) * soft_scale;
                    sp = lt.pos + r_ax * (jitter_xy.x * hx) + u_ax * (jitter_xy.y * hy);
                }
                float3 to_sp = sp - pos;
                float s_dist = length(to_sp);
                if (s_dist > 1e-4) {
                    if (trace_any_hit_shadow(pos, to_sp / s_dist, max(0.001, s_dist - 0.004), U_anim_time, include_excluded)) {
                        return float3(0.0, 0.0, 0.0);
                    }
                }
            }
            cap_vis = eval_capsule_shadow(pos, L, max(0.001, dist - 0.004), self_mesh_idx);
            if (cap_vis <= 1e-4) { return float3(0.0, 0.0, 0.0); }
        }

        float ratio = dist / lt.range;
        float win = max(0.0, 1.0 - ratio * ratio);
        float area_boost = clamp(0.75 + 1.35 * sqrt(hx * hy) / S, 0.75, 2.2);
        float atten = (win * win) / (dist2 + 0.04) * emit_w * area_boost * cap_vis;

        float2 diff_uv = float2(lx / max(2.0 * hx, 1e-4) + 0.5, 0.5 - ly / max(2.0 * hy, 1e-4));
        float diff_blur = clamp(dist / max(lt.range * 1.4, 1e-4), 0.02, 0.32);
        float3 diff_tex = eval_rect_texture(lt, diff_uv, diff_blur);

        if (use_pbr) {
            float3 spec_L = L;
            float2 spec_uv = diff_uv;
            float3 R_ref = reflect(-v, n);
            float denom = dot(R_ref, f_ax);
            if (abs(denom) > 1e-4) {
                float t_pl = dot(lt.pos - pos, f_ax) / denom;
                if (t_pl > 0.0) {
                    float3 hit_pl = pos + R_ref * t_pl - lt.pos;
                    float sx = clamp(dot(hit_pl, r_ax), -hx, hx);
                    float sy = clamp(dot(hit_pl, u_ax), -hy, hy);
                    float3 spec_p = lt.pos + r_ax * sx + u_ax * sy;
                    float3 to_spec = spec_p - pos;
                    if (dot(to_spec, to_spec) > 1e-7) {
                        spec_L = normalize(to_spec);
                    }
                    spec_uv = float2(sx / max(2.0 * hx, 1e-4) + 0.5, 0.5 - sy / max(2.0 * hy, 1e-4));
                }
            }
            float3 spec_tex = eval_rect_texture(lt, spec_uv, clamp(pbr.y * 0.35, 0.0, 0.32));
            float3 diff_part = eval_pbr_direct(n, v, L, albedo, pbr.x, pbr.y, pbr.z) * diff_tex;
            float3 spec_part = eval_pbr_direct(n, v, spec_L, albedo, pbr.x, pbr.y, pbr.z) * spec_tex;
            float3 brdf_n = lerp(diff_part, spec_part, 0.55);
            return lt.color * (lt.intensity * atten * brdf_n);
        }
        return lt.color * diff_tex * (lt.intensity * ndotl * atten);
    }

    if (lt.light_type == LIGHT_TORUS) {
        float3x3 b = light_basis(lt.dir);
        float3 r_ax = b[0];
        float3 u_ax = b[1];
        float3 f_ax = b[2];
        float maj_r = lt.shape.x;
        float min_r = lt.shape.y;

        float3 rel = pos - lt.pos;
        float px = dot(rel, r_ax);
        float py = dot(rel, u_ax);
        float ang0 = (px * px + py * py > 1e-8) ? atan2(py, px) : 0.0;

        float cap_vis = 1.0;
        if (lt.cast_shadows != 0u) {
            if (allow_ray_shadows) {
                float ang_s = ang0;
                float3 tube_off = float3(0.0, 0.0, 0.0);
                if (soft_scale > 0.0) {
                    ang_s = ang0 + (r_jit.x * 2.0 - 1.0) * PI * soft_scale;
                    tube_off = f_ax * ((r_jit.y * 2.0 - 1.0) * min_r * soft_scale);
                }
                float3 sp = lt.pos + (r_ax * cos(ang_s) + u_ax * sin(ang_s)) * maj_r + tube_off;
                float3 to_sp = sp - pos;
                float s_dist = length(to_sp);
                if (s_dist > 1e-4) {
                    if (trace_any_hit_shadow(pos, to_sp / s_dist, max(0.001, s_dist - 0.004), U_anim_time, include_excluded)) {
                        return float3(0.0, 0.0, 0.0);
                    }
                }
            }
            float3 to_c_t = lt.pos - pos;
            float d_t = length(to_c_t);
            if (d_t > 1e-4) {
                cap_vis = eval_capsule_shadow(pos, to_c_t / d_t, max(0.001, d_t - 0.004), self_mesh_idx);
            }
            if (cap_vis <= 1e-4) { return float3(0.0, 0.0, 0.0); }
        }

        float3 ring_sum = float3(0.0, 0.0, 0.0);
        for (int k = 0; k < 4; k = k + 1) {
            float ak = ang0 + float(k) * (PI * 0.5);
            float3 rp = lt.pos + (r_ax * cos(ak) + u_ax * sin(ak)) * maj_r;
            float3 to_rp = rp - pos;
            float d2 = dot(to_rp, to_rp);
            if (d2 < 1e-7 || d2 > lt.range * lt.range) { continue; }
            float d1 = sqrt(d2);
            float3 Lk = to_rp / d1;
            float ndl = dot(n, Lk);
            if (ndl <= 0.0) { continue; }
            float ratio = d1 / lt.range;
            float win = max(0.0, 1.0 - ratio * ratio);
            float atten = (win * win) / (d2 + 0.04);
            float3 brdf_n = use_pbr ? eval_pbr_direct(n, v, Lk, albedo, pbr.x, pbr.y, pbr.z) : float3(ndl, ndl, ndl);
            ring_sum += lt.color * (lt.intensity * atten * brdf_n);
        }
        return ring_sum * (0.25 * cap_vis);
    }

    // LIGHT_TUBE
    float3x3 b = light_basis(lt.dir);
    float3 r_ax = b[0];
    float3 u_ax = b[1];
    float hl = lt.shape.x;
    float tr = lt.shape.y;

    float proj = clamp(dot(pos - lt.pos, r_ax), -hl, hl);
    float3 close_p = lt.pos + r_ax * proj;
    float3 to_c = close_p - pos;
    float dist2 = dot(to_c, to_c);
    if (dist2 < 1e-7 || dist2 > lt.range * lt.range) { return float3(0.0, 0.0, 0.0); }
    float dist = sqrt(dist2);
    float3 L = to_c / dist;
    float ndotl = dot(n, L);
    if (ndotl <= 0.0) { return float3(0.0, 0.0, 0.0); }

    float cap_vis = 1.0;
    if (lt.cast_shadows != 0u) {
        if (allow_ray_shadows) {
            float3 sp = close_p;
            if (soft_scale > 0.0) {
                float seg_u = (r_jit.x * 2.0 - 1.0) * hl * soft_scale;
                sp = lt.pos + r_ax * seg_u + u_ax * ((r_jit.y * 2.0 - 1.0) * tr * soft_scale);
            }
            float3 to_sp = sp - pos;
            float s_dist = length(to_sp);
            if (s_dist > 1e-4) {
                if (trace_any_hit_shadow(pos, to_sp / s_dist, max(0.001, s_dist - 0.004), U_anim_time, include_excluded)) {
                    return float3(0.0, 0.0, 0.0);
                }
            }
        }
        cap_vis = eval_capsule_shadow(pos, L, max(0.001, dist - 0.004), self_mesh_idx);
        if (cap_vis <= 1e-4) { return float3(0.0, 0.0, 0.0); }
    }

    float ratio = dist / lt.range;
    float win = max(0.0, 1.0 - ratio * ratio);
    float len_boost = clamp(0.8 + hl / S, 0.8, 2.0);
    float atten = (win * win) / (dist2 + 0.04) * len_boost * cap_vis;

    if (use_pbr) {
        float3 spec_L = L;
        float3 R_ref = reflect(-v, n);
        float3 ro_rel = lt.pos - pos;
        float rd_ax = dot(R_ref, r_ax);
        float denom = max(1.0 - rd_ax * rd_ax, 1e-4);
        float t_seg = clamp((dot(ro_rel, R_ref) * rd_ax - dot(ro_rel, r_ax)) / denom, -hl, hl);
        float3 spec_p = lt.pos + r_ax * t_seg;
        float3 to_spec = spec_p - pos;
        if (dot(to_spec, to_spec) > 1e-7) {
            spec_L = normalize(to_spec);
        }
        float3 diff_part = eval_pbr_direct(n, v, L, albedo, pbr.x, pbr.y, pbr.z);
        float3 spec_part = eval_pbr_direct(n, v, spec_L, albedo, pbr.x, pbr.y, pbr.z);
        return lt.color * (lt.intensity * atten * lerp(diff_part, spec_part, 0.55));
    }
    return lt.color * (lt.intensity * ndotl * atten);
}

float3 eval_one_light(
    uint i,
    float3 pos,
    float3 n,
    float3 v,
    float3 albedo,
    float3 pbr,
    bool use_pbr,
    bool include_excluded,
    float2 rand2,
    float soft_scale,
    bool allow_ray_shadows
) {
    return eval_one_light_ex(i, pos, n, v, albedo, pbr, use_pbr, include_excluded, rand2, soft_scale, allow_ray_shadows, -1);
}

float3 eval_lights_impl(
    float3 pos, float3 n, float3 v, float3 albedo, float3 pbr,
    bool use_pbr, bool include_excluded, float2 rand2, float soft_scale, bool allow_ray_shadows, int self_mesh_idx
) {
    float3 sum = float3(0.0, 0.0, 0.0);
    for (uint i = 0u; i < U_light_count; i = i + 1u) {
        sum += eval_one_light_ex(i, pos, n, v, albedo, pbr, use_pbr, include_excluded, rand2, soft_scale, allow_ray_shadows, self_mesh_idx);
    }
    return sum;
}

float3 eval_lights(float3 pos, float3 n, bool include_excluded) {
    return eval_lights_impl(pos, n, float3(0.0, 1.0, 0.0), float3(1.0, 1.0, 1.0), float3(0.0, 0.85, 0.0), false, include_excluded, float2(0.5, 0.5), 0.0, true, -1);
}

float3 eval_lights_soft_opt(float3 pos, float3 n, bool include_excluded, float2 rand2, float soft_scale, bool allow_ray_shadows) {
    return eval_lights_impl(pos, n, float3(0.0, 1.0, 0.0), float3(1.0, 1.0, 1.0), float3(0.0, 0.85, 0.0), false, include_excluded, rand2, soft_scale, allow_ray_shadows, -1);
}

float3 eval_lights_soft_opt_ex(float3 pos, float3 n, bool include_excluded, float2 rand2, float soft_scale, bool allow_ray_shadows, int self_mesh_idx) {
    return eval_lights_impl(pos, n, float3(0.0, 1.0, 0.0), float3(1.0, 1.0, 1.0), float3(0.0, 0.85, 0.0), false, include_excluded, rand2, soft_scale, allow_ray_shadows, self_mesh_idx);
}

float3 eval_lights_pbr_soft_opt(float3 pos, float3 n, float3 v, float3 albedo, float3 pbr, bool include_excluded, float2 rand2, float soft_scale, bool allow_ray_shadows) {
    return eval_lights_impl(pos, n, v, albedo, pbr, true, include_excluded, rand2, soft_scale, allow_ray_shadows, -1);
}

float3 eval_lights_pbr_soft_opt_ex(float3 pos, float3 n, float3 v, float3 albedo, float3 pbr, bool include_excluded, float2 rand2, float soft_scale, bool allow_ray_shadows, int self_mesh_idx) {
    return eval_lights_impl(pos, n, v, albedo, pbr, true, include_excluded, rand2, soft_scale, allow_ray_shadows, self_mesh_idx);
}

float phase_hg(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-3);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

float4 eval_volumetric_opt(
    float3 ro, float3 rd, float max_ray_t, float rand_u,
    int steps_per_light, bool include_excluded, bool allow_ray_shadows
) {
    float density = U_vol_params.x;
    if (density <= 1e-4 || U_light_count == 0u || steps_per_light <= 0) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    float S = max(U_room_scale, 0.25);
    float max_vol_t = min(max_ray_t, max(0.5 * S, U_vol_params.z));
    if (max_vol_t <= 1e-4) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    float sigma_t = density * 0.28 / S;
    float total_trans = exp(-sigma_t * max_vol_t);
    float g = clamp(U_vol_params.y, -0.4, 0.92);
    float vol_gain = (density * U_vol_params.w) / S;
    float max_dir_d = 10000.0 * max(S, 1.0);

    float3 inscatter = float3(0.0, 0.0, 0.0);

    for (uint i = 0u; i < U_light_count; i = i + 1u) {
        LightGpu lt = LIGHTS[i];
        if (lt.enabled == 0u || lt.intensity <= 0.0) { continue; }
        float jit = frac(rand_u + float(i) * 0.381966);

        if (lt.light_type == LIGHT_DIRECTIONAL) {
            float3 L = -lt.dir;
            float phase = phase_hg(dot(rd, L), g) * (4.0 * PI);
            float dt = max_vol_t / float(steps_per_light);
            for (int k = 0; k < steps_per_light; k = k + 1) {
                float t = (float(k) + jit) * dt;
                float3 sp = ro + rd * t;
                float cap_vis = 1.0;
                if (lt.cast_shadows != 0u) {
                    if (allow_ray_shadows && trace_any_hit_shadow(sp, L, max_dir_d, U_anim_time, include_excluded)) {
                        continue;
                    }
                    cap_vis = eval_capsule_shadow(sp, L, max_dir_d, -1);
                    if (cap_vis <= 1e-4) { continue; }
                }
                inscatter += lt.color * (lt.intensity * 0.28 * phase * exp(-sigma_t * t) * vol_gain * dt * cap_vis);
            }
            continue;
        }

        float shape_pad = (lt.light_type >= LIGHT_RECT) ? (lt.shape.x + lt.shape.y) : 0.0;
        float bound_r = lt.range + shape_pad;
        float3 oc = ro - lt.pos;
        float b_dot = dot(oc, rd);
        float c_val = dot(oc, oc) - bound_r * bound_r;
        float disc = b_dot * b_dot - c_val;
        if (disc <= 0.0) { continue; }
        float sq = sqrt(disc);
        float t_a = max(0.0, -b_dot - sq);
        float t_b = min(max_vol_t, -b_dot + sq);
        if (t_b <= t_a + 1e-4) { continue; }

        float delta = dot(lt.pos - ro, rd);
        float D = max(length(lt.pos - (ro + rd * delta)), 0.015 * S);
        float theta_a = atan2(t_a - delta, D);
        float theta_b = atan2(t_b - delta, D);
        float theta_span = theta_b - theta_a;
        if (theta_span <= 1e-5) { continue; }
        float d_theta = theta_span / float(steps_per_light);

        bool is_oriented = lt.light_type >= LIGHT_RECT;
        float3x3 b_mat = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
        if (is_oriented) {
            b_mat = light_basis(lt.dir);
        }

        for (int k = 0; k < steps_per_light; k = k + 1) {
            float u = (float(k) + jit) / float(steps_per_light);
            float theta = theta_a + theta_span * u;
            float t = delta + D * tan(theta);
            float3 sp = ro + rd * t;

            float3 target_p = lt.pos;
            float emit_w = 1.0;
            float2 rect_uv = float2(0.5, 0.5);

            if (lt.light_type == LIGHT_RECT) {
                float3 rel = sp - lt.pos;
                float lx = clamp(dot(rel, b_mat[0]), -lt.shape.x, lt.shape.x);
                float ly = clamp(dot(rel, b_mat[1]), -lt.shape.y, lt.shape.y);
                target_p = lt.pos + b_mat[0] * lx + b_mat[1] * ly;
                rect_uv = float2(lx / max(2.0 * lt.shape.x, 1e-4) + 0.5, 0.5 - ly / max(2.0 * lt.shape.y, 1e-4));
            } else if (lt.light_type == LIGHT_TORUS) {
                float3 rel = sp - lt.pos;
                float px = dot(rel, b_mat[0]);
                float py = dot(rel, b_mat[1]);
                float plen = length(float2(px, py));
                float3 r_dir = (plen > 1e-5) ? ((b_mat[0] * px + b_mat[1] * py) / plen) : b_mat[0];
                target_p = lt.pos + r_dir * lt.shape.x;
            } else if (lt.light_type == LIGHT_TUBE) {
                float proj = clamp(dot(sp - lt.pos, b_mat[0]), -lt.shape.x, lt.shape.x);
                target_p = lt.pos + b_mat[0] * proj;
            }

            float3 to_l = target_p - sp;
            float dist2 = dot(to_l, to_l);
            if (dist2 < 1e-7 || dist2 > lt.range * lt.range) { continue; }
            float dist = sqrt(dist2);
            float3 L = to_l / dist;

            float3 proj_col = float3(1.0, 1.0, 1.0);
            if (lt.light_type == LIGHT_SPOT) {
                float cos_theta = dot(-L, lt.dir);
                emit_w = smoothstep(lt.cos_outer, lt.cos_inner, cos_theta);
                if (emit_w <= 0.0) { continue; }
                proj_col = eval_spot_projector(lt, sp);
            } else if (lt.light_type == LIGHT_RECT) {
                float emit_cos = dot(b_mat[2], -L);
                emit_w = (lt.shape.z > 0.5) ? abs(emit_cos) : max(0.0, emit_cos);
                if (emit_w <= 1e-4) { continue; }
                emit_w *= clamp(0.75 + 1.35 * sqrt(lt.shape.x * lt.shape.y) / S, 0.75, 2.2);
                proj_col = eval_rect_texture(lt, rect_uv, clamp(dist / max(lt.range * 1.4, 1e-4), 0.02, 0.25));
            } else if (lt.light_type == LIGHT_TUBE) {
                emit_w = clamp(0.8 + lt.shape.x / S, 0.8, 2.0);
            }

            float cap_vis = 1.0;
            if (lt.cast_shadows != 0u) {
                if (allow_ray_shadows && trace_any_hit_shadow(sp, L, max(0.001, dist - 0.004 * S), U_anim_time, include_excluded)) {
                    continue;
                }
                cap_vis = eval_capsule_shadow(sp, L, max(0.001, dist - 0.004 * S), -1);
                if (cap_vis <= 1e-4) { continue; }
            }

            float ratio = dist / lt.range;
            float win = max(0.0, 1.0 - ratio * ratio);
            float atten = (win * win) / (dist2 + 0.04);
            float cos_c = max(cos(theta), 1e-3);
            float step_dt = (D / (cos_c * cos_c)) * d_theta;
            float phase = phase_hg(dot(rd, L), g) * (4.0 * PI);

            inscatter += lt.color * proj_col * (lt.intensity * 0.42 * emit_w * atten * phase * exp(-sigma_t * t) * vol_gain * step_dt * cap_vis);
        }
    }

    return float4(inscatter, total_trans);
}

float4 eval_volumetric(float3 ro, float3 rd, float max_ray_t, float rand_u, int steps_per_light, bool include_excluded) {
    return eval_volumetric_opt(ro, rd, max_ray_t, rand_u, steps_per_light, include_excluded, true);
}

float3 aces_film(float3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
}
