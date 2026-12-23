// Ported from larp-more-better v0.8.1 (GPL-3.0; raw reflections by Beer).
uint pack_title_rgb9e5(float3 color) {
    color = float3(color.r > 0.0 ? min(color.r, 65408.0) : 0.0,
                   color.g > 0.0 ? min(color.g, 65408.0) : 0.0,
                   color.b > 0.0 ? min(color.b, 65408.0) : 0.0);
    float peak = max(asfloat(0x37800000u), max(color.r, max(color.g, color.b)));
    uint bias_bits = (asuint(peak) + 0x07804000u) & 0x7f800000u;
    precise float3 mantissa = color + asfloat(bias_bits);
    uint3 m = asuint(mantissa) & 511u;
    uint exponent = (bias_bits << 4u) + 0x10000000u;
    return m.r | (m.g << 9u) | (m.b << 18u) | exponent;
}

#define RS "RootConstants(num32BitConstants=12, b0), SRV(t4), SRV(t5), SRV(t6), DescriptorTable(SRV(t0, numDescriptors=4), UAV(u0, numDescriptors=2))"
cbuffer Set : register(b0) {
    uint flags;
    float cpu_in_scale;
    float cpu_out_scale;
    float cpu_s1_const;
    float cpu_s2_const;
    float cpu_spatial_taps;
    uint win_radius;
    float max_rough_diff;
    float inv_rate;
    uint width;
    uint height;
    uint half_rays;
};
Texture2D<float4> samples : register(t0);
Texture2D<uint> rays : register(t1);
Texture2D<float4> material : register(t2);
Texture2D<float4> exposure : register(t3);
ByteAddressBuffer scales_buf : register(t4);
ByteAddressBuffer frame_buf : register(t5);
ByteAddressBuffer gate : register(t6);
RWTexture2D<uint> lit : register(u0);
RWTexture2D<uint> second_lit : register(u1);

static const float3 LUMA = float3(0.2125, 0.7154, 0.0721);

groupshared float2 tile_yr[1024];
groupshared uint tile_n[1024];
groupshared float w2_tile[576];
groupshared float w1m_tile[256];
groupshared uint tile_has_traced;

uint hash_u32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float3 decode_normal(uint p) {
    float2 o = float2(p & 0xfffu, (p >> 12) & 0xfffu) * (2.0 / 4095.0) - 1.0;
    float z = 1.0 - abs(o.x) - abs(o.y);
    float t = saturate(-z);
    o.x += (o.x >= 0.0) ? -t : t;
    o.y += (o.y >= 0.0) ? -t : t;
    return normalize(float3(o.x, o.y, z));
}

uint pack_n10(float3 n) {
    int3 q = int3(round(clamp(n, -1.0, 1.0) * 511.0));
    return (uint(q.x) & 1023u) | ((uint(q.y) & 1023u) << 10) | ((uint(q.z) & 1023u) << 20);
}

int3 unpack_n10(uint p) {
    return int3(int(p << 22) >> 22, int(p << 12) >> 22, int(p << 2) >> 22);
}

static const int NORMAL_DOT_MIN = 235009;


void store_sample(uint2 p, float3 rgb) {
    uint word = pack_title_rgb9e5(rgb);
    lit[p] = word;
    if ((flags & 32u) != 0u) second_lit[p] = word;
}

[RootSignature(RS)]
[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    if ((flags & 128u) != 0u && gate.Load(0u) == 0u) return;
    // Ray words of another frame (`raw_rays.hlsl`): the title's result is left.
    uint2 kept;
    rays.GetDimensions(kept.x, kept.y);
    if (rays[uint2(0u, kept.y - 1u)] != frame_buf.Load(0x180u)) return;
    int2 dims = int2(width, height);
    int2 base = int2(gid.xy) * 16 - 8;

    float in_scale = (flags & 1u) != 0u ? asfloat(scales_buf.Load(0u)) : cpu_in_scale;
    float out_scale = (flags & 1u) != 0u ? asfloat(scales_buf.Load(4u)) : cpu_out_scale;
    float s1_const = (flags & 2u) != 0u ? asfloat(frame_buf.Load(0x190u)) : cpu_s1_const;
    float s2_const = (flags & 2u) != 0u ? asfloat(frame_buf.Load(0x90u)) : cpu_s2_const;
    float spatial_taps = (flags & 2u) != 0u ? asfloat(frame_buf.Load(0x74u)) : cpu_spatial_taps;

    float exp_v = exposure[uint2(0, 0)].r;
    bool valid_params = isfinite(exp_v) && exp_v > 0.0
        && isfinite(in_scale) && in_scale > 0.0
        && isfinite(out_scale) && out_scale > 0.0
        && isfinite(s1_const) && s1_const >= 0.0
        && isfinite(s2_const) && s2_const > 0.0;
    valid_params = valid_params && isfinite(in_scale * out_scale)
        && isfinite(s1_const * in_scale * exp_v) && isfinite(s2_const * in_scale * exp_v);
    float s1 = valid_params ? max(s1_const * in_scale * exp_v, 0.0) : 0.0;
    float s2 = valid_params ? max(s2_const * in_scale * exp_v, 0.0) : 0.0;
    float out_mul = valid_params ? (in_scale * out_scale) : 1.0;
    uint group_size = (isfinite(spatial_taps) && spatial_taps >= 1.0)
        ? (1u + min(uint(round(min(spatial_taps, 24.0))), 24u))
        : 3u;

    uint tid = gtid.y * 16u + gtid.x;
    if (tid == 0u) {
        tile_has_traced = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint own_word = 0xffffffffu;
    bool own_inside = all(dtid.xy < uint2(width, height));
    float3 own_rgb = own_inside ? samples[dtid.xy].rgb : 0.0;
    [unroll]
    for (uint oy = 0; oy < 32; oy += 16) {
        [unroll]
        for (uint ox = 0; ox < 32; ox += 16) {
            uint lx = (gtid.x + 8u + ox) & 31u;
            uint ly = (gtid.y + 8u + oy) & 31u;
            int2 coord = base + int2(lx, ly);
            bool inside = coord.x >= 0 && coord.y >= 0 && coord.x < dims.x && coord.y < dims.y;
            float2 yr = float2(0.0, -1.0);
            uint npack = 0u;
            if (inside) {
                uint word = rays[half_rays ? (uint2(coord) >> 1) : uint2(coord)];
                if (ox == 0u && oy == 0u) {
                    own_word = word;
                }
                if (word != 0xffffffffu && (word & 0x20000000u) == 0u) {
                    float4 mat = material[uint2(coord)];
                    if (isfinite(mat.a) && mat.a >= 0.0 && mat.a <= 1.0) {
                        bool own = ox == 0u && oy == 0u;
                        float3 c = own ? own_rgb : samples[uint2(coord)].rgb;
                        c = isfinite(c) ? max(c, 0.0) : 0.0;
                        if (own) {
                            InterlockedOr(tile_has_traced, 1u);
                        }
                        uint3 b = uint3(saturate(mat.rgb) * 255.0 + 0.5);
                        yr = float2(dot(c, LUMA), mat.a);
                        npack = pack_n10(decode_normal(b.r | (b.g << 8) | (b.b << 16)));
                    }
                }
            }
            tile_yr[ly * 32u + lx] = yr;
            tile_n[ly * 32u + lx] = npack;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    bool filled = own_word != 0xffffffffu && (own_word & 0x20000000u) != 0u;
    bool valid_roughness = tile_yr[(gtid.y + 8u) * 32u + gtid.x + 8u].y >= 0.0;
    uint tag = (own_word >> 24u) & 3u;
    float rt_scale = (flags & 4u) != 0u
        ? exp2(float(4u - tag))
        : ((flags & 8u) != 0u ? (4.0 / float(tag + 1u)) : inv_rate);
    float rate_scale = (own_word & 0x80000000u) != 0u ? rt_scale : 1.0;
    bool force_unit_factor = (flags & 64u) != 0u;
    if (tile_has_traced == 0u || !valid_params || force_unit_factor) {
        if (own_inside) {
            float scale = !valid_params && valid_roughness && !force_unit_factor ? rate_scale : 1.0;
            float3 raw = own_rgb;
            if (scale != 1.0) {
                raw = (isfinite(raw) ? max(raw, 0.0) : 0.0) * scale;
            }
            store_sample(dtid.xy, filled ? 0.0 : raw);
        }
        return;
    }

    for (uint idx = tid; idx < 576u; idx += 256u) {
        uint wy = idx / 24u;
        uint wx = idx - wy * 24u;
        uint lx = wx + 4u;
        uint ly = wy + 4u;
        float2 yr0 = tile_yr[ly * 32u + lx];
        if (yr0.y < 0.0) {
            w2_tile[wy * 24u + wx] = -1.0;
            continue;
        }
        float y0 = yr0.x;
        float r0 = yr0.y;
        int3 n0 = unpack_n10(tile_n[ly * 32u + lx]);
        float w1_0 = 1.0 / (1.0 + s1 * y0);
        float sum_wy = w1_0 * y0;
        float sum_w1 = w1_0;
        uint cnt = 1u;

        int2 gpos = base + int2(lx, ly);
        uint h0 = hash_u32(uint(gpos.x) * 1973u ^ uint(gpos.y) * 9277u ^ 17u);
        uint start = h0 % 81u;
        uint stride = 11u + 3u * ((h0 >> 8) & 15u);

        for (uint step = 0u; step < 81u && cnt < group_size; ++step) {
            uint k = (start + step * stride) % 81u;
            if (k == 40u)
                continue;
            int dy = int(k / 9u) - 4;
            int dx = int(k % 9u) - 4;
            uint nx = uint(int(lx) + dx);
            uint ny = uint(int(ly) + dy);
            float2 yrn = tile_yr[ny * 32u + nx];
            if (yrn.y < 0.0 || abs(yrn.y - r0) > max_rough_diff)
                continue;
            if (dot(unpack_n10(tile_n[ny * 32u + nx]), n0) < NORMAL_DOT_MIN)
                continue;
            float w1n = 1.0 / (1.0 + s1 * yrn.x);
            sum_wy += w1n * yrn.x;
            sum_w1 += w1n;
            cnt += 1u;
        }
        float a = sum_wy / sum_w1;
        w2_tile[wy * 24u + wx] = 1.0 / (1.0 + s2 * a);
        if (wx >= 4u && wx < 20u && wy >= 4u && wy < 20u) {
            w1m_tile[(wy - 4u) * 16u + (wx - 4u)] = sum_w1 / float(cnt);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= width || dtid.y >= height)
        return;
    uint lx = gtid.x + 8u;
    uint ly = gtid.y + 8u;
    uint wx = gtid.x + 4u;
    uint wy = gtid.y + 4u;
    float2 yr0 = tile_yr[ly * 32u + lx];
    if (!valid_roughness) {
        store_sample(dtid.xy, filled ? 0.0 : own_rgb);
        return;
    }

    float y0 = yr0.x;
    float r0 = yr0.y;
    int3 n0 = unpack_n10(tile_n[ly * 32u + lx]);
    int wr = int(min(win_radius, 4u));
    float sum_w2 = 0.0;
    float cnt_w2 = 0.0;
    for (int dy = -wr; dy <= wr; ++dy) {
        for (int dx = -wr; dx <= wr; ++dx) {
            float w2n = w2_tile[(uint(int(wy) + dy)) * 24u + (uint(int(wx) + dx))];
            if (w2n <= 0.0)
                continue;
            uint nx = uint(int(lx) + dx);
            uint ny = uint(int(ly) + dy);
            if (abs(tile_yr[ny * 32u + nx].y - r0) > max_rough_diff)
                continue;
            if (dot(unpack_n10(tile_n[ny * 32u + nx]), n0) < NORMAL_DOT_MIN)
                continue;
            sum_w2 += w2n;
            cnt_w2 += 1.0;
        }
    }
    float w1_0 = 1.0 / (1.0 + s1 * y0);
    float w1_m = w1m_tile[gtid.y * 16u + gtid.x];
    float w2_0 = w2_tile[wy * 24u + wx];
    float w2_m = cnt_w2 > 0.0 ? (sum_w2 / cnt_w2) : w2_0;
    float factor = (w1_0 / w1_m) * (w2_0 / w2_m) * out_mul * rate_scale;
    float3 weighted = isfinite(own_rgb) ? max(own_rgb, 0.0) : 0.0;
    store_sample(dtid.xy, weighted * factor);
}
