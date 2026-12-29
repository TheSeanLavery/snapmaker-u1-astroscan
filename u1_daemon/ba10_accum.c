/*
 * ba10_accum.c — Tiny, zero-dependency C accelerator for Snapmaker U1 (RK3562 aarch64)
 * Rockchip rkcif 10-bit little-endian packed Bayer (SGRBG10 / BA10) unpacking,
 * lossless uint16 multi-frame accumulation, saturation counting, temporal variance,
 * and Bayer-alias-free Gr-plane Tenengrad sharpness.
 *
 * Build for U1 aarch64:
 *   zig cc -target aarch64-linux-gnu.2.34 -O3 -shared -fPIC -s ba10_accum.c -o libba10_accum_aarch64.so
 */

#include <stdint.h>
#include <stddef.h>
#include <math.h>

/*
 * Unpack one horizontal band of `rows` rows (each `width` pixels, `width % 4 == 0`,
 * row stride `stride_bytes >= width * 5 / 4`) from a single raw BA10 frame buffer
 * and accumulate into:
 *   - out_sum   : uint16_t[rows * width]  (caller zeroes before frame 0; lossless up to 64 frames)
 *   - out_sat   : uint8_t[rows * width]   (optional, NULL to skip; increments if px >= sat_thresh)
 *   - out_sumsq : uint32_t[rows * width]  (optional, NULL to skip; adds px*px for variance/noise)
 *
 * Returns total number of saturated pixels encountered in this band for this frame.
 */
uint64_t ba10_accum_band(
    const uint8_t *raw_band,
    int rows,
    int width,
    int stride_bytes,
    uint16_t *out_sum,
    uint8_t *out_sat,
    uint32_t *out_sumsq,
    uint16_t sat_thresh
) {
    const int groups = width >> 2;
    uint64_t sat_total = 0;

    for (int r = 0; r < rows; ++r) {
        const uint8_t *src = raw_band + (size_t)r * (size_t)stride_bytes;
        uint16_t *dst_sum = out_sum + (size_t)r * (size_t)width;
        uint8_t *dst_sat = out_sat ? (out_sat + (size_t)r * (size_t)width) : NULL;
        uint32_t *dst_sq = out_sumsq ? (out_sumsq + (size_t)r * (size_t)width) : NULL;

        for (int g = 0; g < groups; ++g) {
            const uint8_t b0 = src[0];
            const uint8_t b1 = src[1];
            const uint8_t b2 = src[2];
            const uint8_t b3 = src[3];
            const uint8_t b4 = src[4];
            src += 5;

            const uint16_t p0 = (uint16_t)b0 | ((uint16_t)(b1 & 0x03u) << 8);
            const uint16_t p1 = (uint16_t)(b1 >> 2) | ((uint16_t)(b2 & 0x0Fu) << 6);
            const uint16_t p2 = (uint16_t)(b2 >> 4) | ((uint16_t)(b3 & 0x3Fu) << 4);
            const uint16_t p3 = (uint16_t)(b3 >> 6) | ((uint16_t)b4 << 2);

            dst_sum[0] = (uint16_t)(dst_sum[0] + p0);
            dst_sum[1] = (uint16_t)(dst_sum[1] + p1);
            dst_sum[2] = (uint16_t)(dst_sum[2] + p2);
            dst_sum[3] = (uint16_t)(dst_sum[3] + p3);
            dst_sum += 4;

            const uint8_t s0 = (p0 >= sat_thresh) ? 1u : 0u;
            const uint8_t s1 = (p1 >= sat_thresh) ? 1u : 0u;
            const uint8_t s2 = (p2 >= sat_thresh) ? 1u : 0u;
            const uint8_t s3 = (p3 >= sat_thresh) ? 1u : 0u;
            sat_total += (uint64_t)(s0 + s1 + s2 + s3);

            if (dst_sat) {
                dst_sat[0] = (uint8_t)(dst_sat[0] + s0);
                dst_sat[1] = (uint8_t)(dst_sat[1] + s1);
                dst_sat[2] = (uint8_t)(dst_sat[2] + s2);
                dst_sat[3] = (uint8_t)(dst_sat[3] + s3);
                dst_sat += 4;
            }

            if (dst_sq) {
                dst_sq[0] += (uint32_t)p0 * (uint32_t)p0;
                dst_sq[1] += (uint32_t)p1 * (uint32_t)p1;
                dst_sq[2] += (uint32_t)p2 * (uint32_t)p2;
                dst_sq[3] += (uint32_t)p3 * (uint32_t)p3;
                dst_sq += 4;
            }
        }
    }
    return sat_total;
}

/*
 * Unpack a single band of BA10 directly into uint16_t[rows * width] (overwrites dst).
 */
void ba10_unpack_band(
    const uint8_t *raw_band,
    int rows,
    int width,
    int stride_bytes,
    uint16_t *out_u16
) {
    const int groups = width >> 2;
    for (int r = 0; r < rows; ++r) {
        const uint8_t *src = raw_band + (size_t)r * (size_t)stride_bytes;
        uint16_t *dst = out_u16 + (size_t)r * (size_t)width;
        for (int g = 0; g < groups; ++g) {
            const uint8_t b0 = src[0];
            const uint8_t b1 = src[1];
            const uint8_t b2 = src[2];
            const uint8_t b3 = src[3];
            const uint8_t b4 = src[4];
            src += 5;

            dst[0] = (uint16_t)b0 | ((uint16_t)(b1 & 0x03u) << 8);
            dst[1] = (uint16_t)(b1 >> 2) | ((uint16_t)(b2 & 0x0Fu) << 6);
            dst[2] = (uint16_t)(b2 >> 4) | ((uint16_t)(b3 & 0x3Fu) << 4);
            dst[3] = (uint16_t)(b3 >> 6) | ((uint16_t)b4 << 2);
            dst += 4;
        }
    }
}

/*
 * Accumulate Gr-plane (even rows, even cols) 3x3 Sobel Tenengrad sharpness over a band
 * of summed uint16 Bayer rows. Caller passes a band with `rows` rows (rows >= 6, even)
 * and row offset `y_start` (even), plus `n_frames` so gradients are normalized per-frame.
 *
 * Updates:
 *   zone_sum[9]   : 3x3 spatial grid Tenengrad sums (row-major 0..8)
 *   zone_cnt[9]   : 3x3 spatial grid sample counts
 *   center_sum[1] : center bed ROI (y in [360, 960), x in [480, 1440)) Tenengrad sum
 *   center_cnt[1] : center bed ROI sample count
 */
void ba10_tenengrad_gr_band(
    const uint16_t *sum_band,
    int rows,
    int width,
    int full_height,
    int y_start,
    int n_frames,
    double *zone_sum,
    uint64_t *zone_cnt,
    double *center_sum,
    uint64_t *center_cnt
) {
    if (rows < 6 || width < 6 || n_frames <= 0) {
        return;
    }
    const double inv_n = 1.0 / (double)n_frames;
    const double inv_n2 = inv_n * inv_n;

    /* Gr pixels sit at (2*ry, 2*rx). Skip first & last Gr row in the band so 3x3 stays in-bounds. */
    for (int ry = 2; ry < rows - 2; ry += 2) {
        const int y_abs = y_start + ry;
        int zy = (y_abs * 3) / full_height;
        if (zy < 0) zy = 0;
        if (zy > 2) zy = 2;
        const int in_cy = (y_abs >= 360 && y_abs < 960);

        const uint16_t *rm = sum_band + (size_t)(ry - 2) * (size_t)width;
        const uint16_t *r0 = sum_band + (size_t)(ry)     * (size_t)width;
        const uint16_t *rp = sum_band + (size_t)(ry + 2) * (size_t)width;

        for (int rx = 2; rx < width - 2; rx += 2) {
            const int32_t tl = rm[rx - 2], tc = rm[rx], tr = rm[rx + 2];
            const int32_t ml = r0[rx - 2],              mr = r0[rx + 2];
            const int32_t bl = rp[rx - 2], bc = rp[rx], br = rp[rx + 2];

            const double gx = (double)((tr + 2 * mr + br) - (tl + 2 * ml + bl));
            const double gy = (double)((bl + 2 * bc + br) - (tl + 2 * tc + tr));
            const double e = (gx * gx + gy * gy) * inv_n2;

            int zx = (rx * 3) / width;
            if (zx < 0) zx = 0;
            if (zx > 2) zx = 2;
            const int zidx = zy * 3 + zx;
            zone_sum[zidx] += e;
            zone_cnt[zidx] += 1;

            if (in_cy && rx >= 480 && rx < 1440) {
                center_sum[0] += e;
                center_cnt[0] += 1;
            }
        }
    }
}

/*
 * Accumulate summary dark statistics over one band (mean, sum-of-squares temporal variance,
 * and hot-pixel count where per-frame mean exceeds local 4-neighbor same-channel mean by > hot_delta).
 *
 * out_stats[0] += sum of per-frame pixel means
 * out_stats[1] += sum of unbiased temporal variance s^2 = (sumsq - sum^2/N)/(N-1)
 * out_stats[2] += count of hot-pixel candidates (mean > local_nbr_mean + hot_delta)
 * out_stats[3] += total pixels processed
 */
void ba10_dark_stats_band(
    const uint16_t *sum_band,
    const uint32_t *sumsq_band,
    int rows,
    int width,
    int n_frames,
    double hot_delta_dn,
    double *out_stats
) {
    if (n_frames <= 0 || rows <= 0 || width <= 0) {
        return;
    }
    const double inv_n = 1.0 / (double)n_frames;
    const double inv_nm1 = (n_frames > 1) ? (1.0 / (double)(n_frames - 1)) : 0.0;
    const double hot_sum_delta = hot_delta_dn * (double)n_frames;

    double mean_acc = 0.0;
    double var_acc = 0.0;
    uint64_t hot_cnt = 0;
    const uint64_t total = (uint64_t)rows * (uint64_t)width;

    for (uint64_t i = 0; i < total; ++i) {
        const double s = (double)sum_band[i];
        mean_acc += s * inv_n;
        if (sumsq_band && n_frames > 1) {
            double v = ((double)sumsq_band[i] - (s * s) * inv_n) * inv_nm1;
            if (v < 0.0) v = 0.0;
            var_acc += v;
        }
    }

    /* Same-channel 4-neighbor isolated spike check (interior rows/cols) */
    for (int r = 2; r < rows - 2; ++r) {
        const uint16_t *rm = sum_band + (size_t)(r - 2) * (size_t)width;
        const uint16_t *r0 = sum_band + (size_t)(r)     * (size_t)width;
        const uint16_t *rp = sum_band + (size_t)(r + 2) * (size_t)width;
        for (int c = 2; c < width - 2; ++c) {
            const double cur = (double)r0[c];
            const double nbr = 0.25 * ((double)rm[c] + (double)rp[c] + (double)r0[c - 2] + (double)r0[c + 2]);
            if (cur - nbr > hot_sum_delta) {
                hot_cnt += 1;
            }
        }
    }

    out_stats[0] += mean_acc;
    out_stats[1] += var_acc;
    out_stats[2] += (double)hot_cnt;
    out_stats[3] += (double)total;
}
