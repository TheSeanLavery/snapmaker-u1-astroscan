/*
 * astroscan_core.c — Unified Pure-C23 AstroScan Physics Engine
 *
 * Compiles with FTLC 0.5.5 for BOTH:
 *   1. WebAssembly (wasm32-wasi) -> astroscan/web/astroscan_core.wasm
 *   2. Snapmaker U1 ARM64 Linux (a64-linux) -> u1_daemon/astroscan_u1_arm64
 *   3. Local macOS / Linux native sanity binary
 *
 * Exact GC2053 (1920x1080, SGRBG10) Physical Pipeline:
 *   - GRBG Bayer phase: (0,0)=Gr, (0,1)=R, (1,0)=B, (1,1)=Gb
 *   - Factory 17x17 per-channel LSC (R, Gr, Gb, B) bilinear upsampling
 *   - Master Dark subtraction + Hot-pixel 4-neighbor same-channel median inpaint
 *   - GC2053 3x3 max-dilated 400ms silicon charge-blooming guard (890..955 ADU)
 *     + 100ms hard-clip knee (1012..1019.5 ADU)
 *     + Unbiased Poisson-Gaussian MVUE 15-stop linear HDR fusion
 *   - Malvar-He-Cutler 5x5 edge-aware GRBG demosaic + WB + D65_100 CCM
 *     + filmic highlight rolloff + sRGB OETF (RGBA8 + RGB16)
 *   - 4x-Vertical x 2x-Horizontal Z-Stepped Studio Super-Resolution:
 *       * Spatially-varying 2D perspective shift (dx(x,y), dy(x,y)) via tiled
 *         sub-pixel Lucas-Kanade + Huber-IRLS linear plane fit
 *       * Anisotropic Bayer-domain Drizzle (4x-V x 2x-H) directly on raw HDR
 *         photosites (zero pre-demosaicing)
 *       * Clamped Richardson-Lucy-TV (RL-TV) with measured physical PSF
 *         (sigma_y=0.722, sigma_x=0.618 px + pixel boxcar) & projected positivity
 *       * Synchronized overlays: Studio HDR sRGB, Blue Subsurface X-Ray,
 *         Red Outer Skin, log(B/R) Turbo spectral ratio, and 8-Orientation GLRT
 *         Differential Wisp sigma-Map (Inferno colormap)
 *   - Dual-Exposure Ambient-Immune Dark Calibration: BLC = (4*D100 - D400)/3
 *     + dark current floor + isolated hot-pixel detector
 *   - Native CLI embeds a zero-dependency valid PNG writer and streams strips/
 *     channels to keep peak RAM < 16 MB on Snapmaker U1 (RK3562 Cortex-A53).
 */

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#ifndef __wasm__
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define ASTRO_RAW_W 1920
#define ASTRO_RAW_H 1080
#define ASTRO_SCALE_Y 4
#define ASTRO_SCALE_X 2

#define DEFAULT_BLC_ADU 64.25f
#define DEFAULT_T_RATIO 4.0f
#define BLOOM_400_LO_ADU 890.0f
#define BLOOM_400_HI_ADU 955.0f
#define SAT_100_LO_ADU 1012.0f
#define SAT_100_HI_ADU 1019.5f

#define NOISE_SIGMA_100 1.05f
#define NOISE_GAIN_100  0.095f
#define NOISE_SIGMA_400 1.65f
#define NOISE_GAIN_400  0.095f

/* Measured GC2053 physical PSF sigmas (native px) */
#define MEAS_PSF_SIGMA_Y 0.722f
#define MEAS_PSF_SIGMA_X 0.618f
#define PIXEL_FILL_FACTOR 0.88f

static const float DEFAULT_WB[3] = { 1.6966f, 1.0000f, 1.7346f };
static const float DEFAULT_CCM[9] = {
     1.8707f, -0.7227f, -0.1480f,
    -0.2742f,  1.5296f, -0.2554f,
     0.0106f, -0.5802f,  1.5696f
};

/* =========================================================================
 * 0. Basic Math, Clamping, Colormaps & Histograms
 * ========================================================================= */

static inline float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline int clampi(int v, int lo, int hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline float smooth_sat_weight(float raw_adu, float lo, float hi) {
    float u = clampf((raw_adu - lo) / (hi - lo), 0.0f, 1.0f);
    return 0.5f * (1.0f + cosf((float)M_PI * u));
}

static inline float median4f(float a, float b, float c, float d) {
    float t;
    if (a > b) { t = a; a = b; b = t; }
    if (c > d) { t = c; c = d; d = t; }
    if (a > c) { t = a; a = c; c = t; }
    if (b > d) { t = b; b = d; d = t; }
    return 0.5f * (b + c);
}

static int cmp_float_asc(const void *pa, const void *pb) {
    float a = *(const float *)pa;
    float b = *(const float *)pb;
    return (a > b) - (a < b);
}

static float percentile_inplace(float *arr, size_t n, float q) {
    if (n == 0) return 0.0f;
    qsort(arr, n, sizeof(float), cmp_float_asc);
    double pos = clampf(q, 0.0f, 1.0f) * (double)(n - 1);
    size_t i0 = (size_t)pos;
    size_t i1 = (i0 + 1 < n) ? (i0 + 1) : i0;
    double frac = pos - (double)i0;
    return (float)((1.0 - frac) * arr[i0] + frac * arr[i1]);
}

/* Google Turbo colormap (polynomial approximation, exact range [0,1] -> RGB8) */
static inline void colormap_turbo(float t, uint8_t *r, uint8_t *g, uint8_t *b) {
    t = clampf(t, 0.0f, 1.0f);
    float t2 = t * t, t3 = t2 * t, t4 = t3 * t, t5 = t4 * t;
    float rf = 0.13572138f + 4.61539260f * t - 42.66032258f * t2 + 132.13108234f * t3 - 152.94239396f * t4 + 59.28637943f * t5;
    float gf = 0.09140261f + 2.19418839f * t + 4.84296658f * t2 - 14.18503333f * t3 + 4.27729857f * t4 + 2.82956604f * t5;
    float bf = 0.10667330f + 12.64194608f * t - 60.58204836f * t2 + 110.36276771f * t3 - 89.90310912f * t4 + 27.34824973f * t5;
    *r = (uint8_t)clampf(rf * 255.0f + 0.5f, 0.0f, 255.0f);
    *g = (uint8_t)clampf(gf * 255.0f + 0.5f, 0.0f, 255.0f);
    *b = (uint8_t)clampf(bf * 255.0f + 0.5f, 0.0f, 255.0f);
}

/* Matplotlib Inferno colormap (17-stop exact table) */
static const float INFERNO_LUT[17][3] = {
    {0.001462f, 0.000466f, 0.013866f},
    {0.042253f, 0.025663f, 0.139934f},
    {0.129933f, 0.046874f, 0.289695f},
    {0.237441f, 0.059369f, 0.414820f},
    {0.341500f, 0.062325f, 0.429425f},
    {0.449368f, 0.087000f, 0.411919f},
    {0.550287f, 0.136113f, 0.376535f},
    {0.652490f, 0.181629f, 0.326776f},
    {0.735683f, 0.215906f, 0.330245f},
    {0.822901f, 0.280443f, 0.261012f},
    {0.894489f, 0.352627f, 0.194503f},
    {0.949217f, 0.448085f, 0.119483f},
    {0.978422f, 0.557937f, 0.034931f},
    {0.987622f, 0.680892f, 0.072578f},
    {0.974443f, 0.808795f, 0.226681f},
    {0.952995f, 0.922526f, 0.464896f},
    {0.988362f, 0.998364f, 0.644924f}
};

static inline void colormap_inferno(float t, uint8_t *r, uint8_t *g, uint8_t *b) {
    t = clampf(t, 0.0f, 1.0f) * 16.0f;
    int i0 = (int)t;
    if (i0 >= 16) i0 = 15;
    float f = t - (float)i0;
    float rf = INFERNO_LUT[i0][0] * (1.0f - f) + INFERNO_LUT[i0 + 1][0] * f;
    float gf = INFERNO_LUT[i0][1] * (1.0f - f) + INFERNO_LUT[i0 + 1][1] * f;
    float bf = INFERNO_LUT[i0][2] * (1.0f - f) + INFERNO_LUT[i0 + 1][2] * f;
    *r = (uint8_t)clampf(rf * 255.0f + 0.5f, 0.0f, 255.0f);
    *g = (uint8_t)clampf(gf * 255.0f + 0.5f, 0.0f, 255.0f);
    *b = (uint8_t)clampf(bf * 255.0f + 0.5f, 0.0f, 255.0f);
}

/* =========================================================================
 * 1. LSC 17x17 Bilinear Upsampling, Hot-Pixel Median Inpaint & MVUE HDR
 * ========================================================================= */

/*
 * lsc_4x17x17 layout: 4 planes of 17x17 float32 in order:
 *   plane 0: R  (gy even, gx odd)
 *   plane 1: Gr (gy even, gx even)
 *   plane 2: Gb (gy odd,  gx odd)
 *   plane 3: B  (gy odd,  gx even)
 */
static inline float sample_lsc_17x17(const float *lsc_4x17x17, int gy, int gx) {
    if (!lsc_4x17x17) return 1.0f;
    int py = gy & 1;
    int px = gx & 1;
    int plane;
    if (py == 0 && px == 1)      plane = 0; /* R  */
    else if (py == 0 && px == 0) plane = 1; /* Gr */
    else if (py == 1 && px == 1) plane = 2; /* Gb */
    else                         plane = 3; /* B  */

    const float *tbl = lsc_4x17x17 + plane * 289;
    float u = (float)(gy >> 1) * (16.0f / (float)((ASTRO_RAW_H >> 1) - 1));
    float v = (float)(gx >> 1) * (16.0f / (float)((ASTRO_RAW_W >> 1) - 1));
    u = clampf(u, 0.0f, 16.0f);
    v = clampf(v, 0.0f, 16.0f);
    int y0 = (int)u;
    int x0 = (int)v;
    int y1 = (y0 < 16) ? (y0 + 1) : 16;
    int x1 = (x0 < 16) ? (x0 + 1) : 16;
    float fy = u - (float)y0;
    float fx = v - (float)x0;
    float c00 = tbl[y0 * 17 + x0];
    float c01 = tbl[y0 * 17 + x1];
    float c10 = tbl[y1 * 17 + x0];
    float c11 = tbl[y1 * 17 + x1];
    return (1.0f - fy) * ((1.0f - fx) * c00 + fx * c01) +
           fy          * ((1.0f - fx) * c10 + fx * c11);
}

/* 4-neighbor same-Bayer-channel median inpaint for hot pixels */
static void inpaint_hot_pixels_roi(
    float *bayer,
    const uint8_t *hot_roi,
    int H, int W
) {
    if (!hot_roi) return;
    for (int y = 0; y < H; ++y) {
        int ym = (y >= 2) ? (y - 2) : ((y + 2 < H) ? (y + 2) : y);
        int yp = (y + 2 < H) ? (y + 2) : ((y >= 2) ? (y - 2) : y);
        const uint8_t *hrow = hot_roi + (size_t)y * W;
        float *row = bayer + (size_t)y * W;
        const float *row_m = bayer + (size_t)ym * W;
        const float *row_p = bayer + (size_t)yp * W;
        for (int x = 0; x < W; ++x) {
            if (!hrow[x]) continue;
            int xm = (x >= 2) ? (x - 2) : ((x + 2 < W) ? (x + 2) : x);
            int xp = (x + 2 < W) ? (x + 2) : ((x >= 2) ? (x - 2) : x);
            row[x] = median4f(row_m[x], row_p[x], row[xm], row[xp]);
        }
    }
}

/*
 * Bloom-Safe 15-Stop Poisson-Gaussian MVUE HDR Fusion on an ROI [H x W]
 * positioned at global sensor origin (y0_glob, x0_glob).
 *
 * Inputs raw100_roi, raw400_roi are float32 mean raw ADU (sum / n_frames).
 * dark100_roi, dark400_roi may be NULL (defaults to DEFAULT_BLC_ADU).
 * hot_roi may be NULL.
 * Outputs: phi_hdr [H*W], optional tau_hdr [H*W], optional valid_hdr [H*W].
 */
static void fuse_mvue_hdr_roi(
    const float *raw100_adu, int n100,
    const float *raw400_adu, int n400,
    const float *dark100_roi,
    const float *dark400_roi,
    const uint8_t *hot_roi,
    const float *lsc_4x17x17,
    int H, int W, int y0_glob, int x0_glob,
    float *out_phi,
    float *out_tau,
    uint8_t *out_valid
) {
    const float t_ratio = DEFAULT_T_RATIO;
    const float inv_m100 = 1.0f / (float)(n100 > 0 ? n100 : 1);
    const float inv_m400_t2 = 1.0f / ((float)(n400 > 0 ? n400 : 1) * t_ratio * t_ratio);
    const float s100_2 = NOISE_SIGMA_100 * NOISE_SIGMA_100;
    const float s400_2 = NOISE_SIGMA_400 * NOISE_SIGMA_400;

    /* Scratch: pilot_raw [H*W], psi400 [H*W] -> kept tiny (2*H*W*4 bytes) */
    size_t npix = (size_t)H * (size_t)W;
    float *pilot_raw = (float *)malloc(npix * sizeof(float));
    float *psi400_buf = (float *)malloc(npix * sizeof(float));
    if (!pilot_raw || !psi400_buf) {
        free(pilot_raw);
        free(psi400_buf);
        return;
    }

    /* Pass 1: 3x3 max dilation on raw400_adu + bloom-guard weights + pilot_raw */
    for (int y = 0; y < H; ++y) {
        int ym = (y > 0) ? (y - 1) : 0;
        int yp = (y + 1 < H) ? (y + 1) : (H - 1);
        const float *r4m = raw400_adu + (size_t)ym * W;
        const float *r40 = raw400_adu + (size_t)y  * W;
        const float *r4p = raw400_adu + (size_t)yp * W;
        const float *r10 = raw100_adu + (size_t)y  * W;
        const float *d10 = dark100_roi ? (dark100_roi + (size_t)y * W) : NULL;
        const float *d40 = dark400_roi ? (dark400_roi + (size_t)y * W) : NULL;
        const uint8_t *hr = hot_roi ? (hot_roi + (size_t)y * W) : NULL;
        float *pr_row = pilot_raw + (size_t)y * W;
        float *p4_row = psi400_buf + (size_t)y * W;

        for (int x = 0; x < W; ++x) {
            int xm = (x > 0) ? (x - 1) : 0;
            int xp = (x + 1 < W) ? (x + 1) : (W - 1);

            float mx = r4m[xm];
            if (r4m[x]  > mx) mx = r4m[x];
            if (r4m[xp] > mx) mx = r4m[xp];
            if (r40[xm] > mx) mx = r40[xm];
            if (r40[x]  > mx) mx = r40[x];
            if (r40[xp] > mx) mx = r40[xp];
            if (r4p[xm] > mx) mx = r4p[xm];
            if (r4p[x]  > mx) mx = r4p[x];
            if (r4p[xp] > mx) mx = r4p[xp];

            float good = (hr && hr[x]) ? 0.0f : 1.0f;
            float p4 = smooth_sat_weight(mx, BLOOM_400_LO_ADU, BLOOM_400_HI_ADU) * good;
            p4_row[x] = p4;

            float sig100 = r10[x] - (d10 ? d10[x] : DEFAULT_BLC_ADU);
            float sig400 = r40[x] - (d40 ? d40[x] : DEFAULT_BLC_ADU);
            float phi100_s = (sig100 > 0.0f) ? sig100 : 0.0f;
            float phi400_s = (sig400 > 0.0f) ? (sig400 / t_ratio) : 0.0f;
            pr_row[x] = (p4 > 0.5f) ? phi400_s : phi100_s;
        }
    }

    /* Pass 2: Same-Bayer-phase 3x3 Gaussian (sigma=0.8: [0.2286, 0.5428, 0.2286])
     * on pilot_raw + MVUE fusion in a single cache-friendly pass! */
    const float w0 = 0.5428f;
    const float w1 = 0.2286f;
    for (int y = 0; y < H; ++y) {
        int ym = (y >= 2) ? (y - 2) : y;
        int yp = (y + 2 < H) ? (y + 2) : y;
        const float *pm = pilot_raw + (size_t)ym * W;
        const float *p0 = pilot_raw + (size_t)y  * W;
        const float *pp = pilot_raw + (size_t)yp * W;

        const float *r10 = raw100_adu + (size_t)y * W;
        const float *r40 = raw400_adu + (size_t)y * W;
        const float *d10 = dark100_roi ? (dark100_roi + (size_t)y * W) : NULL;
        const float *d40 = dark400_roi ? (dark400_roi + (size_t)y * W) : NULL;
        const uint8_t *hr = hot_roi ? (hot_roi + (size_t)y * W) : NULL;
        const float *p4_row = psi400_buf + (size_t)y * W;

        float *phi_row = out_phi + (size_t)y * W;
        float *tau_row = out_tau ? (out_tau + (size_t)y * W) : NULL;
        uint8_t *val_row = out_valid ? (out_valid + (size_t)y * W) : NULL;

        for (int x = 0; x < W; ++x) {
            int xm = (x >= 2) ? (x - 2) : x;
            int xp = (x + 2 < W) ? (x + 2) : x;

            float rm = w1 * pm[xm] + w0 * pm[x] + w1 * pm[xp];
            float r0 = w1 * p0[xm] + w0 * p0[x] + w1 * p0[xp];
            float rp = w1 * pp[xm] + w0 * pp[x] + w1 * pp[xp];
            float pilot = w1 * rm + w0 * r0 + w1 * rp;
            if (pilot < 0.0f) pilot = 0.0f;

            float lsc = sample_lsc_17x17(lsc_4x17x17, y0_glob + y, x0_glob + x);
            float lsc2 = lsc * lsc;
            if (lsc2 < 1e-4f) lsc2 = 1e-4f;

            float sig100 = r10[x] - (d10 ? d10[x] : DEFAULT_BLC_ADU);
            float sig400 = r40[x] - (d40 ? d40[x] : DEFAULT_BLC_ADU);
            float lin100 = sig100 * lsc;
            float lin400 = (sig400 / t_ratio) * lsc;

            float good = (hr && hr[x]) ? 0.0f : 1.0f;
            float psi100 = smooth_sat_weight(r10[x], SAT_100_LO_ADU, SAT_100_HI_ADU) * good;
            float psi400 = p4_row[x];

            float var100 = lsc2 * (s100_2 + NOISE_GAIN_100 * pilot) * inv_m100;
            float var400 = lsc2 * (s400_2 + NOISE_GAIN_400 * pilot * t_ratio) * inv_m400_t2;
            if (var100 < 1e-6f) var100 = 1e-6f;
            if (var400 < 1e-6f) var400 = 1e-6f;

            float w100 = psi100 / var100;
            float w400 = psi400 / var400;
            float wsum = w100 + w400;

            phi_row[x] = (wsum > 1e-12f) ? ((w100 * lin100 + w400 * lin400) / wsum) : lin100;
            if (tau_row) tau_row[x] = wsum;
            if (val_row) val_row[x] = (wsum > 1e-8f) ? 1u : 0u;
        }
    }

    free(pilot_raw);
    free(psi400_buf);
}

/* =========================================================================
 * 2. Malvar-He-Cutler 5x5 Edge-Aware GRBG Demosaic
 * ========================================================================= */

static inline float bayer_at(const float *b, int H, int W, int y, int x) {
    if (y < 0) y = -y;
    else if (y >= H) y = 2 * H - 2 - y;
    if (x < 0) x = -x;
    else if (x >= W) x = 2 * W - 2 - x;
    y = clampi(y, 0, H - 1);
    x = clampi(x, 0, W - 1);
    return b[(size_t)y * W + x];
}

/* Demosaic a single row `y` of Bayer `b[H x W]` into `rgb_row[W * 3]` (interleaved RGB) */
static void demosaic_mhc_row(
    const float *b, int H, int W,
    int y, int y0_glob, int x0_glob,
    float *rgb_row
) {
    int gy = y0_glob + y;
    int py = gy & 1;

    for (int x = 0; x < W; ++x) {
        int gx = x0_glob + x;
        int px = gx & 1;

        float c00 = bayer_at(b, H, W, y, x);
        float cm10 = bayer_at(b, H, W, y - 1, x);
        float cp10 = bayer_at(b, H, W, y + 1, x);
        float c0m1 = bayer_at(b, H, W, y, x - 1);
        float c0p1 = bayer_at(b, H, W, y, x + 1);
        float cm20 = bayer_at(b, H, W, y - 2, x);
        float cp20 = bayer_at(b, H, W, y + 2, x);
        float c0m2 = bayer_at(b, H, W, y, x - 2);
        float c0p2 = bayer_at(b, H, W, y, x + 2);
        float cm1m1 = bayer_at(b, H, W, y - 1, x - 1);
        float cm1p1 = bayer_at(b, H, W, y - 1, x + 1);
        float cp1m1 = bayer_at(b, H, W, y + 1, x - 1);
        float cp1p1 = bayer_at(b, H, W, y + 1, x + 1);

        float r, g, bl;
        float cross2 = cm20 + cp20 + c0m2 + c0p2;
        float diag1 = cm1m1 + cm1p1 + cp1m1 + cp1p1;

        if (py == 0 && px == 1) {
            /* R site */
            r = c00;
            g = (4.0f * c00 + 2.0f * (cm10 + cp10 + c0m1 + c0p1) - cross2) * 0.125f;
            bl = (6.0f * c00 + 2.0f * diag1 - 1.5f * cross2) * 0.125f;
        } else if (py == 1 && px == 0) {
            /* B site */
            bl = c00;
            g = (4.0f * c00 + 2.0f * (cm10 + cp10 + c0m1 + c0p1) - cross2) * 0.125f;
            r = (6.0f * c00 + 2.0f * diag1 - 1.5f * cross2) * 0.125f;
        } else if (py == 0 && px == 0) {
            /* Gr site: R at (0, +-1), B at (+-1, 0) */
            g = c00;
            r = (5.0f * c00 + 4.0f * (c0m1 + c0p1) - diag1 - (c0m2 + c0p2) + 0.5f * (cm20 + cp20)) * 0.125f;
            bl = (5.0f * c00 + 4.0f * (cm10 + cp10) - diag1 - (cm20 + cp20) + 0.5f * (c0m2 + c0p2)) * 0.125f;
        } else {
            /* Gb site: B at (0, +-1), R at (+-1, 0) */
            g = c00;
            bl = (5.0f * c00 + 4.0f * (c0m1 + c0p1) - diag1 - (c0m2 + c0p2) + 0.5f * (cm20 + cp20)) * 0.125f;
            r = (5.0f * c00 + 4.0f * (cm10 + cp10) - diag1 - (cm20 + cp20) + 0.5f * (c0m2 + c0p2)) * 0.125f;
        }

        rgb_row[x * 3 + 0] = (r > 0.0f) ? r : 0.0f;
        rgb_row[x * 3 + 1] = (g > 0.0f) ? g : 0.0f;
        rgb_row[x * 3 + 2] = (bl > 0.0f) ? bl : 0.0f;
    }
}

/* =========================================================================
 * 3. Color Science: WB -> CCM -> Filmic Tone -> sRGB OETF & Auto-Tone
 * ========================================================================= */

static inline float srgb_oetf(float x) {
    x = clampf(x, 0.0f, 1.0f);
    if (x <= 0.0031308f) return 12.92f * x;
    return 1.055f * powf(x, 1.0f / 2.4f) - 0.055f;
}

static inline void linear_rgb_to_srgb3(
    float r_lin, float g_lin, float b_lin,
    const float *ccm, const float *wb,
    float exp_scale, float shadow_lift,
    float *sr, float *sg, float *sb
) {
    float rw = (r_lin > 0.0f ? r_lin : 0.0f) * wb[0];
    float gw = (g_lin > 0.0f ? g_lin : 0.0f) * wb[1];
    float bw = (b_lin > 0.0f ? b_lin : 0.0f) * wb[2];

    float rc = ccm[0] * rw + ccm[1] * gw + ccm[2] * bw;
    float gc = ccm[3] * rw + ccm[4] * gw + ccm[5] * bw;
    float bc = ccm[6] * rw + ccm[7] * gw + ccm[8] * bw;

    /* Scene-referred linear scaling + subtle optical flare-floor compensation */
    float k = (exp_scale * 0.86f) / 900.0f;
    float r = rc * k - 0.0020f; if (r < 0.0f) r = 0.0f;
    float g = gc * k - 0.0020f; if (g < 0.0f) g = 0.0f;
    float b = bc * k - 0.0020f; if (b < 0.0f) b = 0.0f;

    /* Balanced luminance + soft per-channel filmic shoulder (rich contrast, zero peach shift!) */
    float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    float sh = (shadow_lift > 0.0f) ? (shadow_lift * 0.38f) : 0.0f;
    float ym = (sh > 0.0f) ? ((y * (1.0f + sh)) / (1.0f + sh * y)) : y;
    float y_film = clampf((ym * (2.51f * ym + 0.03f)) / (ym * (2.43f * ym + 0.59f) + 0.14f), 0.0f, 1.0f);
    float y_gain = (y > 1e-6f) ? (y_film / y) : 0.0f;

    /* Soft shoulder on each channel independently so R/G/B never clip hard or add blue to orange */
    float r1 = r * y_gain;
    float g1 = g * y_gain;
    float b1 = b * y_gain;
    r1 = clampf((r1 / (1.0f + 0.22f * r1)) * 1.18f, 0.0f, 1.0f);
    g1 = clampf((g1 / (1.0f + 0.22f * g1)) * 1.18f, 0.0f, 1.0f);
    b1 = clampf((b1 / (1.0f + 0.22f * b1)) * 1.18f, 0.0f, 1.0f);

    /* sRGB OETF + smooth filmic S-curve contrast (0% hard crush/clip) + subtle 1.06x vibrance */
    float cr = srgb_oetf(r1);
    float cg = srgb_oetf(g1);
    float cb = srgb_oetf(b1);
    cr = cr * 0.78f + (cr * cr * (3.0f - 2.0f * cr)) * 0.22f;
    cg = cg * 0.78f + (cg * cg * (3.0f - 2.0f * cg)) * 0.22f;
    cb = cb * 0.78f + (cb * cb * (3.0f - 2.0f * cb)) * 0.22f;
    float ls = 0.2126f * cr + 0.7152f * cg + 0.0722f * cb;
    *sr = clampf(ls + (cr - ls) * 1.06f, 0.0f, 1.0f);
    *sg = clampf(ls + (cg - ls) * 1.06f, 0.0f, 1.0f);
    *sb = clampf(ls + (cb - ls) * 1.06f, 0.0f, 1.0f);
}

/* Fast histogram-based percentile estimator for streaming/large arrays */
typedef struct {
    uint32_t bins[4096];
    float lo;
    float hi;
    uint64_t total;
} FastHist;

static void fhist_init(FastHist *h, float lo, float hi) {
    memset(h->bins, 0, sizeof(h->bins));
    h->lo = lo;
    h->hi = hi;
    h->total = 0;
}

static inline void fhist_add(FastHist *h, float v) {
    if (!(v == v)) return;
    float u = (v - h->lo) / (h->hi - h->lo);
    int idx = (int)(u * 4095.0f + 0.5f);
    if (idx < 0) idx = 0;
    if (idx > 4095) idx = 4095;
    h->bins[idx]++;
    h->total++;
}

static float fhist_percentile(const FastHist *h, float q) {
    if (h->total == 0) return h->lo;
    uint64_t target = (uint64_t)(clampf(q, 0.0f, 1.0f) * (double)(h->total - 1));
    uint64_t acc = 0;
    for (int i = 0; i < 4096; ++i) {
        acc += h->bins[i];
        if (acc > target) {
            return h->lo + ((float)i / 4095.0f) * (h->hi - h->lo);
        }
    }
    return h->hi;
}

static void choose_auto_tone(float p992, float p50, float *exp_scale, float *shadow_lift) {
    if (*exp_scale <= 0.0f) {
        float denom = (p992 > 120.0f) ? p992 : 120.0f;
        *exp_scale = clampf(760.0f / denom, 1.05f, 2.45f);
    }
    if (*shadow_lift < 0.0f) {
        if (p992 > 620.0f && p50 > 95.0f) {
            *shadow_lift = 0.22f;
        } else {
            *shadow_lift = clampf(1.15f - (p50 / 160.0f), 0.25f, 1.05f);
        }
    }
}

/* =========================================================================
 * 4. Honest Quality Metrics (Tenengrad, Dark-Tile Quad-Detrend MAD, DR)
 * ========================================================================= */

static void compute_native_luma_metrics(
    const float *luma_nat, int H, int W,
    float *out_tenengrad,
    float *out_sig_shad,
    float *out_mu_shad,
    float *out_crush_pct,
    float *out_p999,
    float *out_dr_stops
) {
    /* 1. Tenengrad (3x3 Sobel on native luma) */
    double ten_acc = 0.0;
    uint64_t ten_cnt = 0;
    for (int y = 1; y < H - 1; ++y) {
        const float *rm = luma_nat + (size_t)(y - 1) * W;
        const float *r0 = luma_nat + (size_t)y * W;
        const float *rp = luma_nat + (size_t)(y + 1) * W;
        for (int x = 1; x < W - 1; ++x) {
            float gx = (rm[x + 1] + 2.0f * r0[x + 1] + rp[x + 1]) -
                       (rm[x - 1] + 2.0f * r0[x - 1] + rp[x - 1]);
            float gy = (rp[x - 1] + 2.0f * rp[x] + rp[x + 1]) -
                       (rm[x - 1] + 2.0f * rm[x] + rm[x + 1]);
            ten_acc += (double)(gx * gx + gy * gy);
            ten_cnt++;
        }
    }
    *out_tenengrad = (ten_cnt > 0) ? (float)(ten_acc / (double)ten_cnt) : 0.0f;

    /* 2. Peak p99.9 */
    FastHist fh;
    fhist_init(&fh, 0.0f, 2500.0f);
    for (size_t i = 0; i < (size_t)H * W; ++i) fhist_add(&fh, luma_nat[i]);
    float p999 = fhist_percentile(&fh, 0.999f);
    *out_p999 = p999;

    /* 3. Locate darkest smooth tile (up to 8x8 grid of ts x ts tiles) */
    int min_dim = (H < W) ? H : W;
    int ts = min_dim / 5;
    if (ts > 32) ts = 32;
    if (ts < 16) ts = (min_dim >= 16) ? 16 : min_dim;
    int best_y = 0, best_x = 0;
    float best_score = 1e30f;

    int ny = 8, nx = 8;
    int y_max = H - ts - 4;
    int x_max = W - ts - 4;
    if (y_max < 4) { y_max = 0; ny = 1; }
    if (x_max < 4) { x_max = 0; nx = 1; }

    for (int iy = 0; iy < ny; ++iy) {
        int ty = (ny > 1) ? (4 + (iy * (y_max - 4)) / (ny - 1)) : 0;
        for (int ix = 0; ix < nx; ++ix) {
            int tx = (nx > 1) ? (4 + (ix * (x_max - 4)) / (nx - 1)) : 0;
            double mean_v = 0.0, g_loc = 0.0;
            int cnt = 0, gcnt = 0;
            for (int r = 0; r < ts; ++r) {
                const float *row = luma_nat + (size_t)(ty + r) * W + tx;
                for (int c = 0; c < ts; ++c) {
                    mean_v += row[c];
                    cnt++;
                    if (c + 1 < ts) { g_loc += fabsf(row[c + 1] - row[c]); gcnt++; }
                    if (r + 1 < ts) { g_loc += fabsf(row[W + c] - row[c]); gcnt++; }
                }
            }
            float score = (float)(mean_v / (cnt > 0 ? cnt : 1) + 6.0 * g_loc / (gcnt > 0 ? gcnt : 1));
            if (score < best_score) {
                best_score = score;
                best_y = ty;
                best_x = tx;
            }
        }
    }

    /* Planar detrend + MAD on darkest tile */
    int n_tile = ts * ts;
    float *vals = (float *)malloc((size_t)n_tile * sizeof(float));
    float *res = (float *)malloc((size_t)n_tile * sizeof(float));
    if (vals && res && n_tile > 4) {
        double sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0, sz = 0, sxz = 0, syz = 0;
        int crush = 0;
        int idx = 0;
        for (int r = 0; r < ts; ++r) {
            const float *row = luma_nat + (size_t)(best_y + r) * W + best_x;
            for (int c = 0; c < ts; ++c) {
                float v = row[c];
                vals[idx++] = v;
                if (v <= 0.15f) crush++;
                double x = (double)c, y = (double)r;
                sx += x; sy += y; sxx += x * x; sxy += x * y; syy += y * y;
                sz += v; sxz += x * v; syz += y * v;
            }
        }
        /* Solve 3x3 normal equations for plane a + b*x + c*y */
        double M[3][4] = {
            {(double)n_tile, sx, sy, sz},
            {sx, sxx, sxy, sxz},
            {sy, sxy, syy, syz}
        };
        for (int k = 0; k < 3; ++k) {
            double piv = M[k][k];
            if (fabs(piv) < 1e-12) piv = 1e-12;
            for (int j = k; j < 4; ++j) M[k][j] /= piv;
            for (int i = 0; i < 3; ++i) {
                if (i == k) continue;
                double f = M[i][k];
                for (int j = k; j < 4; ++j) M[i][j] -= f * M[k][j];
            }
        }
        double a = M[0][3], b = M[1][3], c_p = M[2][3];
        idx = 0;
        for (int r = 0; r < ts; ++r) {
            const float *row = luma_nat + (size_t)(best_y + r) * W + best_x;
            for (int c = 0; c < ts; ++c) {
                res[idx++] = row[c] - (float)(a + b * c + c_p * r);
            }
        }
        float mu = percentile_inplace(vals, (size_t)n_tile, 0.5f);
        float rmed = percentile_inplace(res, (size_t)n_tile, 0.5f);
        for (int i = 0; i < n_tile; ++i) res[i] = fabsf(res[i] - rmed);
        float mad = 1.4826f * percentile_inplace(res, (size_t)n_tile, 0.5f);

        *out_mu_shad = mu;
        *out_sig_shad = mad;
        *out_crush_pct = 100.0f * (float)crush / (float)n_tile;
        float denom = (mad > 0.04f) ? mad : 0.04f;
        float num = (p999 > 1.0f) ? p999 : 1.0f;
        *out_dr_stops = logf(num / denom) / logf(2.0f);
    } else {
        *out_mu_shad = 0.0f;
        *out_sig_shad = 1.0f;
        *out_crush_pct = 0.0f;
        *out_dr_stops = 10.0f;
    }
    free(vals);
    free(res);
}

/* =========================================================================
 * 5. Spatially-Varying 2D Perspective Shift Estimator (Half-Res Green)
 * ========================================================================= */

typedef struct {
    float coef_x[3]; /* u_rate(x,y) = cx[0] + cx[1]*xn + cx[2]*yn (native px/mm) */
    float coef_y[3]; /* v_rate(x,y) = cy[0] + cy[1]*xn + cy[2]*yn (native px/mm) */
    float u0_glob;
    float v0_glob;
    int   n_valid_tiles;
} ZWarpPlane;

static inline float sample_bilinear(const float *img, int H, int W, float y, float x) {
    y = clampf(y, 0.0f, (float)(H - 1));
    x = clampf(x, 0.0f, (float)(W - 1));
    int y0 = (int)y;
    int x0 = (int)x;
    int y1 = (y0 + 1 < H) ? (y0 + 1) : y0;
    int x1 = (x0 + 1 < W) ? (x0 + 1) : x0;
    float fy = y - (float)y0;
    float fx = x - (float)x0;
    const float *r0 = img + (size_t)y0 * W;
    const float *r1 = img + (size_t)y1 * W;
    return (1.0f - fy) * ((1.0f - fx) * r0[x0] + fx * r0[x1]) +
           fy          * ((1.0f - fx) * r1[x0] + fx * r1[x1]);
}

/* Extract clean half-res superpixel Green/luma (H/2 x W/2) from Bayer ROI */
static void extract_half_green(const float *phi, int H, int W, float *g_half) {
    int hh = H >> 1;
    int ww = W >> 1;
    for (int y = 0; y < hh; ++y) {
        const float *r0 = phi + (size_t)(y * 2) * W;
        const float *r1 = phi + (size_t)(y * 2 + 1) * W;
        float *dst = g_half + (size_t)y * ww;
        for (int x = 0; x < ww; ++x) {
            float v = 0.25f * (r0[x * 2] + r0[x * 2 + 1] + r1[x * 2] + r1[x * 2 + 1]);
            dst[x] = (v > 0.0f) ? v : 0.0f;
        }
    }
}

/* Normalize patch to zero mean, unit std */
static void normalize_patch(const float *src, int hh, int ww, int y0, int y1, int x0, int x1, float *dst) {
    int ph = y1 - y0, pw = x1 - x0;
    double sum = 0.0, sum2 = 0.0;
    int n = ph * pw;
    for (int y = 0; y < ph; ++y) {
        const float *r = src + (size_t)(y0 + y) * ww + x0;
        for (int x = 0; x < pw; ++x) {
            double v = r[x];
            sum += v;
            sum2 += v * v;
        }
    }
    double mean = sum / (double)(n > 0 ? n : 1);
    double var = sum2 / (double)(n > 0 ? n : 1) - mean * mean;
    float inv_std = 1.0f / (sqrtf((float)(var > 1e-8 ? var : 1e-8)) + 1e-5f);
    for (int y = 0; y < ph; ++y) {
        const float *r = src + (size_t)(y0 + y) * ww + x0;
        float *d = dst + (size_t)y * pw;
        for (int x = 0; x < pw; ++x) {
            d[x] = (r[x] - (float)mean) * inv_std;
        }
    }
}

/*
 * Sub-pixel Lucas-Kanade translation tracker on half-res window [y0..y1, x0..x1].
 * Finds (dx, dy) in half-res pixels such that cur(y + dy, x + dx) ~= ref(y, x).
 * Returns normalized cross-correlation in [-1, 1].
 */
static float lk_track_window(
    const float *ref, const float *cur, int hh, int ww,
    int y0, int y1, int x0, int x1,
    float init_dx, float init_dy, int do_coarse,
    float *out_dx, float *out_dy
) {
    int ph = y1 - y0;
    int pw = x1 - x0;
    if (ph < 12 || pw < 12) return -1.0f;

    float dx = init_dx;
    float dy = init_dy;

    /* Optional coarse integer search over [-8..+8]y x [-6..+6]x (half-res px) */
    if (do_coarse) {
        int m_y = 8, m_x = 6;
        if (ph <= 24) m_y = 4;
        if (pw <= 24) m_x = 4;
        float best_ssd = 1e30f;
        int best_dy = (int)roundf(init_dy);
        int best_dx = (int)roundf(init_dx);
        for (int sdy = -m_y; sdy <= m_y; ++sdy) {
            for (int sdx = -m_x; sdx <= m_x; ++sdx) {
                double ssd = 0.0;
                int cnt = 0;
                for (int y = y0 + m_y; y < y1 - m_y; y += 2) {
                    int cy = y + sdy;
                    if (cy < 0 || cy >= hh) continue;
                    const float *rr = ref + (size_t)y * ww;
                    const float *cr = cur + (size_t)cy * ww;
                    for (int x = x0 + m_x; x < x1 - m_x; x += 2) {
                        int cx = x + sdx;
                        if (cx < 0 || cx >= ww) continue;
                        float d = rr[x] - cr[cx];
                        ssd += (double)(d * d);
                        cnt++;
                    }
                }
                if (cnt > 20) {
                    float mean_ssd = (float)(ssd / (double)cnt);
                    if (mean_ssd < best_ssd) {
                        best_ssd = mean_ssd;
                        best_dx = sdx;
                        best_dy = sdy;
                    }
                }
            }
        }
        dx = (float)best_dx;
        dy = (float)best_dy;
    }

    /* Inverse-compositional Gauss-Newton Lucas-Kanade (18 iterations) */
    int margin = 3;
    double h00 = 0.0, h01 = 0.0, h11 = 0.0;
    for (int y = y0 + margin; y < y1 - margin; ++y) {
        for (int x = x0 + margin; x < x1 - margin; ++x) {
            float gx = 0.5f * (ref[(size_t)y * ww + (x + 1)] - ref[(size_t)y * ww + (x - 1)]);
            float gy = 0.5f * (ref[(size_t)(y + 1) * ww + x] - ref[(size_t)(y - 1) * ww + x]);
            h00 += (double)(gx * gx);
            h01 += (double)(gx * gy);
            h11 += (double)(gy * gy);
        }
    }
    double det = h00 * h11 - h01 * h01;
    if (det < 1e-6) {
        *out_dx = dx;
        *out_dy = dy;
        return 0.0f;
    }

    for (int it = 0; it < 18; ++it) {
        double b0 = 0.0, b1 = 0.0;
        for (int y = y0 + margin; y < y1 - margin; ++y) {
            float cy = (float)y + dy;
            if (cy < 1.0f || cy >= (float)(hh - 2)) continue;
            for (int x = x0 + margin; x < x1 - margin; ++x) {
                float cx = (float)x + dx;
                if (cx < 1.0f || cx >= (float)(ww - 2)) continue;
                float gx = 0.5f * (ref[(size_t)y * ww + (x + 1)] - ref[(size_t)y * ww + (x - 1)]);
                float gy = 0.5f * (ref[(size_t)(y + 1) * ww + x] - ref[(size_t)(y - 1) * ww + x]);
                float err = sample_bilinear(cur, hh, ww, cy, cx) - ref[(size_t)y * ww + x];
                b0 += (double)(gx * err);
                b1 += (double)(gy * err);
            }
        }
        /* cur(x+dx, y+dy) - ref(x,y) ~= grad_ref * d_step => solve H * delta = -b */
        double ddx = -(h11 * b0 - h01 * b1) / det;
        double ddy = -(h00 * b1 - h01 * b0) / det;
        ddx = clampf((float)ddx, -1.5f, 1.5f);
        ddy = clampf((float)ddy, -1.5f, 1.5f);
        dx += (float)ddx;
        dy += (float)ddy;
        if (fabs(ddx) < 1e-4 && fabs(ddy) < 1e-4) break;
    }

    /* Compute final NCC */
    double sr = 0, sc = 0, srr = 0, scc = 0, src = 0;
    int cnt = 0;
    for (int y = y0 + margin; y < y1 - margin; ++y) {
        float cy = (float)y + dy;
        if (cy < 1.0f || cy >= (float)(hh - 2)) continue;
        for (int x = x0 + margin; x < x1 - margin; ++x) {
            float cx = (float)x + dx;
            if (cx < 1.0f || cx >= (float)(ww - 2)) continue;
            double vr = ref[(size_t)y * ww + x];
            double vc = sample_bilinear(cur, hh, ww, cy, cx);
            sr += vr; sc += vc;
            srr += vr * vr; scc += vc * vc; src += vr * vc;
            cnt++;
        }
    }
    *out_dx = dx;
    *out_dy = dy;
    if (cnt < 16) return 0.0f;
    double mr = sr / cnt, mc = sc / cnt;
    double vr_v = srr / cnt - mr * mr;
    double vc_v = scc / cnt - mc * mc;
    double cov = src / cnt - mr * mc;
    if (vr_v < 1e-8 || vc_v < 1e-8) return 0.0f;
    return (float)(cov / sqrt(vr_v * vc_v));
}

static float huber_slope_fit(const float *dz, const float *d, int n) {
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; ++i) { num += dz[i] * d[i]; den += dz[i] * dz[i]; }
    double s = (den > 1e-9) ? (num / den) : 0.0;
    float res[64];
    int m = (n < 64) ? n : 64;
    for (int it = 0; it < 5; ++it) {
        for (int i = 0; i < m; ++i) res[i] = fabsf(d[i] - (float)(s * dz[i]));
        float mad = percentile_inplace(res, (size_t)m, 0.5f) * 1.4826f;
        if (mad < 0.02f) mad = 0.02f;
        num = 0.0; den = 0.0;
        for (int i = 0; i < m; ++i) {
            float r = fabsf(d[i] - (float)(s * dz[i]));
            float w = 1.0f / (r / (1.5f * mad) > 1.0f ? (r / (1.5f * mad)) : 1.0f);
            num += w * dz[i] * d[i];
            den += w * dz[i] * dz[i];
        }
        s = (den > 1e-9) ? (num / den) : s;
    }
    return (float)s;
}

/* Solve 3x3 linear system A*x = b via Gaussian elimination with partial pivoting */
static int solve_3x3(double A[3][3], double b[3], double x[3]) {
    double M[3][4];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) M[i][j] = A[i][j];
        M[i][3] = b[i];
    }
    for (int k = 0; k < 3; ++k) {
        int piv_r = k;
        for (int i = k + 1; i < 3; ++i)
            if (fabs(M[i][k]) > fabs(M[piv_r][k])) piv_r = i;
        if (fabs(M[piv_r][k]) < 1e-12) return 0;
        if (piv_r != k) {
            for (int j = k; j < 4; ++j) {
                double t = M[k][j]; M[k][j] = M[piv_r][j]; M[piv_r][j] = t;
            }
        }
        double piv = M[k][k];
        for (int j = k; j < 4; ++j) M[k][j] /= piv;
        for (int i = 0; i < 3; ++i) {
            if (i == k) continue;
            double f = M[i][k];
            for (int j = k; j < 4; ++j) M[i][j] -= f * M[k][j];
        }
    }
    for (int i = 0; i < 3; ++i) x[i] = M[i][3];
    return 1;
}

/* Fit robust linear plane u(x,y) = c[0] + c[1]*xn + c[2]*yn via Huber IRLS */
static void huber_plane_fit(
    const float *xn, const float *yn, const float *val, int n,
    float init_c0, float out_c[3]
) {
    out_c[0] = init_c0;
    out_c[1] = 0.0f;
    out_c[2] = 0.0f;
    if (n < 4) return;

    float w[32], res[32];
    int m = (n < 32) ? n : 32;
    for (int i = 0; i < m; ++i) w[i] = 1.0f;

    double c[3] = { init_c0, 0.0, 0.0 };
    for (int it = 0; it < 6; ++it) {
        double A[3][3] = { {0,0,0}, {0,0.5,0}, {0,0,0.5} };
        double b[3] = { 0, 0, 0 };
        for (int i = 0; i < m; ++i) {
            double row[3] = { 1.0, xn[i], yn[i] };
            for (int r = 0; r < 3; ++r) {
                b[r] += w[i] * row[r] * val[i];
                for (int col = 0; col < 3; ++col) A[r][col] += w[i] * row[r] * row[col];
            }
        }
        if (!solve_3x3(A, b, c)) break;
        for (int i = 0; i < m; ++i) {
            res[i] = fabsf(val[i] - (float)(c[0] + c[1] * xn[i] + c[2] * yn[i]));
        }
        float mad = percentile_inplace(res, (size_t)m, 0.5f) * 1.4826f;
        if (mad < 0.05f) mad = 0.05f;
        for (int i = 0; i < m; ++i) {
            float r = fabsf(val[i] - (float)(c[0] + c[1] * xn[i] + c[2] * yn[i]));
            float ratio = r / (1.5f * mad);
            w[i] = (ratio > 1.0f) ? (1.0f / ratio) : 1.0f;
        }
    }
    out_c[0] = (float)c[0];
    out_c[1] = (float)c[1];
    out_c[2] = (float)c[2];
}

/* =========================================================================
 * 6. Exact Separable PSF Kernel & Clamped RL-TV (Compact RAM!)
 * ========================================================================= */

static int make_exact_psf_1d(float sigma_nat, int scale, float fill_factor, const float drop_k[3], float *out_k, int max_len) {
    /* Deconvolve pixel boxcar variance from measured total sigma to get lens sigma */
    float pix_var = (fill_factor * fill_factor) / 12.0f;
    float sig_lens = sqrtf(fmaxf(sigma_nat * sigma_nat - pix_var, 0.25f * 0.25f)) * 0.78f;
    sig_lens = clampf(sig_lens, 0.35f, 0.75f);

    float sig = fmaxf(sig_lens * (float)scale, 1e-3f);
    float half_box = 0.5f * fill_factor * (float)scale;
    int rad = (int)ceilf(3.0f * sig + half_box);
    if (rad < 3) rad = 3;
    if (2 * rad + 3 > max_len) rad = (max_len - 3) / 2;

    int len0 = 2 * rad + 1;
    float tmp[64];
    float sum0 = 0.0f;
    float inv_s = 1.0f / (sqrtf(2.0f) * sig);
    for (int i = 0; i < len0; ++i) {
        float u = (float)(i - rad);
        float v = 0.5f * (erff((u + half_box) * inv_s) - erff((u - half_box) * inv_s));
        if (v < 0.0f) v = 0.0f;
        tmp[i] = v;
        sum0 += v;
    }
    for (int i = 0; i < len0; ++i) tmp[i] /= (sum0 > 1e-8f ? sum0 : 1.0f);

    /* Convolve with 3-tap Drizzle drop kernel */
    int len = len0 + 2;
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        float acc = 0.0f;
        for (int j = 0; j < 3; ++j) {
            int idx = i - j;
            if (idx >= 0 && idx < len0) acc += tmp[idx] * drop_k[j];
        }
        out_k[i] = acc;
        sum += acc;
    }
    for (int i = 0; i < len; ++i) out_k[i] /= (sum > 1e-8f ? sum : 1.0f);
    return len;
}

static inline int reflect_idx(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}

/* Separable 2D reflect-padded convolution: dst = conv2d(src, ky, kx).
 * Uses only a tiny rolling buffer of (len_y) rows! Supports dst == src in-place! */
static void conv2d_sep_inplace_or_out(
    const float *src, float *dst, int H, int W,
    const float *ky, int len_y,
    const float *kx, int len_x
) {
    int ry = len_y / 2;
    int rx = len_x / 2;
    /* Horizontal pass into a rolling ring buffer of len_y rows -> vertical pass into dst! */
    int ring_n = len_y;
    float *ring = (float *)malloc((size_t)ring_n * (size_t)W * sizeof(float));
    if (!ring) return;

    /* Pre-fill rows -ry .. +ry-1 */
    for (int r = -ry; r < ry; ++r) {
        int sy = reflect_idx(r, H);
        const float *srow = src + (size_t)sy * W;
        int slot = ((r + ry) % ring_n + ring_n) % ring_n;
        float *hrow = ring + (size_t)slot * W;
        for (int x = 0; x < W; ++x) {
            float acc = 0.0f;
            for (int j = -rx; j <= rx; ++j) {
                int sx = reflect_idx(x + j, W);
                acc += kx[j + rx] * srow[sx];
            }
            hrow[x] = acc;
        }
    }

    for (int y = 0; y < H; ++y) {
        /* Compute horizontal pass for row y + ry */
        int sy = reflect_idx(y + ry, H);
        const float *srow = src + (size_t)sy * W;
        int new_slot = (y + 2 * ry) % ring_n;
        float *hrow = ring + (size_t)new_slot * W;
        for (int x = 0; x < W; ++x) {
            float acc = 0.0f;
            for (int j = -rx; j <= rx; ++j) {
                int sx = reflect_idx(x + j, W);
                acc += kx[j + rx] * srow[sx];
            }
            hrow[x] = acc;
        }

        /* Vertical pass -> dst[y] */
        float *drow = dst + (size_t)y * W;
        for (int x = 0; x < W; ++x) drow[x] = 0.0f;
        for (int i = -ry; i <= ry; ++i) {
            int slot = (y + ry + i) % ring_n;
            const float *r_in = ring + (size_t)slot * W;
            float wy = ky[i + ry];
            for (int x = 0; x < W; ++x) drow[x] += wy * r_in[x];
        }
    }

    free(ring);
}

/*
 * Single-channel Clamped Richardson-Lucy-TV (Dey et al. 2006) with projected positivity.
 * Reuses caller-provided `work[H*W]` scratch buffer to guarantee zero heap fragmentation!
 */
static void rltv_deconvolve_1ch(
    float *o,             /* in/out [H_hr * W_hr], initialized with y_driz */
    float *work,          /* caller-provided [H_hr * W_hr] scratch */
    int H, int W,
    const float *ky, int len_y,
    const float *kx, int len_x,
    int iters
) {
    size_t npix = (size_t)H * (size_t)W;
    /* Find p99 for radiometric normalization */
    FastHist fh;
    fhist_init(&fh, 0.0f, 2500.0f);
    for (size_t i = 0; i < npix; ++i) fhist_add(&fh, o[i]);
    float norm_s = fhist_percentile(&fh, 0.99f) + 1e-3f;
    if (norm_s < 10.0f) norm_s = 10.0f;
    const float b_ped = 0.02f;
    const float inv_norm = 1.0f / norm_s;

    /* Compact uint16 read-only copy of normalized y_n (range [0..8.0] -> 16-bit precision!) */
    uint16_t *yn_u16 = (uint16_t *)malloc(npix * sizeof(uint16_t));
    float *nx_row = (float *)malloc((size_t)W * sizeof(float));
    float *ny_prev = (float *)malloc((size_t)W * sizeof(float));
    float *ny_curr = (float *)malloc((size_t)W * sizeof(float));
    if (!yn_u16 || !work || !nx_row || !ny_prev || !ny_curr) {
        free(yn_u16); free(nx_row); free(ny_prev); free(ny_curr);
        return;
    }

    float max_yn = 1.0f;
    for (size_t i = 0; i < npix; ++i) {
        float v = (o[i] > 0.0f ? o[i] : 0.0f) * inv_norm + b_ped;
        o[i] = v;
        if (v > max_yn) max_yn = v;
    }
    const float q_scale = 65535.0f / max_yn;
    const float dq_scale = max_yn / 65535.0f;
    for (size_t i = 0; i < npix; ++i) {
        yn_u16[i] = (uint16_t)clampf(o[i] * q_scale + 0.5f, 0.0f, 65535.0f);
    }

    const float lam_tv = 0.008f;
    const float beta2 = 0.012f * 0.012f;
    const float denom_min = 0.30f;

    /* Symmetric PSF => adjoint == forward */
    float *o_prev_upd = (float *)malloc((size_t)W * sizeof(float));
    float *cur_upd = (float *)malloc((size_t)W * sizeof(float));
    if (!o_prev_upd || !cur_upd) {
        free(o_prev_upd); free(cur_upd);
        goto rltv_done;
    }

    for (int it = 0; it < iters; ++it) {
        /* 1. work = H * o */
        conv2d_sep_inplace_or_out(o, work, H, W, ky, len_y, kx, len_x);

        /* 2. work = y_n / max(H * o, 1e-5) */
        for (size_t i = 0; i < npix; ++i) {
            float yn = (float)yn_u16[i] * dq_scale;
            float ho = (work[i] > 1e-5f) ? work[i] : 1e-5f;
            work[i] = yn / ho;
        }

        /* 3. work = H^T * ratio (in-place!) */
        conv2d_sep_inplace_or_out(work, work, H, W, ky, len_y, kx, len_x);

        /* 4. Streaming TV divergence + multiplicative RL-TV update with projected positivity */
        for (int y = 0; y < H; ++y) {
            const float *r0 = o + (size_t)y * W;
            const float *rp = o + (size_t)((y + 1 < H) ? (y + 1) : y) * W;
            for (int x = 0; x < W; ++x) {
                int xp = (x + 1 < W) ? (x + 1) : x;
                float gx = r0[xp] - r0[x];
                float gy = 0.5f * (rp[x] - r0[x]);
                float inv_gn = 1.0f / sqrtf(gx * gx + gy * gy + beta2);
                nx_row[x] = gx * inv_gn;
                ny_curr[x] = gy * inv_gn;
            }
            if (y == 0) {
                memcpy(ny_prev, ny_curr, (size_t)W * sizeof(float));
            }
            const float *bp_row = work + (size_t)y * W;
            for (int x = 0; x < W; ++x) {
                float nx_l = (x > 0) ? nx_row[x - 1] : nx_row[0];
                float div_tv = (nx_row[x] - nx_l) + 0.5f * (ny_curr[x] - ny_prev[x]);
                float denom = clampf(1.0f - lam_tv * div_tv, denom_min, 2.2f);
                float nv = r0[x] * bp_row[x] / denom;
                if (nv < 1e-4f) nv = 1e-4f;
                cur_upd[x] = nv;
            }
            if (y > 0) {
                memcpy(o + (size_t)(y - 1) * W, o_prev_upd, (size_t)W * sizeof(float));
            }
            float *swp = o_prev_upd; o_prev_upd = cur_upd; cur_upd = swp;
            memcpy(ny_prev, ny_curr, (size_t)W * sizeof(float));
        }
        memcpy(o + (size_t)(H - 1) * W, o_prev_upd, (size_t)W * sizeof(float));
    }
    free(o_prev_upd);
    free(cur_upd);

rltv_done:
    /* Un-normalize with projected positivity (max(x, 1e-4) -> 0.0% black crush!) */
    for (size_t i = 0; i < npix; ++i) {
        float v = (o[i] - b_ped) * norm_s;
        o[i] = (v > 1e-4f) ? v : 1e-4f;
    }

    free(yn_u16);
    free(nx_row);
    free(ny_prev);
    free(ny_curr);
}

/* =========================================================================
 * 7. 8-Orientation Unit-L2 GLRT Differential Wisp sigma-Map
 * ========================================================================= */

typedef struct {
    int8_t dy;
    int8_t dx;
    float  w;
} SparseTap;

typedef void (*WispRowEmitFn)(void *ctx, const uint8_t *rgb_row, int width);

static void compute_glrt_wisp_map(
    const uint16_t *hr_r_u16, float s_r,
    const uint16_t *hr_g_u16, float s_g,
    const uint16_t *hr_b_u16, float s_b,
    int H_nat, int W_nat,
    const float *tau_sum_nat,  /* [H_nat * W_nat] sum of tau across levels */
    const float *coh_half,     /* optional [H_nat/2 * W_nat/2] rigid-motion coherence in [0.15, 1.0] */
    const float *wb,
    float *scratch_2nhr_a,     /* optional [n_hr] scratch (reused for luma + top_pos) */
    float *scratch_2nhr_b,     /* optional [n_hr] scratch (reused for top_neg + max_resp) */
    uint8_t *out_wisp_rgba,    /* [(4*H_nat) * (2*W_nat) * 4] or NULL */
    WispRowEmitFn row_emit_fn, /* optional streaming RGB8 row emitter (saves 4+ MB RAM!) */
    void *row_emit_ctx,
    float *out_peak_sigma,
    float *out_area5_pct
) {
    int H_hr = H_nat * ASTRO_SCALE_Y;
    int W_hr = W_nat * ASTRO_SCALE_X;
    int H_iso = H_nat * 2;
    int W_iso = W_nat * 2;
    size_t n_iso = (size_t)H_iso * (size_t)W_iso;

    int own_mem = (scratch_2nhr_a == NULL || scratch_2nhr_b == NULL);
    float *luma = own_mem ? (float *)malloc(n_iso * sizeof(float)) : scratch_2nhr_a;
    float *top_pos = own_mem ? (float *)malloc(n_iso * sizeof(float)) : (scratch_2nhr_a + n_iso);
    float *top_neg = own_mem ? (float *)malloc(n_iso * sizeof(float)) : scratch_2nhr_b;
    float *max_resp = own_mem ? (float *)calloc(n_iso, sizeof(float)) : (scratch_2nhr_b + n_iso);
    if (!luma || !top_pos || !top_neg || !max_resp) {
        if (own_mem) { free(luma); free(top_pos); free(top_neg); free(max_resp); }
        return;
    }
    if (!own_mem) memset(max_resp, 0, n_iso * sizeof(float));

    /* 1. Downsample 4x-V x 2x-H -> isotropic 2x-V x 2x-H weighted luma */
    const float wr = 0.20f * wb[0] * s_r;
    const float wg = 0.45f * wb[1] * s_g;
    const float wb_c = 0.35f * wb[2] * s_b;
    for (int y = 0; y < H_iso; ++y) {
        size_t o0 = (size_t)(y * 2) * W_hr;
        size_t o1 = (size_t)(y * 2 + 1) * W_hr;
        float *dst = luma + (size_t)y * W_iso;
        for (int x = 0; x < W_iso; ++x) {
            float l0 = wr * hr_r_u16[o0 + x] + wg * hr_g_u16[o0 + x] + wb_c * hr_b_u16[o0 + x];
            float l1 = wr * hr_r_u16[o1 + x] + wg * hr_g_u16[o1 + x] + wb_c * hr_b_u16[o1 + x];
            dst[x] = 0.5f * (l0 + l1);
        }
    }

    /* 2. Morphological 9x9 elliptical opening & closing (r=4, dx^2+dy^2 <= 18) */
    int8_t edy[81], edx[81];
    int n_el = 0;
    for (int dy = -4; dy <= 4; ++dy) {
        for (int dx = -4; dx <= 4; ++dx) {
            if (dy * dy + dx * dx <= 18) {
                edy[n_el] = (int8_t)dy;
                edx[n_el] = (int8_t)dx;
                n_el++;
            }
        }
    }
    /* Pass 2a: erode -> top_pos (temp), dilate -> top_neg (temp) */
    for (int y = 0; y < H_iso; ++y) {
        float *er = top_pos + (size_t)y * W_iso;
        float *di = top_neg + (size_t)y * W_iso;
        for (int x = 0; x < W_iso; ++x) {
            float mn = 1e30f, mx = -1e30f;
            for (int k = 0; k < n_el; ++k) {
                int ny = clampi(y + edy[k], 0, H_iso - 1);
                int nx = clampi(x + edx[k], 0, W_iso - 1);
                float v = luma[(size_t)ny * W_iso + nx];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            er[x] = mn;
            di[x] = mx;
        }
    }
    /* Pass 2b: open = dilate(erode), close = erode(dilate), then top-hat */
    /* Reuse max_resp temporarily for open, compute close on the fly! */
    for (int y = 0; y < H_iso; ++y) {
        float *op = max_resp + (size_t)y * W_iso;
        for (int x = 0; x < W_iso; ++x) {
            float mx = -1e30f;
            for (int k = 0; k < n_el; ++k) {
                int ny = clampi(y + edy[k], 0, H_iso - 1);
                int nx = clampi(x + edx[k], 0, W_iso - 1);
                float v = top_pos[(size_t)ny * W_iso + nx];
                if (v > mx) mx = v;
            }
            float diff = luma[(size_t)y * W_iso + x] - mx;
            op[x] = (diff > 0.0f) ? diff : 0.0f;
        }
    }
    memcpy(top_pos, max_resp, n_iso * sizeof(float));

    for (int y = 0; y < H_iso; ++y) {
        float *cl = max_resp + (size_t)y * W_iso;
        for (int x = 0; x < W_iso; ++x) {
            float mn = 1e30f;
            for (int k = 0; k < n_el; ++k) {
                int ny = clampi(y + edy[k], 0, H_iso - 1);
                int nx = clampi(x + edx[k], 0, W_iso - 1);
                float v = top_neg[(size_t)ny * W_iso + nx];
                if (v < mn) mn = v;
            }
            float diff = mn - luma[(size_t)y * W_iso + x];
            cl[x] = (diff > 0.0f) ? diff : 0.0f;
        }
    }
    memcpy(top_neg, max_resp, n_iso * sizeof(float));
    memset(max_resp, 0, n_iso * sizeof(float));

    /* 3. 8-Orientation Unit-L2 Zero-Mean Line Filter + Edge Suppression (rad=6) */
    const float wb_scale = 0.20f * wb[0] + 0.45f * wb[1] + 0.35f * wb[2];
    const int rad = 6;
    const int klen = 2 * rad + 1;
    SparseTap psi_taps[225], step_taps[225];

    for (int ang = 0; ang < 8; ++ang) {
        float th = (float)ang * ((float)M_PI / 8.0f);
        float cs = cosf(th), sn = sinf(th);
        float psi[169], stp[169];
        double p_mean = 0.0, s_mean = 0.0;
        int n_k = klen * klen;
        for (int dy = -rad; dy <= rad; ++dy) {
            for (int dx = -rad; dx <= rad; ++dx) {
                float xp = cs * (float)dx + sn * (float)dy;
                float yp = -sn * (float)dx + cs * (float)dy;
                float env = expf(-0.5f * (xp / 3.0f) * (xp / 3.0f));
                float u = yp / 1.05f;
                float e2 = expf(-0.5f * u * u);
                int idx = (dy + rad) * klen + (dx + rad);
                psi[idx] = env * (1.0f - u * u) * e2;
                stp[idx] = env * u * e2;
                p_mean += psi[idx];
                s_mean += stp[idx];
            }
        }
        p_mean /= n_k;
        s_mean /= n_k;
        double p_n2 = 0.0, s_n2 = 0.0;
        for (int i = 0; i < n_k; ++i) {
            psi[i] -= (float)p_mean;
            stp[i] -= (float)s_mean;
            p_n2 += (double)psi[i] * psi[i];
            s_n2 += (double)stp[i] * stp[i];
        }
        float inv_pn = 1.0f / (sqrtf((float)p_n2) + 1e-8f);
        float inv_sn = 1.0f / (sqrtf((float)s_n2) + 1e-8f);
        int np = 0, ns = 0;
        for (int dy = -rad; dy <= rad; ++dy) {
            for (int dx = -rad; dx <= rad; ++dx) {
                int idx = (dy + rad) * klen + (dx + rad);
                float wp = psi[idx] * inv_pn;
                float ws = stp[idx] * inv_sn;
                if (fabsf(wp) > 0.012f) {
                    psi_taps[np].dy = (int8_t)dy;
                    psi_taps[np].dx = (int8_t)dx;
                    psi_taps[np].w = wp;
                    np++;
                }
                if (fabsf(ws) > 0.012f) {
                    step_taps[ns].dy = (int8_t)dy;
                    step_taps[ns].dx = (int8_t)dx;
                    step_taps[ns].w = ws;
                    ns++;
                }
            }
        }

        for (int y = 0; y < H_iso; ++y) {
            int yn = y >> 1;
            const float *trow = tau_sum_nat + (size_t)yn * W_nat;
            float *mrow = max_resp + (size_t)y * W_iso;
            for (int x = 0; x < W_iso; ++x) {
                float r_pos = 0.0f, r_neg = 0.0f, r_stp = 0.0f;
                for (int k = 0; k < np; ++k) {
                    int ny = clampi(y + psi_taps[k].dy, 0, H_iso - 1);
                    int nx = clampi(x + psi_taps[k].dx, 0, W_iso - 1);
                    size_t off = (size_t)ny * W_iso + nx;
                    r_pos += psi_taps[k].w * top_pos[off];
                    r_neg += psi_taps[k].w * top_neg[off];
                }
                float r_comb = (r_pos > 0.75f * r_neg) ? r_pos : (0.75f * r_neg);
                if (r_comb <= mrow[x]) continue;

                for (int k = 0; k < ns; ++k) {
                    int ny = clampi(y + step_taps[k].dy, 0, H_iso - 1);
                    int nx = clampi(x + step_taps[k].dx, 0, W_iso - 1);
                    r_stp += step_taps[k].w * luma[(size_t)ny * W_iso + nx];
                }
                float ts = trow[x >> 1];
                float sig_nat = 1.0f / sqrtf(ts > 1e-3f ? ts : 1e-3f);
                if (sig_nat < 0.25f) sig_nat = 0.25f;
                float sig_iso = sig_nat * wb_scale;
                if (sig_iso < 0.25f) sig_iso = 0.25f;

                float denom = (r_comb * 1.4f > 2.0f * sig_iso) ? (r_comb * 1.4f) : (2.0f * sig_iso);
                float ratio_e = fabsf(r_stp) / denom;
                float resp = r_comb / (1.0f + ratio_e * ratio_e);
                if (resp > mrow[x]) mrow[x] = resp;
            }
        }
    }

    /* 4. Normalize to sigma units + empirical background calibration + coherence gate */
    FastHist zh;
    fhist_init(&zh, 0.0f, 200.0f);
    for (int y = 0; y < H_iso; ++y) {
        const float *trow = tau_sum_nat + (size_t)(y >> 1) * W_nat;
        const float *lrow = luma + (size_t)y * W_iso;
        float *mrow = max_resp + (size_t)y * W_iso;
        for (int x = 0; x < W_iso; ++x) {
            float ts = trow[x >> 1];
            float sig_nat = 1.0f / sqrtf(ts > 1e-3f ? ts : 1e-3f);
            if (sig_nat < 0.25f) sig_nat = 0.25f;
            float sig_iso = sig_nat * wb_scale;
            if (sig_iso < 0.25f) sig_iso = 0.25f;
            /* Include local shot-noise floor so bright solid ridges do not blow out sigma */
            float lv = (lrow[x] > 0.0f) ? lrow[x] : 0.0f;
            float sig_eff = sqrtf(sig_iso * sig_iso + 0.04f * lv);
            float z = mrow[x] / sig_eff;
            mrow[x] = z;
            fhist_add(&zh, z);
        }
    }
    float bg_cut = fhist_percentile(&zh, 0.65f);
    FastHist bgh;
    fhist_init(&bgh, 0.0f, (bg_cut > 1.0f ? bg_cut : 1.0f));
    for (size_t i = 0; i < n_iso; ++i) {
        if (max_resp[i] <= bg_cut) fhist_add(&bgh, max_resp[i]);
    }
    float emp_scale = fhist_percentile(&bgh, 0.5f) / 1.15f;
    if (emp_scale < 1.0f) emp_scale = 1.0f;

    int hh = H_nat >> 1;
    int ww = W_nat >> 1;
    float peak_z = 0.0f;
    uint64_t cnt5 = 0;
    for (int y = 0; y < H_iso; ++y) {
        float *mrow = max_resp + (size_t)y * W_iso;
        float hy_f = (float)y * 0.25f;
        for (int x = 0; x < W_iso; ++x) {
            float coh = coh_half ? sample_bilinear(coh_half, hh, ww, hy_f, (float)x * 0.25f) : 1.0f;
            float z = (mrow[x] / emp_scale) * coh;
            mrow[x] = z;
            if (z > peak_z) peak_z = z;
            if (z >= 5.0f) cnt5++;
        }
    }
    if (out_peak_sigma) *out_peak_sigma = peak_z;
    if (out_area5_pct) *out_area5_pct = 100.0f * (float)cnt5 / (float)(n_iso > 0 ? n_iso : 1);

    /* 5. Write 4x-V x 2x-H Inferno RGBA8 or stream RGB8 rows */
    if (out_wisp_rgba || row_emit_fn) {
        uint8_t *srow = row_emit_fn ? (uint8_t *)malloc((size_t)W_hr * 3) : NULL;
        for (int y = 0; y < H_hr; ++y) {
            float sy = (float)y * 0.5f;
            int y0 = (int)sy;
            int y1 = (y0 + 1 < H_iso) ? (y0 + 1) : (H_iso - 1);
            float fy = sy - (float)y0;
            const float *r0 = max_resp + (size_t)y0 * W_iso;
            const float *r1 = max_resp + (size_t)y1 * W_iso;
            uint8_t *dst = out_wisp_rgba ? (out_wisp_rgba + (size_t)y * W_hr * 4) : NULL;
            for (int x = 0; x < W_hr; ++x) {
                float z = (1.0f - fy) * r0[x] + fy * r1[x];
                uint8_t cr, cg, cb;
                colormap_inferno(z / 15.0f, &cr, &cg, &cb);
                if (dst) {
                    dst[x * 4 + 0] = cr;
                    dst[x * 4 + 1] = cg;
                    dst[x * 4 + 2] = cb;
                    dst[x * 4 + 3] = 255;
                }
                if (srow) {
                    srow[x * 3 + 0] = cr;
                    srow[x * 3 + 1] = cg;
                    srow[x * 3 + 2] = cb;
                }
            }
            if (srow) row_emit_fn(row_emit_ctx, srow, W_hr);
        }
        free(srow);
    }

    if (own_mem) {
        free(luma);
        free(top_pos);
        free(top_neg);
        free(max_resp);
    }
}

/* =========================================================================
 * 8. Core Pipelines (Shared between WASM Exports & Native CLI)
 * ========================================================================= */

static void resolve_roi(int in_w, int in_h, int *y0, int *y1, int *x0, int *x1, int *src_y0, int *src_x0) {
    if (*y1 <= *y0 || *x1 <= *x0) {
        *y0 = 0; *y1 = in_h; *x0 = 0; *x1 = in_w;
    }
    int rh = *y1 - *y0;
    int rw = *x1 - *x0;
    if (rh == in_h && rw == in_w) {
        /* Input buffer is already ROI-cropped; (y0, x0) holds global sensor offset */
        *src_y0 = 0;
        *src_x0 = 0;
    } else {
        *y0 = clampi((*y0 / 2) * 2, 0, in_h - 4);
        *x0 = clampi((*x0 / 2) * 2, 0, in_w - 4);
        *y1 = clampi(((*y1 + 1) / 2) * 2, *y0 + 4, in_h);
        *x1 = clampi(((*x1 + 1) / 2) * 2, *x0 + 4, in_w);
        *src_y0 = *y0;
        *src_x0 = *x0;
    }
}

static int core_process_live_quick(
    const uint16_t *raw_u16, int in_w, int in_h, int n_frames,
    const float *dark_f32, const uint8_t *hot_u8,
    const float *lsc_f32, const float *ccm_in, const float *wb_in,
    int y0, int y1, int x0, int x1,
    float exp_scale, float shadow_lift,
    uint8_t *out_rgba, uint16_t *out_rgb16, float *out_metrics
) {
    if (!raw_u16 || !out_rgba || in_w < 8 || in_h < 8) return -1;
    int sy0 = 0, sx0 = 0;
    resolve_roi(in_w, in_h, &y0, &y1, &x0, &x1, &sy0, &sx0);
    int H = y1 - y0, W = x1 - x0;
    const float *ccm = ccm_in ? ccm_in : DEFAULT_CCM;
    const float *wb = wb_in ? wb_in : DEFAULT_WB;
    float inv_n = 1.0f / (float)(n_frames > 0 ? n_frames : 1);

    size_t npix = (size_t)H * (size_t)W;
    float *bayer = (float *)malloc(npix * sizeof(float));
    uint8_t *hot_roi = hot_u8 ? (uint8_t *)malloc(npix) : NULL;
    float *luma_nat = (float *)malloc(npix * sizeof(float));
    float *rgb_row = (float *)malloc((size_t)W * 3 * sizeof(float));
    if (!bayer || !luma_nat || !rgb_row || (hot_u8 && !hot_roi)) {
        free(bayer); free(hot_roi); free(luma_nat); free(rgb_row);
        return -2;
    }

    for (int y = 0; y < H; ++y) {
        size_t srow = (size_t)(sy0 + y) * in_w + sx0;
        float *drow = bayer + (size_t)y * W;
        uint8_t *hrow = hot_roi ? (hot_roi + (size_t)y * W) : NULL;
        for (int x = 0; x < W; ++x) {
            float adu = (float)raw_u16[srow + x] * inv_n;
            float dk = dark_f32 ? dark_f32[srow + x] : DEFAULT_BLC_ADU;
            float v = adu - dk;
            if (v < 0.0f) v = 0.0f;
            drow[x] = v * sample_lsc_17x17(lsc_f32, y0 + y, x0 + x);
            if (hrow) hrow[x] = hot_u8[srow + x];
        }
    }
    inpaint_hot_pixels_roi(bayer, hot_roi, H, W);

    /* Pass 1: Auto-tone histogram + native luma for metrics */
    FastHist fh_wb;
    fhist_init(&fh_wb, 0.0f, 2500.0f);
    for (int y = 0; y < H; ++y) {
        demosaic_mhc_row(bayer, H, W, y, y0, x0, rgb_row);
        float *lrow = luma_nat + (size_t)y * W;
        for (int x = 0; x < W; ++x) {
            float r = rgb_row[x * 3 + 0];
            float g = rgb_row[x * 3 + 1];
            float b = rgb_row[x * 3 + 2];
            lrow[x] = 0.25f * r + 0.50f * g + 0.25f * b;
            if (((y | x) & 1) == 0) {
                float lw = 0.2126f * r * wb[0] + 0.7152f * g * wb[1] + 0.0722f * b * wb[2];
                fhist_add(&fh_wb, lw);
            }
        }
    }
    float p992 = fhist_percentile(&fh_wb, 0.992f);
    float p50 = fhist_percentile(&fh_wb, 0.50f);
    choose_auto_tone(p992, p50, &exp_scale, &shadow_lift);

    /* Pass 2: Final demosaic -> CCM -> sRGB RGBA8 (+ RGB16) */
    int nan_cnt = 0;
    for (int y = 0; y < H; ++y) {
        demosaic_mhc_row(bayer, H, W, y, y0, x0, rgb_row);
        uint8_t *dst8 = out_rgba + (size_t)y * W * 4;
        uint16_t *dst16 = out_rgb16 ? (out_rgb16 + (size_t)y * W * 3) : NULL;
        for (int x = 0; x < W; ++x) {
            float sr, sg, sb;
            linear_rgb_to_srgb3(rgb_row[x * 3], rgb_row[x * 3 + 1], rgb_row[x * 3 + 2],
                                ccm, wb, exp_scale, shadow_lift, &sr, &sg, &sb);
            if (!(sr == sr) || !(sg == sg) || !(sb == sb)) { nan_cnt++; sr = sg = sb = 0.0f; }
            dst8[x * 4 + 0] = (uint8_t)clampf(sr * 255.0f + 0.5f, 0.0f, 255.0f);
            dst8[x * 4 + 1] = (uint8_t)clampf(sg * 255.0f + 0.5f, 0.0f, 255.0f);
            dst8[x * 4 + 2] = (uint8_t)clampf(sb * 255.0f + 0.5f, 0.0f, 255.0f);
            dst8[x * 4 + 3] = 255;
            if (dst16) {
                dst16[x * 3 + 0] = (uint16_t)clampf(sr * 65535.0f + 0.5f, 0.0f, 65535.0f);
                dst16[x * 3 + 1] = (uint16_t)clampf(sg * 65535.0f + 0.5f, 0.0f, 65535.0f);
                dst16[x * 3 + 2] = (uint16_t)clampf(sb * 65535.0f + 0.5f, 0.0f, 65535.0f);
            }
        }
    }

    if (out_metrics) {
        memset(out_metrics, 0, 16 * sizeof(float));
        compute_native_luma_metrics(luma_nat, H, W,
            &out_metrics[0], &out_metrics[1], &out_metrics[2],
            &out_metrics[3], &out_metrics[4], &out_metrics[5]);
        out_metrics[6] = exp_scale;
        out_metrics[7] = shadow_lift;
        out_metrics[13] = (float)W;
        out_metrics[14] = (float)H;
        out_metrics[15] = (float)nan_cnt;
    }

    free(bayer); free(hot_roi); free(luma_nat); free(rgb_row);
    return 0;
}

static int core_process_live_hdr(
    const uint16_t *raw100_u16, int n100,
    const uint16_t *raw400_u16, int n400,
    int in_w, int in_h,
    const float *dark100_f32, const float *dark400_f32,
    const uint8_t *hot_u8,
    const float *lsc_f32, const float *ccm_in, const float *wb_in,
    int y0, int y1, int x0, int x1,
    float exp_scale, float shadow_lift,
    uint8_t *out_rgba, uint8_t *out_blue_rgba, uint8_t *out_red_rgba, uint8_t *out_logbr_rgba,
    uint16_t *out_rgb16, float *out_metrics
) {
    if (!raw100_u16 || !raw400_u16 || !out_rgba || in_w < 8 || in_h < 8) return -1;
    int sy0 = 0, sx0 = 0;
    resolve_roi(in_w, in_h, &y0, &y1, &x0, &x1, &sy0, &sx0);
    int H = y1 - y0, W = x1 - x0;
    const float *ccm = ccm_in ? ccm_in : DEFAULT_CCM;
    const float *wb = wb_in ? wb_in : DEFAULT_WB;
    float inv100 = 1.0f / (float)(n100 > 0 ? n100 : 1);
    float inv400 = 1.0f / (float)(n400 > 0 ? n400 : 1);

    size_t npix = (size_t)H * (size_t)W;
    float *r100 = (float *)malloc(npix * sizeof(float));
    float *r400 = (float *)malloc(npix * sizeof(float));
    float *d100 = dark100_f32 ? (float *)malloc(npix * sizeof(float)) : NULL;
    float *d400 = dark400_f32 ? (float *)malloc(npix * sizeof(float)) : NULL;
    uint8_t *hot_roi = hot_u8 ? (uint8_t *)malloc(npix) : NULL;
    float *phi = (float *)malloc(npix * sizeof(float));
    float *luma_nat = (float *)malloc(npix * sizeof(float));
    float *rgb_row = (float *)malloc((size_t)W * 3 * sizeof(float));
    if (!r100 || !r400 || !phi || !luma_nat || !rgb_row ||
        (dark100_f32 && !d100) || (dark400_f32 && !d400) || (hot_u8 && !hot_roi)) {
        free(r100); free(r400); free(d100); free(d400); free(hot_roi);
        free(phi); free(luma_nat); free(rgb_row);
        return -2;
    }

    for (int y = 0; y < H; ++y) {
        size_t sr = (size_t)(sy0 + y) * in_w + sx0;
        size_t dr = (size_t)y * W;
        for (int x = 0; x < W; ++x) {
            r100[dr + x] = (float)raw100_u16[sr + x] * inv100;
            r400[dr + x] = (float)raw400_u16[sr + x] * inv400;
            if (d100) d100[dr + x] = dark100_f32[sr + x];
            if (d400) d400[dr + x] = dark400_f32[sr + x];
            if (hot_roi) hot_roi[dr + x] = hot_u8[sr + x];
        }
    }

    fuse_mvue_hdr_roi(r100, n100, r400, n400, d100, d400, hot_roi, lsc_f32,
                      H, W, y0, x0, phi, NULL, NULL);
    free(r100); free(r400); free(d100); free(d400);
    inpaint_hot_pixels_roi(phi, hot_roi, H, W);
    free(hot_roi);

    /* Pass 1: Auto-tone & spectral percentile histograms */
    FastHist fh_wb, fh_b, fh_r, fh_g, fh_rat;
    fhist_init(&fh_wb, 0.0f, 2500.0f);
    fhist_init(&fh_b, 0.0f, 2500.0f);
    fhist_init(&fh_r, 0.0f, 2500.0f);
    fhist_init(&fh_g, 0.0f, 2500.0f);
    fhist_init(&fh_rat, -3.0f, 3.0f);

    for (int y = 0; y < H; ++y) {
        demosaic_mhc_row(phi, H, W, y, y0, x0, rgb_row);
        float *lrow = luma_nat + (size_t)y * W;
        for (int x = 0; x < W; ++x) {
            float r = rgb_row[x * 3 + 0];
            float g = rgb_row[x * 3 + 1];
            float b = rgb_row[x * 3 + 2];
            lrow[x] = 0.25f * r + 0.50f * g + 0.25f * b;
            float rw = r * wb[0], gw = g * wb[1], bw = b * wb[2];
            if (((y | x) & 1) == 0) {
                fhist_add(&fh_wb, 0.2126f * rw + 0.7152f * gw + 0.0722f * bw);
            }
            fhist_add(&fh_r, rw);
            fhist_add(&fh_g, gw);
            fhist_add(&fh_b, bw);
        }
    }

    choose_auto_tone(fhist_percentile(&fh_wb, 0.992f), fhist_percentile(&fh_wb, 0.50f),
                     &exp_scale, &shadow_lift);
    float b_p995 = fhist_percentile(&fh_b, 0.995f) + 1e-3f;
    float r_p995 = fhist_percentile(&fh_r, 0.995f) + 1e-3f;
    float eps_br = fhist_percentile(&fh_g, 0.05f) * 0.5f;
    if (eps_br < 2.0f) eps_br = 2.0f;

    float lo_rat = -1.0f, hi_rat = 1.0f;
    if (out_logbr_rgba) {
        for (int y = 0; y < H; y += 2) {
            demosaic_mhc_row(phi, H, W, y, y0, x0, rgb_row);
            for (int x = 0; x < W; x += 2) {
                float rw = rgb_row[x * 3 + 0] * wb[0];
                float bw = rgb_row[x * 3 + 2] * wb[2];
                fhist_add(&fh_rat, logf((bw + eps_br) / (rw + eps_br)));
            }
        }
        lo_rat = fhist_percentile(&fh_rat, 0.02f);
        hi_rat = fhist_percentile(&fh_rat, 0.985f);
        if (hi_rat - lo_rat < 1e-3f) hi_rat = lo_rat + 1e-3f;
    }

    /* Pass 2: Render all outputs */
    int nan_cnt = 0;
    for (int y = 0; y < H; ++y) {
        demosaic_mhc_row(phi, H, W, y, y0, x0, rgb_row);
        uint8_t *dst8 = out_rgba + (size_t)y * W * 4;
        uint8_t *db = out_blue_rgba ? (out_blue_rgba + (size_t)y * W * 4) : NULL;
        uint8_t *dr = out_red_rgba ? (out_red_rgba + (size_t)y * W * 4) : NULL;
        uint8_t *dl = out_logbr_rgba ? (out_logbr_rgba + (size_t)y * W * 4) : NULL;
        uint16_t *dst16 = out_rgb16 ? (out_rgb16 + (size_t)y * W * 3) : NULL;

        for (int x = 0; x < W; ++x) {
            float r = rgb_row[x * 3 + 0];
            float g = rgb_row[x * 3 + 1];
            float b = rgb_row[x * 3 + 2];
            float sr, sg, sb;
            linear_rgb_to_srgb3(r, g, b, ccm, wb, exp_scale, shadow_lift, &sr, &sg, &sb);
            if (!(sr == sr) || !(sg == sg) || !(sb == sb)) { nan_cnt++; sr = sg = sb = 0.0f; }

            dst8[x * 4 + 0] = (uint8_t)clampf(sr * 255.0f + 0.5f, 0.0f, 255.0f);
            dst8[x * 4 + 1] = (uint8_t)clampf(sg * 255.0f + 0.5f, 0.0f, 255.0f);
            dst8[x * 4 + 2] = (uint8_t)clampf(sb * 255.0f + 0.5f, 0.0f, 255.0f);
            dst8[x * 4 + 3] = 255;

            if (dst16) {
                dst16[x * 3 + 0] = (uint16_t)clampf(sr * 65535.0f + 0.5f, 0.0f, 65535.0f);
                dst16[x * 3 + 1] = (uint16_t)clampf(sg * 65535.0f + 0.5f, 0.0f, 65535.0f);
                dst16[x * 3 + 2] = (uint16_t)clampf(sb * 65535.0f + 0.5f, 0.0f, 65535.0f);
            }
            if (db) {
                float bv = powf(clampf((b * wb[2]) / b_p995, 0.0f, 1.0f), 1.0f / 2.2f);
                uint8_t u = (uint8_t)clampf(bv * 255.0f + 0.5f, 0.0f, 255.0f);
                db[x * 4 + 0] = u; db[x * 4 + 1] = u; db[x * 4 + 2] = u; db[x * 4 + 3] = 255;
            }
            if (dr) {
                float rv = powf(clampf((r * wb[0]) / r_p995, 0.0f, 1.0f), 1.0f / 2.2f);
                uint8_t u = (uint8_t)clampf(rv * 255.0f + 0.5f, 0.0f, 255.0f);
                dr[x * 4 + 0] = u; dr[x * 4 + 1] = u; dr[x * 4 + 2] = u; dr[x * 4 + 3] = 255;
            }
            if (dl) {
                float rat = logf((b * wb[2] + eps_br) / (r * wb[0] + eps_br));
                float t = (rat - lo_rat) / (hi_rat - lo_rat);
                uint8_t cr, cg, cb;
                colormap_turbo(t, &cr, &cg, &cb);
                dl[x * 4 + 0] = cr; dl[x * 4 + 1] = cg; dl[x * 4 + 2] = cb; dl[x * 4 + 3] = 255;
            }
        }
    }

    if (out_metrics) {
        memset(out_metrics, 0, 16 * sizeof(float));
        compute_native_luma_metrics(luma_nat, H, W,
            &out_metrics[0], &out_metrics[1], &out_metrics[2],
            &out_metrics[3], &out_metrics[4], &out_metrics[5]);
        out_metrics[6] = exp_scale;
        out_metrics[7] = shadow_lift;
        out_metrics[13] = (float)W;
        out_metrics[14] = (float)H;
        out_metrics[15] = (float)nan_cnt;
    }

    free(phi); free(luma_nat); free(rgb_row);
    return 0;
}

/*
 * Level loader abstraction: works identically for in-memory WASM stacks AND
 * disk-streamed `pread` stacks on Snapmaker U1 (< 16 MB peak RAM!).
 */
typedef int (*LevelFetchFn)(void *ctx, int k, float *out_r100_adu, float *out_r400_adu);

typedef struct {
    const uint16_t *s100;
    const uint16_t *s400;
    int in_w, in_h;
    int sy0, sx0, H, W;
    float inv100, inv400;
} MemStackCtx;

static int mem_stack_fetch(void *vctx, int k, float *out_r100, float *out_r400) {
    MemStackCtx *c = (MemStackCtx *)vctx;
    size_t frame_off = (size_t)k * (size_t)c->in_w * (size_t)c->in_h;
    const uint16_t *f100 = c->s100 + frame_off;
    const uint16_t *f400 = c->s400 + frame_off;
    for (int y = 0; y < c->H; ++y) {
        size_t sr = (size_t)(c->sy0 + y) * c->in_w + c->sx0;
        size_t dr = (size_t)y * c->W;
        for (int x = 0; x < c->W; ++x) {
            out_r100[dr + x] = (float)f100[sr + x] * c->inv100;
            out_r400[dr + x] = (float)f400[sr + x] * c->inv400;
        }
    }
    return 0;
}

/*
 * Studio 4x-V x 2x-H Core Engine (channel-sequential & level-streamed!)
 * Peak RAM on 300x312 ROI: ~10 MB; on 260x490 ROI: ~14 MB!
 */
static int core_process_studio_4x_stream(
    int n_levels,
    LevelFetchFn fetch_fn, void *fetch_ctx,
    int n100, int n400,
    const float *z_levels_mm,
    const float *dark100_roi, const float *dark400_roi,
    const uint8_t *hot_roi,
    const float *lsc_f32, const float *ccm_in, const float *wb_in,
    int H, int W, int y0_glob, int x0_glob,
    float exp_scale, float shadow_lift, int rltv_iters,
    /* Callback or direct pointers for writing 4x-V x 2x-H outputs */
    uint8_t *out_rgba, uint8_t *out_blue_rgba, uint8_t *out_red_rgba,
    uint8_t *out_logbr_rgba, uint8_t *out_wisp_rgba,
    uint16_t *out_rgb16, float *out_metrics,
    /* Optional streaming output hook for native CLI (saves 16 MB of RGBA buffers!) */
    void (*stream_emit_fn)(
        void *emit_ctx,
        const uint16_t *hr_r, float s_r,
        const uint16_t *hr_g, float s_g,
        const uint16_t *hr_b, float s_b,
        const float *tau_sum_nat, const float *coh_half,
        float *scratch_a, float *scratch_b,
        int H_nat, int W_nat,
        const float *ccm, const float *wb,
        float exp_s, float sh_l,
        float *out_peak_wisp, float *out_area5_wisp
    ),
    void *emit_ctx
) {
    if (n_levels < 1 || H < 16 || W < 16) return -1;
    if (rltv_iters <= 0) rltv_iters = 14;
    const float *ccm = ccm_in ? ccm_in : DEFAULT_CCM;
    const float *wb = wb_in ? wb_in : DEFAULT_WB;

    const int H_hr = H * ASTRO_SCALE_Y;
    const int W_hr = W * ASTRO_SCALE_X;
    const size_t n_nat = (size_t)H * (size_t)W;
    const size_t n_hr = (size_t)H_hr * (size_t)W_hr;
    const int hh = H >> 1;
    const int ww = W >> 1;
    const size_t n_half = (size_t)hh * (size_t)ww;

    /* Single-level native working buffers (~2.5 MB max for 512x512, ~0.5 MB for 300x312) */
    float *r100 = (float *)malloc(n_nat * sizeof(float));
    float *r400 = (float *)malloc(n_nat * sizeof(float));
    float *phi = (float *)malloc(n_nat * sizeof(float));
    float *tau = (float *)malloc(n_nat * sizeof(float));
    uint8_t *valid = (uint8_t *)malloc(n_nat);
    float *tau_sum_nat = (float *)calloc(n_nat, sizeof(float));

    /* Half-res buffers for warp estimation + rigid-motion coherence */
    float *ref_g = (float *)malloc(n_half * sizeof(float));
    float *cur_g = (float *)malloc(n_half * sizeof(float));
    float *ref_n = (float *)malloc(n_half * sizeof(float));
    float *cur_n = (float *)malloc(n_half * sizeof(float));
    float *hp_sum = (float *)calloc(n_half, sizeof(float));
    float *hp_sq = (float *)calloc(n_half, sizeof(float));
    float *coh_half = (float *)malloc(n_half * sizeof(float));

    if (!r100 || !r400 || !phi || !tau || !valid || !tau_sum_nat ||
        !ref_g || !cur_g || !ref_n || !cur_n || !hp_sum || !hp_sq || !coh_half) {
        free(r100); free(r400); free(phi); free(tau); free(valid); free(tau_sum_nat);
        free(ref_g); free(cur_g); free(ref_n); free(cur_n); free(hp_sum); free(hp_sq); free(coh_half);
        return -2;
    }

    /* =====================================================================
     * Phase 1: Spatially-Varying 2D Perspective Shift Estimation
     * ===================================================================== */
    ZWarpPlane wp;
    memset(&wp, 0, sizeof(wp));

    /* Fetch level 0 as reference */
    fetch_fn(fetch_ctx, 0, r100, r400);
    fuse_mvue_hdr_roi(r100, n100, r400, n400, dark100_roi, dark400_roi, hot_roi,
                      lsc_f32, H, W, y0_glob, x0_glob, phi, tau, valid);
    inpaint_hot_pixels_roi(phi, hot_roi, H, W);
    extract_half_green(phi, H, W, ref_g);
    normalize_patch(ref_g, hh, ww, 0, hh, 0, ww, ref_n);

    /* Save reference level-0 Bayer for low-coverage fallback init */
    float *phi0 = (float *)malloc(n_nat * sizeof(float));
    if (phi0) memcpy(phi0, phi, n_nat * sizeof(float));

    if (n_levels >= 2) {
        float dz_arr[64], dx_arr[64], dy_arr[64];
        int n_glob = 0;

        /* Pick up to 6 spread non-ref levels */
        int step = (n_levels - 1 > 6) ? ((n_levels - 1) / 6) : 1;
        int k_far = n_levels - 1;
        float max_dz = 0.0f;
        for (int k = 1; k < n_levels; ++k) {
            float dz = z_levels_mm[k] - z_levels_mm[0];
            if (fabsf(dz) > max_dz) { max_dz = fabsf(dz); k_far = k; }
        }

        for (int k = 1; k < n_levels && n_glob < 64; k += step) {
            float dz = z_levels_mm[k] - z_levels_mm[0];
            if (fabsf(dz) < 1e-6f) continue;
            fetch_fn(fetch_ctx, k, r100, r400);
            fuse_mvue_hdr_roi(r100, n100, r400, n400, dark100_roi, dark400_roi, hot_roi,
                              lsc_f32, H, W, y0_glob, x0_glob, phi, tau, valid);
            inpaint_hot_pixels_roi(phi, hot_roi, H, W);
            extract_half_green(phi, H, W, cur_g);
            normalize_patch(cur_g, hh, ww, 0, hh, 0, ww, cur_n);

            float dx_h = 0.0f, dy_h = 0.0f;
            lk_track_window(ref_n, cur_n, hh, ww, 0, hh, 0, ww, 0.0f, 0.0f, 1, &dx_h, &dy_h);
            dx_arr[n_glob] = dx_h * 2.0f;
            dy_arr[n_glob] = dy_h * 2.0f;
            dz_arr[n_glob] = dz;
            n_glob++;
        }

        if (n_glob > 0) {
            wp.u0_glob = huber_slope_fit(dz_arr, dx_arr, n_glob);
            wp.v0_glob = huber_slope_fit(dz_arr, dy_arr, n_glob);

            /* Sign verification on furthest level k_far */
            float dz_far = z_levels_mm[k_far] - z_levels_mm[0];
            fetch_fn(fetch_ctx, k_far, r100, r400);
            fuse_mvue_hdr_roi(r100, n100, r400, n400, dark100_roi, dark400_roi, hot_roi,
                              lsc_f32, H, W, y0_glob, x0_glob, phi, tau, valid);
            inpaint_hot_pixels_roi(phi, hot_roi, H, W);
            extract_half_green(phi, H, W, cur_g);

            float best_sgn = 1.0f;
            double best_err = 1e30;
            int mb = (hh / 6 < 6) ? (hh / 6) : 6;
            for (int si = 0; si < 2; ++si) {
                float sgn = (si == 0) ? 1.0f : -1.0f;
                float sdx = sgn * wp.u0_glob * dz_far * 0.5f;
                float sdy = sgn * wp.v0_glob * dz_far * 0.5f;
                double err = 0.0;
                int cnt = 0;
                for (int y = mb; y < hh - mb; ++y) {
                    for (int x = mb; x < ww - mb; ++x) {
                        float vr = sample_bilinear(ref_g, hh, ww, (float)y - sdy, (float)x - sdx);
                        float d = vr - cur_g[(size_t)y * ww + x];
                        err += (double)(d * d);
                        cnt++;
                    }
                }
                if (cnt > 0 && err / cnt < best_err) {
                    best_err = err / cnt;
                    best_sgn = sgn;
                }
            }
            wp.u0_glob *= best_sgn;
            wp.v0_glob *= best_sgn;

            /* 3x3 tiled sub-pixel Lucas-Kanade on up to 3 furthest levels */
            int far_ks[3];
            int n_far = 0;
            for (int k = n_levels - 1; k >= 1 && n_far < 3; --k) {
                if (fabsf(z_levels_mm[k] - z_levels_mm[0]) > 0.45f * max_dz) {
                    far_ks[n_far++] = k;
                }
            }
            if (n_far == 0) { far_ks[0] = k_far; n_far = 1; }

            /* Compute gradient energy on ref_g to filter flat tiles */
            float grad_med = 0.0f;
            {
                FastHist gh;
                fhist_init(&gh, 0.0f, 200.0f);
                for (int y = 1; y < hh - 1; ++y) {
                    for (int x = 1; x < ww - 1; ++x) {
                        float gx = ref_g[(size_t)y * ww + (x + 1)] - ref_g[(size_t)y * ww + (x - 1)];
                        float gy = ref_g[(size_t)(y + 1) * ww + x] - ref_g[(size_t)(y - 1) * ww + x];
                        fhist_add(&gh, sqrtf(gx * gx + gy * gy));
                    }
                }
                grad_med = fhist_percentile(&gh, 0.5f) + 1e-4f;
            }

            const int ny_t = 3, nx_t = 3;
            int th = hh / 2; if (th < 24) th = 24; if (th > hh) th = hh;
            int tw = ww / 2; if (tw < 24) tw = 24; if (tw > ww) tw = ww;

            float tile_u[9][3], tile_v[9][3];
            int tile_cnt[9];
            memset(tile_cnt, 0, sizeof(tile_cnt));

            for (int fi = 0; fi < n_far; ++fi) {
                int kf = far_ks[fi];
                float dzk = z_levels_mm[kf] - z_levels_mm[0];
                if (fabsf(dzk) < 1e-6f) continue;
                fetch_fn(fetch_ctx, kf, r100, r400);
                fuse_mvue_hdr_roi(r100, n100, r400, n400, dark100_roi, dark400_roi, hot_roi,
                                  lsc_f32, H, W, y0_glob, x0_glob, phi, tau, valid);
                inpaint_hot_pixels_roi(phi, hot_roi, H, W);
                extract_half_green(phi, H, W, cur_g);
                normalize_patch(cur_g, hh, ww, 0, hh, 0, ww, cur_n);

                for (int iy = 0; iy < ny_t; ++iy) {
                    int ty0 = (ny_t > 1) ? ((iy * (hh - th)) / (ny_t - 1)) : 0;
                    int ty1 = ty0 + th;
                    for (int ix = 0; ix < nx_t; ++ix) {
                        int tx0 = (nx_t > 1) ? ((ix * (ww - tw)) / (nx_t - 1)) : 0;
                        int tx1 = tx0 + tw;
                        int tidx = iy * nx_t + ix;

                        /* Check tile texture */
                        double ge = 0.0;
                        int gcnt = 0;
                        for (int y = ty0 + 1; y < ty1 - 1; ++y) {
                            for (int x = tx0 + 1; x < tx1 - 1; ++x) {
                                float gx = ref_g[(size_t)y * ww + (x + 1)] - ref_g[(size_t)y * ww + (x - 1)];
                                float gy = ref_g[(size_t)(y + 1) * ww + x] - ref_g[(size_t)(y - 1) * ww + x];
                                ge += sqrtf(gx * gx + gy * gy);
                                gcnt++;
                            }
                        }
                        if (gcnt < 20 || (float)(ge / gcnt) < 0.45f * grad_med) continue;

                        float dx_h = wp.u0_glob * dzk * 0.5f;
                        float dy_h = wp.v0_glob * dzk * 0.5f;
                        float cc = lk_track_window(ref_n, cur_n, hh, ww, ty0, ty1, tx0, tx1,
                                                   dx_h, dy_h, 0, &dx_h, &dy_h);
                        float u_cand = (dx_h * 2.0f) / dzk;
                        float v_cand = (dy_h * 2.0f) / dzk;
                        if (cc > 0.60f &&
                            fabsf(v_cand - wp.v0_glob) < 0.50f * fabsf(wp.v0_glob) + 1.5f &&
                            fabsf(u_cand - wp.u0_glob) < 3.0f) {
                            int c_i = tile_cnt[tidx];
                            if (c_i < 3) {
                                tile_u[tidx][c_i] = u_cand;
                                tile_v[tidx][c_i] = v_cand;
                                tile_cnt[tidx] = c_i + 1;
                            }
                        }
                    }
                }
            }

            float pts_xn[9], pts_yn[9], pts_u[9], pts_v[9];
            int n_pts = 0;
            for (int iy = 0; iy < ny_t; ++iy) {
                int ty0 = (ny_t > 1) ? ((iy * (hh - th)) / (ny_t - 1)) : 0;
                int ty1 = ty0 + th;
                for (int ix = 0; ix < nx_t; ++ix) {
                    int tx0 = (nx_t > 1) ? ((ix * (ww - tw)) / (nx_t - 1)) : 0;
                    int tx1 = tx0 + tw;
                    int tidx = iy * nx_t + ix;
                    if (tile_cnt[tidx] >= 2 || (n_far == 1 && tile_cnt[tidx] == 1)) {
                        float cy = (float)(ty0 + ty1);
                        float cx = (float)(tx0 + tx1);
                        pts_yn[n_pts] = 2.0f * cy / (float)(H > 1 ? H - 1 : 1) - 1.0f;
                        pts_xn[n_pts] = 2.0f * cx / (float)(W > 1 ? W - 1 : 1) - 1.0f;
                        pts_u[n_pts] = percentile_inplace(tile_u[tidx], (size_t)tile_cnt[tidx], 0.5f);
                        pts_v[n_pts] = percentile_inplace(tile_v[tidx], (size_t)tile_cnt[tidx], 0.5f);
                        n_pts++;
                    }
                }
            }
            wp.n_valid_tiles = n_pts;
            huber_plane_fit(pts_xn, pts_yn, pts_u, n_pts, wp.u0_glob, wp.coef_x);
            huber_plane_fit(pts_xn, pts_yn, pts_v, n_pts, wp.v0_glob, wp.coef_y);
        }
    }

    free(ref_g); free(ref_n); free(cur_n);

    /* =====================================================================
     * Phase 2: Channel-Sequential Anisotropic Bayer Drizzle (4x-V x 2x-H)
     *          + Clamped RL-TV (12-16 iters) with Projected Positivity
     * ===================================================================== */
    uint16_t *hr_u16[3] = { NULL, NULL, NULL };
    float hr_scale[3] = { 1.0f, 1.0f, 1.0f };

    const float drop_ky[3] = { 0.22f, 0.56f, 0.22f };
    const float drop_kx[3] = { 0.18f, 0.64f, 0.18f };
    float psf_ky[48], psf_kx[48];
    int len_ky = make_exact_psf_1d(MEAS_PSF_SIGMA_Y, ASTRO_SCALE_Y, PIXEL_FILL_FACTOR, drop_ky, psf_ky, 48);
    int len_kx = make_exact_psf_1d(MEAS_PSF_SIGMA_X, ASTRO_SCALE_X, PIXEL_FILL_FACTOR, drop_kx, psf_kx, 48);

    const float inv_hm1 = 1.0f / (float)(H > 1 ? H - 1 : 1);
    const float inv_wm1 = 1.0f / (float)(W > 1 ? W - 1 : 1);

    /* Pre-allocate TWO reusable n_hr float planes (6 MB total for 300x312!)
     * Shared across Drizzle (num/den), RL-TV (o/work), AND GLRT Wisp (4*n_iso == 2*n_hr)
     * -> ZERO allocator fragmentation and < 14 MB peak RSS! */
    float *scratch_a = (float *)malloc(n_hr * sizeof(float));
    float *scratch_b = (float *)malloc(n_hr * sizeof(float));
    if (!scratch_a || !scratch_b) {
        free(scratch_a); free(scratch_b);
        goto studio_oom;
    }

    /* Process channels in order: G (1), R (0), B (2) */
    const int ch_order[3] = { 1, 0, 2 };
    for (int ci = 0; ci < 3; ++ci) {
        int ch = ch_order[ci];
        float *num = scratch_a;
        float *den = scratch_b;
        memset(num, 0, n_hr * sizeof(float));
        memset(den, 0, n_hr * sizeof(float));

        float py_drop = (ch == 1) ? 0.66f : 0.72f;
        float px_drop = (ch == 1) ? 0.90f : 1.55f;
        float hy = 0.5f * py_drop * (float)ASTRO_SCALE_Y;
        float hx = 0.5f * px_drop * (float)ASTRO_SCALE_X;
        int ry = (int)ceilf(hy + 0.5f);
        int rx = (int)ceilf(hx + 0.5f);

        for (int k = 0; k < n_levels; ++k) {
            fetch_fn(fetch_ctx, k, r100, r400);
            fuse_mvue_hdr_roi(r100, n100, r400, n400, dark100_roi, dark400_roi, hot_roi,
                              lsc_f32, H, W, y0_glob, x0_glob, phi, tau, valid);

            float dz = z_levels_mm[k] - z_levels_mm[0];

            /* During G pass (first pass), accumulate tau_sum_nat + rigid-motion coherence */
            if (ci == 0) {
                for (size_t i = 0; i < n_nat; ++i) {
                    if (valid[i]) tau_sum_nat[i] += tau[i];
                }
                extract_half_green(phi, H, W, cur_g);
                for (int y = 0; y < hh; ++y) {
                    float yn = 2.0f * (float)(y * 2) * inv_hm1 - 1.0f;
                    for (int x = 0; x < ww; ++x) {
                        float xn = 2.0f * (float)(x * 2) * inv_wm1 - 1.0f;
                        float u = wp.coef_x[0] + wp.coef_x[1] * xn + wp.coef_x[2] * yn;
                        float v = wp.coef_y[0] + wp.coef_y[1] * xn + wp.coef_y[2] * yn;
                        float wy = (float)y + v * dz * 0.5f;
                        float wx = (float)x + u * dz * 0.5f;
                        float c0 = sample_bilinear(cur_g, hh, ww, wy, wx);
                        /* Cheap 5-point high-pass residual */
                        float c_blur = 0.25f * (
                            sample_bilinear(cur_g, hh, ww, wy - 2.0f, wx) +
                            sample_bilinear(cur_g, hh, ww, wy + 2.0f, wx) +
                            sample_bilinear(cur_g, hh, ww, wy, wx - 2.0f) +
                            sample_bilinear(cur_g, hh, ww, wy, wx + 2.0f)
                        );
                        float hp = c0 - c_blur;
                        size_t idx = (size_t)y * ww + x;
                        hp_sum[idx] += hp;
                        hp_sq[idx] += hp * hp;
                    }
                }
            }

            /* Splat exact GRBG photosites belonging to channel `ch` */
            for (int y = 0; y < H; ++y) {
                int py = (y0_glob + y) & 1;
                if (ch == 0 && py != 0) continue; /* R only on even global rows */
                if (ch == 2 && py != 1) continue; /* B only on odd global rows */

                float yn = 2.0f * (float)y * inv_hm1 - 1.0f;
                int x_start;
                if (ch == 0)      x_start = ((x0_glob & 1) == 1) ? 0 : 1; /* R: gx odd */
                else if (ch == 2) x_start = ((x0_glob & 1) == 0) ? 0 : 1; /* B: gx even */
                else              x_start = (((y0_glob + y) ^ x0_glob) & 1) == 0 ? 0 : 1; /* Gr/Gb */

                const float *prow = phi + (size_t)y * W;
                const float *trow = tau + (size_t)y * W;
                const uint8_t *vrow = valid + (size_t)y * W;

                for (int x = x_start; x < W; x += 2) {
                    if (!vrow[x]) continue;
                    float wt = trow[x];
                    if (wt <= 1e-8f) continue;
                    float val = prow[x];

                    float xn = 2.0f * (float)x * inv_wm1 - 1.0f;
                    float u = wp.coef_x[0] + wp.coef_x[1] * xn + wp.coef_x[2] * yn;
                    float v = wp.coef_y[0] + wp.coef_y[1] * xn + wp.coef_y[2] * yn;

                    float yc = (float)y * (float)ASTRO_SCALE_Y + 1.5f - (dz * v) * (float)ASTRO_SCALE_Y;
                    float xc = (float)x * (float)ASTRO_SCALE_X + 0.5f - (dz * u) * (float)ASTRO_SCALE_X;

                    int yci = (int)floorf(yc + 0.5f);
                    int xci = (int)floorf(xc + 0.5f);

                    for (int dy = -ry; dy <= ry; ++dy) {
                        int uy = yci + dy;
                        if (uy < 0 || uy >= H_hr) continue;
                        float hi_y = ((float)uy + 0.5f < yc + hy) ? ((float)uy + 0.5f) : (yc + hy);
                        float lo_y = ((float)uy - 0.5f > yc - hy) ? ((float)uy - 0.5f) : (yc - hy);
                        float ov_y = hi_y - lo_y;
                        if (ov_y <= 0.0f) continue;

                        size_t row_off = (size_t)uy * W_hr;
                        for (int dx = -rx; dx <= rx; ++dx) {
                            int vx = xci + dx;
                            if (vx < 0 || vx >= W_hr) continue;
                            float hi_x = ((float)vx + 0.5f < xc + hx) ? ((float)vx + 0.5f) : (xc + hx);
                            float lo_x = ((float)vx - 0.5f > xc - hx) ? ((float)vx - 0.5f) : (xc - hx);
                            float ov_x = hi_x - lo_x;
                            if (ov_x <= 0.0f) continue;

                            float ew = wt * ov_y * ov_x;
                            num[row_off + vx] += ew * val;
                            den[row_off + vx] += ew;
                        }
                    }
                }
            }
        }

        /* Compute median weight for smooth low-coverage fallback blending */
        FastHist dh;
        fhist_init(&dh, 0.0f, 500.0f);
        for (size_t i = 0; i < n_hr; i += 4) fhist_add(&dh, den[i]);
        float den_med = fhist_percentile(&dh, 0.5f);
        if (den_med < 1e-3f) den_med = 1e-3f;
        float conf_thr = 0.12f * den_med;

        /* Normalize Drizzle in-place into `num` (and blend level-0 fallback on borders) */
        for (int uy = 0; uy < H_hr; ++uy) {
            int ny = clampi((int)(((float)uy - 1.5f) / (float)ASTRO_SCALE_Y + 0.5f), 0, H - 1);
            /* Align ny to exact Bayer row for R/B */
            if (ch == 0 && (((y0_glob + ny) & 1) != 0)) ny = (ny > 0) ? (ny - 1) : (ny + 1);
            if (ch == 2 && (((y0_glob + ny) & 1) != 1)) ny = (ny > 0) ? (ny - 1) : (ny + 1);

            for (int vx = 0; vx < W_hr; ++vx) {
                size_t idx = (size_t)uy * W_hr + vx;
                float d = den[idx];
                float conf = clampf(d / conf_thr, 0.0f, 1.0f);
                float driz = (d > 1e-6f) ? (num[idx] / d) : 0.0f;
                if (conf < 0.999f && phi0) {
                    int nx = clampi((int)(((float)vx - 0.5f) / (float)ASTRO_SCALE_X + 0.5f), 0, W - 1);
                    if (ch == 0 && (((x0_glob + nx) & 1) != 1)) nx = (nx > 0) ? (nx - 1) : (nx + 1);
                    if (ch == 2 && (((x0_glob + nx) & 1) != 0)) nx = (nx > 0) ? (nx - 1) : (nx + 1);
                    if (ch == 1 && ((((y0_glob + ny) ^ (x0_glob + nx)) & 1) != 0)) nx = (nx > 0) ? (nx - 1) : (nx + 1);
                    float bk = phi0[(size_t)ny * W + nx];
                    if (bk < 0.0f) bk = 0.0f;
                    driz = conf * driz + (1.0f - conf) * bk;
                }
                num[idx] = (driz > 1e-4f) ? driz : 1e-4f;
            }
        }
        /* Run Clamped RL-TV directly on `num` reusing `den` as `work`! */
        rltv_deconvolve_1ch(num, den, H_hr, W_hr, psf_ky, len_ky, psf_kx, len_kx, rltv_iters);

        /* Compress finished linear HDR channel to 16-bit linear (0.015 DN precision!) */
        float vmax = 10.0f;
        for (size_t i = 0; i < n_hr; ++i) {
            if (num[i] > vmax) vmax = num[i];
        }
        hr_u16[ch] = (uint16_t *)malloc(n_hr * sizeof(uint16_t));
        if (!hr_u16[ch]) { free(scratch_a); free(scratch_b); goto studio_oom; }
        hr_scale[ch] = vmax / 65535.0f;
        float inv_s = 65535.0f / vmax;
        for (size_t i = 0; i < n_hr; ++i) {
            hr_u16[ch][i] = (uint16_t)clampf(num[i] * inv_s + 0.5f, 0.0f, 65535.0f);
        }
    }

    /* Free single-level buffers before color stabilization & overlay export */
    free(r100); r100 = NULL;
    free(r400); r400 = NULL;
    free(phi); phi = NULL;
    free(tau); tau = NULL;
    free(valid); valid = NULL;
    free(phi0); phi0 = NULL;
    free(cur_g); cur_g = NULL;

    /* Finalize half-res rigid-motion coherence map */
    for (size_t i = 0; i < n_half; ++i) {
        float mean = hp_sum[i] / (float)n_levels;
        float var = (hp_sq[i] / (float)n_levels) - mean * mean;
        if (var < 0.0f) var = 0.0f;
        float se = sqrtf(var / (float)n_levels);
        coh_half[i] = clampf(fabsf(mean) / (se * 1.5f + 0.25f), 0.15f, 1.0f);
    }
    free(hp_sum); hp_sum = NULL;
    free(hp_sq); hp_sq = NULL;

    /* Gentle 2-pass 3x3 color-difference stabilization on R-G and B-G (keeps G 100% razor-sharp!) */
    {
        float *diff_prev = (float *)malloc((size_t)W_hr * sizeof(float));
        float *diff_curr = (float *)malloc((size_t)W_hr * sizeof(float));
        float *diff_next = (float *)malloc((size_t)W_hr * sizeof(float));
        if (diff_prev && diff_curr && diff_next) {
            const float kw0 = 0.50f, kw1 = 0.25f;
            for (int pass = 0; pass < 2; ++pass) {
                for (int c_idx = 0; c_idx < 2; ++c_idx) {
                    int ch = (c_idx == 0) ? 0 : 2;
                    float sc = hr_scale[ch], sg = hr_scale[1];
                    float inv_sc = 1.0f / sc;
                    uint16_t *pch = hr_u16[ch];
                    const uint16_t *pg = hr_u16[1];

                    for (int y = 0; y < H_hr; ++y) {
                        int ym = (y > 0) ? (y - 1) : 0;
                        int yp = (y + 1 < H_hr) ? (y + 1) : (H_hr - 1);
                        if (y == 0) {
                            for (int x = 0; x < W_hr; ++x) {
                                diff_prev[x] = pch[(size_t)ym * W_hr + x] * sc - pg[(size_t)ym * W_hr + x] * sg;
                                diff_curr[x] = pch[x] * sc - pg[x] * sg;
                            }
                        }
                        for (int x = 0; x < W_hr; ++x) {
                            diff_next[x] = pch[(size_t)yp * W_hr + x] * sc - pg[(size_t)yp * W_hr + x] * sg;
                        }
                        uint16_t *dst_row = pch + (size_t)y * W_hr;
                        const uint16_t *g_row = pg + (size_t)y * W_hr;
                        for (int x = 0; x < W_hr; ++x) {
                            int xm = (x > 0) ? (x - 1) : 0;
                            int xp = (x + 1 < W_hr) ? (x + 1) : (W_hr - 1);
                            float dm = kw1 * diff_prev[xm] + kw0 * diff_prev[x] + kw1 * diff_prev[xp];
                            float d0 = kw1 * diff_curr[xm] + kw0 * diff_curr[x] + kw1 * diff_curr[xp];
                            float dp = kw1 * diff_next[xm] + kw0 * diff_next[x] + kw1 * diff_next[xp];
                            float d_sm = kw1 * dm + kw0 * d0 + kw1 * dp;
                            float nv = g_row[x] * sg + d_sm;
                            if (nv < 1e-4f) nv = 1e-4f;
                            dst_row[x] = (uint16_t)clampf(nv * inv_sc + 0.5f, 0.0f, 65535.0f);
                        }
                        float *tmp = diff_prev;
                        diff_prev = diff_curr;
                        diff_curr = diff_next;
                        diff_next = tmp;
                    }
                }
            }
        }
        free(diff_prev); free(diff_curr); free(diff_next);
    }

    /* Compute auto-tone params + area-averaged native luma for honest quality metrics */
    FastHist fh_wb, fh_b, fh_r, fh_g, fh_rat;
    fhist_init(&fh_wb, 0.0f, 2500.0f);
    fhist_init(&fh_b, 0.0f, 2500.0f);
    fhist_init(&fh_r, 0.0f, 2500.0f);
    fhist_init(&fh_g, 0.0f, 2500.0f);
    fhist_init(&fh_rat, -3.0f, 3.0f);

    float *luma_nat = (float *)calloc(n_nat, sizeof(float));
    for (int y = 0; y < H_hr; ++y) {
        size_t row = (size_t)y * W_hr;
        int yn = y / ASTRO_SCALE_Y;
        for (int x = 0; x < W_hr; ++x) {
            float r = hr_u16[0][row + x] * hr_scale[0];
            float g = hr_u16[1][row + x] * hr_scale[1];
            float b = hr_u16[2][row + x] * hr_scale[2];
            if (luma_nat) {
                luma_nat[(size_t)yn * W + (x / ASTRO_SCALE_X)] += (0.25f * r + 0.50f * g + 0.25f * b) * 0.125f;
            }
            if (((y | x) & 1) == 0) {
                float rw = r * wb[0], gw = g * wb[1], bw = b * wb[2];
                fhist_add(&fh_wb, 0.2126f * rw + 0.7152f * gw + 0.0722f * bw);
                fhist_add(&fh_r, rw);
                fhist_add(&fh_g, gw);
                fhist_add(&fh_b, bw);
            }
        }
    }
    choose_auto_tone(fhist_percentile(&fh_wb, 0.992f), fhist_percentile(&fh_wb, 0.50f),
                     &exp_scale, &shadow_lift);

    float peak_wisp = 0.0f, area5_wisp = 0.0f;
    int nan_cnt = 0;

    if (stream_emit_fn) {
        stream_emit_fn(emit_ctx,
                       hr_u16[0], hr_scale[0], hr_u16[1], hr_scale[1], hr_u16[2], hr_scale[2],
                       tau_sum_nat, coh_half, scratch_a, scratch_b, H, W, ccm, wb, exp_scale, shadow_lift,
                       &peak_wisp, &area5_wisp);
    } else {
        float b_p995 = fhist_percentile(&fh_b, 0.995f) + 1e-3f;
        float r_p995 = fhist_percentile(&fh_r, 0.995f) + 1e-3f;
        float eps_br = fhist_percentile(&fh_g, 0.05f) * 0.5f;
        if (eps_br < 2.0f) eps_br = 2.0f;

        float lo_rat = -1.0f, hi_rat = 1.0f;
        if (out_logbr_rgba) {
            for (size_t i = 0; i < n_hr; i += 4) {
                float rw = hr_u16[0][i] * hr_scale[0] * wb[0];
                float bw = hr_u16[2][i] * hr_scale[2] * wb[2];
                fhist_add(&fh_rat, logf((bw + eps_br) / (rw + eps_br)));
            }
            lo_rat = fhist_percentile(&fh_rat, 0.02f);
            hi_rat = fhist_percentile(&fh_rat, 0.985f);
            if (hi_rat - lo_rat < 1e-3f) hi_rat = lo_rat + 1e-3f;
        }

        for (size_t i = 0; i < n_hr; ++i) {
            float r = hr_u16[0][i] * hr_scale[0];
            float g = hr_u16[1][i] * hr_scale[1];
            float b = hr_u16[2][i] * hr_scale[2];
            float sr, sg, sb;
            linear_rgb_to_srgb3(r, g, b, ccm, wb, exp_scale, shadow_lift, &sr, &sg, &sb);
            if (!(sr == sr) || !(sg == sg) || !(sb == sb)) { nan_cnt++; sr = sg = sb = 0.0f; }

            if (out_rgba) {
                out_rgba[i * 4 + 0] = (uint8_t)clampf(sr * 255.0f + 0.5f, 0.0f, 255.0f);
                out_rgba[i * 4 + 1] = (uint8_t)clampf(sg * 255.0f + 0.5f, 0.0f, 255.0f);
                out_rgba[i * 4 + 2] = (uint8_t)clampf(sb * 255.0f + 0.5f, 0.0f, 255.0f);
                out_rgba[i * 4 + 3] = 255;
            }
            if (out_rgb16) {
                out_rgb16[i * 3 + 0] = (uint16_t)clampf(sr * 65535.0f + 0.5f, 0.0f, 65535.0f);
                out_rgb16[i * 3 + 1] = (uint16_t)clampf(sg * 65535.0f + 0.5f, 0.0f, 65535.0f);
                out_rgb16[i * 3 + 2] = (uint16_t)clampf(sb * 65535.0f + 0.5f, 0.0f, 65535.0f);
            }
            if (out_blue_rgba) {
                float bv = powf(clampf((b * wb[2]) / b_p995, 0.0f, 1.0f), 1.0f / 2.2f);
                uint8_t u = (uint8_t)clampf(bv * 255.0f + 0.5f, 0.0f, 255.0f);
                out_blue_rgba[i * 4 + 0] = u; out_blue_rgba[i * 4 + 1] = u;
                out_blue_rgba[i * 4 + 2] = u; out_blue_rgba[i * 4 + 3] = 255;
            }
            if (out_red_rgba) {
                float rv = powf(clampf((r * wb[0]) / r_p995, 0.0f, 1.0f), 1.0f / 2.2f);
                uint8_t u = (uint8_t)clampf(rv * 255.0f + 0.5f, 0.0f, 255.0f);
                out_red_rgba[i * 4 + 0] = u; out_red_rgba[i * 4 + 1] = u;
                out_red_rgba[i * 4 + 2] = u; out_red_rgba[i * 4 + 3] = 255;
            }
            if (out_logbr_rgba) {
                float rat = logf((b * wb[2] + eps_br) / (r * wb[0] + eps_br));
                uint8_t cr, cg, cb;
                colormap_turbo((rat - lo_rat) / (hi_rat - lo_rat), &cr, &cg, &cb);
                out_logbr_rgba[i * 4 + 0] = cr; out_logbr_rgba[i * 4 + 1] = cg;
                out_logbr_rgba[i * 4 + 2] = cb; out_logbr_rgba[i * 4 + 3] = 255;
            }
        }

        if (out_wisp_rgba || out_metrics) {
            compute_glrt_wisp_map(hr_u16[0], hr_scale[0], hr_u16[1], hr_scale[1], hr_u16[2], hr_scale[2],
                                  H, W, tau_sum_nat, coh_half, wb, scratch_a, scratch_b, out_wisp_rgba,
                                  NULL, NULL, &peak_wisp, &area5_wisp);
        }
    }

    if (out_metrics && luma_nat) {
        memset(out_metrics, 0, 16 * sizeof(float));
        compute_native_luma_metrics(luma_nat, H, W,
            &out_metrics[0], &out_metrics[1], &out_metrics[2],
            &out_metrics[3], &out_metrics[4], &out_metrics[5]);
        out_metrics[6] = exp_scale;
        out_metrics[7] = shadow_lift;
        out_metrics[8] = wp.u0_glob;
        out_metrics[9] = wp.v0_glob;
        out_metrics[10] = (float)wp.n_valid_tiles;
        out_metrics[11] = peak_wisp;
        out_metrics[12] = area5_wisp;
        out_metrics[13] = (float)W_hr;
        out_metrics[14] = (float)H_hr;
        out_metrics[15] = (float)nan_cnt;
    }

    free(scratch_a); free(scratch_b);
    free(luma_nat);
    free(hr_u16[0]); free(hr_u16[1]); free(hr_u16[2]);
    free(tau_sum_nat); free(coh_half);
    return 0;

studio_oom:
    free(r100); free(r400); free(phi); free(tau); free(valid); free(phi0);
    free(tau_sum_nat); free(cur_g); free(hp_sum); free(hp_sq); free(coh_half);
    free(hr_u16[0]); free(hr_u16[1]); free(hr_u16[2]);
    return -2;
}

/* =========================================================================
 * 9. Dual-Exposure Ambient-Immune Dark Calibration
 * ========================================================================= */

static inline void same_ch_8nbr_spike(
    const float *img, int H, int W, int y, int x,
    float *out_spike, float *out_med
) {
    float nb[8];
    int k = 0;
    for (int dy = -2; dy <= 2; dy += 2) {
        int ny = reflect_idx(y + dy, H);
        for (int dx = -2; dx <= 2; dx += 2) {
            if (dy == 0 && dx == 0) continue;
            int nx = reflect_idx(x + dx, W);
            nb[k++] = img[(size_t)ny * W + nx];
        }
    }
    /* Insertion sort 8 floats */
    for (int i = 1; i < 8; ++i) {
        float key = nb[i];
        int j = i - 1;
        while (j >= 0 && nb[j] > key) { nb[j + 1] = nb[j]; j--; }
        nb[j + 1] = key;
    }
    float c = img[(size_t)y * W + x];
    float above = c - nb[7];
    float below = nb[0] - c;
    *out_spike = (above > below) ? (above > 0.0f ? above : 0.0f) : (below > 0.0f ? below : 0.0f);
    *out_med = 0.5f * (nb[3] + nb[4]);
}

static int core_calibrate_dark(
    const uint16_t *sum100, int n100,
    const uint16_t *sum400, int n400,
    int W, int H,
    float *out_dark100, float *out_dark400,
    uint8_t *out_hot, float *out_metrics
) {
    if (!sum100 || !sum400 || !out_dark100 || !out_dark400 || !out_hot || W < 8 || H < 8) return -1;
    size_t npix = (size_t)W * (size_t)H;
    float inv100 = 1.0f / (float)(n100 > 0 ? n100 : 1);
    float inv400 = 1.0f / (float)(n400 > 0 ? n400 : 1);

    /* Use out_dark100 for blc_map, out_dark400 for d400 temporarily, allocate rate100 */
    float *rate100 = (float *)malloc(npix * sizeof(float));
    if (!rate100) return -2;

    FastHist fh_rate, fh_blc, fh_a100, fh_a400;
    fhist_init(&fh_rate, -20.0f, 100.0f);
    fhist_init(&fh_blc, 0.0f, 256.0f);
    fhist_init(&fh_a100, 0.0f, 512.0f);
    fhist_init(&fh_a400, 0.0f, 1024.0f);

    double blc_sum = 0.0, blc_sq = 0.0;
    for (size_t i = 0; i < npix; ++i) {
        float d100 = (float)sum100[i] * inv100;
        float d400 = (float)sum400[i] * inv400;
        float blc = (4.0f * d100 - d400) / 3.0f;
        float r100 = (d400 - d100) / 3.0f;
        out_dark100[i] = blc;
        out_dark400[i] = d400;
        rate100[i] = r100;
        blc_sum += blc;
        blc_sq += (double)blc * blc;
        fhist_add(&fh_rate, r100);
        fhist_add(&fh_blc, blc);
        fhist_add(&fh_a100, d100);
        fhist_add(&fh_a400, d400);
    }
    float dc_floor_100 = fhist_percentile(&fh_rate, 0.005f);
    float blc_med = fhist_percentile(&fh_blc, 0.5f);
    double blc_mean = blc_sum / (double)npix;
    float blc_std = sqrtf((float)fmax(blc_sq / (double)npix - blc_mean * blc_mean, 0.0));

    uint64_t hot_cnt = 0;
    /* Need unmodified blc and d400 while computing spikes -> write into temp row buffer */
    float *d100_prev = (float *)malloc((size_t)W * sizeof(float));
    float *d400_prev = (float *)malloc((size_t)W * sizeof(float));
    float *d100_p2 = (float *)malloc((size_t)W * sizeof(float));
    float *d400_p2 = (float *)malloc((size_t)W * sizeof(float));
    if (!d100_prev || !d400_prev || !d100_p2 || !d400_p2) {
        free(rate100); free(d100_prev); free(d400_prev); free(d100_p2); free(d400_p2);
        return -2;
    }

    /* Delay writes by 2 rows so 8-neighbor spike check reads original blc & d400! */
    float *row_buf100[3] = { d100_prev, d100_p2, (float *)malloc((size_t)W * sizeof(float)) };
    float *row_buf400[3] = { d400_prev, d400_p2, (float *)malloc((size_t)W * sizeof(float)) };
    if (!row_buf100[2] || !row_buf400[2]) {
        free(rate100); free(row_buf100[0]); free(row_buf100[1]); free(row_buf100[2]);
        free(row_buf400[0]); free(row_buf400[1]); free(row_buf400[2]);
        return -2;
    }

    for (int y = 0; y < H; ++y) {
        int slot = y % 3;
        float *b100 = row_buf100[slot];
        float *b400 = row_buf400[slot];
        uint8_t *hrow = out_hot + (size_t)y * W;

        for (int x = 0; x < W; ++x) {
            float sp_d400, sp_blc, sp_r100, med_r100, dummy;
            same_ch_8nbr_spike(out_dark400, H, W, y, x, &sp_d400, &dummy);
            same_ch_8nbr_spike(out_dark100, H, W, y, x, &sp_blc, &dummy);
            same_ch_8nbr_spike(rate100, H, W, y, x, &sp_r100, &med_r100);

            uint8_t is_hot = (sp_d400 > 8.0f || sp_blc > 4.0f) ? 1u : 0u;
            hrow[x] = is_hot;
            hot_cnt += is_hot;

            size_t idx = (size_t)y * W + x;
            float blc = out_dark100[idx];
            float excess = (sp_r100 > 2.0f && rate100[idx] > med_r100) ? (rate100[idx] - med_r100) : 0.0f;
            b100[x] = blc + dc_floor_100 + excess;
            b400[x] = blc + 4.0f * dc_floor_100 + 4.0f * excess;
        }
        if (y >= 2) {
            int wy = y - 2;
            int wslot = wy % 3;
            memcpy(out_dark100 + (size_t)wy * W, row_buf100[wslot], (size_t)W * sizeof(float));
            memcpy(out_dark400 + (size_t)wy * W, row_buf400[wslot], (size_t)W * sizeof(float));
        }
    }
    for (int wy = H - 2; wy < H; ++wy) {
        if (wy >= 0) {
            int wslot = wy % 3;
            memcpy(out_dark100 + (size_t)wy * W, row_buf100[wslot], (size_t)W * sizeof(float));
            memcpy(out_dark400 + (size_t)wy * W, row_buf400[wslot], (size_t)W * sizeof(float));
        }
    }

    if (out_metrics) {
        out_metrics[0] = blc_med;
        out_metrics[1] = blc_std;
        out_metrics[2] = dc_floor_100;
        out_metrics[3] = 4.0f * dc_floor_100;
        out_metrics[4] = (float)hot_cnt;
        out_metrics[5] = (float)hot_cnt / (float)npix;
        out_metrics[6] = fhist_percentile(&fh_a100, 0.5f);
        out_metrics[7] = fhist_percentile(&fh_a400, 0.5f);
    }

    free(rate100);
    for (int i = 0; i < 3; ++i) { free(row_buf100[i]); free(row_buf400[i]); }
    return 0;
}

/* =========================================================================
 * 10. WebAssembly Export ABI (FTLC 0.5.5 wasm32-wasi)
 * ========================================================================= */
#ifdef __wasm__

__attribute__((export_name("astro_alloc")))
uint32_t astro_alloc(uint32_t bytes) {
    return (uint32_t)(uintptr_t)malloc((size_t)bytes);
}

__attribute__((export_name("astro_free")))
void astro_free(uint32_t ptr) {
    free((void *)(uintptr_t)ptr);
}

__attribute__((export_name("astro_process_live_quick")))
int32_t astro_process_live_quick(
    uint32_t raw_u16_ptr,
    int32_t in_w, int32_t in_h, int32_t n_frames,
    uint32_t dark_f32_ptr, uint32_t hot_u8_ptr,
    uint32_t lsc_f32_ptr, uint32_t ccm_f32_ptr, uint32_t wb_f32_ptr,
    int32_t y0, int32_t y1, int32_t x0, int32_t x1,
    float exp_scale, float shadow_lift,
    uint32_t out_rgba_ptr, uint32_t out_rgb16_ptr, uint32_t out_metrics_ptr
) {
    return core_process_live_quick(
        (const uint16_t *)(uintptr_t)raw_u16_ptr, in_w, in_h, n_frames,
        (const float *)(uintptr_t)dark_f32_ptr, (const uint8_t *)(uintptr_t)hot_u8_ptr,
        (const float *)(uintptr_t)lsc_f32_ptr, (const float *)(uintptr_t)ccm_f32_ptr,
        (const float *)(uintptr_t)wb_f32_ptr,
        y0, y1, x0, x1, exp_scale, shadow_lift,
        (uint8_t *)(uintptr_t)out_rgba_ptr, (uint16_t *)(uintptr_t)out_rgb16_ptr,
        (float *)(uintptr_t)out_metrics_ptr
    );
}

__attribute__((export_name("astro_process_live_hdr")))
int32_t astro_process_live_hdr(
    uint32_t raw100_u16_ptr, int32_t n100,
    uint32_t raw400_u16_ptr, int32_t n400,
    int32_t in_w, int32_t in_h,
    uint32_t dark100_f32_ptr, uint32_t dark400_f32_ptr,
    uint32_t hot_u8_ptr,
    uint32_t lsc_f32_ptr, uint32_t ccm_f32_ptr, uint32_t wb_f32_ptr,
    int32_t y0, int32_t y1, int32_t x0, int32_t x1,
    float exp_scale, float shadow_lift,
    uint32_t out_rgba_ptr, uint32_t out_blue_rgba_ptr,
    uint32_t out_red_rgba_ptr, uint32_t out_logbr_rgba_ptr,
    uint32_t out_rgb16_ptr, uint32_t out_metrics_ptr
) {
    return core_process_live_hdr(
        (const uint16_t *)(uintptr_t)raw100_u16_ptr, n100,
        (const uint16_t *)(uintptr_t)raw400_u16_ptr, n400,
        in_w, in_h,
        (const float *)(uintptr_t)dark100_f32_ptr, (const float *)(uintptr_t)dark400_f32_ptr,
        (const uint8_t *)(uintptr_t)hot_u8_ptr,
        (const float *)(uintptr_t)lsc_f32_ptr, (const float *)(uintptr_t)ccm_f32_ptr,
        (const float *)(uintptr_t)wb_f32_ptr,
        y0, y1, x0, x1, exp_scale, shadow_lift,
        (uint8_t *)(uintptr_t)out_rgba_ptr, (uint8_t *)(uintptr_t)out_blue_rgba_ptr,
        (uint8_t *)(uintptr_t)out_red_rgba_ptr, (uint8_t *)(uintptr_t)out_logbr_rgba_ptr,
        (uint16_t *)(uintptr_t)out_rgb16_ptr, (float *)(uintptr_t)out_metrics_ptr
    );
}

__attribute__((export_name("astro_process_studio_4x")))
int32_t astro_process_studio_4x(
    int32_t n_levels,
    uint32_t stack100_u16_ptr, int32_t n100,
    uint32_t stack400_u16_ptr, int32_t n400,
    uint32_t z_levels_f32_ptr,
    int32_t in_w, int32_t in_h,
    uint32_t dark100_f32_ptr, uint32_t dark400_f32_ptr,
    uint32_t hot_u8_ptr,
    uint32_t lsc_f32_ptr, uint32_t ccm_f32_ptr, uint32_t wb_f32_ptr,
    int32_t y0, int32_t y1, int32_t x0, int32_t x1,
    float exp_scale, float shadow_lift, int32_t rltv_iters,
    uint32_t out_rgba_ptr, uint32_t out_blue_rgba_ptr,
    uint32_t out_red_rgba_ptr, uint32_t out_logbr_rgba_ptr,
    uint32_t out_wisp_rgba_ptr, uint32_t out_rgb16_ptr,
    uint32_t out_metrics_ptr
) {
    int sy0 = 0, sx0 = 0;
    resolve_roi(in_w, in_h, &y0, &y1, &x0, &x1, &sy0, &sx0);
    int H = y1 - y0, W = x1 - x0;

    /* Extract ROI dark/hot if full-frame buffers were passed */
    const float *d100_in = (const float *)(uintptr_t)dark100_f32_ptr;
    const float *d400_in = (const float *)(uintptr_t)dark400_f32_ptr;
    const uint8_t *hot_in = (const uint8_t *)(uintptr_t)hot_u8_ptr;
    float *d100_crop = NULL, *d400_crop = NULL;
    uint8_t *hot_crop = NULL;
    if (sy0 != 0 || sx0 != 0 || in_w != W || in_h != H) {
        size_t n_nat = (size_t)H * (size_t)W;
        if (d100_in) {
            d100_crop = (float *)malloc(n_nat * sizeof(float));
            if (d100_crop) for (int y = 0; y < H; ++y)
                memcpy(d100_crop + (size_t)y * W, d100_in + (size_t)(sy0 + y) * in_w + sx0, (size_t)W * sizeof(float));
        }
        if (d400_in) {
            d400_crop = (float *)malloc(n_nat * sizeof(float));
            if (d400_crop) for (int y = 0; y < H; ++y)
                memcpy(d400_crop + (size_t)y * W, d400_in + (size_t)(sy0 + y) * in_w + sx0, (size_t)W * sizeof(float));
        }
        if (hot_in) {
            hot_crop = (uint8_t *)malloc(n_nat);
            if (hot_crop) for (int y = 0; y < H; ++y)
                memcpy(hot_crop + (size_t)y * W, hot_in + (size_t)(sy0 + y) * in_w + sx0, (size_t)W);
        }
    }

    MemStackCtx ctx;
    ctx.s100 = (const uint16_t *)(uintptr_t)stack100_u16_ptr;
    ctx.s400 = (const uint16_t *)(uintptr_t)stack400_u16_ptr;
    ctx.in_w = in_w; ctx.in_h = in_h;
    ctx.sy0 = sy0; ctx.sx0 = sx0; ctx.H = H; ctx.W = W;
    ctx.inv100 = 1.0f / (float)(n100 > 0 ? n100 : 1);
    ctx.inv400 = 1.0f / (float)(n400 > 0 ? n400 : 1);

    int rc = core_process_studio_4x_stream(
        n_levels, mem_stack_fetch, &ctx, n100, n400,
        (const float *)(uintptr_t)z_levels_f32_ptr,
        d100_crop ? d100_crop : d100_in,
        d400_crop ? d400_crop : d400_in,
        hot_crop ? hot_crop : hot_in,
        (const float *)(uintptr_t)lsc_f32_ptr,
        (const float *)(uintptr_t)ccm_f32_ptr,
        (const float *)(uintptr_t)wb_f32_ptr,
        H, W, y0, x0, exp_scale, shadow_lift, rltv_iters,
        (uint8_t *)(uintptr_t)out_rgba_ptr,
        (uint8_t *)(uintptr_t)out_blue_rgba_ptr,
        (uint8_t *)(uintptr_t)out_red_rgba_ptr,
        (uint8_t *)(uintptr_t)out_logbr_rgba_ptr,
        (uint8_t *)(uintptr_t)out_wisp_rgba_ptr,
        (uint16_t *)(uintptr_t)out_rgb16_ptr,
        (float *)(uintptr_t)out_metrics_ptr,
        NULL, NULL
    );

    free(d100_crop); free(d400_crop); free(hot_crop);
    return rc;
}

__attribute__((export_name("astro_calibrate_dark")))
int32_t astro_calibrate_dark(
    uint32_t dark_sum100_u16_ptr, int32_t n100,
    uint32_t dark_sum400_u16_ptr, int32_t n400,
    int32_t w, int32_t h,
    uint32_t out_dark100_f32_ptr, uint32_t out_dark400_f32_ptr,
    uint32_t out_hot_u8_ptr, uint32_t out_metrics_ptr
) {
    return core_calibrate_dark(
        (const uint16_t *)(uintptr_t)dark_sum100_u16_ptr, n100,
        (const uint16_t *)(uintptr_t)dark_sum400_u16_ptr, n400,
        w, h,
        (float *)(uintptr_t)out_dark100_f32_ptr,
        (float *)(uintptr_t)out_dark400_f32_ptr,
        (uint8_t *)(uintptr_t)out_hot_u8_ptr,
        (float *)(uintptr_t)out_metrics_ptr
    );
}

int main(void) { return 0; }

#else /* !__wasm__ : Native Standalone On-Printer CLI (ARM64 Linux & macOS) */

/* =========================================================================
 * 11. Zero-Dependency Streaming Stored-Block PNG Writer (CRC32 + Adler32)
 *     Uses < 64 KB RAM per open PNG! 100% valid PNG-24 (RGB8, color_type=2).
 * ========================================================================= */

static uint32_t g_crc32_tbl[256];
static int g_crc32_init = 0;

static void init_crc32(void) {
    if (g_crc32_init) return;
    for (uint32_t n = 0; n < 256; ++n) {
        uint32_t c = n;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        g_crc32_tbl[n] = c;
    }
    g_crc32_init = 1;
}

static uint32_t crc32_update(uint32_t crc, const uint8_t *buf, size_t len) {
    uint32_t c = crc ^ 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c = g_crc32_tbl[(c ^ buf[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

static void put_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)((v >> 24) & 0xFFu);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >> 8)  & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

static int png_write_chunk(FILE *fp, const char type[4], const uint8_t *data, uint32_t len) {
    uint8_t hdr[8];
    put_be32(hdr, len);
    memcpy(hdr + 4, type, 4);
    if (fwrite(hdr, 1, 8, fp) != 8) return -1;
    if (len > 0 && fwrite(data, 1, len, fp) != len) return -1;
    uint32_t crc = crc32_update(0u, (const uint8_t *)type, 4);
    if (len > 0) crc = crc32_update(crc, data, len);
    uint8_t cb[4];
    put_be32(cb, crc);
    return (fwrite(cb, 1, 4, fp) == 4) ? 0 : -1;
}

typedef struct {
    FILE *fp;
    int width;
    int height;
    uint32_t adler_s1;
    uint32_t adler_s2;
    uint8_t *blk;
    size_t blk_cap;
    size_t blk_len;
    int zlib_hdr_written;
} PngStream;

static int png_stream_open(PngStream *ps, const char *path, int width, int height) {
    init_crc32();
    memset(ps, 0, sizeof(*ps));
    ps->fp = fopen(path, "wb");
    if (!ps->fp) return -1;
    ps->width = width;
    ps->height = height;
    ps->adler_s1 = 1u;
    ps->adler_s2 = 0u;
    ps->blk_cap = 60000; /* <= 65535 for stored DEFLATE block */
    ps->blk = (uint8_t *)malloc(ps->blk_cap);
    if (!ps->blk) { fclose(ps->fp); ps->fp = NULL; return -1; }

    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (fwrite(sig, 1, 8, ps->fp) != 8) { free(ps->blk); fclose(ps->fp); return -1; }

    uint8_t ihdr[13];
    put_be32(ihdr + 0, (uint32_t)width);
    put_be32(ihdr + 4, (uint32_t)height);
    ihdr[8] = 8;  /* bit depth */
    ihdr[9] = 2;  /* RGB */
    ihdr[10] = 0; /* deflate */
    ihdr[11] = 0; /* filter */
    ihdr[12] = 0; /* non-interlaced */
    if (png_write_chunk(ps->fp, "IHDR", ihdr, 13) != 0) {
        free(ps->blk); fclose(ps->fp); return -1;
    }
    return 0;
}

static int png_stream_flush_block(PngStream *ps, int is_final) {
    /* Each stored block is wrapped as its own IDAT chunk (valid PNG spec!) */
    size_t extra = ps->zlib_hdr_written ? 0 : 2;
    size_t trail = is_final ? 4 : 0;
    uint32_t idat_len = (uint32_t)(extra + 5 + ps->blk_len + trail);
    uint8_t *buf = (uint8_t *)malloc(idat_len);
    if (!buf) return -1;
    size_t pos = 0;
    if (!ps->zlib_hdr_written) {
        buf[pos++] = 0x78; /* CMF: deflate, 32K window */
        buf[pos++] = 0x01; /* FLG: FCHECK so (0x7801 % 31 == 0) */
        ps->zlib_hdr_written = 1;
    }
    uint16_t len16 = (uint16_t)ps->blk_len;
    uint16_t nlen16 = (uint16_t)(~len16);
    buf[pos++] = is_final ? 0x01 : 0x00; /* BFINAL, BTYPE=00 stored */
    buf[pos++] = (uint8_t)(len16 & 0xFFu);
    buf[pos++] = (uint8_t)((len16 >> 8) & 0xFFu);
    buf[pos++] = (uint8_t)(nlen16 & 0xFFu);
    buf[pos++] = (uint8_t)((nlen16 >> 8) & 0xFFu);
    if (ps->blk_len > 0) {
        memcpy(buf + pos, ps->blk, ps->blk_len);
        pos += ps->blk_len;
    }
    if (is_final) {
        uint32_t adler = (ps->adler_s2 << 16) | ps->adler_s1;
        put_be32(buf + pos, adler);
        pos += 4;
    }
    int rc = png_write_chunk(ps->fp, "IDAT", buf, (uint32_t)pos);
    free(buf);
    ps->blk_len = 0;
    return rc;
}

static int png_stream_push_bytes(PngStream *ps, const uint8_t *data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        ps->adler_s1 = (ps->adler_s1 + data[i]) % 65521u;
        ps->adler_s2 = (ps->adler_s2 + ps->adler_s1) % 65521u;
    }
    size_t off = 0;
    while (off < n) {
        size_t avail = ps->blk_cap - ps->blk_len;
        size_t take = (n - off < avail) ? (n - off) : avail;
        memcpy(ps->blk + ps->blk_len, data + off, take);
        ps->blk_len += take;
        off += take;
        if (ps->blk_len == ps->blk_cap) {
            if (png_stream_flush_block(ps, 0) != 0) return -1;
        }
    }
    return 0;
}

static int png_stream_write_rgb_row(PngStream *ps, const uint8_t *rgb_row) {
    uint8_t fbyte = 0;
    if (png_stream_push_bytes(ps, &fbyte, 1) != 0) return -1;
    return png_stream_push_bytes(ps, rgb_row, (size_t)ps->width * 3);
}

static int png_stream_close(PngStream *ps) {
    if (!ps->fp) return 0;
    int rc = png_stream_flush_block(ps, 1);
    if (rc == 0) rc = png_write_chunk(ps->fp, "IEND", NULL, 0);
    fflush(ps->fp);
#ifdef __linux__
    posix_fadvise(fileno(ps->fp), 0, 0, POSIX_FADV_DONTNEED);
#endif
    fclose(ps->fp);
    free(ps->blk);
    ps->fp = NULL;
    ps->blk = NULL;
    return rc;
}

/* =========================================================================
 * 12. Native CLI Calibration Loader (gc2053_iq.json OR lsc.bin) + pread I/O
 * ========================================================================= */

typedef struct {
    float lsc[4 * 289]; /* [R, Gr, Gb, B] normalized 17x17 */
    float ccm[9];
    float wb[3];
    int   has_lsc;
    int   has_ccm;
} IqParams;

static int parse_float_array_after(const char *start, const char *key, float *out, int count) {
    const char *p = strstr(start, key);
    if (!p) return 0;
    p = strchr(p, '[');
    if (!p) return 0;
    p++;
    for (int i = 0; i < count; ++i) {
        while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',')) p++;
        if (!*p || *p == ']') return 0;
        char *endp = NULL;
        double v = strtod(p, &endp);
        if (endp == p) return 0;
        out[i] = (float)v;
        p = endp;
    }
    return 1;
}

static void load_iq_or_lsc(const char *path, IqParams *iq) {
    memset(iq, 0, sizeof(*iq));
    memcpy(iq->ccm, DEFAULT_CCM, sizeof(DEFAULT_CCM));
    memcpy(iq->wb, DEFAULT_WB, sizeof(DEFAULT_WB));
    if (!path || strcmp(path, "-") == 0 || strcmp(path, "none") == 0) return;

    struct stat st;
    if (stat(path, &st) != 0 || st.st_size <= 0) return;

    /* Binary lsc.bin: 4*289*4 = 4624 bytes (or 4660 with 9-float CCM) */
    if (st.st_size == 4 * 289 * 4 || st.st_size == (4 * 289 + 9) * 4) {
        FILE *fp = fopen(path, "rb");
        if (!fp) return;
        if (fread(iq->lsc, sizeof(float), 4 * 289, fp) == 4 * 289) {
            iq->has_lsc = 1;
        }
        if (st.st_size == (4 * 289 + 9) * 4) {
            if (fread(iq->ccm, sizeof(float), 9, fp) == 9) iq->has_ccm = 1;
        }
        fclose(fp);
        return;
    }

    /* Otherwise parse Rockchip ISP32 gc2053_iq.json */
    if (st.st_size > 4 * 1024 * 1024) return;
    char *txt = (char *)malloc((size_t)st.st_size + 1);
    if (!txt) return;
    FILE *fp = fopen(path, "rb");
    if (!fp) { free(txt); return; }
    size_t nr = fread(txt, 1, (size_t)st.st_size, fp);
    fclose(fp);
    txt[nr] = '\0';

    const char *lsc_sec = strstr(txt, "\"1920x1080_D65_100\"");
    if (!lsc_sec) lsc_sec = strstr(txt, "\"lsc_samples_red\"");
    if (lsc_sec) {
        const char *keys[4] = {
            "\"lsc_samples_red\"", "\"lsc_samples_greenR\"",
            "\"lsc_samples_greenB\"", "\"lsc_samples_blue\""
        };
        int ok = 1;
        for (int p = 0; p < 4; ++p) {
            const char *kp = strstr(lsc_sec, keys[p]);
            if (!kp || !parse_float_array_after(kp, "\"uCoeff\"", iq->lsc + p * 289, 289)) {
                ok = 0;
                break;
            }
            float center = iq->lsc[p * 289 + 8 * 17 + 8] / 1024.0f;
            if (center < 1e-4f) center = 1.0f;
            for (int i = 0; i < 289; ++i) {
                iq->lsc[p * 289 + i] = (iq->lsc[p * 289 + i] / 1024.0f) / center;
            }
        }
        iq->has_lsc = ok;
    }

    const char *ccm_sec = strstr(txt, "\"D65_100\"");
    while (ccm_sec) {
        const char *cm = strstr(ccm_sec, "\"ccMatrix\"");
        if (cm && (cm - ccm_sec) < 300) {
            if (parse_float_array_after(cm, "\"ccMatrix\"", iq->ccm, 9)) {
                iq->has_ccm = 1;
                break;
            }
        }
        ccm_sec = strstr(ccm_sec + 9, "\"D65_100\"");
    }

    free(txt);
}

static int pread_exact(int fd, void *buf, size_t n, off_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, off + (off_t)got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int read_roi_u16_file(
    const char *path, int full_w, int full_h,
    int y0, int x0, int H, int W, float scale, float *out_f32
) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -1; }

    size_t roi_bytes = (size_t)H * (size_t)W * 2;
    size_t full_bytes = (size_t)full_w * (size_t)full_h * 2;
    int is_cropped = ((size_t)st.st_size == roi_bytes);
    int stride_w = is_cropped ? W : full_w;
    int base_y = is_cropped ? 0 : y0;
    int base_x = is_cropped ? 0 : x0;
    if (!is_cropped && (size_t)st.st_size < full_bytes) {
        close(fd);
        return -1;
    }

    uint16_t *row_buf = (uint16_t *)malloc((size_t)W * sizeof(uint16_t));
    if (!row_buf) { close(fd); return -2; }

    for (int y = 0; y < H; ++y) {
        off_t off = ((off_t)(base_y + y) * stride_w + base_x) * 2;
        if (pread_exact(fd, row_buf, (size_t)W * 2, off) != 0) {
            free(row_buf); close(fd); return -1;
        }
        float *dst = out_f32 + (size_t)y * W;
        for (int x = 0; x < W; ++x) dst[x] = (float)row_buf[x] * scale;
    }
    free(row_buf);
    close(fd);
    return 0;
}

static float *read_roi_f32_optional(const char *path, int full_w, int full_h, int y0, int x0, int H, int W) {
    if (!path || !path[0]) return NULL;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    size_t roi_bytes = (size_t)H * (size_t)W * 4;
    int is_cropped = ((size_t)st.st_size == roi_bytes);
    int stride_w = is_cropped ? W : full_w;
    int base_y = is_cropped ? 0 : y0;
    int base_x = is_cropped ? 0 : x0;

    float *buf = (float *)malloc(roi_bytes);
    if (!buf) { close(fd); return NULL; }
    for (int y = 0; y < H; ++y) {
        off_t off = ((off_t)(base_y + y) * stride_w + base_x) * 4;
        if (pread_exact(fd, buf + (size_t)y * W, (size_t)W * 4, off) != 0) {
            free(buf); close(fd); return NULL;
        }
    }
    close(fd);
    return buf;
}

static uint8_t *read_roi_u8_optional(const char *path, int full_w, int full_h, int y0, int x0, int H, int W) {
    if (!path || !path[0]) return NULL;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    size_t roi_bytes = (size_t)H * (size_t)W;
    int is_cropped = ((size_t)st.st_size == roi_bytes);
    int stride_w = is_cropped ? W : full_w;
    int base_y = is_cropped ? 0 : y0;
    int base_x = is_cropped ? 0 : x0;

    uint8_t *buf = (uint8_t *)malloc(roi_bytes);
    if (!buf) { close(fd); return NULL; }
    for (int y = 0; y < H; ++y) {
        off_t off = (off_t)(base_y + y) * stride_w + base_x;
        if (pread_exact(fd, buf + (size_t)y * W, (size_t)W, off) != 0) {
            free(buf); close(fd); return NULL;
        }
    }
    close(fd);
    return buf;
}

static void mkdir_p(const char *dir) {
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s", dir);
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0755);
            *p = '/';
        }
    }
    mkdir(tmp, 0755);
}

/* =========================================================================
 * 13. Low-RAM Tiled Strip Quick & HDR CLI Commands (< 8 MB even at 1080p!)
 * ========================================================================= */

static int cli_quick(
    const char *raw_path, int n_frames, const char *iq_path, const char *out_png,
    int y0, int y1, int x0, int x1,
    const char *dark100_path, const char *hot_path,
    float exp_scale, float shadow_lift
) {
    IqParams iq;
    load_iq_or_lsc(iq_path, &iq);
    if (y1 <= y0 || x1 <= x0) { y0 = 0; y1 = ASTRO_RAW_H; x0 = 0; x1 = ASTRO_RAW_W; }
    y0 = clampi((y0 / 2) * 2, 0, ASTRO_RAW_H - 4);
    x0 = clampi((x0 / 2) * 2, 0, ASTRO_RAW_W - 4);
    y1 = clampi(((y1 + 1) / 2) * 2, y0 + 4, ASTRO_RAW_H);
    x1 = clampi(((x1 + 1) / 2) * 2, x0 + 4, ASTRO_RAW_W);
    int H = y1 - y0, W = x1 - x0;
    float inv_n = 1.0f / (float)(n_frames > 0 ? n_frames : 1);

    const int strip_h = 128;
    const int halo = 4;
    float *b_strip = (float *)malloc((size_t)(strip_h + 2 * halo) * W * sizeof(float));
    float *rgb_row = (float *)malloc((size_t)W * 3 * sizeof(float));
    uint8_t *out_row = (uint8_t *)malloc((size_t)W * 3);
    if (!b_strip || !rgb_row || !out_row) { free(b_strip); free(rgb_row); free(out_row); return -2; }

    /* Pass 1: Auto-tone histogram over strips (if auto needed) */
    if (exp_scale <= 0.0f || shadow_lift < 0.0f) {
        FastHist fh_wb;
        fhist_init(&fh_wb, 0.0f, 2500.0f);
        for (int sy = 0; sy < H; sy += strip_h) {
            int sh = (sy + strip_h <= H) ? strip_h : (H - sy);
            int hy0 = clampi(y0 + sy - halo, 0, ASTRO_RAW_H - 1);
            int hy1 = clampi(y0 + sy + sh + halo, hy0 + 2, ASTRO_RAW_H);
            int bh = hy1 - hy0;
            if (read_roi_u16_file(raw_path, ASTRO_RAW_W, ASTRO_RAW_H, hy0, x0, bh, W, inv_n, b_strip) != 0) {
                free(b_strip); free(rgb_row); free(out_row); return -1;
            }
            float *dk = read_roi_f32_optional(dark100_path, ASTRO_RAW_W, ASTRO_RAW_H, hy0, x0, bh, W);
            uint8_t *ht = read_roi_u8_optional(hot_path, ASTRO_RAW_W, ASTRO_RAW_H, hy0, x0, bh, W);
            for (int y = 0; y < bh; ++y) {
                float *row = b_strip + (size_t)y * W;
                for (int x = 0; x < W; ++x) {
                    float v = row[x] - (dk ? dk[(size_t)y * W + x] : DEFAULT_BLC_ADU);
                    if (v < 0.0f) v = 0.0f;
                    row[x] = v * sample_lsc_17x17(iq.has_lsc ? iq.lsc : NULL, hy0 + y, x0 + x);
                }
            }
            inpaint_hot_pixels_roi(b_strip, ht, bh, W);
            free(dk); free(ht);

            int loc_start = (y0 + sy) - hy0;
            for (int y = 0; y < sh; y += 2) {
                demosaic_mhc_row(b_strip, bh, W, loc_start + y, hy0, x0, rgb_row);
                for (int x = 0; x < W; x += 2) {
                    float lw = 0.2126f * rgb_row[x * 3] * iq.wb[0] +
                               0.7152f * rgb_row[x * 3 + 1] * iq.wb[1] +
                               0.0722f * rgb_row[x * 3 + 2] * iq.wb[2];
                    fhist_add(&fh_wb, lw);
                }
            }
        }
        choose_auto_tone(fhist_percentile(&fh_wb, 0.992f), fhist_percentile(&fh_wb, 0.50f),
                         &exp_scale, &shadow_lift);
    }

    /* Pass 2: Stream PNG row-by-row (< 5 MB RAM even at full 1080p!) */
    PngStream ps;
    if (png_stream_open(&ps, out_png, W, H) != 0) {
        free(b_strip); free(rgb_row); free(out_row); return -3;
    }

    for (int sy = 0; sy < H; sy += strip_h) {
        int sh = (sy + strip_h <= H) ? strip_h : (H - sy);
        int hy0 = clampi(y0 + sy - halo, 0, ASTRO_RAW_H - 1);
        int hy1 = clampi(y0 + sy + sh + halo, hy0 + 2, ASTRO_RAW_H);
        int bh = hy1 - hy0;
        if (read_roi_u16_file(raw_path, ASTRO_RAW_W, ASTRO_RAW_H, hy0, x0, bh, W, inv_n, b_strip) != 0) {
            png_stream_close(&ps); free(b_strip); free(rgb_row); free(out_row); return -1;
        }
        float *dk = read_roi_f32_optional(dark100_path, ASTRO_RAW_W, ASTRO_RAW_H, hy0, x0, bh, W);
        uint8_t *ht = read_roi_u8_optional(hot_path, ASTRO_RAW_W, ASTRO_RAW_H, hy0, x0, bh, W);
        for (int y = 0; y < bh; ++y) {
            float *row = b_strip + (size_t)y * W;
            for (int x = 0; x < W; ++x) {
                float v = row[x] - (dk ? dk[(size_t)y * W + x] : DEFAULT_BLC_ADU);
                if (v < 0.0f) v = 0.0f;
                row[x] = v * sample_lsc_17x17(iq.has_lsc ? iq.lsc : NULL, hy0 + y, x0 + x);
            }
        }
        inpaint_hot_pixels_roi(b_strip, ht, bh, W);
        free(dk); free(ht);

        int loc_start = (y0 + sy) - hy0;
        for (int y = 0; y < sh; ++y) {
            demosaic_mhc_row(b_strip, bh, W, loc_start + y, hy0, x0, rgb_row);
            for (int x = 0; x < W; ++x) {
                float sr, sg, sb;
                linear_rgb_to_srgb3(rgb_row[x * 3], rgb_row[x * 3 + 1], rgb_row[x * 3 + 2],
                                    iq.ccm, iq.wb, exp_scale, shadow_lift, &sr, &sg, &sb);
                out_row[x * 3 + 0] = (uint8_t)clampf(sr * 255.0f + 0.5f, 0.0f, 255.0f);
                out_row[x * 3 + 1] = (uint8_t)clampf(sg * 255.0f + 0.5f, 0.0f, 255.0f);
                out_row[x * 3 + 2] = (uint8_t)clampf(sb * 255.0f + 0.5f, 0.0f, 255.0f);
            }
            png_stream_write_rgb_row(&ps, out_row);
        }
    }

    png_stream_close(&ps);
    free(b_strip); free(rgb_row); free(out_row);
    printf("{\"mode\":\"quick\",\"width\":%d,\"height\":%d,\"exp_scale\":%.3f,\"shadow_lift\":%.3f}\n",
           W, H, exp_scale, shadow_lift);
    return 0;
}

static int cli_hdr(
    const char *raw100_path, int n100, const char *raw400_path, int n400,
    const char *iq_path, const char *out_dir,
    int y0, int y1, int x0, int x1,
    const char *dark100_path, const char *dark400_path, const char *hot_path,
    float exp_scale, float shadow_lift
) {
    IqParams iq;
    load_iq_or_lsc(iq_path, &iq);
    mkdir_p(out_dir);
    if (y1 <= y0 || x1 <= x0) { y0 = 0; y1 = ASTRO_RAW_H; x0 = 0; x1 = ASTRO_RAW_W; }
    y0 = clampi((y0 / 2) * 2, 0, ASTRO_RAW_H - 4);
    x0 = clampi((x0 / 2) * 2, 0, ASTRO_RAW_W - 4);
    y1 = clampi(((y1 + 1) / 2) * 2, y0 + 4, ASTRO_RAW_H);
    x1 = clampi(((x1 + 1) / 2) * 2, x0 + 4, ASTRO_RAW_W);
    int H = y1 - y0, W = x1 - x0;
    float inv100 = 1.0f / (float)(n100 > 0 ? n100 : 1);
    float inv400 = 1.0f / (float)(n400 > 0 ? n400 : 1);

    const int strip_h = 128;
    const int halo = 4;
    size_t sb_max = (size_t)(strip_h + 2 * halo) * (size_t)W;
    float *r100 = (float *)malloc(sb_max * sizeof(float));
    float *r400 = (float *)malloc(sb_max * sizeof(float));
    float *phi = (float *)malloc(sb_max * sizeof(float));
    float *rgb_row = (float *)malloc((size_t)W * 3 * sizeof(float));
    uint8_t *row_rgb = (uint8_t *)malloc((size_t)W * 3);
    uint8_t *row_b = (uint8_t *)malloc((size_t)W * 3);
    uint8_t *row_r = (uint8_t *)malloc((size_t)W * 3);
    uint8_t *row_l = (uint8_t *)malloc((size_t)W * 3);
    if (!r100 || !r400 || !phi || !rgb_row || !row_rgb || !row_b || !row_r || !row_l) {
        free(r100); free(r400); free(phi); free(rgb_row);
        free(row_rgb); free(row_b); free(row_r); free(row_l);
        return -2;
    }

    /* Pass 1: Gather auto-tone + spectral percentiles + Tenengrad */
    FastHist fh_wb, fh_b, fh_r, fh_g, fh_rat, fh_luma;
    fhist_init(&fh_wb, 0.0f, 2500.0f);
    fhist_init(&fh_b, 0.0f, 2500.0f);
    fhist_init(&fh_r, 0.0f, 2500.0f);
    fhist_init(&fh_g, 0.0f, 2500.0f);
    fhist_init(&fh_rat, -3.0f, 3.0f);
    fhist_init(&fh_luma, 0.0f, 2500.0f);
    double ten_acc = 0.0; uint64_t ten_cnt = 0;

    for (int sy = 0; sy < H; sy += strip_h) {
        int sh = (sy + strip_h <= H) ? strip_h : (H - sy);
        int hy0 = clampi(y0 + sy - halo, 0, ASTRO_RAW_H - 1);
        int hy1 = clampi(y0 + sy + sh + halo, hy0 + 2, ASTRO_RAW_H);
        int bh = hy1 - hy0;
        if (read_roi_u16_file(raw100_path, ASTRO_RAW_W, ASTRO_RAW_H, hy0, x0, bh, W, inv100, r100) != 0 ||
            read_roi_u16_file(raw400_path, ASTRO_RAW_W, ASTRO_RAW_H, hy0, x0, bh, W, inv400, r400) != 0) {
            goto hdr_fail;
        }
        float *d100 = read_roi_f32_optional(dark100_path, ASTRO_RAW_W, ASTRO_RAW_H, hy0, x0, bh, W);
        float *d400 = read_roi_f32_optional(dark400_path, ASTRO_RAW_W, ASTRO_RAW_H, hy0, x0, bh, W);
        uint8_t *ht = read_roi_u8_optional(hot_path, ASTRO_RAW_W, ASTRO_RAW_H, hy0, x0, bh, W);
        fuse_mvue_hdr_roi(r100, n100, r400, n400, d100, d400, ht,
                          iq.has_lsc ? iq.lsc : NULL, bh, W, hy0, x0, phi, NULL, NULL);
        inpaint_hot_pixels_roi(phi, ht, bh, W);
        free(d100); free(d400); free(ht);

        int loc_start = (y0 + sy) - hy0;
        for (int y = 0; y < sh; y += 2) {
            demosaic_mhc_row(phi, bh, W, loc_start + y, hy0, x0, rgb_row);
            for (int x = 0; x < W; x += 2) {
                float r = rgb_row[x * 3], g = rgb_row[x * 3 + 1], b = rgb_row[x * 3 + 2];
                float rw = r * iq.wb[0], gw = g * iq.wb[1], bw = b * iq.wb[2];
                fhist_add(&fh_wb, 0.2126f * rw + 0.7152f * gw + 0.0722f * bw);
                fhist_add(&fh_r, rw); fhist_add(&fh_g, gw); fhist_add(&fh_b, bw);
                fhist_add(&fh_luma, 0.25f * r + 0.50f * g + 0.25f * b);
                fhist_add(&fh_rat, logf((bw + 2.0f) / (rw + 2.0f)));
            }
            /* Gr Sobel Tenengrad estimate */
            int ly = loc_start + y;
            if (ly >= 2 && ly + 2 < bh) {
                for (int x = 2; x < W - 2; x += 2) {
                    float gx = phi[(size_t)ly * W + x + 2] - phi[(size_t)ly * W + x - 2];
                    float gy = phi[(size_t)(ly + 2) * W + x] - phi[(size_t)(ly - 2) * W + x];
                    ten_acc += (double)(gx * gx + gy * gy);
                    ten_cnt++;
                }
            }
        }
    }

    choose_auto_tone(fhist_percentile(&fh_wb, 0.992f), fhist_percentile(&fh_wb, 0.50f),
                     &exp_scale, &shadow_lift);
    float b_p995 = fhist_percentile(&fh_b, 0.995f) + 1e-3f;
    float r_p995 = fhist_percentile(&fh_r, 0.995f) + 1e-3f;
    float eps_br = fhist_percentile(&fh_g, 0.05f) * 0.5f;
    if (eps_br < 2.0f) eps_br = 2.0f;
    float lo_rat = fhist_percentile(&fh_rat, 0.02f);
    float hi_rat = fhist_percentile(&fh_rat, 0.985f);
    if (hi_rat - lo_rat < 1e-3f) hi_rat = lo_rat + 1e-3f;

    /* Pass 2: Stream all 4 PNGs simultaneously! */
    char p_lat[512], p_b[512], p_r[512], p_l[512], p_m[512];
    snprintf(p_lat, sizeof(p_lat), "%s/latest.png", out_dir);
    snprintf(p_b, sizeof(p_b), "%s/blue_xray.png", out_dir);
    snprintf(p_r, sizeof(p_r), "%s/red_skin.png", out_dir);
    snprintf(p_l, sizeof(p_l), "%s/log_br.png", out_dir);
    snprintf(p_m, sizeof(p_m), "%s/metrics.json", out_dir);

    PngStream ps_lat, ps_b, ps_r, ps_l;
    if (png_stream_open(&ps_lat, p_lat, W, H) != 0 ||
        png_stream_open(&ps_b, p_b, W, H) != 0 ||
        png_stream_open(&ps_r, p_r, W, H) != 0 ||
        png_stream_open(&ps_l, p_l, W, H) != 0) {
        goto hdr_fail;
    }

    for (int sy = 0; sy < H; sy += strip_h) {
        int sh = (sy + strip_h <= H) ? strip_h : (H - sy);
        int hy0 = clampi(y0 + sy - halo, 0, ASTRO_RAW_H - 1);
        int hy1 = clampi(y0 + sy + sh + halo, hy0 + 2, ASTRO_RAW_H);
        int bh = hy1 - hy0;
        if (read_roi_u16_file(raw100_path, ASTRO_RAW_W, ASTRO_RAW_H, hy0, x0, bh, W, inv100, r100) != 0 ||
            read_roi_u16_file(raw400_path, ASTRO_RAW_W, ASTRO_RAW_H, hy0, x0, bh, W, inv400, r400) != 0) {
            break;
        }
        float *d100 = read_roi_f32_optional(dark100_path, ASTRO_RAW_W, ASTRO_RAW_H, hy0, x0, bh, W);
        float *d400 = read_roi_f32_optional(dark400_path, ASTRO_RAW_W, ASTRO_RAW_H, hy0, x0, bh, W);
        uint8_t *ht = read_roi_u8_optional(hot_path, ASTRO_RAW_W, ASTRO_RAW_H, hy0, x0, bh, W);
        fuse_mvue_hdr_roi(r100, n100, r400, n400, d100, d400, ht,
                          iq.has_lsc ? iq.lsc : NULL, bh, W, hy0, x0, phi, NULL, NULL);
        inpaint_hot_pixels_roi(phi, ht, bh, W);
        free(d100); free(d400); free(ht);

        int loc_start = (y0 + sy) - hy0;
        for (int y = 0; y < sh; ++y) {
            demosaic_mhc_row(phi, bh, W, loc_start + y, hy0, x0, rgb_row);
            for (int x = 0; x < W; ++x) {
                float r = rgb_row[x * 3], g = rgb_row[x * 3 + 1], b = rgb_row[x * 3 + 2];
                float sr, sg, sb;
                linear_rgb_to_srgb3(r, g, b, iq.ccm, iq.wb, exp_scale, shadow_lift, &sr, &sg, &sb);
                row_rgb[x * 3 + 0] = (uint8_t)clampf(sr * 255.0f + 0.5f, 0.0f, 255.0f);
                row_rgb[x * 3 + 1] = (uint8_t)clampf(sg * 255.0f + 0.5f, 0.0f, 255.0f);
                row_rgb[x * 3 + 2] = (uint8_t)clampf(sb * 255.0f + 0.5f, 0.0f, 255.0f);

                uint8_t ub = (uint8_t)clampf(powf(clampf((b * iq.wb[2]) / b_p995, 0.0f, 1.0f), 1.0f / 2.2f) * 255.0f + 0.5f, 0.0f, 255.0f);
                row_b[x * 3 + 0] = ub; row_b[x * 3 + 1] = ub; row_b[x * 3 + 2] = ub;

                uint8_t ur = (uint8_t)clampf(powf(clampf((r * iq.wb[0]) / r_p995, 0.0f, 1.0f), 1.0f / 2.2f) * 255.0f + 0.5f, 0.0f, 255.0f);
                row_r[x * 3 + 0] = ur; row_r[x * 3 + 1] = ur; row_r[x * 3 + 2] = ur;

                float rat = logf((b * iq.wb[2] + eps_br) / (r * iq.wb[0] + eps_br));
                colormap_turbo((rat - lo_rat) / (hi_rat - lo_rat), &row_l[x * 3 + 0], &row_l[x * 3 + 1], &row_l[x * 3 + 2]);
            }
            png_stream_write_rgb_row(&ps_lat, row_rgb);
            png_stream_write_rgb_row(&ps_b, row_b);
            png_stream_write_rgb_row(&ps_r, row_r);
            png_stream_write_rgb_row(&ps_l, row_l);
        }
    }

    png_stream_close(&ps_lat);
    png_stream_close(&ps_b);
    png_stream_close(&ps_r);
    png_stream_close(&ps_l);

    FILE *mf = fopen(p_m, "w");
    if (mf) {
        fprintf(mf,
            "{\n"
            "  \"mode\": \"live_hdr\",\n"
            "  \"roi\": [%d, %d, %d, %d],\n"
            "  \"width\": %d,\n"
            "  \"height\": %d,\n"
            "  \"n_100\": %d,\n"
            "  \"n_400\": %d,\n"
            "  \"exp_scale\": %.3f,\n"
            "  \"shadow_lift\": %.3f,\n"
            "  \"tenengrad_gr\": %.2f,\n"
            "  \"peak_p999_dn\": %.2f\n"
            "}\n",
            y0, y1, x0, x1, W, H, n100, n400, exp_scale, shadow_lift,
            (ten_cnt > 0) ? (ten_acc / (double)ten_cnt) : 0.0,
            fhist_percentile(&fh_luma, 0.999f));
        fclose(mf);
    }

    free(r100); free(r400); free(phi); free(rgb_row);
    free(row_rgb); free(row_b); free(row_r); free(row_l);
    return 0;

hdr_fail:
    free(r100); free(r400); free(phi); free(rgb_row);
    free(row_rgb); free(row_b); free(row_r); free(row_l);
    return -1;
}

/* =========================================================================
 * 14. Low-RAM Disk-Streamed Studio 4x CLI Command (< 16 MB Peak RAM!)
 * ========================================================================= */

typedef struct {
    const char *stack_dir;
    int y0, x0, H, W;
    float inv100, inv400;
} DiskStackCtx;

static int disk_stack_fetch(void *vctx, int k, float *out_r100, float *out_r400) {
    DiskStackCtx *c = (DiskStackCtx *)vctx;
    char p100[512], p400[512];
    snprintf(p100, sizeof(p100), "%s/level_%d_100.bin", c->stack_dir, k);
    snprintf(p400, sizeof(p400), "%s/level_%d_400.bin", c->stack_dir, k);
    if (read_roi_u16_file(p100, ASTRO_RAW_W, ASTRO_RAW_H, c->y0, c->x0, c->H, c->W, c->inv100, out_r100) != 0) return -1;
    if (read_roi_u16_file(p400, ASTRO_RAW_W, ASTRO_RAW_H, c->y0, c->x0, c->H, c->W, c->inv400, out_r400) != 0) return -1;
    return 0;
}

static void wisp_png_row_cb(void *ctx, const uint8_t *rgb_row, int width) {
    (void)width;
    png_stream_write_rgb_row((PngStream *)ctx, rgb_row);
}

static void studio_stream_emit_pngs(
    void *emit_ctx,
    const uint16_t *hr_r, float s_r,
    const uint16_t *hr_g, float s_g,
    const uint16_t *hr_b, float s_b,
    const float *tau_sum_nat, const float *coh_half,
    float *scratch_a, float *scratch_b,
    int H_nat, int W_nat,
    const float *ccm, const float *wb,
    float exp_s, float sh_l,
    float *out_peak_wisp, float *out_area5_wisp
) {
    const char *out_dir = (const char *)emit_ctx;
    int H_hr = H_nat * ASTRO_SCALE_Y;
    int W_hr = W_nat * ASTRO_SCALE_X;
    size_t n_hr = (size_t)H_hr * (size_t)W_hr;

    FastHist fh_b, fh_r, fh_g, fh_rat;
    fhist_init(&fh_b, 0.0f, 2500.0f);
    fhist_init(&fh_r, 0.0f, 2500.0f);
    fhist_init(&fh_g, 0.0f, 2500.0f);
    fhist_init(&fh_rat, -3.0f, 3.0f);
    for (size_t i = 0; i < n_hr; i += 4) {
        fhist_add(&fh_r, hr_r[i] * s_r * wb[0]);
        fhist_add(&fh_g, hr_g[i] * s_g * wb[1]);
        fhist_add(&fh_b, hr_b[i] * s_b * wb[2]);
    }
    float b_p995 = fhist_percentile(&fh_b, 0.995f) + 1e-3f;
    float r_p995 = fhist_percentile(&fh_r, 0.995f) + 1e-3f;
    float eps_br = fhist_percentile(&fh_g, 0.05f) * 0.5f;
    if (eps_br < 2.0f) eps_br = 2.0f;
    for (size_t i = 0; i < n_hr; i += 4) {
        float rw = hr_r[i] * s_r * wb[0];
        float bw = hr_b[i] * s_b * wb[2];
        fhist_add(&fh_rat, logf((bw + eps_br) / (rw + eps_br)));
    }
    float lo_rat = fhist_percentile(&fh_rat, 0.02f);
    float hi_rat = fhist_percentile(&fh_rat, 0.985f);
    if (hi_rat - lo_rat < 1e-3f) hi_rat = lo_rat + 1e-3f;

    char p_lat[512], p_b[512], p_r[512], p_l[512], p_w[512];
    snprintf(p_lat, sizeof(p_lat), "%s/latest.png", out_dir);
    snprintf(p_b, sizeof(p_b), "%s/blue_xray.png", out_dir);
    snprintf(p_r, sizeof(p_r), "%s/red_skin.png", out_dir);
    snprintf(p_l, sizeof(p_l), "%s/log_br.png", out_dir);
    snprintf(p_w, sizeof(p_w), "%s/wisp_sigma.png", out_dir);

    PngStream ps_lat, ps_b, ps_r, ps_l;
    uint8_t *row_rgb = (uint8_t *)malloc((size_t)W_hr * 3);
    uint8_t *row_b = (uint8_t *)malloc((size_t)W_hr * 3);
    uint8_t *row_r = (uint8_t *)malloc((size_t)W_hr * 3);
    uint8_t *row_l = (uint8_t *)malloc((size_t)W_hr * 3);
    if (row_rgb && row_b && row_r && row_l &&
        png_stream_open(&ps_lat, p_lat, W_hr, H_hr) == 0 &&
        png_stream_open(&ps_b, p_b, W_hr, H_hr) == 0 &&
        png_stream_open(&ps_r, p_r, W_hr, H_hr) == 0 &&
        png_stream_open(&ps_l, p_l, W_hr, H_hr) == 0) {
        for (int y = 0; y < H_hr; ++y) {
            size_t ro = (size_t)y * W_hr;
            for (int x = 0; x < W_hr; ++x) {
                float r = hr_r[ro + x] * s_r;
                float g = hr_g[ro + x] * s_g;
                float b = hr_b[ro + x] * s_b;
                float sr, sg, sb;
                linear_rgb_to_srgb3(r, g, b, ccm, wb, exp_s, sh_l, &sr, &sg, &sb);
                row_rgb[x * 3 + 0] = (uint8_t)clampf(sr * 255.0f + 0.5f, 0.0f, 255.0f);
                row_rgb[x * 3 + 1] = (uint8_t)clampf(sg * 255.0f + 0.5f, 0.0f, 255.0f);
                row_rgb[x * 3 + 2] = (uint8_t)clampf(sb * 255.0f + 0.5f, 0.0f, 255.0f);

                uint8_t ub = (uint8_t)clampf(powf(clampf((b * wb[2]) / b_p995, 0.0f, 1.0f), 1.0f / 2.2f) * 255.0f + 0.5f, 0.0f, 255.0f);
                row_b[x * 3 + 0] = ub; row_b[x * 3 + 1] = ub; row_b[x * 3 + 2] = ub;

                uint8_t ur = (uint8_t)clampf(powf(clampf((r * wb[0]) / r_p995, 0.0f, 1.0f), 1.0f / 2.2f) * 255.0f + 0.5f, 0.0f, 255.0f);
                row_r[x * 3 + 0] = ur; row_r[x * 3 + 1] = ur; row_r[x * 3 + 2] = ur;

                float rat = logf((b * wb[2] + eps_br) / (r * wb[0] + eps_br));
                colormap_turbo((rat - lo_rat) / (hi_rat - lo_rat), &row_l[x * 3 + 0], &row_l[x * 3 + 1], &row_l[x * 3 + 2]);
            }
            png_stream_write_rgb_row(&ps_lat, row_rgb);
            png_stream_write_rgb_row(&ps_b, row_b);
            png_stream_write_rgb_row(&ps_r, row_r);
            png_stream_write_rgb_row(&ps_l, row_l);
        }
        png_stream_close(&ps_lat);
        png_stream_close(&ps_b);
        png_stream_close(&ps_r);
        png_stream_close(&ps_l);
    }
    free(row_rgb); free(row_b); free(row_r); free(row_l);

    /* Now compute GLRT Wisp sigma-map reusing scratch_a/scratch_b and stream wisp_sigma.png! */
    PngStream ps_w;
    if (png_stream_open(&ps_w, p_w, W_hr, H_hr) == 0) {
        compute_glrt_wisp_map(hr_r, s_r, hr_g, s_g, hr_b, s_b, H_nat, W_nat,
                              tau_sum_nat, coh_half, wb, scratch_a, scratch_b, NULL,
                              wisp_png_row_cb, &ps_w,
                              out_peak_wisp, out_area5_wisp);
        png_stream_close(&ps_w);
    }
}

static int cli_studio(
    const char *stack_dir, int n_levels, int n100, int n400,
    const char *iq_path, const char *out_dir,
    int y0, int y1, int x0, int x1,
    const char *dark100_path, const char *dark400_path, const char *hot_path,
    float exp_scale, float shadow_lift, int rltv_iters, float z_step_mm
) {
    IqParams iq;
    load_iq_or_lsc(iq_path, &iq);
    mkdir_p(out_dir);

    y0 = clampi((y0 / 2) * 2, 0, ASTRO_RAW_H - 16);
    x0 = clampi((x0 / 2) * 2, 0, ASTRO_RAW_W - 16);
    y1 = clampi(((y1 + 1) / 2) * 2, y0 + 16, ASTRO_RAW_H);
    x1 = clampi(((x1 + 1) / 2) * 2, x0 + 16, ASTRO_RAW_W);
    int H = y1 - y0, W = x1 - x0;

    float z_levels[128];
    if (n_levels > 128) n_levels = 128;
    for (int k = 0; k < n_levels; ++k) z_levels[k] = (float)k * z_step_mm;

    /* Load optional z_levels.txt from stack_dir if present */
    char zpath[512];
    snprintf(zpath, sizeof(zpath), "%s/z_levels.txt", stack_dir);
    FILE *zf = fopen(zpath, "r");
    if (zf) {
        for (int k = 0; k < n_levels; ++k) {
            if (fscanf(zf, "%f", &z_levels[k]) != 1) break;
        }
        fclose(zf);
    }

    /* Auto-discover master_dark_{100,400}.bin and hot_mask.bin inside stack_dir if not passed */
    char d100_auto[512], d400_auto[512], hot_auto[512];
    if (!dark100_path || !dark100_path[0]) {
        snprintf(d100_auto, sizeof(d100_auto), "%s/master_dark_100.bin", stack_dir);
        dark100_path = d100_auto;
    }
    if (!dark400_path || !dark400_path[0]) {
        snprintf(d400_auto, sizeof(d400_auto), "%s/master_dark_400.bin", stack_dir);
        dark400_path = d400_auto;
    }
    if (!hot_path || !hot_path[0]) {
        snprintf(hot_auto, sizeof(hot_auto), "%s/hot_mask.bin", stack_dir);
        hot_path = hot_auto;
    }

    float *d100_roi = read_roi_f32_optional(dark100_path, ASTRO_RAW_W, ASTRO_RAW_H, y0, x0, H, W);
    float *d400_roi = read_roi_f32_optional(dark400_path, ASTRO_RAW_W, ASTRO_RAW_H, y0, x0, H, W);
    uint8_t *hot_roi = read_roi_u8_optional(hot_path, ASTRO_RAW_W, ASTRO_RAW_H, y0, x0, H, W);

    DiskStackCtx dctx;
    dctx.stack_dir = stack_dir;
    dctx.y0 = y0; dctx.x0 = x0; dctx.H = H; dctx.W = W;
    dctx.inv100 = 1.0f / (float)(n100 > 0 ? n100 : 1);
    dctx.inv400 = 1.0f / (float)(n400 > 0 ? n400 : 1);

    float metrics[16];
    memset(metrics, 0, sizeof(metrics));
    int rc = core_process_studio_4x_stream(
        n_levels, disk_stack_fetch, &dctx, n100, n400, z_levels,
        d100_roi, d400_roi, hot_roi,
        iq.has_lsc ? iq.lsc : NULL, iq.ccm, iq.wb,
        H, W, y0, x0, exp_scale, shadow_lift, rltv_iters,
        NULL, NULL, NULL, NULL, NULL, NULL, metrics,
        studio_stream_emit_pngs, (void *)out_dir
    );

    free(d100_roi); free(d400_roi); free(hot_roi);
    if (rc != 0) return rc;

    char p_m[512];
    snprintf(p_m, sizeof(p_m), "%s/metrics.json", out_dir);
    FILE *mf = fopen(p_m, "w");
    if (mf) {
        fprintf(mf,
            "{\n"
            "  \"mode\": \"studio_4x\",\n"
            "  \"roi\": [%d, %d, %d, %d],\n"
            "  \"native_size\": [%d, %d],\n"
            "  \"output_size\": [%d, %d],\n"
            "  \"n_levels\": %d,\n"
            "  \"tenengrad_score\": %.2f,\n"
            "  \"shadow_noise_sigma_dn\": %.4f,\n"
            "  \"shadow_median_dn\": %.3f,\n"
            "  \"black_crush_pct\": %.2f,\n"
            "  \"peak_p999_dn\": %.2f,\n"
            "  \"dynamic_range_stops\": %.2f,\n"
            "  \"exp_scale\": %.3f,\n"
            "  \"shadow_lift\": %.3f,\n"
            "  \"warp_u_px_per_mm\": %.4f,\n"
            "  \"warp_v_px_per_mm\": %.4f,\n"
            "  \"warp_valid_tiles\": %d,\n"
            "  \"wisp_peak_sigma\": %.2f,\n"
            "  \"wisp_area_5sigma_pct\": %.3f,\n"
            "  \"nan_count\": %d\n"
            "}\n",
            y0, y1, x0, x1, W, H, (int)metrics[13], (int)metrics[14], n_levels,
            metrics[0], metrics[1], metrics[2], metrics[3], metrics[4], metrics[5],
            metrics[6], metrics[7], metrics[8], metrics[9], (int)metrics[10],
            metrics[11], metrics[12], (int)metrics[15]);
        fclose(mf);
    }
    return 0;
}

static void print_usage(void) {
    fprintf(stderr,
        "astroscan_u1_arm64 — Pure-C23 FTLC AstroScan Physics Engine\n"
        "Usage:\n"
        "  quick  <raw100_u16.bin> <n_frames> <iq.json|lsc.bin|none> <out.png> [y0 y1 x0 x1] [opts]\n"
        "  hdr    <raw100_u16.bin> <n100> <raw400_u16.bin> <n400> <iq.json|lsc.bin|none> <out_dir> [y0 y1 x0 x1] [opts]\n"
        "  studio <stack_dir> <n_levels> <n100> <n400> <iq.json|lsc.bin|none> <out_dir> <y0> <y1> <x0> <x1> [opts]\n"
        "Options (append anywhere after positional args):\n"
        "  --dark100 <path>  --dark400 <path>  --hot <path>\n"
        "  --exp <float>     --shadow <float>  --iters <int>  --zstep <float>\n"
    );
}

static void maybe_log_vmhwm(void) {
#ifdef __linux__
    if (!getenv("ASTRO_LOG_MEM")) return;
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6) == 0 || strncmp(line, "VmRSS:", 6) == 0) {
            fprintf(stderr, "%s", line);
        }
    }
    fclose(f);
#endif
}

int main(int argc, char **argv) {
    if (argc < 2) { print_usage(); return 1; }

    /* Extract optional --flags from argv while preserving positional args */
    const char *pos[16];
    int npos = 0;
    const char *dark100 = NULL, *dark400 = NULL, *hot = NULL;
    float exp_s = -1.0f, sh_l = -1.0f, z_step = 0.04f;
    int rltv_iters = 14;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--dark100") == 0 && i + 1 < argc) { dark100 = argv[++i]; }
        else if (strcmp(argv[i], "--dark400") == 0 && i + 1 < argc) { dark400 = argv[++i]; }
        else if (strcmp(argv[i], "--hot") == 0 && i + 1 < argc) { hot = argv[++i]; }
        else if (strcmp(argv[i], "--exp") == 0 && i + 1 < argc) { exp_s = (float)atof(argv[++i]); }
        else if (strcmp(argv[i], "--shadow") == 0 && i + 1 < argc) { sh_l = (float)atof(argv[++i]); }
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) { rltv_iters = atoi(argv[++i]); }
        else if (strcmp(argv[i], "--zstep") == 0 && i + 1 < argc) { z_step = (float)atof(argv[++i]); }
        else if (npos < 16) { pos[npos++] = argv[i]; }
    }

    if (npos < 1) { print_usage(); return 1; }

    int rc = 1;
    if (strcmp(pos[0], "quick") == 0) {
        if (npos < 5) { print_usage(); return 1; }
        int y0 = 0, y1 = 0, x0 = 0, x1 = 0;
        if (npos >= 9) { y0 = atoi(pos[5]); y1 = atoi(pos[6]); x0 = atoi(pos[7]); x1 = atoi(pos[8]); }
        rc = cli_quick(pos[1], atoi(pos[2]), pos[3], pos[4], y0, y1, x0, x1,
                       dark100, hot, exp_s, sh_l);
    } else if (strcmp(pos[0], "hdr") == 0) {
        if (npos < 7) { print_usage(); return 1; }
        int y0 = 0, y1 = 0, x0 = 0, x1 = 0;
        if (npos >= 11) { y0 = atoi(pos[7]); y1 = atoi(pos[8]); x0 = atoi(pos[9]); x1 = atoi(pos[10]); }
        rc = cli_hdr(pos[1], atoi(pos[2]), pos[3], atoi(pos[4]), pos[5], pos[6],
                     y0, y1, x0, x1, dark100, dark400, hot, exp_s, sh_l);
    } else if (strcmp(pos[0], "studio") == 0) {
        if (npos < 11) { print_usage(); return 1; }
        rc = cli_studio(pos[1], atoi(pos[2]), atoi(pos[3]), atoi(pos[4]),
                        pos[5], pos[6], atoi(pos[7]), atoi(pos[8]), atoi(pos[9]), atoi(pos[10]),
                        dark100, dark400, hot, exp_s, sh_l, rltv_iters, z_step);
    } else {
        print_usage();
        return 1;
    }
    maybe_log_vmhwm();
    return rc;
}

#endif /* __wasm__ */
