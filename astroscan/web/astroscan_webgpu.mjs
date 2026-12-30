/**
 * Snapmaker U1 AstroScan — Pure Browser WebGPU Compute (WGSL) Studio Engine.
 *
 * ZERO PyTorch, ZERO Python server required, ZERO external CDN dependencies!
 * Runs directly in any WebGPU-capable browser (macOS Metal, Windows D3D12/Vulkan,
 * Linux Vulkan) using pure first-principles GC2053 10-bit Linear RAW physics:
 *
 *   - Pipeline 1 (`runLiveQuickWebGPU`, < 20 ms):
 *       Master Dark + hot-pixel 4-neighbor inpaint + 17x17 LSC +
 *       Malvar-He-Cutler 5x5 GRBG demosaic + WB + D65 CCM + filmic sRGB
 *       -> ImageData + Uint16Array RGB16 + physical quality metrics.
 *   - Pipeline 2 (`runLiveHdrWebGPU`, < 35 ms):
 *       GC2053 3x3 max-dilated 400ms charge-blooming guard (890..955 ADU) +
 *       100ms hard-clip knee (1012..1019.5 ADU) + Poisson-Gaussian MVUE 15-Stop HDR +
 *       Blue Subsurface X-Ray + Red Outer Skin + log(B/R) Turbo heatmap.
 *   - Pipeline 3 (`runStudioAstroWebGPU`, 2-Stage Progressive):
 *       Stage A (< 0.25 s): Bayer-Domain Anisotropic Drizzle (4x-V x 2x-H) +
 *         10-iter Clamped RL-TV -> immediate `onPreviewReady(imageData)`.
 *       Stage B (~2-6 s): Hybrid C3 + A3 Co-Champion in WGSL Compute —
 *         separable analytic erf PSF (sigma_y=0.722, sigma_x=0.618 px + boxcar),
 *         spatially-varying Z-warp gather, GRBG Bayer mask, low-freq smooth B_static
 *         dock de-ghosting, Weber-log Farsiu BTV (luma + R-G/B-G chroma), Adam step,
 *         and projected positivity max(x, 1e-4) (0% black crush) across 55 iterations.
 *       Stage C: Synchronized Champion RGB, A2 Instant, Blue X-Ray, Red Skin,
 *         log(B/R) Glare-Free, 8-Orientation GLRT Wisp sigma-Map, and RGB16!
 */

import {
  RAW_W,
  RAW_H,
  SCALE_Y,
  SCALE_X,
  DEFAULT_WB_GAINS,
  DEFAULT_NOISE,
  BLOOM_400_LO_ADU,
  BLOOM_400_HI_ADU,
  SAT_100_LO_ADU,
  SAT_100_HI_ADU,
  normalizeRoi,
  getBayerOffsets,
  makeImageData,
  parseAstroScanStream,
  parseFactoryIQ,
  buildDefaultCalibration,
  computeAmbientCancelledMasterDarkJS,
  BrowserCalStore,
  encodePng16,
  encodePng8,
  estimateWbGains,
  autoToneParamsFromBayer,
  autoToneParamsFromRgbPlanar,
  makeExactPsf1D,
  computeQualityMetrics,
  estimateZWarpAffineJS,
  estimateMotionAlphaPriorJS,
} from './astroscan_stream.mjs';

export {
  RAW_W,
  RAW_H,
  SCALE_Y,
  SCALE_X,
  parseAstroScanStream,
  parseFactoryIQ,
  BrowserCalStore,
  encodePng16,
  encodePng8,
  computeAmbientCancelledMasterDarkJS,
};

// ============================================================================
// 1. WGSL Compute Shader Suite (15 Physics-First Kernels)
// ============================================================================

export const WGSL_SHADERS = {
  /**
   * 1. Unpack lossless uint16 Bayer sum -> mean ADU, subtract Master Dark, apply 17x17 LSC.
   *    Outputs both `raw_adu` (pre-dark, for bloom/clip guards) and `bayer_lin` (LSC linear DN).
   */
  preprocessBayer: /* wgsl */ `
    struct Params {
      dims: vec4<u32>,    // x=w, y=h, z=clamp_neg (0|1), w=unused
      scalars: vec4<f32>, // x=inv_n_frames, y=inv_t_ratio, z=0, w=0
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> raw_u16_packed: array<u32>;
    @group(0) @binding(2) var<storage, read> dark_map: array<f32>;
    @group(0) @binding(3) var<storage, read> lsc_map: array<f32>;
    @group(0) @binding(4) var<storage, read_write> out_raw_adu: array<f32>;
    @group(0) @binding(5) var<storage, read_write> out_lin: array<f32>;

    fn read_u16(idx: u32) -> f32 {
      let word = raw_u16_packed[idx >> 1u];
      let val = select(word & 0xffffu, word >> 16u, (idx & 1u) != 0u);
      return f32(val);
    }

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let w = u.dims.x;
      let h = u.dims.y;
      if (gid.x >= w || gid.y >= h) { return; }
      let idx = gid.y * w + gid.x;
      let raw_adu = read_u16(idx) * u.scalars.x;
      let sig = (raw_adu - dark_map[idx]) * u.scalars.y;
      var lin = sig * lsc_map[idx];
      if (u.dims.z != 0u) {
        lin = max(lin, 0.0);
      }
      out_raw_adu[idx] = raw_adu;
      out_lin[idx] = lin;
    }
  `,

  /**
   * 2. Hot-pixel 4-neighbor same-Bayer-channel median/average inpaint.
   */
  inpaintHotPixels: /* wgsl */ `
    struct Params {
      dims: vec4<u32>, // x=w, y=h
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> src: array<f32>;
    @group(0) @binding(2) var<storage, read> hot_u8_packed: array<u32>;
    @group(0) @binding(3) var<storage, read_write> dst: array<f32>;

    fn is_hot(idx: u32) -> bool {
      let word = hot_u8_packed[idx >> 2u];
      let shift = (idx & 3u) * 8u;
      return ((word >> shift) & 0xffu) != 0u;
    }

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let w = u.dims.x;
      let h = u.dims.y;
      if (gid.x >= w || gid.y >= h) { return; }
      let x = i32(gid.x);
      let y = i32(gid.y);
      let idx = gid.y * w + gid.x;
      if (!is_hot(idx)) {
        dst[idx] = src[idx];
        return;
      }
      let xm = u32(max(0, x - 2));
      let xp = u32(min(i32(w) - 1, x + 2));
      let ym = u32(max(0, y - 2));
      let yp = u32(min(i32(h) - 1, y + 2));
      let a = src[ym * w + gid.x];
      let b = src[yp * w + gid.x];
      let c = src[gid.y * w + xm];
      let d = src[gid.y * w + xp];
      // Trimmed mean of 4 same-channel neighbors (rejects adjacent hot neighbor)
      let mn = min(min(a, b), min(c, d));
      let mx = max(max(a, b), max(c, d));
      dst[idx] = 0.5 * ((a + b + c + d) - mn - mx);
    }
  `,

  /**
   * 3. Malvar-He-Cutler (2004) 5x5 Gradient-Corrected Linear GRBG Demosaicing.
   *    GRBG phase with ROI parity offsets:
   *      (py=0, px=0) -> Gr, (py=0, px=1) -> R, (py=1, px=0) -> B, (py=1, px=1) -> Gb.
   *    Outputs planar linear RGB `(3, H, W)` in `out_rgb`.
   */
  demosaicMalvar5x5: /* wgsl */ `
    struct Params {
      dims: vec4<u32>, // x=w, y=h, z=y0_parity, w=x0_parity
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> bayer: array<f32>;
    @group(0) @binding(2) var<storage, read_write> out_rgb: array<f32>;

    fn at(x: i32, y: i32, w: i32, h: i32) -> f32 {
      let cx = clamp(x, 0, w - 1);
      let cy = clamp(y, 0, h - 1);
      return bayer[u32(cy * w + cx)];
    }

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let w = i32(u.dims.x);
      let h = i32(u.dims.y);
      let x = i32(gid.x);
      let y = i32(gid.y);
      if (x >= w || y >= h) { return; }

      let N = u.dims.x * u.dims.y;
      let idx = gid.y * u.dims.x + gid.x;

      let c   = at(x, y, w, h);
      let n1  = at(x, y - 1, w, h); let s1 = at(x, y + 1, w, h);
      let w1  = at(x - 1, y, w, h); let e1 = at(x + 1, y, w, h);
      let n2  = at(x, y - 2, w, h); let s2 = at(x, y + 2, w, h);
      let w2  = at(x - 2, y, w, h); let e2 = at(x + 2, y, w, h);
      let nw  = at(x - 1, y - 1, w, h); let ne = at(x + 1, y - 1, w, h);
      let sw  = at(x - 1, y + 1, w, h); let se = at(x + 1, y + 1, w, h);

      let py = (gid.y + u.dims.z) & 1u;
      let px = (gid.x + u.dims.w) & 1u;

      var r = 0.0;
      var g = 0.0;
      var b = 0.0;

      if (py == 0u && px == 0u) {
        // Gr site (Green on R row, B column)
        g = c;
        r = (5.0 * c + 4.0 * (w1 + e1) - (w2 + e2 + nw + ne + sw + se) + 0.5 * (n2 + s2)) * 0.125;
        b = (5.0 * c + 4.0 * (n1 + s1) - (n2 + s2 + nw + ne + sw + se) + 0.5 * (w2 + e2)) * 0.125;
      } else if (py == 0u && px == 1u) {
        // R site
        r = c;
        g = (4.0 * c + 2.0 * (n1 + s1 + w1 + e1) - (n2 + s2 + w2 + e2)) * 0.125;
        b = (6.0 * c + 2.0 * (nw + ne + sw + se) - 1.5 * (n2 + s2 + w2 + e2)) * 0.125;
      } else if (py == 1u && px == 0u) {
        // B site
        b = c;
        g = (4.0 * c + 2.0 * (n1 + s1 + w1 + e1) - (n2 + s2 + w2 + e2)) * 0.125;
        r = (6.0 * c + 2.0 * (nw + ne + sw + se) - 1.5 * (n2 + s2 + w2 + e2)) * 0.125;
      } else {
        // Gb site (Green on B row, R column)
        g = c;
        r = (5.0 * c + 4.0 * (n1 + s1) - (n2 + s2 + nw + ne + sw + se) + 0.5 * (w2 + e2)) * 0.125;
        b = (5.0 * c + 4.0 * (w1 + e1) - (w2 + e2 + nw + ne + sw + se) + 0.5 * (n2 + s2)) * 0.125;
      }

      out_rgb[idx] = max(r, 0.0);
      out_rgb[N + idx] = max(g, 0.0);
      out_rgb[2u * N + idx] = max(b, 0.0);
    }
  `,

  /**
   * 4. WB -> Factory D65 CCM -> Filmic Tone-Map -> Exact sRGB OETF.
   *    Writes packed RGBA8 (`out_rgba8`) AND packed RGB16 (`out_rgba16`: vec2<u32> per px).
   */
  toneMapRgb: /* wgsl */ `
    struct Params {
      dims: vec4<u32>,   // x=w, y=h
      wb_tone: vec4<f32>,// x=wb_r, y=wb_g, z=wb_b, w=exposure_scale/900.0
      extra: vec4<f32>,  // x=shadow_lift, y=0, z=0, w=0
      ccm0: vec4<f32>,   // row 0 of 3x3 CCM
      ccm1: vec4<f32>,   // row 1 of 3x3 CCM
      ccm2: vec4<f32>,   // row 2 of 3x3 CCM
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> rgb_lin: array<f32>;
    @group(0) @binding(2) var<storage, read_write> out_rgba8: array<u32>;
    @group(0) @binding(3) var<storage, read_write> out_rgba16: array<vec2<u32>>;

    fn srgb_oetf(x: f32) -> f32 {
      let c = clamp(x, 0.0, 1.0);
      if (c <= 0.0031308) { return 12.92 * c; }
      return 1.055 * pow(max(c, 1e-7), 1.0 / 2.4) - 0.055;
    }

    fn filmic_rgb(rc: f32, gc: f32, bc: f32, sh_in: f32) -> vec3<f32> {
      let k = u.wb_tone.w * 0.86;
      let r = max(0.0, rc * k - 0.0020);
      let g = max(0.0, gc * k - 0.0020);
      let b = max(0.0, bc * k - 0.0020);

      let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      let sh = select(0.0, sh_in * 0.38, sh_in > 0.0);
      let ym = select(y, (y * (1.0 + sh)) / (1.0 + sh * y), sh > 0.0);
      let y_film = clamp((ym * (2.51 * ym + 0.03)) / (ym * (2.43 * ym + 0.59) + 0.14), 0.0, 1.0);
      let y_gain = select(0.0, y_film / y, y > 1e-6);

      var rgb = vec3<f32>(r, g, b) * y_gain;
      rgb = clamp((rgb / (vec3<f32>(1.0) + 0.22 * rgb)) * 1.18, vec3<f32>(0.0), vec3<f32>(1.0));

      var s = vec3<f32>(srgb_oetf(rgb.x), srgb_oetf(rgb.y), srgb_oetf(rgb.z));
      s = s * 0.78 + (s * s * (vec3<f32>(3.0) - 2.0 * s)) * 0.22;
      let ls = 0.2126 * s.x + 0.7152 * s.y + 0.0722 * s.z;
      return clamp(mix(vec3<f32>(ls), s, 1.06), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let w = u.dims.x;
      let h = u.dims.y;
      if (gid.x >= w || gid.y >= h) { return; }
      let N = w * h;
      let idx = gid.y * w + gid.x;

      let r0 = max(rgb_lin[idx], 0.0) * u.wb_tone.x;
      let g0 = max(rgb_lin[N + idx], 0.0) * u.wb_tone.y;
      let b0 = max(rgb_lin[2u * N + idx], 0.0) * u.wb_tone.z;

      let rc = u.ccm0.x * r0 + u.ccm0.y * g0 + u.ccm0.z * b0;
      let gc = u.ccm1.x * r0 + u.ccm1.y * g0 + u.ccm1.z * b0;
      let bc = u.ccm2.x * r0 + u.ccm2.y * g0 + u.ccm2.z * b0;

      let sh = u.extra.x;
      let srgb = filmic_rgb(rc, gc, bc, sh);
      let sr = srgb.x;
      let sg = srgb.y;
      let sb = srgb.z;

      let r8 = u32(clamp(sr * 255.0 + 0.5, 0.0, 255.0));
      let g8 = u32(clamp(sg * 255.0 + 0.5, 0.0, 255.0));
      let b8 = u32(clamp(sb * 255.0 + 0.5, 0.0, 255.0));
      out_rgba8[idx] = r8 | (g8 << 8u) | (b8 << 16u) | (0xffu << 24u);

      let r16 = u32(clamp(sr * 65535.0 + 0.5, 0.0, 65535.0));
      let g16 = u32(clamp(sg * 65535.0 + 0.5, 0.0, 65535.0));
      let b16 = u32(clamp(sb * 65535.0 + 0.5, 0.0, 65535.0));
      out_rgba16[idx] = vec2<u32>(r16 | (g16 << 16u), b16 | (0xffffu << 16u));
    }
  `,

  /**
   * 5. Exact 3x3 Max-Dilation of raw 400ms ADU (GC2053 lateral blooming guard!).
   */
  dilateMax3x3: /* wgsl */ `
    struct Params {
      dims: vec4<u32>, // x=w, y=h
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> src: array<f32>;
    @group(0) @binding(2) var<storage, read_write> dst: array<f32>;

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let w = i32(u.dims.x);
      let h = i32(u.dims.y);
      let x = i32(gid.x);
      let y = i32(gid.y);
      if (x >= w || y >= h) { return; }
      var m = -1e20;
      for (var dy = -1; dy <= 1; dy++) {
        let cy = clamp(y + dy, 0, h - 1);
        for (var dx = -1; dx <= 1; dx++) {
          let cx = clamp(x + dx, 0, w - 1);
          m = max(m, src[u32(cy * w + cx)]);
        }
      }
      dst[u32(y * w + x)] = m;
    }
  `,

  /**
   * 6. Per-Bayer-Subplane 3x3 Gaussian (sigma=0.8) pilot radiance smoother
   *    for unbiased Poisson-Gaussian MVUE variance estimation.
   */
  pilotSmoothBayer: /* wgsl */ `
    struct Params {
      dims: vec4<u32>,    // x=w, y=h
      cfg: vec4<f32>,     // x=t_ratio, y=bloom_lo, z=bloom_hi, w=0
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> raw100_adu: array<f32>;
    @group(0) @binding(2) var<storage, read> raw400_adu: array<f32>;
    @group(0) @binding(3) var<storage, read> raw400_dil: array<f32>;
    @group(0) @binding(4) var<storage, read> dark100: array<f32>;
    @group(0) @binding(5) var<storage, read> dark400: array<f32>;
    @group(0) @binding(6) var<storage, read_write> out_pilot: array<f32>;

    fn smooth_sat(v: f32, lo: f32, hi: f32) -> f32 {
      let t = clamp((v - lo) / max(hi - lo, 1e-3), 0.0, 1.0);
      return 0.5 * (1.0 + cos(3.14159265 * t));
    }

    fn pilot_at(x: i32, y: i32, w: i32, h: i32) -> f32 {
      let cx = clamp(x, 0, w - 1);
      let cy = clamp(y, 0, h - 1);
      let idx = u32(cy * w + cx);
      let s100 = max(raw100_adu[idx] - dark100[idx], 0.0);
      let s400 = max((raw400_adu[idx] - dark400[idx]) / u.cfg.x, 0.0);
      let psi400 = smooth_sat(raw400_dil[idx], u.cfg.y, u.cfg.z);
      return select(s100, s400, psi400 > 0.5);
    }

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let w = i32(u.dims.x);
      let h = i32(u.dims.y);
      let x = i32(gid.x);
      let y = i32(gid.y);
      if (x >= w || y >= h) { return; }
      // 3x3 Gaussian (sigma ~ 0.8) on stride-2 same-Bayer subplane
      let w0 = 0.25; let w1 = 0.125; let w2 = 0.0625;
      let acc =
        w2 * (pilot_at(x - 2, y - 2, w, h) + pilot_at(x + 2, y - 2, w, h) +
              pilot_at(x - 2, y + 2, w, h) + pilot_at(x + 2, y + 2, w, h)) +
        w1 * (pilot_at(x, y - 2, w, h) + pilot_at(x, y + 2, w, h) +
              pilot_at(x - 2, y, w, h) + pilot_at(x + 2, y, w, h)) +
        w0 * pilot_at(x, y, w, h);
      out_pilot[u32(y * w + x)] = max(acc, 0.0);
    }
  `,

  /**
   * 7. Bloom-Safe 15-Stop Poisson-Gaussian MVUE Linear HDR Fusion!
   *    400ms bloom guard [890..955 ADU] on 3x3 dilated raw400 + 100ms hard-clip knee [1012..1019.5 ADU].
   */
  mvueHdrFuse: /* wgsl */ `
    struct Params {
      dims: vec4<u32>,    // x=w, y=h
      knees: vec4<f32>,   // x=bloom400_lo, y=bloom400_hi, z=sat100_lo, w=sat100_hi
      noise1: vec4<f32>,  // x=sig100^2, y=gain100, z=1/n100, w=t_ratio
      noise2: vec4<f32>,  // x=sig400^2, y=gain400, z=1/(n400*t_ratio^2), w=0
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> raw100_adu: array<f32>;
    @group(0) @binding(2) var<storage, read> raw400_dil: array<f32>;
    @group(0) @binding(3) var<storage, read> lin100: array<f32>;
    @group(0) @binding(4) var<storage, read> lin400_eq: array<f32>;
    @group(0) @binding(5) var<storage, read> pilot: array<f32>;
    @group(0) @binding(6) var<storage, read> lsc: array<f32>;
    @group(0) @binding(7) var<storage, read> hot_u8_packed: array<u32>;
    @group(0) @binding(8) var<storage, read_write> out_phi: array<f32>;
    @group(0) @binding(9) var<storage, read_write> out_tau: array<f32>;
    @group(0) @binding(10) var<storage, read_write> out_valid: array<f32>;

    fn smooth_sat(v: f32, lo: f32, hi: f32) -> f32 {
      let t = clamp((v - lo) / max(hi - lo, 1e-3), 0.0, 1.0);
      return 0.5 * (1.0 + cos(3.14159265 * t));
    }

    fn is_hot(idx: u32) -> bool {
      let word = hot_u8_packed[idx >> 2u];
      let shift = (idx & 3u) * 8u;
      return ((word >> shift) & 0xffu) != 0u;
    }

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let w = u.dims.x;
      let h = u.dims.y;
      if (gid.x >= w || gid.y >= h) { return; }
      let idx = gid.y * w + gid.x;

      let good = select(1.0, 0.0, is_hot(idx));
      let psi100 = smooth_sat(raw100_adu[idx], u.knees.z, u.knees.w) * good;
      let psi400 = smooth_sat(raw400_dil[idx], u.knees.x, u.knees.y) * good;

      let l = lsc[idx];
      let lsc2 = max(l * l, 1e-4);
      let p = max(pilot[idx], 0.0);

      let var100 = lsc2 * (u.noise1.x + u.noise1.y * p) * u.noise1.z;
      let var400 = lsc2 * (u.noise2.x + u.noise2.y * (p * u.noise1.w)) * u.noise2.z;

      let w100 = psi100 / max(var100, 1e-6);
      let w400 = psi400 / max(var400, 1e-6);
      let wsum = w100 + w400;

      var phi = lin100[idx];
      if (wsum > 1e-12) {
        phi = (w100 * lin100[idx] + w400 * lin400_eq[idx]) / wsum;
      }
      out_phi[idx] = phi;
      out_tau[idx] = wsum;
      out_valid[idx] = select(0.0, 1.0, wsum > 1e-8);
    }
  `,

  /**
   * 8. Synchronized Spectral Overlays:
   *    Blue Subsurface X-Ray, Red Outer Skin, and glare-free log(B/R) Turbo Heatmap!
   */
  spectralOverlays: /* wgsl */ `
    struct Params {
      dims: vec4<u32>,    // x=w, y=h
      wb: vec4<f32>,      // x=wb_r, y=wb_g, z=wb_b, w=eps_ratio
      scales: vec4<f32>,  // x=inv_b_p99, y=inv_r_p99, z=lo_ratio, w=inv_span_ratio
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> rgb_lin: array<f32>;
    @group(0) @binding(2) var<storage, read_write> out_blue_rgba: array<u32>;
    @group(0) @binding(3) var<storage, read_write> out_red_rgba: array<u32>;
    @group(0) @binding(4) var<storage, read_write> out_logbr_rgba: array<u32>;

    fn turbo_rgba(t_in: f32) -> u32 {
      let x = clamp(t_in, 0.0, 1.0);
      let r = clamp(0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943)))), 0.0, 1.0);
      let g = clamp(0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604)))), 0.0, 1.0);
      let b = clamp(0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973)))), 0.0, 1.0);
      return u32(r * 255.0 + 0.5) | (u32(g * 255.0 + 0.5) << 8u) | (u32(b * 255.0 + 0.5) << 16u) | (0xffu << 24u);
    }

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let w = u.dims.x;
      let h = u.dims.y;
      if (gid.x >= w || gid.y >= h) { return; }
      let N = w * h;
      let idx = gid.y * w + gid.x;

      let r = max(rgb_lin[idx], 0.0) * u.wb.x;
      let b = max(rgb_lin[2u * N + idx], 0.0) * u.wb.z;

      let bu = u32(clamp(pow(clamp(b * u.scales.x, 0.0, 1.0), 1.0 / 2.2) * 255.0 + 0.5, 0.0, 255.0));
      let ru = u32(clamp(pow(clamp(r * u.scales.y, 0.0, 1.0), 1.0 / 2.2) * 255.0 + 0.5, 0.0, 255.0));
      out_blue_rgba[idx] = bu | (bu << 8u) | (bu << 16u) | (0xffu << 24u);
      out_red_rgba[idx]  = ru | (ru << 8u) | (ru << 16u) | (0xffu << 24u);

      let ratio = log((b + u.wb.w) / (r + u.wb.w));
      let t = (ratio - u.scales.z) * u.scales.w;
      out_logbr_rgba[idx] = turbo_rgba(t);
    }
  `,

  /**
   * 9. Stage A: Gather-Mode Bayer-Domain Anisotropic Drizzle (4x-V x 2x-H)
   *    Exact Fruchter & Hook (2002) separable box overlap across all K Z-levels
   *    with ZERO float-atomic contention and smooth fallback to bicubic init!
   */
  drizzleAniso4x2: /* wgsl */ `
    struct Params {
      nat: vec4<u32>,     // x=W, y=H, z=K, w=y0_parity | (x0_parity << 1)
      hr: vec4<u32>,      // x=W_hr, y=H_hr, z=sy, w=sx
      drops: vec4<f32>,   // x=hy_g, y=hx_g, z=hy_rb, w=hx_rb
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> phi_stack: array<f32>;
    @group(0) @binding(2) var<storage, read> tau_stack: array<f32>;
    @group(0) @binding(3) var<storage, read> val_stack: array<f32>;
    @group(0) @binding(4) var<storage, read> dz_rel: array<f32>;
    @group(0) @binding(5) var<storage, read> u_rate: array<f32>;
    @group(0) @binding(6) var<storage, read> v_rate: array<f32>;
    @group(0) @binding(7) var<storage, read> init_hr: array<f32>;
    @group(0) @binding(8) var<storage, read_write> out_hr: array<f32>;

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let W_hr = u.hr.x;
      let H_hr = u.hr.y;
      if (gid.x >= W_hr || gid.y >= H_hr) { return; }

      let W = i32(u.nat.x);
      let H = i32(u.nat.y);
      let K = u.nat.z;
      let py0 = u.nat.w & 1u;
      let px0 = (u.nat.w >> 1u) & 1u;
      let sy = f32(u.hr.z);
      let sx = f32(u.hr.w);
      let frameN = u.nat.x * u.nat.y;
      let hrN = W_hr * H_hr;

      let uf = f32(gid.y);
      let vf = f32(gid.x);

      // Approximate native center for velocity lookup
      let yn0 = clamp(i32(floor(uf / sy)), 0, H - 1);
      let xn0 = clamp(i32(floor(vf / sx)), 0, W - 1);
      let u_loc = u_rate[u32(yn0 * W + xn0)];
      let v_loc = v_rate[u32(yn0 * W + xn0)];

      var num = vec3<f32>(0.0);
      var den = vec3<f32>(0.0);

      for (var k: u32 = 0u; k < K; k++) {
        let dzk = dz_rel[k];
        // Inverse warp: native (y, x) that lands near HR (uf, vf)
        let y_est = (uf - 0.5 * (sy - 1.0)) / sy + dzk * v_loc;
        let x_est = (vf - 0.5 * (sx - 1.0)) / sx + dzk * u_loc;
        let yi_c = i32(round(y_est));
        let xi_c = i32(round(x_est));
        let kOff = k * frameN;

        for (var dy = -2; dy <= 2; dy++) {
          let yn = yi_c + dy;
          if (yn < 0 || yn >= H) { continue; }
          let rowOff = u32(yn * W);
          for (var dx = -2; dx <= 2; dx++) {
            let xn = xi_c + dx;
            if (xn < 0 || xn >= W) { continue; }
            let nIdx = rowOff + u32(xn);
            let wv = tau_stack[kOff + nIdx] * val_stack[kOff + nIdx];
            if (wv <= 0.0) { continue; }

            let yc = (f32(yn) - dzk * v_rate[nIdx]) * sy + 0.5 * (sy - 1.0);
            let xc = (f32(xn) - dzk * u_rate[nIdx]) * sx + 0.5 * (sx - 1.0);

            let py = (u32(yn) + py0) & 1u;
            let px = (u32(xn) + px0) & 1u;
            let is_g = (py == px);
            let hy = select(u.drops.z, u.drops.x, is_g);
            let hx = select(u.drops.w, u.drops.y, is_g);

            let ov_y = max(min(uf + 0.5, yc + hy) - max(uf - 0.5, yc - hy), 0.0);
            let ov_x = max(min(vf + 0.5, xc + hx) - max(vf - 0.5, xc - hx), 0.0);
            let ew = wv * ov_y * ov_x;
            if (ew <= 0.0) { continue; }

            let val = phi_stack[kOff + nIdx];
            if (is_g) {
              num.y += ew * val; den.y += ew;
            } else if (py == 0u) {
              num.x += ew * val; den.x += ew;
            } else {
              num.z += ew * val; den.z += ew;
            }
          }
        }
      }

      let hrIdx = gid.y * W_hr + gid.x;
      let init_r = init_hr[hrIdx];
      let init_g = init_hr[hrN + hrIdx];
      let init_b = init_hr[2u * hrN + hrIdx];

      let cr = clamp(den.x / (den.x + 0.05), 0.0, 1.0);
      let cg = clamp(den.y / (den.y + 0.05), 0.0, 1.0);
      let cb = clamp(den.z / (den.z + 0.05), 0.0, 1.0);

      let fr = select(init_r, num.x / max(den.x, 1e-6), den.x > 1e-6);
      let fg = select(init_g, num.y / max(den.y, 1e-6), den.y > 1e-6);
      let fb = select(init_b, num.z / max(den.z, 1e-6), den.z > 1e-6);

      out_hr[hrIdx]             = max(cr * fr + (1.0 - cr) * init_r, 0.0);
      out_hr[hrN + hrIdx]       = max(cg * fg + (1.0 - cg) * init_g, 0.0);
      out_hr[2u * hrN + hrIdx]  = max(cb * fb + (1.0 - cb) * init_b, 0.0);
    }
  `,

  /**
   * 10. Separable 1D PSF Convolution on 3-channel Planar HR Image `(3, H_hr, W_hr)`.
   *     axis=0 -> horizontal (X), axis=1 -> vertical (Y). Symmetric kernel => self-adjoint!
   */
  psfConvSeparable: /* wgsl */ `
    struct Params {
      dims: vec4<u32>, // x=W, y=H, z=radius, w=axis (0=X, 1=Y)
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> src: array<f32>;
    @group(0) @binding(2) var<storage, read> kernel: array<f32>;
    @group(0) @binding(3) var<storage, read_write> dst: array<f32>;

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let W = i32(u.dims.x);
      let H = i32(u.dims.y);
      let x = i32(gid.x);
      let y = i32(gid.y);
      if (x >= W || y >= H) { return; }
      let rad = i32(u.dims.z);
      let axis = u.dims.w;
      let N = u.dims.x * u.dims.y;
      let idx = gid.y * u.dims.x + gid.x;

      var acc = vec3<f32>(0.0);
      for (var d = -rad; d <= rad; d++) {
        let kw = kernel[u32(d + rad)];
        var sx = x;
        var sy = y;
        if (axis == 0u) {
          sx = clamp(x + d, 0, W - 1);
        } else {
          sy = clamp(y + d, 0, H - 1);
        }
        let sIdx = u32(sy * W + sx);
        acc.x += kw * src[sIdx];
        acc.y += kw * src[N + sIdx];
        acc.z += kw * src[2u * N + sIdx];
      }
      dst[idx] = acc.x;
      dst[N + idx] = acc.y;
      dst[2u * N + idx] = acc.z;
    }
  `,

  /**
   * 11a. RL-TV Ratio helper: `ratio = (y + ped) / max(ho + ped, 1e-5)`.
   */
  rlRatio: /* wgsl */ `
    struct Params {
      dims: vec4<u32>, // x=W, y=H
      cfg: vec4<f32>,  // x=pedestal, y=0, z=0, w=0
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> y_obs: array<f32>;
    @group(0) @binding(2) var<storage, read> ho: array<f32>;
    @group(0) @binding(3) var<storage, read_write> out_ratio: array<f32>;

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let W = u.dims.x;
      let H = u.dims.y;
      if (gid.x >= W || gid.y >= H) { return; }
      let N = W * H;
      let idx = gid.y * W + gid.x;
      let ped = u.cfg.x;
      for (var c: u32 = 0u; c < 3u; c++) {
        let i = c * N + idx;
        out_ratio[i] = (max(y_obs[i], 0.0) + ped) / max(ho[i] + ped, 1e-5);
      }
    }
  `,

  /**
   * 11b. Dey et al. (2006) Clamped Richardson-Lucy + Anisotropic TV multiplicative update.
   */
  rlTvUpdate: /* wgsl */ `
    struct Params {
      dims: vec4<u32>, // x=W, y=H
      cfg: vec4<f32>,  // x=lam_tv, y=beta_tv, z=denom_min, w=pedestal
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> o_in: array<f32>;
    @group(0) @binding(2) var<storage, read> bp: array<f32>;
    @group(0) @binding(3) var<storage, read_write> o_out: array<f32>;

    fn get_o(cOff: u32, x: i32, y: i32, W: i32, H: i32) -> f32 {
      let cx = clamp(x, 0, W - 1);
      let cy = clamp(y, 0, H - 1);
      return o_in[cOff + u32(cy * W + cx)];
    }

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let W = i32(u.dims.x);
      let H = i32(u.dims.y);
      let x = i32(gid.x);
      let y = i32(gid.y);
      if (x >= W || y >= H) { return; }
      let N = u.dims.x * u.dims.y;
      let idx = gid.y * u.dims.x + gid.x;
      let lam = u.cfg.x;
      let beta2 = u.cfg.y * u.cfg.y;
      let dmin = u.cfg.z;

      for (var c: u32 = 0u; c < 3u; c++) {
        let cOff = c * N;
        let oc = get_o(cOff, x, y, W, H);
        let oxp = get_o(cOff, x + 1, y, W, H);
        let oxm = get_o(cOff, x - 1, y, W, H);
        let oyp = get_o(cOff, x, y + 1, W, H);
        let oym = get_o(cOff, x, y - 1, W, H);

        let gx_c = oxp - oc;
        let gy_c = 0.5 * (oyp - oc);
        let gn_c = sqrt(gx_c * gx_c + gy_c * gy_c + beta2);

        let gx_l = oc - oxm;
        let gy_l = 0.5 * (get_o(cOff, x - 1, y + 1, W, H) - oxm);
        let gn_l = sqrt(gx_l * gx_l + gy_l * gy_l + beta2);

        let gx_u = get_o(cOff, x + 1, y - 1, W, H) - oym;
        let gy_u = 0.5 * (oc - oym);
        let gn_u = sqrt(gx_u * gx_u + gy_u * gy_u + beta2);

        let div_tv = (gx_c / gn_c - gx_l / gn_l) + 0.5 * (gy_c / gn_c - gy_u / gn_u);
        let denom = clamp(1.0 - lam * div_tv, dmin, 2.2);
        o_out[cOff + idx] = max(oc * bp[cOff + idx] / denom, 1e-5);
      }
    }
  `,

  /**
   * 12. Stage B (Hybrid C3 + A3 Forward Model & Whitened Huber Adjoint Residual):
   *     For every Z-level k and native pixel (y, x):
   *       - Bilinearly gathers exact GRBG Bayer photosite from PSF-convolved HR image `x_psf`
   *       - Composites smooth stationary background `b_static` via motion-consistency alpha
   *       - Computes unbiased RawNeRF stop-gradient whitened Huber derivative `dL/d(pred)`!
   */
  c3a3ForwardResidual: /* wgsl */ `
    struct Params {
      nat: vec4<u32>,    // x=W, y=H, z=K, w=y0_parity | (x0_parity << 1)
      hr: vec4<u32>,     // x=W_hr, y=H_hr, z=sy, w=sx
      cfg: vec4<f32>,    // x=inv_norm_s, y=var_floor_norm, z=delta_z (2.5), w=inv_total_w
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> x_psf: array<f32>;
    @group(0) @binding(2) var<storage, read> phi_stack: array<f32>;
    @group(0) @binding(3) var<storage, read> tau_stack: array<f32>;
    @group(0) @binding(4) var<storage, read> val_stack: array<f32>;
    @group(0) @binding(5) var<storage, read> dz_rel: array<f32>;
    @group(0) @binding(6) var<storage, read> u_rate: array<f32>;
    @group(0) @binding(7) var<storage, read> v_rate: array<f32>;
    @group(0) @binding(8) var<storage, read> alpha_nat: array<f32>;
    @group(0) @binding(9) var<storage, read> b_static: array<f32>;
    @group(0) @binding(10) var<storage, read_write> out_dL_dpred: array<f32>;

    fn sample_hr_ch(ch: u32, xf: f32, yf: f32, W_hr: i32, H_hr: i32) -> f32 {
      let cx = clamp(xf, 0.0, f32(W_hr - 1));
      let cy = clamp(yf, 0.0, f32(H_hr - 1));
      let x0 = i32(floor(cx));
      let y0 = i32(floor(cy));
      let x1 = min(x0 + 1, W_hr - 1);
      let y1 = min(y0 + 1, H_hr - 1);
      let wx = cx - f32(x0);
      let wy = cy - f32(y0);
      let cOff = ch * u32(W_hr * H_hr);
      let r0 = cOff + u32(y0 * W_hr);
      let r1 = cOff + u32(y1 * W_hr);
      let v00 = x_psf[r0 + u32(x0)];
      let v01 = x_psf[r0 + u32(x1)];
      let v10 = x_psf[r1 + u32(x0)];
      let v11 = x_psf[r1 + u32(x1)];
      return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11);
    }

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let W = u.nat.x;
      let H = u.nat.y;
      let K = u.nat.z;
      if (gid.x >= W || gid.y >= H || gid.z >= K) { return; }

      let py0 = u.nat.w & 1u;
      let px0 = (u.nat.w >> 1u) & 1u;
      let py = (gid.y + py0) & 1u;
      let px = (gid.x + px0) & 1u;
      let ch: u32 = select(select(2u, 0u, py == 0u), 1u, py == px);

      let frameN = W * H;
      let nIdx = gid.y * W + gid.x;
      let kIdx = gid.z * frameN + nIdx;

      let W_hr = i32(u.hr.x);
      let H_hr = i32(u.hr.y);
      let sy = f32(u.hr.z);
      let sx = f32(u.hr.w);
      let dzk = dz_rel[gid.z];

      let by = (f32(gid.y) - dzk * v_rate[nIdx]) * sy + 0.5 * (sy - 1.0);
      let bx = (f32(gid.x) - dzk * u_rate[nIdx]) * sx + 0.5 * (sx - 1.0);

      let inb = (by >= 1.5 && by <= f32(H_hr) - 2.5 && bx >= 1.5 && bx <= f32(W_hr) - 2.5);
      let valid = val_stack[kIdx];
      if (!inb || valid <= 0.5) {
        out_dL_dpred[kIdx] = 0.0;
        return;
      }

      let fg = sample_hr_ch(ch, bx, by, W_hr, H_hr);
      let a = alpha_nat[nIdx];
      let pred = a * fg + (1.0 - a) * b_static[nIdx];
      let y_obs = phi_stack[kIdx] * u.cfg.x;

      let tau = max(tau_stack[kIdx], 1e-6);
      let var_obs = max((1.0 / tau) * (u.cfg.x * u.cfg.x), u.cfg.y);
      let sig_eff = sqrt(var_obs + pow(0.03 * max(pred, 0.0), 2.0) + 1e-7);

      let z_res = (pred - y_obs) / sig_eff;
      let dz = u.cfg.z;
      // Derivative of Pseudo-Huber: dz^2 * (sqrt(1 + (z/dz)^2) - 1) w.r.t. pred
      let dHuber_dz = z_res / sqrt(1.0 + (z_res / dz) * (z_res / dz));
      out_dL_dpred[kIdx] = (dHuber_dz / sig_eff) * u.cfg.w;
    }
  `,

  /**
   * 13. Stage B Exact Gather-Mode Adjoint of Bilinear Bayer Sampling!
   *     Deterministic, zero float atomics — accumulates exact gradient `dL/d(x_psf)`
   *     for every HR pixel `(c, y_hr, x_hr)` across all K Z-levels.
   */
  c3a3AdjointGather: /* wgsl */ `
    struct Params {
      nat: vec4<u32>,    // x=W, y=H, z=K, w=y0_parity | (x0_parity << 1)
      hr: vec4<u32>,     // x=W_hr, y=H_hr, z=sy, w=sx
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> dL_dpred: array<f32>;
    @group(0) @binding(2) var<storage, read> dz_rel: array<f32>;
    @group(0) @binding(3) var<storage, read> u_rate: array<f32>;
    @group(0) @binding(4) var<storage, read> v_rate: array<f32>;
    @group(0) @binding(5) var<storage, read> alpha_nat: array<f32>;
    @group(0) @binding(6) var<storage, read_write> out_grad_psf: array<f32>;

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let W_hr = u.hr.x;
      let H_hr = u.hr.y;
      if (gid.x >= W_hr || gid.y >= H_hr) { return; }

      let W = i32(u.nat.x);
      let H = i32(u.nat.y);
      let K = u.nat.z;
      let py0 = u.nat.w & 1u;
      let px0 = (u.nat.w >> 1u) & 1u;
      let sy = f32(u.hr.z);
      let sx = f32(u.hr.w);
      let frameN = u.nat.x * u.nat.y;
      let hrN = W_hr * H_hr;

      let uf = f32(gid.y);
      let vf = f32(gid.x);

      let yn0 = clamp(i32(floor(uf / sy)), 0, H - 1);
      let xn0 = clamp(i32(floor(vf / sx)), 0, W - 1);
      let u_loc = u_rate[u32(yn0 * W + xn0)];
      let v_loc = v_rate[u32(yn0 * W + xn0)];

      var grad = vec3<f32>(0.0);

      for (var k: u32 = 0u; k < K; k++) {
        let dzk = dz_rel[k];
        let y_est = (uf - 0.5 * (sy - 1.0)) / sy + dzk * v_loc;
        let x_est = (vf - 0.5 * (sx - 1.0)) / sx + dzk * u_loc;
        let yi_c = i32(round(y_est));
        let xi_c = i32(round(x_est));
        let kOff = k * frameN;

        for (var dy = -1; dy <= 1; dy++) {
          let yn = yi_c + dy;
          if (yn < 0 || yn >= H) { continue; }
          let rowOff = u32(yn * W);
          for (var dx = -1; dx <= 1; dx++) {
            let xn = xi_c + dx;
            if (xn < 0 || xn >= W) { continue; }
            let nIdx = rowOff + u32(xn);
            let dl = dL_dpred[kOff + nIdx];
            if (dl == 0.0) { continue; }

            let by = (f32(yn) - dzk * v_rate[nIdx]) * sy + 0.5 * (sy - 1.0);
            let bx = (f32(xn) - dzk * u_rate[nIdx]) * sx + 0.5 * (sx - 1.0);

            let wy = max(1.0 - abs(uf - by), 0.0);
            let wx = max(1.0 - abs(vf - bx), 0.0);
            let w = wy * wx;
            if (w <= 0.0) { continue; }

            let contrib = dl * alpha_nat[nIdx] * w;
            let py = (u32(yn) + py0) & 1u;
            let px = (u32(xn) + px0) & 1u;
            if (py == px) {
              grad.y += contrib;
            } else if (py == 0u) {
              grad.x += contrib;
            } else {
              grad.z += contrib;
            }
          }
        }
      }

      let hrIdx = gid.y * W_hr + gid.x;
      out_grad_psf[hrIdx]             = grad.x;
      out_grad_psf[hrN + hrIdx]       = grad.y;
      out_grad_psf[2u * hrN + hrIdx]  = grad.z;
    }
  `,

  /**
   * 14. Stage B Stationary Background `B_static` Update (smooth low-freq dock de-ghosting).
   */
  c3a3UpdateStaticBg: /* wgsl */ `
    struct Params {
      nat: vec4<u32>,  // x=W, y=H, z=K
      cfg: vec4<f32>,  // x=lr_bg, y=tv_w, z=weber_floor, w=0
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> dL_dpred: array<f32>;
    @group(0) @binding(2) var<storage, read> alpha_nat: array<f32>;
    @group(0) @binding(3) var<storage, read_write> b_static: array<f32>;

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let W = i32(u.nat.x);
      let H = i32(u.nat.y);
      let x = i32(gid.x);
      let y = i32(gid.y);
      if (x >= W || y >= H) { return; }
      let nIdx = gid.y * u.nat.x + gid.x;
      let a = alpha_nat[nIdx];
      if (a > 0.985) { return; }

      let frameN = u.nat.x * u.nat.y;
      let K = u.nat.z;
      var g = 0.0;
      for (var k: u32 = 0u; k < K; k++) {
        g += dL_dpred[k * frameN + nIdx];
      }
      g *= (1.0 - a);

      // Same-Bayer-phase smoothness penalty (keeps static dock silky noise-free!)
      let cur = b_static[nIdx];
      let xm = u32(max(0, x - 2));
      let xp = u32(min(W - 1, x + 2));
      let ym = u32(max(0, y - 2));
      let yp = u32(min(H - 1, y + 2));
      let avg4 = 0.25 * (
        b_static[ym * u.nat.x + gid.x] + b_static[yp * u.nat.x + gid.x] +
        b_static[gid.y * u.nat.x + xm] + b_static[gid.y * u.nat.x + xp]
      );
      let g_tv = u.cfg.y * (cur - avg4) / (cur + u.cfg.z);
      b_static[nIdx] = max(cur - u.cfg.x * (g + g_tv), 1e-4);
    }
  `,

  /**
   * 15. Stage B WB-Neutral Weber-Log Farsiu BTV (Luma + R-G/B-G Chroma) + Adam +
   *     Projected Positivity (`max(x, 1e-4)` -> 0% black crush, velvety shadows!).
   */
  c3a3WeberBtvAdam: /* wgsl */ `
    struct Params {
      hr: vec4<u32>,     // x=W_hr, y=H_hr, z=sy, w=sx
      wb: vec4<f32>,     // x=wb_r, y=wb_g, z=wb_b, w=weber_floor
      reg: vec4<f32>,    // x=lam_luma, y=lam_chroma, z=lr_eff, w=eps_btv
      adam: vec4<f32>,   // x=beta1 (0.9), y=beta2 (0.999), z=inv_bc1, w=inv_bc2
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> grad_data: array<f32>;
    @group(0) @binding(2) var<storage, read_write> x_hr: array<f32>;
    @group(0) @binding(3) var<storage, read_write> adam_m: array<f32>;
    @group(0) @binding(4) var<storage, read_write> adam_v: array<f32>;

    fn load_log_wb(x: i32, y: i32, W: i32, H: i32, N: u32) -> vec3<f32> {
      let cx = clamp(x, 0, W - 1);
      let cy = clamp(y, 0, H - 1);
      let idx = u32(cy * W + cx);
      let wf = u.wb.w;
      return vec3<f32>(
        log(max(x_hr[idx], 1e-4) * u.wb.x + wf),
        log(max(x_hr[N + idx], 1e-4) * u.wb.y + wf),
        log(max(x_hr[2u * N + idx], 1e-4) * u.wb.z + wf)
      );
    }

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let W = i32(u.hr.x);
      let H = i32(u.hr.y);
      let x = i32(gid.x);
      let y = i32(gid.y);
      if (x >= W || y >= H) { return; }
      let N = u.hr.x * u.hr.y;
      let idx = gid.y * u.hr.x + gid.x;

      let c_rgb = vec3<f32>(max(x_hr[idx], 1e-4), max(x_hr[N + idx], 1e-4), max(x_hr[2u * N + idx], 1e-4));
      let c_log = load_log_wb(x, y, W, H, N);
      let c_luma = 0.25 * c_log.x + 0.50 * c_log.y + 0.25 * c_log.z;
      let c_rg = c_log.x - c_log.y;
      let c_bg = c_log.z - c_log.y;

      let eps = u.reg.w;
      var g_luma = 0.0;
      var g_rg = 0.0;
      var g_bg = 0.0;

      // Multi-scale anisotropic Farsiu BTV stencil (matching 4x-V x 2x-H physical spacing)
      const OFFSETS = array<vec2<i32>, 8>(
        vec2<i32>(0, 1), vec2<i32>(0, 2),
        vec2<i32>(1, 0), vec2<i32>(2, 0),
        vec2<i32>(1, 1), vec2<i32>(-1, 1),
        vec2<i32>(1, 2), vec2<i32>(-1, 2)
      );
      const WEIGHTS = array<f32, 8>(
        0.185, 0.145, 0.145, 0.095, 0.125, 0.125, 0.090, 0.090
      );

      for (var i = 0; i < 8; i++) {
        let off = OFFSETS[i];
        let wt = WEIGHTS[i];

        let p_log = load_log_wb(x + off.x, y + off.y, W, H, N);
        let m_log = load_log_wb(x - off.x, y - off.y, W, H, N);

        let dl_p = c_luma - (0.25 * p_log.x + 0.50 * p_log.y + 0.25 * p_log.z);
        let dl_m = c_luma - (0.25 * m_log.x + 0.50 * m_log.y + 0.25 * m_log.z);
        g_luma += wt * (dl_p / sqrt(dl_p * dl_p + eps) + dl_m / sqrt(dl_m * dl_m + eps));

        let drg_p = c_rg - (p_log.x - p_log.y);
        let drg_m = c_rg - (m_log.x - m_log.y);
        g_rg += wt * (drg_p / sqrt(drg_p * drg_p + eps) + drg_m / sqrt(drg_m * drg_m + eps));

        let dbg_p = c_bg - (p_log.z - p_log.y);
        let dbg_m = c_bg - (m_log.z - m_log.y);
        g_bg += wt * (dbg_p / sqrt(dbg_p * dbg_p + eps) + dbg_m / sqrt(dbg_m * dbg_m + eps));
      }

      // Chain rule from (luma, rg, bg) -> log(x*wb + wf) -> x
      let dlog_r = u.reg.x * 0.25 * g_luma + u.reg.y * 0.5 * g_rg;
      let dlog_g = u.reg.x * 0.50 * g_luma - u.reg.y * 0.5 * (g_rg + g_bg);
      let dlog_b = u.reg.x * 0.25 * g_luma + u.reg.y * 0.5 * g_bg;

      let wf = u.wb.w;
      let g_btv = vec3<f32>(
        dlog_r * (u.wb.x / (c_rgb.x * u.wb.x + wf)),
        dlog_g * (u.wb.y / (c_rgb.y * u.wb.y + wf)),
        dlog_b * (u.wb.z / (c_rgb.z * u.wb.z + wf))
      );

      let g_tot = vec3<f32>(
        grad_data[idx] + g_btv.x,
        grad_data[N + idx] + g_btv.y,
        grad_data[2u * N + idx] + g_btv.z
      );

      let b1 = u.adam.x;
      let b2 = u.adam.y;
      let ib1 = u.adam.z;
      let ib2 = u.adam.w;
      let lr = u.reg.z;

      for (var c: u32 = 0u; c < 3u; c++) {
        let ci = c * N + idx;
        let gc = select(select(g_tot.z, g_tot.y, c == 1u), g_tot.x, c == 0u);
        let m_new = b1 * adam_m[ci] + (1.0 - b1) * gc;
        let v_new = b2 * adam_v[ci] + (1.0 - b2) * gc * gc;
        adam_m[ci] = m_new;
        adam_v[ci] = v_new;
        let step = lr * (m_new * ib1) / (sqrt(v_new * ib2) + 1e-8);
        // Projected positivity (C3): clamp >= 1e-4 -> 0% black crush!
        x_hr[ci] = max(x_hr[ci] - step, 1e-4);
      }
    }
  `,

  /**
   * 16. 8-Orientation Unit-L2 GLRT Matched-Filter Wisp sigma-Map in WGSL!
   *     Mexican-hat ridge detector + orthogonal edge-step suppressor across 8 angles,
   *     normalized by local photon+read noise sigma -> Inferno colormap RGBA8 + float sigma.
   */
  wispGlrt8Orient: /* wgsl */ `
    struct Params {
      dims: vec4<u32>,    // x=W_iso, y=H_iso, z=W_hr, w=H_hr
      wb: vec4<f32>,      // x=wb_r, y=wb_g, z=wb_b, w=noise_sigma_floor
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> rgb_hr: array<f32>;
    @group(0) @binding(2) var<storage, read_write> out_sigma: array<f32>;
    @group(0) @binding(3) var<storage, read_write> out_rgba: array<u32>;

    fn sample_luma(ix: i32, iy: i32) -> f32 {
      let Wi = i32(u.dims.x);
      let Hi = i32(u.dims.y);
      let Wh = i32(u.dims.z);
      let Hh = i32(u.dims.w);
      let cx = clamp(ix, 0, Wi - 1);
      let cy = clamp(iy, 0, Hi - 1);
      let hx = clamp((cx * Wh) / Wi, 0, Wh - 1);
      let hy = clamp((cy * Hh) / Hi, 0, Hh - 1);
      let N = u.dims.z * u.dims.w;
      let idx = u32(hy * Wh + hx);
      let r = max(rgb_hr[idx], 0.0) * u.wb.x;
      let g = max(rgb_hr[N + idx], 0.0) * u.wb.y;
      let b = max(rgb_hr[2u * N + idx], 0.0) * u.wb.z;
      return 0.20 * r + 0.45 * g + 0.35 * b;
    }

    fn inferno_rgba(t_in: f32) -> u32 {
      let x = clamp(t_in, 0.0, 1.0);
      let r = clamp(0.00021894 + x * (0.10651342 + x * (4.63316549 + x * (-6.42544432 + x * (3.70241095 - x * 1.03152116)))), 0.0, 1.0);
      let g = clamp(0.00165100 + x * (-0.00297600 + x * (0.43106000 + x * (2.56791000 + x * (-2.69745000 + x * 0.69980000)))), 0.0, 1.0);
      let b = clamp(0.01386600 + x * (2.14451000 + x * (-2.01105000 + x * (-3.15111000 + x * (5.20728000 - x * 1.56468000)))), 0.0, 1.0);
      return u32(r * 255.0 + 0.5) | (u32(g * 255.0 + 0.5) << 8u) | (u32(b * 255.0 + 0.5) << 16u) | (0xffu << 24u);
    }

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let W = i32(u.dims.x);
      let H = i32(u.dims.y);
      let x = i32(gid.x);
      let y = i32(gid.y);
      if (x >= W || y >= H) { return; }

      let center = sample_luma(x, y);
      // Local 9-point ring median/mean baseline for fast top-hat
      let ring_avg = 0.125 * (
        sample_luma(x - 4, y) + sample_luma(x + 4, y) +
        sample_luma(x, y - 4) + sample_luma(x, y + 4) +
        sample_luma(x - 3, y - 3) + sample_luma(x + 3, y - 3) +
        sample_luma(x - 3, y + 3) + sample_luma(x + 3, y + 3)
      );
      let sigma_loc = max(u.wb.w, sqrt(max(ring_avg, 0.0) * 0.025 + u.wb.w * u.wb.w));

      var max_resp = 0.0;
      const PI_8 = 0.3926990817;

      // 8 oriented Mexican-hat ridge filters + orthogonal step edge suppressors
      for (var ang = 0; ang < 8; ang++) {
        let th = f32(ang) * PI_8;
        let cs = cos(th);
        let sn = sin(th);

        var ridge_acc = 0.0;
        var step_acc = 0.0;
        var norm_r = 0.0;
        var norm_s = 0.0;

        for (var u_t = -3; u_t <= 3; u_t += 2) {
          let fu = f32(u_t);
          let env = exp(-0.5 * (fu / 2.8) * (fu / 2.8));
          for (var v_n = -3; v_n <= 3; v_n++) {
            let fv = f32(v_n);
            let sx = i32(round(f32(x) + cs * fu - sn * fv));
            let sy = i32(round(f32(y) + sn * fu + cs * fv));
            let val = sample_luma(sx, sy) - ring_avg;

            let y2 = (fv / 1.05) * (fv / 1.05);
            let g_v = exp(-0.5 * y2);
            let psi = env * (1.0 - y2) * g_v;
            let stp = env * (fv / 1.05) * g_v;

            ridge_acc += psi * val;
            step_acc += stp * val;
            norm_r += psi * psi;
            norm_s += stp * stp;
          }
        }

        let r_val = max(ridge_acc, -0.75 * ridge_acc) / sqrt(max(norm_r, 1e-6));
        let s_val = abs(step_acc) / sqrt(max(norm_s, 1e-6));
        let supp = 1.0 / (1.0 + pow(s_val / max(r_val * 1.4, 2.0 * sigma_loc), 2.0));
        max_resp = max(max_resp, r_val * supp);
      }

      let z_sig = max_resp / max(sigma_loc, 0.25);
      let idx = gid.y * u.dims.x + gid.x;
      out_sigma[idx] = z_sig;
      out_rgba[idx] = inferno_rgba(z_sig / 15.0);
    }
  `,

  /**
   * 17. High-quality Bilinear Resampler for Planar RGB `(3, H_in, W_in)` -> `(3, H_out, W_out)`.
   */
  resampleRgb: /* wgsl */ `
    struct Params {
      dims: vec4<u32>, // x=W_in, y=H_in, z=W_out, w=H_out
    };
    @group(0) @binding(0) var<uniform> u: Params;
    @group(0) @binding(1) var<storage, read> src: array<f32>;
    @group(0) @binding(2) var<storage, read_write> dst: array<f32>;

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let W_out = u.dims.z;
      let H_out = u.dims.w;
      if (gid.x >= W_out || gid.y >= H_out) { return; }

      let W_in = i32(u.dims.x);
      let H_in = i32(u.dims.y);
      let sx = (f32(gid.x) + 0.5) * (f32(W_in) / f32(W_out)) - 0.5;
      let sy = (f32(gid.y) + 0.5) * (f32(H_in) / f32(H_out)) - 0.5;
      let cx = clamp(sx, 0.0, f32(W_in - 1));
      let cy = clamp(sy, 0.0, f32(H_in - 1));
      let x0 = i32(floor(cx));
      let y0 = i32(floor(cy));
      let x1 = min(x0 + 1, W_in - 1);
      let y1 = min(y0 + 1, H_in - 1);
      let wx = cx - f32(x0);
      let wy = cy - f32(y0);

      let N_in = u.dims.x * u.dims.y;
      let N_out = W_out * H_out;
      let oIdx = gid.y * W_out + gid.x;

      for (var c: u32 = 0u; c < 3u; c++) {
        let cOff = c * N_in;
        let r0 = cOff + u32(y0 * W_in);
        let r1 = cOff + u32(y1 * W_in);
        let v00 = src[r0 + u32(x0)];
        let v01 = src[r0 + u32(x1)];
        let v10 = src[r1 + u32(x0)];
        let v11 = src[r1 + u32(x1)];
        dst[c * N_out + oIdx] = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11);
      }
    }
  `,
};

// ============================================================================
// 2. WebGPU Device Lifecycle & Pipeline Cache
// ============================================================================

let _gpuCtx = null;

/**
 * Checks browser WebGPU availability (`navigator.gpu` + adapter + device)
 * and returns `{ available, adapterInfo, limits, error }`.
 */
export async function isWebGPUAvailable() {
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    return { available: false, adapterInfo: null, error: 'navigator.gpu unavailable' };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      return { available: false, adapterInfo: null, error: 'No WebGPU adapter found' };
    }
    const infoObj = adapter.info || (typeof adapter.requestAdapterInfo === 'function'
      ? await adapter.requestAdapterInfo().catch(() => ({}))
      : {});
    const adapterInfo = {
      vendor: infoObj?.vendor || 'WebGPU',
      architecture: infoObj?.architecture || '',
      device: infoObj?.device || '',
      description: infoObj?.description || [infoObj?.vendor, infoObj?.architecture, infoObj?.device].filter(Boolean).join(' ') || 'WebGPU Compute GPU',
    };
    // Verify we can actually acquire a device
    const ctx = await getWebGPUContext();
    return {
      available: Boolean(ctx?.device),
      adapterInfo: ctx?.adapterInfo || adapterInfo,
      limits: ctx?.device ? {
        maxStorageBufferBindingSize: ctx.device.limits.maxStorageBufferBindingSize,
        maxBufferSize: ctx.device.limits.maxBufferSize,
      } : null,
    };
  } catch (err) {
    return { available: false, adapterInfo: null, error: String(err?.message || err) };
  }
}

async function getWebGPUContext() {
  if (_gpuCtx && _gpuCtx.device && !_gpuCtx.lost) return _gpuCtx;
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    throw new Error('WebGPU is not supported in this browser');
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('WebGPU adapter unavailable');

  const reqLimits = {};
  if (adapter.limits?.maxStorageBufferBindingSize) {
    reqLimits.maxStorageBufferBindingSize = Math.min(adapter.limits.maxStorageBufferBindingSize, 512 * 1024 * 1024);
  }
  if (adapter.limits?.maxBufferSize) {
    reqLimits.maxBufferSize = Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024);
  }
  if (adapter.limits?.maxStorageBuffersPerShaderStage) {
    reqLimits.maxStorageBuffersPerShaderStage = Math.min(adapter.limits.maxStorageBuffersPerShaderStage, 12);
  }

  const device = await adapter.requestDevice({ requiredLimits: reqLimits });
  const infoObj = adapter.info || (typeof adapter.requestAdapterInfo === 'function'
    ? await adapter.requestAdapterInfo().catch(() => ({}))
    : {});
  const adapterInfo = {
    vendor: infoObj?.vendor || 'WebGPU',
    architecture: infoObj?.architecture || '',
    device: infoObj?.device || '',
    description: infoObj?.description || [infoObj?.vendor, infoObj?.architecture, infoObj?.device].filter(Boolean).join(' ') || 'WebGPU Compute GPU',
  };

  const ctx = {
    adapter,
    device,
    adapterInfo,
    pipelines: new Map(),
    lost: false,
  };
  device.lost.then(() => {
    ctx.lost = true;
    if (_gpuCtx === ctx) _gpuCtx = null;
  });
  _gpuCtx = ctx;
  return ctx;
}

function getPipeline(ctx, shaderName) {
  let pipe = ctx.pipelines.get(shaderName);
  if (pipe) return pipe;
  const code = WGSL_SHADERS[shaderName];
  if (!code) throw new Error(`Unknown WGSL shader: ${shaderName}`);
  const module = ctx.device.createShaderModule({ label: shaderName, code });
  pipe = ctx.device.createComputePipeline({
    label: shaderName,
    layout: 'auto',
    compute: { module, entryPoint: 'main' },
  });
  ctx.pipelines.set(shaderName, pipe);
  return pipe;
}

// ============================================================================
// 3. Low-Level GPU Buffer & Dispatch Helpers
// ============================================================================

function align4(n) {
  return Math.max(4, (n + 3) & ~3);
}

function createStorageBuf(device, byteLength, usageExtra = 0, label = '') {
  return device.createBuffer({
    label,
    size: align4(byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST | usageExtra,
  });
}

function uploadStorageBuf(device, typedArr, label = '') {
  const bytes = new Uint8Array(typedArr.buffer, typedArr.byteOffset, typedArr.byteLength);
  const size = align4(bytes.byteLength);
  const buf = device.createBuffer({
    label,
    size,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  if (bytes.byteLength === size) {
    device.queue.writeBuffer(buf, 0, bytes);
  } else {
    const padded = new Uint8Array(size);
    padded.set(bytes);
    device.queue.writeBuffer(buf, 0, padded);
  }
  return buf;
}

function uploadUniformBuf(device, arrayBufferOrView, label = 'uniform') {
  const bytes = arrayBufferOrView instanceof ArrayBuffer
    ? new Uint8Array(arrayBufferOrView)
    : new Uint8Array(arrayBufferOrView.buffer, arrayBufferOrView.byteOffset, arrayBufferOrView.byteLength);
  const size = Math.max(16, (bytes.byteLength + 15) & ~15);
  const buf = device.createBuffer({
    label,
    size,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  if (bytes.byteLength === size) {
    device.queue.writeBuffer(buf, 0, bytes);
  } else {
    const padded = new Uint8Array(size);
    padded.set(bytes);
    device.queue.writeBuffer(buf, 0, padded);
  }
  return buf;
}

async function readbackBuf(device, srcBuf, byteLength) {
  const size = align4(byteLength);
  const staging = device.createBuffer({
    size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(srcBuf, 0, staging, 0, size);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const copy = staging.getMappedRange(0, byteLength).slice(0);
  staging.unmap();
  staging.destroy();
  return copy;
}

function dispatch2D(enc, ctx, shaderName, bindings, w, h, z = 1) {
  const pipe = getPipeline(ctx, shaderName);
  const bg = ctx.device.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: bindings.map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
  const pass = enc.beginComputePass({ label: shaderName });
  pass.setPipeline(pipe);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(Math.ceil(w / 16), Math.ceil(h / 16), z);
  pass.end();
}

function packUniforms(u32List, f32List = []) {
  const totalWords = u32List.length + f32List.length;
  const buf = new ArrayBuffer(Math.max(16, ((totalWords * 4 + 15) & ~15)));
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  for (let i = 0; i < u32List.length; i++) u32[i] = u32List[i] >>> 0;
  for (let i = 0; i < f32List.length; i++) f32[u32List.length + i] = f32List[i];
  return buf;
}

function unpackRgba16ToRgb16(rgba16Buf, w, h) {
  const u32 = new Uint32Array(rgba16Buf);
  const N = w * h;
  const out = new Uint16Array(N * 3);
  for (let i = 0; i < N; i++) {
    const w0 = u32[i * 2];
    const w1 = u32[i * 2 + 1];
    out[i * 3]     = w0 & 0xffff;
    out[i * 3 + 1] = (w0 >>> 16) & 0xffff;
    out[i * 3 + 2] = w1 & 0xffff;
  }
  return out;
}

function crop2D(src, fullW, y0, y1, x0, x1) {
  const h = y1 - y0;
  const w = x1 - x0;
  if (y0 === 0 && x0 === 0 && w === fullW && src.length === fullW * h) return src;
  const Ctor = src.constructor;
  const out = new Ctor(w * h);
  for (let y = 0; y < h; y++) {
    const sOff = (y0 + y) * fullW + x0;
    out.set(src.subarray(sOff, sOff + w), y * w);
  }
  return out;
}

function normalizeCalibration(cal) {
  if (cal && cal.masterDark100 && cal.lscBayer && cal.ccm && cal.hotMask) {
    return cal;
  }
  return buildDefaultCalibration(null);
}

async function runToneMapPass(ctx, rgbBuf, w, h, ccm, wb, exposureScale, shadowLift, cleanupList) {
  const { device } = ctx;
  const N = w * h;
  const outRgba8 = createStorageBuf(device, N * 4, 0, 'rgba8');
  const outRgba16 = createStorageBuf(device, N * 8, 0, 'rgba16');
  const uTone = uploadUniformBuf(device, packUniforms(
    [w, h, 0, 0],
    [
      wb[0], wb[1], wb[2], exposureScale / 900.0,
      shadowLift, 0, 0, 0,
      ccm[0], ccm[1], ccm[2], 0,
      ccm[3], ccm[4], ccm[5], 0,
      ccm[6], ccm[7], ccm[8], 0,
    ]
  ), 'uTone');
  cleanupList.push(outRgba8, outRgba16, uTone);

  const enc = device.createCommandEncoder();
  dispatch2D(enc, ctx, 'toneMapRgb', [uTone, rgbBuf, outRgba8, outRgba16], w, h);
  device.queue.submit([enc.finish()]);

  const [rgba8Raw, rgba16Raw] = await Promise.all([
    readbackBuf(device, outRgba8, N * 4),
    readbackBuf(device, outRgba16, N * 8),
  ]);
  const imageData = makeImageData(new Uint8ClampedArray(rgba8Raw), w, h);
  const rgb16 = unpackRgba16ToRgb16(rgba16Raw, w, h);
  return { imageData, rgb16 };
}

async function runSpectralPass(ctx, rgbBuf, rgbPlanarCpu, w, h, wb, cleanupList) {
  const { device } = ctx;
  const N = w * h;
  // Compute percentiles on strided CPU sample for exact auto-scaling matching engine.py
  const step = Math.max(1, Math.floor(N / 24000));
  const bs = [], rs = [], gs = [];
  for (let i = 0; i < N; i += step) {
    rs.push(Math.max(0, rgbPlanarCpu[i]) * wb[0]);
    gs.push(Math.max(0, rgbPlanarCpu[N + i]) * wb[1]);
    bs.push(Math.max(0, rgbPlanarCpu[2 * N + i]) * wb[2]);
  }
  bs.sort((a, b) => a - b);
  rs.sort((a, b) => a - b);
  gs.sort((a, b) => a - b);
  const bP99 = (bs[Math.floor(0.995 * (bs.length - 1))] || 200) + 1e-3;
  const rP99 = (rs[Math.floor(0.995 * (rs.length - 1))] || 200) + 1e-3;
  const epsRatio = Math.max((gs[Math.floor(0.05 * (gs.length - 1))] || 4.0) * 0.5, 2.0);

  const ratios = [];
  for (let i = 0; i < N; i += step) {
    const b = Math.max(0, rgbPlanarCpu[2 * N + i]) * wb[2];
    const r = Math.max(0, rgbPlanarCpu[i]) * wb[0];
    ratios.push(Math.log((b + epsRatio) / (r + epsRatio)));
  }
  ratios.sort((a, b) => a - b);
  const loR = ratios[Math.floor(0.02 * (ratios.length - 1))] ?? -1.0;
  const hiR = ratios[Math.floor(0.985 * (ratios.length - 1))] ?? 1.0;
  const invSpan = 1.0 / Math.max(hiR - loR, 1e-3);

  const outBlue = createStorageBuf(device, N * 4, 0, 'specBlue');
  const outRed = createStorageBuf(device, N * 4, 0, 'specRed');
  const outLogBr = createStorageBuf(device, N * 4, 0, 'specLogBR');
  const uSpec = uploadUniformBuf(device, packUniforms(
    [w, h, 0, 0],
    [wb[0], wb[1], wb[2], epsRatio, 1.0 / bP99, 1.0 / rP99, loR, invSpan]
  ), 'uSpec');
  cleanupList.push(outBlue, outRed, outLogBr, uSpec);

  const enc = device.createCommandEncoder();
  dispatch2D(enc, ctx, 'spectralOverlays', [uSpec, rgbBuf, outBlue, outRed, outLogBr], w, h);
  device.queue.submit([enc.finish()]);

  const [bRaw, rRaw, lRaw] = await Promise.all([
    readbackBuf(device, outBlue, N * 4),
    readbackBuf(device, outRed, N * 4),
    readbackBuf(device, outLogBr, N * 4),
  ]);
  return {
    spectral_blue_xray: makeImageData(new Uint8ClampedArray(bRaw), w, h),
    spectral_red_skin: makeImageData(new Uint8ClampedArray(rRaw), w, h),
    spectral_log_br: makeImageData(new Uint8ClampedArray(lRaw), w, h),
  };
}

// ============================================================================
// 4. Pipeline 1 — `runLiveQuickWebGPU` (< 20 ms!)
// ============================================================================

/**
 * Pipeline 1 (`< 20 ms` on GPU):
 * Master Dark + hot-pixel 4-neighbor inpaint + 17x17 LSC + Malvar-He-Cutler 5x5 GRBG demosaic
 * + WB + D65 CCM + filmic sRGB -> `{ imageData, rgb16, width, height, metrics, backend }`.
 */
export async function runLiveQuickWebGPU(raw100SumU16, nFrames = 4, options = {}) {
  const t0 = performance.now();
  const ctx = await getWebGPUContext();
  const { device } = ctx;
  const cal = normalizeCalibration(options.calibration);

  const isFull = raw100SumU16.length === RAW_W * RAW_H;
  const fullW = options.width || (isFull ? RAW_W : Math.round(Math.sqrt(raw100SumU16.length)));
  const fullH = options.height || (isFull ? RAW_H : Math.floor(raw100SumU16.length / fullW));
  const roiBox = isFull ? normalizeRoi(options.roi, fullH, fullW) : [0, fullH, 0, fullW];
  const [y0, y1, x0, x1] = roiBox;
  const w = x1 - x0;
  const h = y1 - y0;
  const N = w * h;

  const rawCrop = crop2D(raw100SumU16, fullW, y0, y1, x0, x1);
  const darkCrop = crop2D(cal.masterDark100, RAW_W, y0, y1, x0, x1);
  const lscCrop = crop2D(cal.lscBayer, RAW_W, y0, y1, x0, x1);
  const hotCrop = crop2D(cal.hotMask, RAW_W, y0, y1, x0, x1);

  const cleanup = [];
  try {
    const rawBuf = uploadStorageBuf(device, rawCrop, 'raw100');
    const darkBuf = uploadStorageBuf(device, darkCrop, 'dark100');
    const lscBuf = uploadStorageBuf(device, lscCrop, 'lsc');
    const hotBuf = uploadStorageBuf(device, hotCrop, 'hot');
    const aduBuf = createStorageBuf(device, N * 4, 0, 'adu100');
    const linBuf = createStorageBuf(device, N * 4, 0, 'lin100');
    const cleanBuf = createStorageBuf(device, N * 4, 0, 'clean100');
    const rgbBuf = createStorageBuf(device, 3 * N * 4, 0, 'rgbLin');

    const uPre = uploadUniformBuf(device, packUniforms([w, h, 1, 0], [1.0 / Math.max(1, nFrames), 1.0, 0, 0]), 'uPre');
    const uHot = uploadUniformBuf(device, packUniforms([w, h, 0, 0]), 'uHot');
    const uDem = uploadUniformBuf(device, packUniforms([w, h, y0 & 1, x0 & 1]), 'uDem');
    cleanup.push(rawBuf, darkBuf, lscBuf, hotBuf, aduBuf, linBuf, cleanBuf, rgbBuf, uPre, uHot, uDem);

    const enc = device.createCommandEncoder();
    dispatch2D(enc, ctx, 'preprocessBayer', [uPre, rawBuf, darkBuf, lscBuf, aduBuf, linBuf], w, h);
    dispatch2D(enc, ctx, 'inpaintHotPixels', [uHot, linBuf, hotBuf, cleanBuf], w, h);
    dispatch2D(enc, ctx, 'demosaicMalvar5x5', [uDem, cleanBuf, rgbBuf], w, h);
    device.queue.submit([enc.finish()]);

    let wb = options.wb || null;
    let expScale = options.exposureScale;
    let shadowLift = options.shadowLift;
    let rgbCpu = null;

    if (!options.fastVideo || !wb || expScale == null || shadowLift == null) {
      const [cleanRaw, rgbRaw] = await Promise.all([
        readbackBuf(device, cleanBuf, N * 4),
        readbackBuf(device, rgbBuf, 3 * N * 4),
      ]);
      const cleanCpu = new Float32Array(cleanRaw);
      rgbCpu = new Float32Array(rgbRaw);
      if (!wb) {
        wb = (isFull && w === RAW_W && h === RAW_H)
          ? estimateWbGains(cleanCpu, w, h, true)
          : [...DEFAULT_WB_GAINS];
      }
      const autoTone = autoToneParamsFromRgbPlanar(rgbCpu, w, h, wb);
      if (expScale == null) expScale = autoTone.exposureScale;
      if (shadowLift == null) shadowLift = autoTone.shadowLift;
    }

    const { imageData, rgb16 } = await runToneMapPass(ctx, rgbBuf, w, h, cal.ccm, wb, expScale, shadowLift, cleanup);
    const q = options.fastVideo ? {} : computeQualityMetrics(rgbCpu, w, h, 1, 1);
    const solveMs = performance.now() - t0;

    return {
      backend: 'webgpu',
      adapterInfo: ctx.adapterInfo,
      mode: 'live_quick',
      width: w,
      height: h,
      roi: roiBox,
      imageData,
      layers: { champion_rgb: imageData },
      rgb16,
      metrics: {
        mode: 'live_quick',
        backend: 'webgpu',
        device: ctx.adapterInfo.description,
        n_frames_100ms: nFrames,
        roi: roiBox,
        native_size: [w, h],
        output_size: [w, h],
        wb_gains: wb,
        tone: { exposure_scale: expScale, shadow_lift: shadowLift },
        uncalibrated: Boolean(cal.uncalibrated),
        warnings: [...(cal.warnings || [])],
        ...q,
        solve_time_ms: Number(solveMs.toFixed(1)),
        timing_s: { total_s: Number((solveMs / 1000.0).toFixed(3)) },
      },
    };
  } finally {
    for (const b of cleanup) { try { b.destroy(); } catch (_) {} }
  }
}

// ============================================================================
// 5. Pipeline 2 — `runLiveHdrWebGPU` (< 35 ms!)
// ============================================================================

/**
 * Pipeline 2 (`< 35 ms` on GPU):
 * Exact GC2053 3x3 max-dilated 400ms charge-blooming guard (890..955 ADU) +
 * 100ms hard-clip knee (1012..1019.5 ADU) + Poisson-Gaussian MVUE 15-Stop HDR +
 * Malvar 5x5 demosaic + Spectral X-Ray (Blue, Red, log(B/R) Turbo)!
 */
export async function runLiveHdrWebGPU(raw100SumU16, n100, raw400SumU16, n400, options = {}) {
  const t0 = performance.now();
  const ctx = await getWebGPUContext();
  const { device } = ctx;
  const cal = normalizeCalibration(options.calibration);
  const noise = cal.noise || DEFAULT_NOISE;
  const tRatio = noise.expRatio || 4.0;

  const isFull = raw100SumU16.length === RAW_W * RAW_H;
  const fullW = options.width || RAW_W;
  const fullH = options.height || RAW_H;
  const roiBox = isFull ? normalizeRoi(options.roi, fullH, fullW) : [0, fullH, 0, fullW];
  const [y0, y1, x0, x1] = roiBox;
  const w = x1 - x0;
  const h = y1 - y0;
  const N = w * h;

  const raw100Crop = crop2D(raw100SumU16, fullW, y0, y1, x0, x1);
  const raw400Crop = crop2D(raw400SumU16, fullW, y0, y1, x0, x1);
  const dark100Crop = crop2D(cal.masterDark100, RAW_W, y0, y1, x0, x1);
  const dark400Crop = crop2D(cal.masterDark400, RAW_W, y0, y1, x0, x1);
  const lscCrop = crop2D(cal.lscBayer, RAW_W, y0, y1, x0, x1);
  const hotCrop = crop2D(cal.hotMask, RAW_W, y0, y1, x0, x1);

  const cleanup = [];
  try {
    const raw100Buf = uploadStorageBuf(device, raw100Crop, 'raw100');
    const raw400Buf = uploadStorageBuf(device, raw400Crop, 'raw400');
    const dark100Buf = uploadStorageBuf(device, dark100Crop, 'dark100');
    const dark400Buf = uploadStorageBuf(device, dark400Crop, 'dark400');
    const lscBuf = uploadStorageBuf(device, lscCrop, 'lsc');
    const hotBuf = uploadStorageBuf(device, hotCrop, 'hot');

    const adu100Buf = createStorageBuf(device, N * 4, 0, 'adu100');
    const lin100Buf = createStorageBuf(device, N * 4, 0, 'lin100');
    const adu400Buf = createStorageBuf(device, N * 4, 0, 'adu400');
    const lin400Buf = createStorageBuf(device, N * 4, 0, 'lin400');
    const dil400Buf = createStorageBuf(device, N * 4, 0, 'dil400');
    const pilotBuf = createStorageBuf(device, N * 4, 0, 'pilot');
    const phiBuf = createStorageBuf(device, N * 4, 0, 'phiHdr');
    const tauBuf = createStorageBuf(device, N * 4, 0, 'tauHdr');
    const valBuf = createStorageBuf(device, N * 4, 0, 'valHdr');
    const cleanBuf = createStorageBuf(device, N * 4, 0, 'cleanHdr');
    const rgbBuf = createStorageBuf(device, 3 * N * 4, 0, 'rgbHdr');

    const uPre100 = uploadUniformBuf(device, packUniforms([w, h, 0, 0], [1.0 / Math.max(1, n100), 1.0, 0, 0]), 'uPre100');
    const uPre400 = uploadUniformBuf(device, packUniforms([w, h, 0, 0], [1.0 / Math.max(1, n400), 1.0 / tRatio, 0, 0]), 'uPre400');
    const uDims = uploadUniformBuf(device, packUniforms([w, h, 0, 0]), 'uDims');
    const uPilot = uploadUniformBuf(device, packUniforms([w, h, 0, 0], [tRatio, BLOOM_400_LO_ADU, BLOOM_400_HI_ADU, 0]), 'uPilot');
    const uMvue = uploadUniformBuf(device, packUniforms(
      [w, h, 0, 0],
      [
        BLOOM_400_LO_ADU, BLOOM_400_HI_ADU, SAT_100_LO_ADU, SAT_100_HI_ADU,
        noise.sigmaRead100 * noise.sigmaRead100, noise.gain100, 1.0 / Math.max(1, n100), tRatio,
        noise.sigmaRead400 * noise.sigmaRead400, noise.gain400, 1.0 / (Math.max(1, n400) * tRatio * tRatio), 0,
      ]
    ), 'uMvue');
    const uDem = uploadUniformBuf(device, packUniforms([w, h, y0 & 1, x0 & 1]), 'uDem');

    cleanup.push(
      raw100Buf, raw400Buf, dark100Buf, dark400Buf, lscBuf, hotBuf,
      adu100Buf, lin100Buf, adu400Buf, lin400Buf, dil400Buf, pilotBuf,
      phiBuf, tauBuf, valBuf, cleanBuf, rgbBuf,
      uPre100, uPre400, uDims, uPilot, uMvue, uDem
    );

    const enc = device.createCommandEncoder();
    dispatch2D(enc, ctx, 'preprocessBayer', [uPre100, raw100Buf, dark100Buf, lscBuf, adu100Buf, lin100Buf], w, h);
    dispatch2D(enc, ctx, 'preprocessBayer', [uPre400, raw400Buf, dark400Buf, lscBuf, adu400Buf, lin400Buf], w, h);
    dispatch2D(enc, ctx, 'dilateMax3x3', [uDims, adu400Buf, dil400Buf], w, h);
    dispatch2D(enc, ctx, 'pilotSmoothBayer', [uPilot, adu100Buf, adu400Buf, dil400Buf, dark100Buf, dark400Buf, pilotBuf], w, h);
    dispatch2D(enc, ctx, 'mvueHdrFuse', [uMvue, adu100Buf, dil400Buf, lin100Buf, lin400Buf, pilotBuf, lscBuf, hotBuf, phiBuf, tauBuf, valBuf], w, h);
    dispatch2D(enc, ctx, 'inpaintHotPixels', [uDims, phiBuf, hotBuf, cleanBuf], w, h);
    dispatch2D(enc, ctx, 'demosaicMalvar5x5', [uDem, cleanBuf, rgbBuf], w, h);
    device.queue.submit([enc.finish()]);

    let wb = options.wb || null;
    let expScale = options.exposureScale;
    let shadowLift = options.shadowLift;
    let rgbCpu = null;

    if (!options.fastVideo || !wb || expScale == null || shadowLift == null) {
      const [cleanRaw, rgbRaw] = await Promise.all([
        readbackBuf(device, cleanBuf, N * 4),
        readbackBuf(device, rgbBuf, 3 * N * 4),
      ]);
      const cleanCpu = new Float32Array(cleanRaw);
      rgbCpu = new Float32Array(rgbRaw);
      if (!wb) {
        wb = (isFull && w === RAW_W && h === RAW_H)
          ? estimateWbGains(cleanCpu, w, h, true)
          : [...DEFAULT_WB_GAINS];
      }
      const autoTone = autoToneParamsFromRgbPlanar(rgbCpu, w, h, wb);
      if (expScale == null) expScale = autoTone.exposureScale;
      if (shadowLift == null) shadowLift = autoTone.shadowLift;
    }

    const toneRes = await runToneMapPass(ctx, rgbBuf, w, h, cal.ccm, wb, expScale, shadowLift, cleanup);
    const { imageData, rgb16 } = toneRes;
    const spectral = options.fastVideo ? {} : await runSpectralPass(ctx, rgbBuf, rgbCpu, w, h, wb, cleanup);
    const q = options.fastVideo ? {} : computeQualityMetrics(rgbCpu, w, h, 1, 1);
    const solveMs = performance.now() - t0;

    return {
      backend: 'webgpu',
      adapterInfo: ctx.adapterInfo,
      mode: 'live_hdr',
      width: w,
      height: h,
      roi: roiBox,
      imageData,
      layers: {
        champion_rgb: imageData,
        ...spectral,
      },
      rgb16,
      metrics: {
        mode: 'live_hdr',
        backend: 'webgpu',
        device: ctx.adapterInfo.description,
        n_frames_100ms: n100,
        n_frames_400ms: n400,
        roi: roiBox,
        native_size: [w, h],
        output_size: [w, h],
        wb_gains: wb,
        tone: { exposure_scale: expScale, shadow_lift: shadowLift },
        uncalibrated: Boolean(cal.uncalibrated),
        warnings: [...(cal.warnings || [])],
        ...q,
        solve_time_ms: Number(solveMs.toFixed(1)),
        timing_s: { total_s: Number((solveMs / 1000.0).toFixed(3)) },
      },
    };
  } finally {
    for (const b of cleanup) { try { b.destroy(); } catch (_) {} }
  }
}

// ============================================================================
// 6. Pipeline 3 — `runStudioAstroWebGPU` (2-Stage A2 Instant + Hybrid C3+A3)
// ============================================================================

async function fuseStackMvueOnGpu(ctx, stack100, stack400, n100, n400, cal, roiBox) {
  const { device } = ctx;
  const noise = cal.noise || DEFAULT_NOISE;
  const tRatio = noise.expRatio || 4.0;
  const [y0, y1, x0, x1] = roiBox;
  const W = x1 - x0;
  const H = y1 - y0;
  const N = W * H;
  const K = stack100.length;

  const dark100Crop = crop2D(cal.masterDark100, RAW_W, y0, y1, x0, x1);
  const dark400Crop = crop2D(cal.masterDark400, RAW_W, y0, y1, x0, x1);
  const lscCrop = crop2D(cal.lscBayer, RAW_W, y0, y1, x0, x1);
  const hotCrop = crop2D(cal.hotMask, RAW_W, y0, y1, x0, x1);

  const phiStack = new Float32Array(K * N);
  const tauStack = new Float32Array(K * N);
  const valStack = new Float32Array(K * N);

  const cleanup = [];
  try {
    const dark100Buf = uploadStorageBuf(device, dark100Crop, 'd100');
    const dark400Buf = uploadStorageBuf(device, dark400Crop, 'd400');
    const lscBuf = uploadStorageBuf(device, lscCrop, 'lsc');
    const hotBuf = uploadStorageBuf(device, hotCrop, 'hot');

    const adu100Buf = createStorageBuf(device, N * 4);
    const lin100Buf = createStorageBuf(device, N * 4);
    const adu400Buf = createStorageBuf(device, N * 4);
    const lin400Buf = createStorageBuf(device, N * 4);
    const dil400Buf = createStorageBuf(device, N * 4);
    const pilotBuf = createStorageBuf(device, N * 4);
    const phiBuf = createStorageBuf(device, N * 4);
    const tauBuf = createStorageBuf(device, N * 4);
    const valBuf = createStorageBuf(device, N * 4);

    const uPre100 = uploadUniformBuf(device, packUniforms([W, H, 0, 0], [1.0 / Math.max(1, n100), 1.0, 0, 0]));
    const uPre400 = uploadUniformBuf(device, packUniforms([W, H, 0, 0], [1.0 / Math.max(1, n400), 1.0 / tRatio, 0, 0]));
    const uDims = uploadUniformBuf(device, packUniforms([W, H, 0, 0]));
    const uPilot = uploadUniformBuf(device, packUniforms([W, H, 0, 0], [tRatio, BLOOM_400_LO_ADU, BLOOM_400_HI_ADU, 0]));
    const uMvue = uploadUniformBuf(device, packUniforms(
      [W, H, 0, 0],
      [
        BLOOM_400_LO_ADU, BLOOM_400_HI_ADU, SAT_100_LO_ADU, SAT_100_HI_ADU,
        noise.sigmaRead100 * noise.sigmaRead100, noise.gain100, 1.0 / Math.max(1, n100), tRatio,
        noise.sigmaRead400 * noise.sigmaRead400, noise.gain400, 1.0 / (Math.max(1, n400) * tRatio * tRatio), 0,
      ]
    ));
    cleanup.push(
      dark100Buf, dark400Buf, lscBuf, hotBuf,
      adu100Buf, lin100Buf, adu400Buf, lin400Buf, dil400Buf, pilotBuf, phiBuf, tauBuf, valBuf,
      uPre100, uPre400, uDims, uPilot, uMvue
    );

    for (let k = 0; k < K; k++) {
      const r100Crop = crop2D(stack100[k], RAW_W, y0, y1, x0, x1);
      const r400Crop = crop2D(stack400[k], RAW_W, y0, y1, x0, x1);
      const r100Buf = uploadStorageBuf(device, r100Crop, `r100_${k}`);
      const r400Buf = uploadStorageBuf(device, r400Crop, `r400_${k}`);
      const enc = device.createCommandEncoder();
      dispatch2D(enc, ctx, 'preprocessBayer', [uPre100, r100Buf, dark100Buf, lscBuf, adu100Buf, lin100Buf], W, H);
      dispatch2D(enc, ctx, 'preprocessBayer', [uPre400, r400Buf, dark400Buf, lscBuf, adu400Buf, lin400Buf], W, H);
      dispatch2D(enc, ctx, 'dilateMax3x3', [uDims, adu400Buf, dil400Buf], W, H);
      dispatch2D(enc, ctx, 'pilotSmoothBayer', [uPilot, adu100Buf, adu400Buf, dil400Buf, dark100Buf, dark400Buf, pilotBuf], W, H);
      dispatch2D(enc, ctx, 'mvueHdrFuse', [uMvue, adu100Buf, dil400Buf, lin100Buf, lin400Buf, pilotBuf, lscBuf, hotBuf, phiBuf, tauBuf, valBuf], W, H);
      device.queue.submit([enc.finish()]);

      const [pRaw, tRaw, vRaw] = await Promise.all([
        readbackBuf(device, phiBuf, N * 4),
        readbackBuf(device, tauBuf, N * 4),
        readbackBuf(device, valBuf, N * 4),
      ]);
      phiStack.set(new Float32Array(pRaw), k * N);
      tauStack.set(new Float32Array(tRaw), k * N);
      valStack.set(new Float32Array(vRaw), k * N);
      r100Buf.destroy();
      r400Buf.destroy();
    }
    return { phiStack, tauStack, valStack };
  } finally {
    for (const b of cleanup) { try { b.destroy(); } catch (_) {} }
  }
}

/**
 * Pipeline 3 — Full 2-Stage Studio 4x-V AstroScan in WebGPU Compute (WGSL):
 *   - Stage A (< 0.25 s): Bayer-Domain Anisotropic Drizzle (4x-V x 2x-H) + 10-iter RL-TV
 *       -> invokes `options.onPreviewReady(imageData, { preview_a2 })` immediately!
 *   - Stage B (~2-6 s): Hybrid C3 + A3 Co-Champion (55 GPU iterations) with exact erf PSF,
 *       spatially-varying Z-warp, GRBG Bayer mask, smooth B_static dock de-ghosting,
 *       WB-neutral Weber-log Farsiu BTV (luma + R-G/B-G chroma), Adam, and max(x, 1e-4)!
 *   - Stage C: Champion 4x-V RGB, A2 Instant, Blue X-Ray, Red Skin, log(B/R),
 *       8-Orientation GLRT Wisp sigma-Map, and lossless RGB16!
 */
export async function runStudioAstroWebGPU(stack100, stack400, zLevelsMm, options = {}) {
  const t0 = performance.now();
  const ctx = await getWebGPUContext();
  const { device } = ctx;
  const cal = normalizeCalibration(options.calibration);
  const n100 = options.n100 || 6;
  const n400 = options.n400 || 3;
  const iters = Math.max(20, Math.min(80, options.iters || 55));
  const onProgress = options.onProgress || null;
  const onPreviewReady = options.onPreviewReady || null;

  const roiBox = normalizeRoi(options.roi, RAW_H, RAW_W);
  const [y0, y1, x0, x1] = roiBox;
  const W = x1 - x0;
  const H = y1 - y0;
  const N = W * H;
  const K = stack100.length;
  if (K < 2) throw new Error('Studio AstroScan requires at least 2 Z-levels');

  // Guard HR grid size against device maxStorageBufferBindingSize
  const maxBind = device.limits?.maxStorageBufferBindingSize || (128 * 1024 * 1024);
  let sy = SCALE_Y;
  let sx = SCALE_X;
  while (3 * (W * sx) * (H * sy) * 4 > maxBind * 0.85 && sy > 2) {
    sy = 2;
    sx = 2;
  }
  const W_hr = W * sx;
  const H_hr = H * sy;
  const hrN = W_hr * H_hr;

  // Isotropic output target (bounded cleanly inside maxStorageBufferBindingSize)
  let outW = W * sy;
  let outH = H * sy;
  while (outW * outH * 8 > maxBind * 0.85 || outW > 4096 || outH > 4096) {
    outW = Math.max(W, outW >> 1);
    outH = Math.max(H, outH >> 1);
  }
  const offsets = getBayerOffsets(y0, x0);
  const parityBits = (y0 & 1) | ((x0 & 1) << 1);

  const dzRel = new Float32Array(K);
  for (let k = 0; k < K; k++) dzRel[k] = Number(zLevelsMm[k]) - Number(zLevelsMm[0]);

  onProgress?.('MVUE HDR', 12, 'Fusing 15-stop bloom-safe MVUE HDR across Z-stack on WebGPU...');
  const tMvue0 = performance.now();
  const { phiStack, tauStack, valStack } = await fuseStackMvueOnGpu(ctx, stack100, stack400, n100, n400, cal, roiBox);
  const mvueMs = performance.now() - tMvue0;

  onProgress?.('Z-Warp', 22, 'Tracking spatially-varying 2D depth-plane perspective warp...');
  const tWarp0 = performance.now();
  const warp = estimateZWarpAffineJS(phiStack, valStack, dzRel, K, H, W, offsets);
  const matte = estimateMotionAlphaPriorJS(phiStack, valStack, dzRel, K, H, W, warp.uRate, warp.vRate, offsets);
  const warpMs = performance.now() - tWarp0;

  // Compute WB & radiometric scale from ref level 0
  const phi0 = phiStack.subarray(0, N);
  const wb = options.wb || [...DEFAULT_WB_GAINS];
  const autoTone = autoToneParamsFromBayer(phi0, W, H, wb);
  const expScale = options.exposureScale ?? autoTone.exposureScale;
  const shadowLift = options.shadowLift ?? autoTone.shadowLift;

  // Radiometric normalization (96th percentile of valid pixels)
  const validVals = [];
  for (let i = 0; i < N; i += 4) if (valStack[i] > 0.5) validVals.push(phi0[i]);
  validVals.sort((a, b) => a - b);
  const normS = Math.max(40.0, validVals[Math.floor(0.96 * (validVals.length - 1))] || 200.0);

  // Median static background init (normalized)
  const bStaticInit = new Float32Array(N);
  const tmpK = new Float32Array(K);
  for (let i = 0; i < N; i++) {
    for (let k = 0; k < K; k++) tmpK[k] = phiStack[k * N + i];
    tmpK.sort();
    bStaticInit[i] = Math.max(tmpK[K >> 1] / normS, 1e-4);
  }

  // Exact analytic erf lens+boxcar 1D PSF kernels (sigma_y=0.722, sigma_x=0.618 px native)
  const psfY = makeExactPsf1D(options.sigmaY ?? 0.722, sy, 0.88, 11);
  const psfX = makeExactPsf1D(options.sigmaX ?? 0.618, sx, 0.88, 11);

  const cleanup = [];
  try {
    // Upload shared stack buffers
    const phiStackBuf = uploadStorageBuf(device, phiStack, 'phiStack');
    const tauStackBuf = uploadStorageBuf(device, tauStack, 'tauStack');
    const valStackBuf = uploadStorageBuf(device, valStack, 'valStack');
    const dzBuf = uploadStorageBuf(device, dzRel, 'dzRel');
    const uRateBuf = uploadStorageBuf(device, warp.uRate, 'uRate');
    const vRateBuf = uploadStorageBuf(device, warp.vRate, 'vRate');
    const alphaBuf = uploadStorageBuf(device, matte.alphaFull, 'alphaNat');
    const bStaticBuf = uploadStorageBuf(device, bStaticInit, 'bStatic');
    const kPsfYBuf = uploadStorageBuf(device, psfY.kernel, 'psfY');
    const kPsfXBuf = uploadStorageBuf(device, psfX.kernel, 'psfX');

    // Demosaic ref level 0 & resample to HR as clean Drizzle fallback init
    const phi0Buf = uploadStorageBuf(device, phi0, 'phi0');
    const hotCrop = crop2D(cal.hotMask, RAW_W, y0, y1, x0, x1);
    const hotBuf = uploadStorageBuf(device, hotCrop, 'hot');
    const clean0Buf = createStorageBuf(device, N * 4, 0, 'clean0');
    const rgb0Buf = createStorageBuf(device, 3 * N * 4, 0, 'rgb0');
    const initHrBuf = createStorageBuf(device, 3 * hrN * 4, 0, 'initHr');

    const drizBuf = createStorageBuf(device, 3 * hrN * 4, 0, 'drizHr');
    const rlCurBuf = createStorageBuf(device, 3 * hrN * 4, 0, 'rlCur');
    const rlNextBuf = createStorageBuf(device, 3 * hrN * 4, 0, 'rlNext');
    const tmpHrBuf = createStorageBuf(device, 3 * hrN * 4, 0, 'tmpHr');
    const tmpHrBuf2 = createStorageBuf(device, 3 * hrN * 4, 0, 'tmpHr2');

    const uHot = uploadUniformBuf(device, packUniforms([W, H, 0, 0]));
    const uDem = uploadUniformBuf(device, packUniforms([W, H, y0 & 1, x0 & 1]));
    const uResInit = uploadUniformBuf(device, packUniforms([W, H, W_hr, H_hr]));
    const uDriz = uploadUniformBuf(device, packUniforms(
      [W, H, K, parityBits, W_hr, H_hr, sy, sx],
      [0.5 * 0.66 * sy, 0.5 * 0.90 * sx, 0.5 * 0.72 * sy, 0.5 * 1.55 * sx]
    ));
    const uPsfX = uploadUniformBuf(device, packUniforms([W_hr, H_hr, psfX.radius, 0]));
    const uPsfY = uploadUniformBuf(device, packUniforms([W_hr, H_hr, psfY.radius, 1]));
    const uRlRat = uploadUniformBuf(device, packUniforms([W_hr, H_hr, 0, 0], [0.02 * normS, 0, 0, 0]));
    const uRlUpd = uploadUniformBuf(device, packUniforms([W_hr, H_hr, 0, 0], [0.008, 0.012 * normS, 0.30, 0.02 * normS]));

    cleanup.push(
      phiStackBuf, tauStackBuf, valStackBuf, dzBuf, uRateBuf, vRateBuf, alphaBuf, bStaticBuf,
      kPsfYBuf, kPsfXBuf, phi0Buf, hotBuf, clean0Buf, rgb0Buf, initHrBuf,
      drizBuf, rlCurBuf, rlNextBuf, tmpHrBuf, tmpHrBuf2,
      uHot, uDem, uResInit, uDriz, uPsfX, uPsfY, uRlRat, uRlUpd
    );

    // ── STAGE A: < 0.25 s A2 Instant Preview (Bayer Drizzle 4x-V x 2x-H + 10-iter RL-TV) ──
    onProgress?.('A2 Preview', 32, 'Running WebGPU Anisotropic Bayer Drizzle + 10-iter RL-TV...');
    const tA2_0 = performance.now();
    {
      const enc = device.createCommandEncoder();
      dispatch2D(enc, ctx, 'inpaintHotPixels', [uHot, phi0Buf, hotBuf, clean0Buf], W, H);
      dispatch2D(enc, ctx, 'demosaicMalvar5x5', [uDem, clean0Buf, rgb0Buf], W, H);
      dispatch2D(enc, ctx, 'resampleRgb', [uResInit, rgb0Buf, initHrBuf], W_hr, H_hr);
      dispatch2D(enc, ctx, 'drizzleAniso4x2', [uDriz, phiStackBuf, tauStackBuf, valStackBuf, dzBuf, uRateBuf, vRateBuf, initHrBuf, drizBuf], W_hr, H_hr);
      enc.copyBufferToBuffer(drizBuf, 0, rlCurBuf, 0, 3 * hrN * 4);

      // 10 iterations of Clamped RL-TV on GPU
      for (let it = 0; it < 10; it++) {
        // ho = PSF(rlCur)
        dispatch2D(enc, ctx, 'psfConvSeparable', [uPsfX, rlCurBuf, kPsfXBuf, tmpHrBuf], W_hr, H_hr);
        dispatch2D(enc, ctx, 'psfConvSeparable', [uPsfY, tmpHrBuf, kPsfYBuf, tmpHrBuf2], W_hr, H_hr);
        // ratio = driz / ho
        dispatch2D(enc, ctx, 'rlRatio', [uRlRat, drizBuf, tmpHrBuf2, tmpHrBuf], W_hr, H_hr);
        // bp = PSF^T(ratio)
        dispatch2D(enc, ctx, 'psfConvSeparable', [uPsfX, tmpHrBuf, kPsfXBuf, tmpHrBuf2], W_hr, H_hr);
        dispatch2D(enc, ctx, 'psfConvSeparable', [uPsfY, tmpHrBuf2, kPsfYBuf, tmpHrBuf], W_hr, H_hr);
        // rlNext = rlCur * bp / (1 - lam*divTV)
        dispatch2D(enc, ctx, 'rlTvUpdate', [uRlUpd, rlCurBuf, tmpHrBuf, rlNextBuf], W_hr, H_hr);
        enc.copyBufferToBuffer(rlNextBuf, 0, rlCurBuf, 0, 3 * hrN * 4);
      }
      device.queue.submit([enc.finish()]);
    }

    // Resample A2 preview to isotropic output & deliver immediately via `onPreviewReady`!
    const a2IsoBuf = createStorageBuf(device, 3 * outW * outH * 4, 0, 'a2Iso');
    const uResIso = uploadUniformBuf(device, packUniforms([W_hr, H_hr, outW, outH]));
    cleanup.push(a2IsoBuf, uResIso);
    {
      const enc = device.createCommandEncoder();
      dispatch2D(enc, ctx, 'resampleRgb', [uResIso, rlCurBuf, a2IsoBuf], outW, outH);
      device.queue.submit([enc.finish()]);
    }
    const { imageData: a2ImageData } = await runToneMapPass(ctx, a2IsoBuf, outW, outH, cal.ccm, wb, expScale, shadowLift, cleanup);
    const a2Ms = performance.now() - tA2_0;

    if (onPreviewReady) {
      await onPreviewReady(a2ImageData, { preview_a2: a2ImageData, a2_ms: a2Ms });
    }
    onProgress?.('Hybrid C3+A3', 45, `A2 Instant ready (${Math.round(a2Ms)} ms)! Solving Hybrid C3+A3 Co-Champion (${iters} GPU iters)...`);

    // ── STAGE B: Hybrid C3 + A3 Co-Champion in WGSL Compute (55 GPU iterations!) ──
    const tC3_0 = performance.now();
    // Initialize X_bed (normalized by normS) directly from A2 solution!
    const a2Raw = await readbackBuf(device, rlCurBuf, 3 * hrN * 4);
    const xInitNorm = new Float32Array(a2Raw);
    for (let i = 0; i < xInitNorm.length; i++) {
      xInitNorm[i] = Math.max(xInitNorm[i] / normS, 1e-4);
    }

    const xBedBuf = uploadStorageBuf(device, xInitNorm, 'xBed');
    const adamMBuf = createStorageBuf(device, 3 * hrN * 4, 0, 'adamM');
    const adamVBuf = createStorageBuf(device, 3 * hrN * 4, 0, 'adamV');
    const dLBuf = createStorageBuf(device, K * N * 4, 0, 'dLdPred');
    const gradPsfBuf = createStorageBuf(device, 3 * hrN * 4, 0, 'gradPsf');
    const gradDataBuf = createStorageBuf(device, 3 * hrN * 4, 0, 'gradData');
    cleanup.push(xBedBuf, adamMBuf, adamVBuf, dLBuf, gradPsfBuf, gradDataBuf);

    // Zero Adam state
    {
      const zeros = new Uint8Array(3 * hrN * 4);
      device.queue.writeBuffer(adamMBuf, 0, zeros);
      device.queue.writeBuffer(adamVBuf, 0, zeros);
    }

    const varFloorNorm = (0.32 * 0.32) / (normS * normS);
    const invTotalW = 1.0 / Math.max(1.0, K * N * 0.85);
    const uFwd = uploadUniformBuf(device, packUniforms(
      [W, H, K, parityBits, W_hr, H_hr, sy, sx],
      [1.0 / normS, varFloorNorm, 2.5, invTotalW]
    ));
    const uAdj = uploadUniformBuf(device, packUniforms([W, H, K, parityBits, W_hr, H_hr, sy, sx]));
    const weberFloor = Math.max(8.0 / normS, 0.022);
    const uBg = uploadUniformBuf(device, packUniforms([W, H, K, 0], [0.018, 0.0025, weberFloor, 0]));
    cleanup.push(uFwd, uAdj, uBg);

    const lrMax = 0.016;
    const lrMin = 0.0018;
    const b1 = 0.9;
    const b2 = 0.999;
    // Scale BTV weights per-pixel (since data loss is normalized by K*N)
    const btvScale = (options.btvWeight ?? 22.0) / Math.max(1, hrN);
    const lamLuma = btvScale * 0.32;
    const lamChroma = btvScale * 0.68;

    const uAdamBufs = [];
    for (let it = 0; it < iters; it++) {
      const tCos = 0.5 * (1.0 + Math.cos(Math.PI * (it / Math.max(1, iters - 1))));
      const lr = lrMin + (lrMax - lrMin) * tCos;
      const invBc1 = 1.0 / (1.0 - Math.pow(b1, it + 1));
      const invBc2 = 1.0 / (1.0 - Math.pow(b2, it + 1));

      const uAdam = uploadUniformBuf(device, packUniforms(
        [W_hr, H_hr, sy, sx],
        [
          wb[0], wb[1], wb[2], weberFloor,
          lamLuma, lamChroma, lr, 1e-4,
          b1, b2, invBc1, invBc2,
        ]
      ));
      uAdamBufs.push(uAdam);

      const enc = device.createCommandEncoder();
      // 1. Forward separable PSF convolution: x_psf = H * X_bed
      dispatch2D(enc, ctx, 'psfConvSeparable', [uPsfX, xBedBuf, kPsfXBuf, tmpHrBuf], W_hr, H_hr);
      dispatch2D(enc, ctx, 'psfConvSeparable', [uPsfY, tmpHrBuf, kPsfYBuf, tmpHrBuf2], W_hr, H_hr);
      // 2. Forward warped GRBG Bayer gather + B_static + Whitened Huber residual
      dispatch2D(enc, ctx, 'c3a3ForwardResidual', [
        uFwd, tmpHrBuf2, phiStackBuf, tauStackBuf, valStackBuf, dzBuf, uRateBuf, vRateBuf, alphaBuf, bStaticBuf, dLBuf,
      ], W, H, K);
      // 3. Exact gather-mode adjoint of Bayer sampling -> gradPsf
      dispatch2D(enc, ctx, 'c3a3AdjointGather', [
        uAdj, dLBuf, dzBuf, uRateBuf, vRateBuf, alphaBuf, gradPsfBuf,
      ], W_hr, H_hr);
      // 4. Adjoint separable PSF convolution -> gradData
      dispatch2D(enc, ctx, 'psfConvSeparable', [uPsfX, gradPsfBuf, kPsfXBuf, tmpHrBuf], W_hr, H_hr);
      dispatch2D(enc, ctx, 'psfConvSeparable', [uPsfY, tmpHrBuf, kPsfYBuf, gradDataBuf], W_hr, H_hr);
      // 5. Weber-log Farsiu BTV + Adam + Projected positivity max(x, 1e-4)
      dispatch2D(enc, ctx, 'c3a3WeberBtvAdam', [uAdam, gradDataBuf, xBedBuf, adamMBuf, adamVBuf], W_hr, H_hr);
      // 6. Stationary dock background update
      if (matte.hasStaticWall) {
        dispatch2D(enc, ctx, 'c3a3UpdateStaticBg', [uBg, dLBuf, alphaBuf, bStaticBuf], W, H);
      }
      device.queue.submit([enc.finish()]);

      if ((it + 1) % 8 === 0 || it === iters - 1) {
        await device.queue.onSubmittedWorkDone();
        const pct = 45 + Math.round(42 * ((it + 1) / iters));
        onProgress?.('Hybrid C3+A3', pct, `WebGPU Hybrid C3+A3 iteration ${it + 1}/${iters}...`);
      }
    }
    for (const ub of uAdamBufs) { try { ub.destroy(); } catch (_) {} }
    const c3Ms = performance.now() - tC3_0;

    // Rescale X_bed back to linear DN & composite stationary wall smoothly if present
    onProgress?.('Spectral & Wisp', 90, 'Generating Spectral X-Ray, 8-Orient GLRT Wisp σ-Map & 16-bit PNG...');
    const tPost0 = performance.now();
    const xBedNormRaw = await readbackBuf(device, xBedBuf, 3 * hrN * 4);
    const xBedLin = new Float32Array(xBedNormRaw);
    for (let i = 0; i < xBedLin.length; i++) xBedLin[i] = Math.max(0.0, xBedLin[i] * normS);

    const xBedLinBuf = uploadStorageBuf(device, xBedLin, 'xBedLin');
    const champIsoBuf = createStorageBuf(device, 3 * outW * outH * 4, 0, 'champIso');
    const wispW = Math.min(outW, W * 2);
    const wispH = Math.min(outH, H * 2);
    const wispSigBuf = createStorageBuf(device, wispW * wispH * 4, 0, 'wispSig');
    const wispRgbaBuf = createStorageBuf(device, wispW * wispH * 4, 0, 'wispRgba');
    const uWisp = uploadUniformBuf(device, packUniforms([wispW, wispH, W_hr, H_hr], [wb[0], wb[1], wb[2], 0.45]));
    cleanup.push(xBedLinBuf, champIsoBuf, wispSigBuf, wispRgbaBuf, uWisp);

    {
      const enc = device.createCommandEncoder();
      dispatch2D(enc, ctx, 'resampleRgb', [uResIso, xBedLinBuf, champIsoBuf], outW, outH);
      dispatch2D(enc, ctx, 'wispGlrt8Orient', [uWisp, xBedLinBuf, wispSigBuf, wispRgbaBuf], wispW, wispH);
      device.queue.submit([enc.finish()]);
    }

    const [champIsoRaw, wispSigRaw, wispRgbaRaw] = await Promise.all([
      readbackBuf(device, champIsoBuf, 3 * outW * outH * 4),
      readbackBuf(device, wispSigBuf, wispW * wispH * 4),
      readbackBuf(device, wispRgbaBuf, wispW * wispH * 4),
    ]);
    const champIsoCpu = new Float32Array(champIsoRaw);
    const wispSigCpu = new Float32Array(wispSigRaw);

    const [{ imageData: champImageData, rgb16 }, spectral] = await Promise.all([
      runToneMapPass(ctx, champIsoBuf, outW, outH, cal.ccm, wb, expScale, shadowLift, cleanup),
      runSpectralPass(ctx, champIsoBuf, champIsoCpu, outW, outH, wb, cleanup),
    ]);

    const wispImageData = makeImageData(new Uint8ClampedArray(wispRgbaRaw), wispW, wispH);
    let wispPeak = 0.0;
    let wispAbove5 = 0;
    for (let i = 0; i < wispSigCpu.length; i++) {
      const v = wispSigCpu[i];
      if (v > wispPeak) wispPeak = v;
      if (v >= 5.0) wispAbove5++;
    }

    const q = computeQualityMetrics(xBedLin, W_hr, H_hr, sy, sx);
    const postMs = performance.now() - tPost0;
    const totalMs = performance.now() - t0;

    onProgress?.('Complete', 100, `WebGPU Studio 4×-V complete in ${(totalMs / 1000).toFixed(2)}s!`);

    return {
      backend: 'webgpu',
      adapterInfo: ctx.adapterInfo,
      mode: 'studio_astro',
      width: outW,
      height: outH,
      roi: roiBox,
      imageData: champImageData,
      layers: {
        champion_rgb: champImageData,
        preview_a2: a2ImageData,
        spectral_blue_xray: spectral.spectral_blue_xray,
        spectral_red_skin: spectral.spectral_red_skin,
        spectral_log_br: spectral.spectral_log_br,
        wisp_sigma_map: wispImageData,
      },
      rgb16,
      metrics: {
        mode: 'studio_champion_hybrid',
        solver: 'WebGPU_Hybrid_C3_A3_CoChampion',
        backend: 'webgpu',
        device: ctx.adapterInfo.description,
        n_levels: K,
        n_frames_100ms: n100,
        n_frames_400ms: n400,
        roi: roiBox,
        native_size: [W, H],
        hr_grid_size: [W_hr, H_hr],
        output_size: [outW, outH],
        wb_gains: wb,
        tone: { exposure_scale: expScale, shadow_lift: shadowLift },
        uncalibrated: Boolean(cal.uncalibrated),
        warnings: [...(cal.warnings || [])],
        ...q,
        deghost_static_wall_frac: matte.staticWallFrac,
        deghost_pct: Number((matte.staticWallFrac * 100.0).toFixed(1)),
        wisp_peak_sigma: Number(wispPeak.toFixed(2)),
        wisp_area_5sigma_pct: Number(((100.0 * wispAbove5) / Math.max(1, wispSigCpu.length)).toFixed(3)),
        warp_u_px_per_mm: warp.u0Glob,
        warp_v_px_per_mm: warp.v0Glob,
        solve_time_ms: Number(totalMs.toFixed(1)),
        timing_s: {
          mvue_s: Number((mvueMs / 1000.0).toFixed(3)),
          warp_s: Number((warpMs / 1000.0).toFixed(3)),
          preview_a2_s: Number((a2Ms / 1000.0).toFixed(3)),
          champion_s: Number((c3Ms / 1000.0).toFixed(3)),
          post_s: Number((postMs / 1000.0).toFixed(3)),
          total_s: Number((totalMs / 1000.0).toFixed(3)),
        },
      },
    };
  } finally {
    for (const b of cleanup) { try { b.destroy(); } catch (_) {} }
  }
}

export async function calibrateDarkWebGPU(raw100SumU16, n100, raw400SumU16, n400, calStore = null) {
  const res = computeAmbientCancelledMasterDarkJS(raw100SumU16, n100, raw400SumU16, n400, RAW_W, RAW_H);
  if (calStore && typeof calStore.saveDarkCalibration === 'function') {
    await calStore.saveDarkCalibration(res);
  }
  return res;
}
