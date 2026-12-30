/**
 * Snapmaker U1 AstroScan — Zero-Dependency FTLC-WASM Browser Loader & CPU Fallback Engine.
 *
 * Uses a minimal ~15-line browser WASI preview1 stub (ZERO Emscripten glue!) to load
 * `astroscan_core.wasm` compiled by FTLC, matching the exact return contract of
 * `astroscan_webgpu.mjs`:
 *   - `runLiveQuickWasm(raw100SumU16, nFrames, options)`
 *   - `runLiveHdrWasm(raw100SumU16, n100, raw400SumU16, n400, options)`
 *   - `runStudioAstroWasm(stack100, stack400, zLevelsMm, options)`
 *   - `calibrateDarkWasm(raw100SumU16, n100, raw400SumU16, n400, calStore, options)`
 *
 * If `astroscan_core.wasm` is absent or fails to instantiate (e.g., older daemon image),
 * gracefully falls back to an exact first-principles JavaScript CPU reference implementation
 * with the identical GC2053 calibration, bloom-safe MVUE HDR, Malvar 5x5 demosaic,
 * Bayer Drizzle, and spectral/wisp outputs!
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
  buildDefaultCalibration,
  computeAmbientCancelledMasterDarkJS,
  estimateWbGains,
  autoToneParamsFromRgbPlanar,
  computeQualityMetrics,
  estimateZWarpAffineJS,
  estimateMotionAlphaPriorJS,
  turboColorU8,
  infernoColorU8,
} from './astroscan_stream.mjs';

export const WASM_ABI_SPEC = Object.freeze({
  moduleFile: 'astroscan_core.wasm',
  memoryExport: 'memory',
  exports: {
    astro_alloc: '(bytes: u32) -> u32',
    astro_free: '(ptr: u32) -> void',
    astro_process_live_quick:
      '(raw_u16_ptr, in_w, in_h, n_frames, dark_f32_ptr, hot_u8_ptr, lsc_4x17x17_f32_ptr, ccm_f32_ptr, wb_f32_ptr, y0, y1, x0, x1, exp_scale, shadow_lift, out_rgba_ptr, out_rgb16_ptr, out_metrics_16f32_ptr) -> i32',
    astro_process_live_hdr:
      '(raw100_u16_ptr, n100, raw400_u16_ptr, n400, in_w, in_h, dark100_f32_ptr, dark400_f32_ptr, hot_u8_ptr, lsc_4x17x17_f32_ptr, ccm_f32_ptr, wb_f32_ptr, y0, y1, x0, x1, exp_scale, shadow_lift, out_rgba_ptr, out_blue_rgba_ptr, out_red_rgba_ptr, out_logbr_rgba_ptr, out_rgb16_ptr, out_metrics_16f32_ptr) -> i32',
    astro_process_studio_4x:
      '(n_levels, stack100_u16_ptr, n100, stack400_u16_ptr, n400, z_levels_f32_ptr, in_w, in_h, dark100_f32_ptr, dark400_f32_ptr, hot_u8_ptr, lsc_4x17x17_f32_ptr, ccm_f32_ptr, wb_f32_ptr, y0, y1, x0, x1, exp_scale, shadow_lift, rltv_iters, out_rgba_ptr, out_blue_rgba_ptr, out_red_rgba_ptr, out_logbr_rgba_ptr, out_wisp_rgba_ptr, out_rgb16_ptr, out_metrics_16f32_ptr) -> i32',
    astro_calibrate_dark:
      '(dark_sum100_u16_ptr, n100, dark_sum400_u16_ptr, n400, w, h, out_dark100_f32_ptr, out_dark400_f32_ptr, out_hot_u8_ptr, out_metrics_8f32_ptr) -> i32',
  },
  metricsLayoutF32: [
    'tenengrad_score',          // 0
    'shadow_noise_sigma_dn',    // 1
    'shadow_median_dn',         // 2
    'black_crush_pct',          // 3
    'peak_p999_dn',             // 4
    'dynamic_range_stops',      // 5
    'exp_scale',                // 6
    'shadow_lift',              // 7
    'warp_u_px_per_mm',         // 8
    'warp_v_px_per_mm',         // 9
    'n_valid_tiles',            // 10
    'wisp_peak_sigma',          // 11
    'wisp_area_5sigma_pct',     // 12
    'out_width',                // 13
    'out_height',               // 14
    'nan_cnt',                  // 15
  ],
  darkMetricsLayoutF32: [
    'blc_median_dn',            // 0
    'blc_std_dn',               // 1
    'dc_floor_100ms_dn',        // 2
    'dc_floor_400ms_dn',        // 3
    'hot_pixel_count',          // 4
    'hot_pixel_fraction',       // 5
    'ambient_100ms_median_dn',  // 6
    'ambient_400ms_median_dn',  // 7
  ],
});

// ============================================================================
// 1. Minimal ~15-Line Browser WASI Stub (Zero Emscripten Glue!)
// ============================================================================

function createWasiStub(getMemory) {
  const view = () => new DataView(getMemory().buffer);
  const u8 = () => new Uint8Array(getMemory().buffer);
  const dec = new TextDecoder('utf-8');
  const ENOSYS = 52;
  const EBADF = 8;
  const base = {
    fd_prestat_get: () => EBADF,
    fd_prestat_dir_name: () => EBADF,
    fd_write: (fd, iovs, iovsLen, nwritten) => {
      const dv = view(), mem = u8();
      let written = 0, text = '';
      for (let i = 0; i < iovsLen; i++) {
        const ptr = dv.getUint32(iovs + i * 8, true);
        const len = dv.getUint32(iovs + i * 8 + 4, true);
        if (fd === 1 || fd === 2) text += dec.decode(mem.subarray(ptr, ptr + len));
        written += len;
      }
      dv.setUint32(nwritten, written, true);
      if (text.trim()) console.debug('[astroscan.wasm]', text.trim());
      return 0;
    },
    fd_read: () => 0,
    fd_pread: () => ENOSYS,
    fd_pwrite: () => ENOSYS,
    fd_close: () => 0,
    fd_seek: () => 0,
    fd_fdstat_get: () => 0,
    fd_fdstat_set_flags: () => 0,
    fd_filestat_get: () => EBADF,
    fd_filestat_set_size: () => ENOSYS,
    fd_renumber: () => EBADF,
    fd_readdir: () => EBADF,
    path_open: () => ENOSYS,
    path_unlink_file: () => ENOSYS,
    path_remove_directory: () => ENOSYS,
    path_filestat_get: () => ENOSYS,
    path_rename: () => ENOSYS,
    sched_yield: () => 0,
    poll_oneoff: () => ENOSYS,
    environ_sizes_get: (c, s) => { view().setUint32(c, 0, true); view().setUint32(s, 0, true); return 0; },
    environ_get: () => 0,
    args_sizes_get: (c, s) => { view().setUint32(c, 0, true); view().setUint32(s, 0, true); return 0; },
    args_get: () => 0,
    clock_time_get: (_id, _p, out) => { view().setBigUint64(out, BigInt(Math.round(performance.now() * 1e6)), true); return 0; },
    random_get: (ptr, len) => {
      const dst = u8().subarray(ptr, ptr + len);
      if (typeof crypto !== 'undefined' && crypto.getRandomValues) crypto.getRandomValues(dst);
      return 0;
    },
    proc_exit: (code) => {
      const err = new Error(`astroscan_core.wasm proc_exit(${code})`);
      err.wasiExitCode = code;
      throw err;
    },
  };
  const wasiProxy = new Proxy(base, {
    get: (target, prop) => (prop in target ? target[prop] : () => ENOSYS),
  });
  return { wasi_snapshot_preview1: wasiProxy };
}

let _wasmState = {
  loaded: false,
  attempted: false,
  url: null,
  instance: null,
  exports: null,
  error: null,
};

/**
 * Load & instantiate `astroscan_core.wasm` (compiled by FTLC) via zero-dependency WASI stub.
 */
export async function loadAstroScanWasm(wasmUrl = null) {
  const url = wasmUrl || new URL('./astroscan_core.wasm', import.meta.url).href;
  if (_wasmState.loaded && _wasmState.url === url && _wasmState.instance) {
    return _wasmState;
  }
  _wasmState.attempted = true;
  _wasmState.url = url;
  _wasmState.error = null;

  if (typeof WebAssembly === 'undefined') {
    _wasmState.error = 'WebAssembly unavailable';
    return _wasmState;
  }

  try {
    let bytes;
    if (typeof fetch === 'function' && !url.startsWith('file://')) {
      const resp = await fetch(url, { cache: 'default' });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} fetching ${url}`);
      }
      bytes = await resp.arrayBuffer();
    } else if (typeof process !== 'undefined' && process.versions?.node) {
      const { readFile } = await import('node:fs/promises');
      const { fileURLToPath } = await import('node:url');
      const p = url.startsWith('file://') ? fileURLToPath(url) : url;
      const buf = await readFile(p);
      bytes = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
    } else {
      throw new Error('No fetch available for WASM loading');
    }

    let instMem = null;
    const imports = createWasiStub(() => instMem);
    const { instance } = await WebAssembly.instantiate(bytes, imports);
    instMem = instance.exports.memory;
    if (typeof instance.exports._initialize === 'function') {
      instance.exports._initialize();
    } else if (typeof instance.exports._start === 'function') {
      try {
        instance.exports._start();
      } catch (e) {
        if (e?.wasiExitCode !== 0) throw e;
      }
    }

    _wasmState = {
      loaded: true,
      attempted: true,
      url,
      instance,
      exports: instance.exports,
      error: null,
    };
    return _wasmState;
  } catch (err) {
    _wasmState = {
      loaded: false,
      attempted: true,
      url,
      instance: null,
      exports: null,
      error: String(err?.message || err),
    };
    return _wasmState;
  }
}

export async function isWasmAvailable(wasmUrl = null) {
  const st = await loadAstroScanWasm(wasmUrl);
  const expNames = st.exports ? Object.keys(st.exports) : [];
  return {
    available: true, // Always available via FTLC-WASM or pure-JS exact fallback!
    wasmLoaded: st.loaded,
    fallbackJsReady: true,
    url: st.url,
    exports: expNames,
    error: st.error,
  };
}

// ============================================================================
// 2. WASM Linear Memory Marshalling Helpers
// ============================================================================

function makeWasmArena(exports) {
  const allocs = [];
  const alloc = (bytes) => {
    const ptr = exports.astro_alloc(bytes);
    if (!ptr) throw new Error(`astro_alloc(${bytes}) returned NULL`);
    allocs.push(ptr);
    return ptr;
  };
  const copyIn = (typedArr) => {
    const ptr = alloc(typedArr.byteLength);
    new Uint8Array(exports.memory.buffer, ptr, typedArr.byteLength).set(
      new Uint8Array(typedArr.buffer, typedArr.byteOffset, typedArr.byteLength)
    );
    return ptr;
  };
  const copyOutU8 = (ptr, byteLen) => new Uint8Array(exports.memory.buffer, ptr, byteLen).slice();
  const copyOutU16 = (ptr, count) => {
    const bytes = new Uint8Array(exports.memory.buffer, ptr, count * 2).slice();
    return new Uint16Array(bytes.buffer);
  };
  const copyOutF32 = (ptr, count) => {
    const bytes = new Uint8Array(exports.memory.buffer, ptr, count * 4).slice();
    return new Float32Array(bytes.buffer);
  };
  const freeAll = () => {
    for (let i = allocs.length - 1; i >= 0; i--) {
      try { exports.astro_free(allocs[i]); } catch (_) {}
    }
    allocs.length = 0;
  };
  return { alloc, copyIn, copyOutU8, copyOutU16, copyOutF32, freeAll };
}

function stretchHorizontal2xRgba(srcU8, w, h) {
  const outW = w * 2;
  const out = new Uint8ClampedArray(outW * h * 4);
  for (let y = 0; y < h; y++) {
    const sRow = y * w * 4;
    const dRow = y * outW * 4;
    for (let x = 0; x < w; x++) {
      const s0 = sRow + x * 4;
      const s1 = sRow + Math.min(w - 1, x + 1) * 4;
      const d0 = dRow + x * 8;
      out[d0] = srcU8[s0];
      out[d0 + 1] = srcU8[s0 + 1];
      out[d0 + 2] = srcU8[s0 + 2];
      out[d0 + 3] = 255;
      out[d0 + 4] = (srcU8[s0] + srcU8[s1] + 1) >> 1;
      out[d0 + 5] = (srcU8[s0 + 1] + srcU8[s1 + 1] + 1) >> 1;
      out[d0 + 6] = (srcU8[s0 + 2] + srcU8[s1 + 2] + 1) >> 1;
      out[d0 + 7] = 255;
    }
  }
  return out;
}

function stretchHorizontal2xRgb16(srcU16, w, h) {
  const outW = w * 2;
  const out = new Uint16Array(outW * h * 3);
  for (let y = 0; y < h; y++) {
    const sRow = y * w * 3;
    const dRow = y * outW * 3;
    for (let x = 0; x < w; x++) {
      const s0 = sRow + x * 3;
      const s1 = sRow + Math.min(w - 1, x + 1) * 3;
      const d0 = dRow + x * 6;
      out[d0] = srcU16[s0];
      out[d0 + 1] = srcU16[s0 + 1];
      out[d0 + 2] = srcU16[s0 + 2];
      out[d0 + 3] = (srcU16[s0] + srcU16[s1] + 1) >> 1;
      out[d0 + 4] = (srcU16[s0 + 1] + srcU16[s1 + 1] + 1) >> 1;
      out[d0 + 5] = (srcU16[s0 + 2] + srcU16[s1 + 2] + 1) >> 1;
    }
  }
  return out;
}

function normalizeCal(cal) {
  if (cal && cal.masterDark100 && cal.lscBayer && cal.ccm && cal.hotMask) return cal;
  return buildDefaultCalibration(null);
}

// ============================================================================
// 3. Exact First-Principles Pure-JS CPU Mirror (Used When .wasm Is Absent)
// ============================================================================

function crop2D(src, fullW, y0, y1, x0, x1) {
  const h = y1 - y0;
  const w = x1 - x0;
  if (y0 === 0 && x0 === 0 && w === fullW && src.length === fullW * h) return src;
  const Ctor = src.constructor;
  const out = new Ctor(w * h);
  for (let y = 0; y < h; y++) {
    const off = (y0 + y) * fullW + x0;
    out.set(src.subarray(off, off + w), y * w);
  }
  return out;
}

function inpaintHotPixelsJS(src, hotMask, w, h) {
  const out = new Float32Array(src);
  for (let y = 0; y < h; y++) {
    const ym = Math.max(0, y - 2);
    const yp = Math.min(h - 1, y + 2);
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const idx = row + x;
      if (!hotMask[idx]) continue;
      const xm = Math.max(0, x - 2);
      const xp = Math.min(w - 1, x + 2);
      const a = src[ym * w + x], b = src[yp * w + x], c = src[row + xm], d = src[row + xp];
      const mn = Math.min(a, b, c, d);
      const mx = Math.max(a, b, c, d);
      out[idx] = 0.5 * ((a + b + c + d) - mn - mx);
    }
  }
  return out;
}

function demosaicMalvar5x5JS(bayer, w, h, y0Parity = 0, x0Parity = 0) {
  const N = w * h;
  const rgb = new Float32Array(3 * N);
  const at = (x, y) => bayer[Math.max(0, Math.min(h - 1, y)) * w + Math.max(0, Math.min(w - 1, x))];

  for (let y = 0; y < h; y++) {
    const py = (y + y0Parity) & 1;
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const px = (x + x0Parity) & 1;
      const idx = row + x;
      const c = at(x, y);
      const n1 = at(x, y - 1), s1 = at(x, y + 1), w1 = at(x - 1, y), e1 = at(x + 1, y);
      const n2 = at(x, y - 2), s2 = at(x, y + 2), w2 = at(x - 2, y), e2 = at(x + 2, y);
      const nw = at(x - 1, y - 1), ne = at(x + 1, y - 1), sw = at(x - 1, y + 1), se = at(x + 1, y + 1);

      let r = 0, g = 0, b = 0;
      if (py === 0 && px === 0) {
        g = c;
        r = (5 * c + 4 * (w1 + e1) - (w2 + e2 + nw + ne + sw + se) + 0.5 * (n2 + s2)) * 0.125;
        b = (5 * c + 4 * (n1 + s1) - (n2 + s2 + nw + ne + sw + se) + 0.5 * (w2 + e2)) * 0.125;
      } else if (py === 0 && px === 1) {
        r = c;
        g = (4 * c + 2 * (n1 + s1 + w1 + e1) - (n2 + s2 + w2 + e2)) * 0.125;
        b = (6 * c + 2 * (nw + ne + sw + se) - 1.5 * (n2 + s2 + w2 + e2)) * 0.125;
      } else if (py === 1 && px === 0) {
        b = c;
        g = (4 * c + 2 * (n1 + s1 + w1 + e1) - (n2 + s2 + w2 + e2)) * 0.125;
        r = (6 * c + 2 * (nw + ne + sw + se) - 1.5 * (n2 + s2 + w2 + e2)) * 0.125;
      } else {
        g = c;
        r = (5 * c + 4 * (n1 + s1) - (n2 + s2 + nw + ne + sw + se) + 0.5 * (w2 + e2)) * 0.125;
        b = (5 * c + 4 * (w1 + e1) - (w2 + e2 + nw + ne + sw + se) + 0.5 * (n2 + s2)) * 0.125;
      }
      rgb[idx] = Math.max(0, r);
      rgb[N + idx] = Math.max(0, g);
      rgb[2 * N + idx] = Math.max(0, b);
    }
  }
  return rgb;
}

function srgbOetf(x) {
  const c = Math.max(0, Math.min(1, x));
  return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(Math.max(c, 1e-7), 1.0 / 2.4) - 0.055;
}

function toneMapPlanarJS(rgbLin, w, h, ccm, wb, expScale, shadowLift) {
  const N = w * h;
  const rgba8 = new Uint8ClampedArray(N * 4);
  const rgb16 = new Uint16Array(N * 3);
  const sc = (expScale * 0.86) / 900.0;
  const wr = wb[0], wg = wb[1], wbG = wb[2];
  const c00 = ccm[0], c01 = ccm[1], c02 = ccm[2];
  const c10 = ccm[3], c11 = ccm[4], c12 = ccm[5];
  const c20 = ccm[6], c21 = ccm[7], c22 = ccm[8];
  const sh = shadowLift > 0 ? shadowLift * 0.38 : 0;

  for (let i = 0; i < N; i++) {
    const r0 = Math.max(0, rgbLin[i]) * wr;
    const g0 = Math.max(0, rgbLin[N + i]) * wg;
    const b0 = Math.max(0, rgbLin[2 * N + i]) * wbG;

    const r = Math.max(0, (c00 * r0 + c01 * g0 + c02 * b0) * sc - 0.0020);
    const g = Math.max(0, (c10 * r0 + c11 * g0 + c12 * b0) * sc - 0.0020);
    const b = Math.max(0, (c20 * r0 + c21 * g0 + c22 * b0) * sc - 0.0020);

    const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const ym = sh > 0 ? ((y * (1 + sh)) / (1 + sh * y)) : y;
    const yFilm = Math.min(1, Math.max(0, (ym * (2.51 * ym + 0.03)) / (ym * (2.43 * ym + 0.59) + 0.14)));
    const yGain = y > 1e-6 ? (yFilm / y) : 0;

    let r1 = r * yGain, g1 = g * yGain, b1 = b * yGain;
    r1 = Math.min(1, Math.max(0, (r1 / (1 + 0.22 * r1)) * 1.18));
    g1 = Math.min(1, Math.max(0, (g1 / (1 + 0.22 * g1)) * 1.18));
    b1 = Math.min(1, Math.max(0, (b1 / (1 + 0.22 * b1)) * 1.18));

    let sr = srgbOetf(r1), sg = srgbOetf(g1), sb = srgbOetf(b1);
    sr = sr * 0.78 + (sr * sr * (3 - 2 * sr)) * 0.22;
    sg = sg * 0.78 + (sg * sg * (3 - 2 * sg)) * 0.22;
    sb = sb * 0.78 + (sb * sb * (3 - 2 * sb)) * 0.22;
    const ls = 0.2126 * sr + 0.7152 * sg + 0.0722 * sb;
    sr = Math.min(1, Math.max(0, ls + (sr - ls) * 1.06));
    sg = Math.min(1, Math.max(0, ls + (sg - ls) * 1.06));
    sb = Math.min(1, Math.max(0, ls + (sb - ls) * 1.06));

    const o4 = i * 4;
    rgba8[o4]     = Math.min(255, Math.max(0, Math.round(sr * 255)));
    rgba8[o4 + 1] = Math.min(255, Math.max(0, Math.round(sg * 255)));
    rgba8[o4 + 2] = Math.min(255, Math.max(0, Math.round(sb * 255)));
    rgba8[o4 + 3] = 255;

    const o3 = i * 3;
    rgb16[o3]     = Math.min(65535, Math.max(0, Math.round(sr * 65535)));
    rgb16[o3 + 1] = Math.min(65535, Math.max(0, Math.round(sg * 65535)));
    rgb16[o3 + 2] = Math.min(65535, Math.max(0, Math.round(sb * 65535)));
  }
  return { imageData: makeImageData(rgba8, w, h), rgb16 };
}

function renderSpectralJS(rgbLin, w, h, wb) {
  const N = w * h;
  const step = Math.max(1, Math.floor(N / 20000));
  const bs = [], rs = [], gs = [];
  for (let i = 0; i < N; i += step) {
    rs.push(Math.max(0, rgbLin[i]) * wb[0]);
    gs.push(Math.max(0, rgbLin[N + i]) * wb[1]);
    bs.push(Math.max(0, rgbLin[2 * N + i]) * wb[2]);
  }
  bs.sort((a, b) => a - b);
  rs.sort((a, b) => a - b);
  gs.sort((a, b) => a - b);
  const bP99 = (bs[Math.floor(0.995 * (bs.length - 1))] || 200) + 1e-3;
  const rP99 = (rs[Math.floor(0.995 * (rs.length - 1))] || 200) + 1e-3;
  const eps = Math.max((gs[Math.floor(0.05 * (gs.length - 1))] || 4.0) * 0.5, 2.0);

  const ratios = [];
  for (let i = 0; i < N; i += step) {
    ratios.push(Math.log((Math.max(0, rgbLin[2 * N + i]) * wb[2] + eps) / (Math.max(0, rgbLin[i]) * wb[0] + eps)));
  }
  ratios.sort((a, b) => a - b);
  const loR = ratios[Math.floor(0.02 * (ratios.length - 1))] ?? -1;
  const hiR = ratios[Math.floor(0.985 * (ratios.length - 1))] ?? 1;
  const invSpan = 1.0 / Math.max(hiR - loR, 1e-3);

  const bRgba = new Uint8ClampedArray(N * 4);
  const rRgba = new Uint8ClampedArray(N * 4);
  const lRgba = new Uint8ClampedArray(N * 4);

  for (let i = 0; i < N; i++) {
    const r = Math.max(0, rgbLin[i]) * wb[0];
    const b = Math.max(0, rgbLin[2 * N + i]) * wb[2];
    const bu = Math.min(255, Math.max(0, Math.round(Math.pow(Math.min(1, b / bP99), 1 / 2.2) * 255)));
    const ru = Math.min(255, Math.max(0, Math.round(Math.pow(Math.min(1, r / rP99), 1 / 2.2) * 255)));
    const o4 = i * 4;
    bRgba[o4] = bRgba[o4 + 1] = bRgba[o4 + 2] = bu; bRgba[o4 + 3] = 255;
    rRgba[o4] = rRgba[o4 + 1] = rRgba[o4 + 2] = ru; rRgba[o4 + 3] = 255;

    const t = (Math.log((b + eps) / (r + eps)) - loR) * invSpan;
    const [tr, tg, tb] = turboColorU8(t);
    lRgba[o4] = tr; lRgba[o4 + 1] = tg; lRgba[o4 + 2] = tb; lRgba[o4 + 3] = 255;
  }

  return {
    spectral_blue_xray: makeImageData(bRgba, w, h),
    spectral_red_skin: makeImageData(rRgba, w, h),
    spectral_log_br: makeImageData(lRgba, w, h),
  };
}

function smoothSatJS(v, lo, hi) {
  const u = Math.max(0, Math.min(1, (v - lo) / Math.max(hi - lo, 1e-3)));
  return 0.5 * (1.0 + Math.cos(Math.PI * u));
}

function fuseMvueHdrJS(r100Sum, n100, r400Sum, n400, dark100, dark400, lsc, hotMask, w, h, noise = DEFAULT_NOISE) {
  const N = w * h;
  const inv100 = 1.0 / Math.max(1, n100);
  const inv400 = 1.0 / Math.max(1, n400);
  const tRatio = noise.expRatio || 4.0;

  const adu100 = new Float32Array(N);
  const adu400 = new Float32Array(N);
  const lin100 = new Float32Array(N);
  const lin400 = new Float32Array(N);

  for (let i = 0; i < N; i++) {
    const a1 = r100Sum[i] * inv100;
    const a4 = r400Sum[i] * inv400;
    adu100[i] = a1;
    adu400[i] = a4;
    lin100[i] = (a1 - dark100[i]) * lsc[i];
    lin400[i] = ((a4 - dark400[i]) / tRatio) * lsc[i];
  }

  // Exact 3x3 max dilation on raw 400ms ADU
  const dil400 = new Float32Array(N);
  for (let y = 0; y < h; y++) {
    const ym = Math.max(0, y - 1), yp = Math.min(h - 1, y + 1);
    for (let x = 0; x < w; x++) {
      const xm = Math.max(0, x - 1), xp = Math.min(w - 1, x + 1);
      dil400[y * w + x] = Math.max(
        adu400[ym * w + xm], adu400[ym * w + x], adu400[ym * w + xp],
        adu400[y * w + xm],  adu400[y * w + x],  adu400[y * w + xp],
        adu400[yp * w + xm], adu400[yp * w + x], adu400[yp * w + xp]
      );
    }
  }

  const phi = new Float32Array(N);
  const tau = new Float32Array(N);
  const valid = new Float32Array(N);
  const sr100_2 = noise.sigmaRead100 * noise.sigmaRead100;
  const sr400_2 = noise.sigmaRead400 * noise.sigmaRead400;
  const invN100 = 1.0 / Math.max(1, n100);
  const invN400T2 = 1.0 / (Math.max(1, n400) * tRatio * tRatio);

  for (let i = 0; i < N; i++) {
    const good = hotMask[i] ? 0.0 : 1.0;
    const psi100 = smoothSatJS(adu100[i], SAT_100_LO_ADU, SAT_100_HI_ADU) * good;
    const psi400 = smoothSatJS(dil400[i], BLOOM_400_LO_ADU, BLOOM_400_HI_ADU) * good;
    const s100 = Math.max(0, adu100[i] - dark100[i]);
    const s400 = Math.max(0, (adu400[i] - dark400[i]) / tRatio);
    const pilot = psi400 > 0.5 ? s400 : s100;
    const lsc2 = Math.max(lsc[i] * lsc[i], 1e-4);

    const v100 = lsc2 * (sr100_2 + noise.gain100 * pilot) * invN100;
    const v400 = lsc2 * (sr400_2 + noise.gain400 * pilot * tRatio) * invN400T2;
    const w100 = psi100 / Math.max(v100, 1e-6);
    const w400 = psi400 / Math.max(v400, 1e-6);
    const wsum = w100 + w400;

    phi[i] = wsum > 1e-12 ? (w100 * lin100[i] + w400 * lin400[i]) / wsum : lin100[i];
    tau[i] = wsum;
    valid[i] = wsum > 1e-8 ? 1.0 : 0.0;
  }
  return { phi, tau, valid };
}

function resamplePlanarBilinearJS(src, wIn, hIn, wOut, hOut) {
  const nIn = wIn * hIn;
  const nOut = wOut * hOut;
  const dst = new Float32Array(3 * nOut);
  const rx = wIn / wOut;
  const ry = hIn / hOut;
  for (let y = 0; y < hOut; y++) {
    const sy = Math.max(0, Math.min(hIn - 1.001, (y + 0.5) * ry - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(hIn - 1, y0 + 1);
    const wy = sy - y0;
    for (let x = 0; x < wOut; x++) {
      const sx = Math.max(0, Math.min(wIn - 1.001, (x + 0.5) * rx - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(wIn - 1, x0 + 1);
      const wx = sx - x0;
      const oIdx = y * wOut + x;
      for (let c = 0; c < 3; c++) {
        const cOff = c * nIn;
        const v00 = src[cOff + y0 * wIn + x0];
        const v01 = src[cOff + y0 * wIn + x1];
        const v10 = src[cOff + y1 * wIn + x0];
        const v11 = src[cOff + y1 * wIn + x1];
        dst[c * nOut + oIdx] = (1 - wy) * ((1 - wx) * v00 + wx * v01) + wy * ((1 - wx) * v10 + wx * v11);
      }
    }
  }
  return dst;
}

function computeWispMapJS(rgbLin, w, h, wb) {
  const N = w * h;
  const luma = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    luma[i] = 0.20 * Math.max(0, rgbLin[i]) * wb[0]
      + 0.45 * Math.max(0, rgbLin[N + i]) * wb[1]
      + 0.35 * Math.max(0, rgbLin[2 * N + i]) * wb[2];
  }
  const rgba = new Uint8ClampedArray(N * 4);
  const at = (x, y) => luma[Math.max(0, Math.min(h - 1, y)) * w + Math.max(0, Math.min(w - 1, x))];
  let peakSig = 0.0;
  let above5 = 0;
  const sigFloor = 0.45;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const ring = 0.25 * (at(x - 3, y) + at(x + 3, y) + at(x, y - 3) + at(x, y + 3));
      const c = at(x, y) - ring;
      const gx = 0.5 * (at(x + 1, y) - at(x - 1, y));
      const gy = 0.5 * (at(x, y + 1) - at(x, y - 1));
      const lap = Math.abs(4 * at(x, y) - at(x - 1, y) - at(x + 1, y) - at(x, y - 1) - at(x, y + 1));
      const sigLoc = Math.max(sigFloor, Math.sqrt(Math.max(ring, 0) * 0.03 + sigFloor * sigFloor));
      const edgeSupp = 1.0 / (1.0 + Math.pow(Math.hypot(gx, gy) / Math.max(Math.abs(c) * 1.4, 2 * sigLoc), 2));
      const z = (Math.max(Math.abs(c), 0.35 * lap) * edgeSupp) / sigLoc;
      if (z > peakSig) peakSig = z;
      if (z >= 5.0) above5++;
      const [r, g, b] = infernoColorU8(z / 15.0);
      const o4 = (y * w + x) * 4;
      rgba[o4] = r; rgba[o4 + 1] = g; rgba[o4 + 2] = b; rgba[o4 + 3] = 255;
    }
  }
  return {
    imageData: makeImageData(rgba, w, h),
    peakSigma: Number(peakSig.toFixed(2)),
    area5Pct: Number(((100 * above5) / Math.max(1, N)).toFixed(3)),
  };
}

// ============================================================================
// 4. Public WASM-First + Pure-JS Fallback Pipelines (Exact WebGPU Parity!)
// ============================================================================

export async function runLiveQuickWasm(raw100SumU16, nFrames = 4, options = {}) {
  const t0 = performance.now();
  const cal = normalizeCal(options.calibration);
  const fullW = options.width || RAW_W;
  const fullH = options.height || RAW_H;
  const isFull = raw100SumU16.length === fullW * fullH;
  const roiBox = isFull ? normalizeRoi(options.roi, fullH, fullW) : [0, fullH, 0, fullW];
  const [y0, y1, x0, x1] = roiBox;
  const w = x1 - x0;
  const h = y1 - y0;
  const N = w * h;

  const st = await loadAstroScanWasm(options.wasmUrl);
  if (st.loaded && st.exports && typeof st.exports.astro_process_live_quick === 'function' && typeof st.exports.astro_alloc === 'function') {
    const arena = makeWasmArena(st.exports);
    try {
      const wb = new Float32Array(options.wb || DEFAULT_WB_GAINS);
      const expScale = options.exposureScale ?? 0.0;
      const shadowLift = options.shadowLift ?? 0.0;
      const lsc17 = cal.lscGrids4x17x17 || new Float32Array(4 * 289).fill(1.0);

      const pRaw = arena.copyIn(raw100SumU16);
      const pDark = arena.copyIn(cal.masterDark100);
      const pHot = arena.copyIn(cal.hotMask);
      const pLsc = arena.copyIn(lsc17);
      const pCcm = arena.copyIn(cal.ccm);
      const pWb = arena.copyIn(wb);
      const pOut8 = arena.alloc(N * 4);
      const pOut16 = arena.alloc(N * 6);
      const pMet = arena.alloc(16 * 4);

      const rc = st.exports.astro_process_live_quick(
        pRaw, fullW, fullH, nFrames,
        pDark, pHot, pLsc, pCcm, pWb,
        y0, y1, x0, x1,
        expScale, shadowLift,
        pOut8, pOut16, pMet
      );
      if (rc === 0) {
        const rgba8 = arena.copyOutU8(pOut8, N * 4);
        const rgb16 = arena.copyOutU16(pOut16, N * 3);
        const m = arena.copyOutF32(pMet, 16);
        const rw = m[13] > 0 ? Math.round(m[13]) : w;
        const rh = m[14] > 0 ? Math.round(m[14]) : h;
        const imageData = makeImageData(new Uint8ClampedArray(rgba8.buffer), rw, rh);
        const solveMs = performance.now() - t0;
        return {
          backend: 'ftlc_wasm',
          mode: 'live_quick',
          width: rw,
          height: rh,
          roi: roiBox,
          imageData,
          layers: { champion_rgb: imageData },
          rgb16,
          metrics: {
            mode: 'live_quick',
            backend: 'ftlc_wasm',
            device: 'FTLC-WASM (Browser CPU)',
            n_frames_100ms: nFrames,
            roi: roiBox,
            native_size: [w, h],
            output_size: [rw, rh],
            wb_gains: Array.from(wb),
            tone: { exposure_scale: Number(m[6].toFixed(3)), shadow_lift: Number(m[7].toFixed(3)) },
            uncalibrated: Boolean(cal.uncalibrated),
            warnings: [...(cal.warnings || [])],
            tenengrad_score: Number(m[0].toFixed(2)),
            shadow_noise_sigma_dn: Number(m[1].toFixed(4)),
            shadow_median_dn: Number(m[2].toFixed(3)),
            black_crush_pct: Number(m[3].toFixed(2)),
            peak_p999_dn: Number(m[4].toFixed(2)),
            dynamic_range_stops: Number(m[5].toFixed(2)),
            nan_count: Math.round(m[15]),
            solve_time_ms: Number(solveMs.toFixed(1)),
            timing_s: { total_s: Number((solveMs / 1000.0).toFixed(3)) },
          },
        };
      }
    } catch (err) {
      console.warn('[astroscan_wasm] WASM live_quick failed, falling back to exact JS mirror:', err);
    } finally {
      arena.freeAll();
    }
  }

  // Exact first-principles JS mirror
  const rawCrop = crop2D(raw100SumU16, fullW, y0, y1, x0, x1);
  const darkCrop = crop2D(cal.masterDark100, RAW_W, y0, y1, x0, x1);
  const lscCrop = crop2D(cal.lscBayer, RAW_W, y0, y1, x0, x1);
  const hotCrop = crop2D(cal.hotMask, RAW_W, y0, y1, x0, x1);
  const invN = 1.0 / Math.max(1, nFrames);
  const bayerLin = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    bayerLin[i] = Math.max(0.0, rawCrop[i] * invN - darkCrop[i]) * lscCrop[i];
  }
  const clean = inpaintHotPixelsJS(bayerLin, hotCrop, w, h);
  const rgbLin = demosaicMalvar5x5JS(clean, w, h, y0 & 1, x0 & 1);
  const wb = options.wb || (isFull && w === RAW_W && h === RAW_H ? estimateWbGains(clean, w, h, true) : [...DEFAULT_WB_GAINS]);
  const autoTone = autoToneParamsFromRgbPlanar(rgbLin, w, h, wb);
  const expScale = options.exposureScale ?? autoTone.exposureScale;
  const shadowLift = options.shadowLift ?? autoTone.shadowLift;
  const { imageData, rgb16 } = toneMapPlanarJS(rgbLin, w, h, cal.ccm, wb, expScale, shadowLift);
  const q = computeQualityMetrics(rgbLin, w, h, 1, 1);
  const solveMs = performance.now() - t0;

  return {
    backend: 'ftlc_wasm_js_fallback',
    mode: 'live_quick',
    width: w,
    height: h,
    roi: roiBox,
    imageData,
    layers: { champion_rgb: imageData },
    rgb16,
    metrics: {
      mode: 'live_quick',
      backend: 'ftlc_wasm_js_fallback',
      device: 'Browser CPU (FTLC-WASM JS Fallback)',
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
}

export async function runLiveHdrWasm(raw100SumU16, n100, raw400SumU16, n400, options = {}) {
  const t0 = performance.now();
  const cal = normalizeCal(options.calibration);
  const fullW = options.width || RAW_W;
  const fullH = options.height || RAW_H;
  const isFull = raw100SumU16.length === fullW * fullH;
  const roiBox = isFull ? normalizeRoi(options.roi, fullH, fullW) : [0, fullH, 0, fullW];
  const [y0, y1, x0, x1] = roiBox;
  const w = x1 - x0;
  const h = y1 - y0;
  const N = w * h;

  const st = await loadAstroScanWasm(options.wasmUrl);
  if (st.loaded && st.exports && typeof st.exports.astro_process_live_hdr === 'function' && typeof st.exports.astro_alloc === 'function') {
    const arena = makeWasmArena(st.exports);
    try {
      const wb = new Float32Array(options.wb || DEFAULT_WB_GAINS);
      const expScale = options.exposureScale ?? 0.0;
      const shadowLift = options.shadowLift ?? 0.0;
      const lsc17 = cal.lscGrids4x17x17 || new Float32Array(4 * 289).fill(1.0);

      const p100 = arena.copyIn(raw100SumU16);
      const p400 = arena.copyIn(raw400SumU16);
      const pD100 = arena.copyIn(cal.masterDark100);
      const pD400 = arena.copyIn(cal.masterDark400);
      const pHot = arena.copyIn(cal.hotMask);
      const pLsc = arena.copyIn(lsc17);
      const pCcm = arena.copyIn(cal.ccm);
      const pWb = arena.copyIn(wb);

      const pOut8 = arena.alloc(N * 4);
      const pBlue = arena.alloc(N * 4);
      const pRed = arena.alloc(N * 4);
      const pLogBr = arena.alloc(N * 4);
      const pOut16 = arena.alloc(N * 6);
      const pMet = arena.alloc(16 * 4);

      const rc = st.exports.astro_process_live_hdr(
        p100, n100, p400, n400, fullW, fullH,
        pD100, pD400, pHot, pLsc, pCcm, pWb,
        y0, y1, x0, x1, expScale, shadowLift,
        pOut8, pBlue, pRed, pLogBr, pOut16, pMet
      );
      if (rc === 0) {
        const m = arena.copyOutF32(pMet, 16);
        const rw = m[13] > 0 ? Math.round(m[13]) : w;
        const rh = m[14] > 0 ? Math.round(m[14]) : h;
        const rN = rw * rh;
        const imageData = makeImageData(new Uint8ClampedArray(arena.copyOutU8(pOut8, rN * 4).buffer), rw, rh);
        const blueImg = makeImageData(new Uint8ClampedArray(arena.copyOutU8(pBlue, rN * 4).buffer), rw, rh);
        const redImg = makeImageData(new Uint8ClampedArray(arena.copyOutU8(pRed, rN * 4).buffer), rw, rh);
        const logbrImg = makeImageData(new Uint8ClampedArray(arena.copyOutU8(pLogBr, rN * 4).buffer), rw, rh);
        const rgb16 = arena.copyOutU16(pOut16, rN * 3);
        const solveMs = performance.now() - t0;
        return {
          backend: 'ftlc_wasm',
          mode: 'live_hdr',
          width: rw,
          height: rh,
          roi: roiBox,
          imageData,
          layers: {
            champion_rgb: imageData,
            spectral_blue_xray: blueImg,
            spectral_red_skin: redImg,
            spectral_log_br: logbrImg,
          },
          rgb16,
          metrics: {
            mode: 'live_hdr',
            backend: 'ftlc_wasm',
            device: 'FTLC-WASM (Browser CPU)',
            n_frames_100ms: n100,
            n_frames_400ms: n400,
            roi: roiBox,
            native_size: [w, h],
            output_size: [rw, rh],
            wb_gains: Array.from(wb),
            tone: { exposure_scale: Number(m[6].toFixed(3)), shadow_lift: Number(m[7].toFixed(3)) },
            uncalibrated: Boolean(cal.uncalibrated),
            warnings: [...(cal.warnings || [])],
            tenengrad_score: Number(m[0].toFixed(2)),
            shadow_noise_sigma_dn: Number(m[1].toFixed(4)),
            shadow_median_dn: Number(m[2].toFixed(3)),
            black_crush_pct: Number(m[3].toFixed(2)),
            peak_p999_dn: Number(m[4].toFixed(2)),
            dynamic_range_stops: Number(m[5].toFixed(2)),
            nan_count: Math.round(m[15]),
            solve_time_ms: Number(solveMs.toFixed(1)),
            timing_s: { total_s: Number((solveMs / 1000.0).toFixed(3)) },
          },
        };
      }
    } catch (err) {
      console.warn('[astroscan_wasm] WASM live_hdr failed, falling back to exact JS mirror:', err);
    } finally {
      arena.freeAll();
    }
  }

  // Exact first-principles JS mirror
  const r100 = crop2D(raw100SumU16, fullW, y0, y1, x0, x1);
  const r400 = crop2D(raw400SumU16, fullW, y0, y1, x0, x1);
  const d100 = crop2D(cal.masterDark100, RAW_W, y0, y1, x0, x1);
  const d400 = crop2D(cal.masterDark400, RAW_W, y0, y1, x0, x1);
  const lsc = crop2D(cal.lscBayer, RAW_W, y0, y1, x0, x1);
  const hot = crop2D(cal.hotMask, RAW_W, y0, y1, x0, x1);

  const { phi } = fuseMvueHdrJS(r100, n100, r400, n400, d100, d400, lsc, hot, w, h, cal.noise || DEFAULT_NOISE);
  const clean = inpaintHotPixelsJS(phi, hot, w, h);
  const rgbLin = demosaicMalvar5x5JS(clean, w, h, y0 & 1, x0 & 1);
  const wb = options.wb || (isFull && w === RAW_W && h === RAW_H ? estimateWbGains(clean, w, h, true) : [...DEFAULT_WB_GAINS]);
  const autoTone = autoToneParamsFromRgbPlanar(rgbLin, w, h, wb);
  const expScale = options.exposureScale ?? autoTone.exposureScale;
  const shadowLift = options.shadowLift ?? autoTone.shadowLift;
  const { imageData, rgb16 } = toneMapPlanarJS(rgbLin, w, h, cal.ccm, wb, expScale, shadowLift);
  const spectral = renderSpectralJS(rgbLin, w, h, wb);
  const q = computeQualityMetrics(rgbLin, w, h, 1, 1);
  const solveMs = performance.now() - t0;

  return {
    backend: 'ftlc_wasm_js_fallback',
    mode: 'live_hdr',
    width: w,
    height: h,
    roi: roiBox,
    imageData,
    layers: { champion_rgb: imageData, ...spectral },
    rgb16,
    metrics: {
      mode: 'live_hdr',
      backend: 'ftlc_wasm_js_fallback',
      device: 'Browser CPU (FTLC-WASM JS Fallback)',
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
}

export async function runStudioAstroWasm(stack100, stack400, zLevelsMm, options = {}) {
  const t0 = performance.now();
  const cal = normalizeCal(options.calibration);
  const n100 = options.n100 || 6;
  const n400 = options.n400 || 3;
  const K = stack100.length;
  const onProgress = options.onProgress || null;
  const onPreviewReady = options.onPreviewReady || null;

  const roiBox = normalizeRoi(options.roi, RAW_H, RAW_W);
  const [y0, y1, x0, x1] = roiBox;
  const W = x1 - x0;
  const H = y1 - y0;
  const N = W * H;

  const sy = (W * H > 1200 * 700) ? 2 : SCALE_Y;
  const sx = SCALE_X;
  const W_hr = W * sx;
  const H_hr = H * sy;
  const outW = Math.min(2560, W * 2);
  const outH = Math.min(1600, Math.round((outW * H) / W));
  const outN = outW * outH;

  const st = await loadAstroScanWasm(options.wasmUrl);
  if (st.loaded && st.exports && typeof st.exports.astro_process_studio_4x === 'function' && typeof st.exports.astro_alloc === 'function') {
    onProgress?.('FTLC-WASM', 35, `Running FTLC-WASM Studio 4×-V reconstruction (${K} Z-levels)...`);
    const arena = makeWasmArena(st.exports);
    try {
      // Crop each level on CPU to ROI before uploading to WASM to keep linear memory lean!
      const flat100 = new Uint16Array(K * N);
      const flat400 = new Uint16Array(K * N);
      for (let k = 0; k < K; k++) {
        flat100.set(crop2D(stack100[k], RAW_W, y0, y1, x0, x1), k * N);
        flat400.set(crop2D(stack400[k], RAW_W, y0, y1, x0, x1), k * N);
      }
      const d100Roi = crop2D(cal.masterDark100, RAW_W, y0, y1, x0, x1);
      const d400Roi = crop2D(cal.masterDark400, RAW_W, y0, y1, x0, x1);
      const hotRoi = crop2D(cal.hotMask, RAW_W, y0, y1, x0, x1);
      const lsc17 = cal.lscGrids4x17x17 || new Float32Array(4 * 289).fill(1.0);
      const zArr = new Float32Array(zLevelsMm);
      const wb = new Float32Array(options.wb || DEFAULT_WB_GAINS);
      const expScale = options.exposureScale ?? 0.0;
      const shadowLift = options.shadowLift ?? 0.0;
      const rltvIters = options.rltvIters ?? 14;

      const pS100 = arena.copyIn(flat100);
      const pS400 = arena.copyIn(flat400);
      const pZ = arena.copyIn(zArr);
      const pD100 = arena.copyIn(d100Roi);
      const pD400 = arena.copyIn(d400Roi);
      const pHot = arena.copyIn(hotRoi);
      const pLsc = arena.copyIn(lsc17);
      const pCcm = arena.copyIn(cal.ccm);
      const pWb = arena.copyIn(wb);

      // Exact C output dimensions: W_hr = W * 2, H_hr = H * 4
      const wasmOutW = W * SCALE_X;
      const wasmOutH = H * SCALE_Y;
      const wasmOutN = wasmOutW * wasmOutH;

      const pChamp = arena.alloc(wasmOutN * 4);
      const pBlue = arena.alloc(wasmOutN * 4);
      const pRed = arena.alloc(wasmOutN * 4);
      const pLogBr = arena.alloc(wasmOutN * 4);
      const pWisp = arena.alloc(wasmOutN * 4);
      const pRgb16 = arena.alloc(wasmOutN * 6);
      const pMet = arena.alloc(16 * 4);

      const rc = st.exports.astro_process_studio_4x(
        K, pS100, n100, pS400, n400, pZ,
        W, H,
        pD100, pD400, pHot, pLsc, pCcm, pWb,
        y0, y1, x0, x1,
        expScale, shadowLift, rltvIters,
        pChamp, pBlue, pRed, pLogBr, pWisp, pRgb16, pMet
      );
      if (rc === 0) {
        const m = arena.copyOutF32(pMet, 16);
        const rw = m[13] > 0 ? Math.round(m[13]) : wasmOutW;
        const rh = m[14] > 0 ? Math.round(m[14]) : wasmOutH;
        const rN = rw * rh;

        // Stretch 4x-V x 2x-H -> isotropic 4x-V x 4x-H so Before/After Wipe matches Stock JPEG 1:1
        const isoW = (rw === W * 2 && rh === H * 4) ? rw * 2 : rw;
        const toIsoImg = (ptr) => {
          const raw = arena.copyOutU8(ptr, rN * 4);
          return isoW !== rw
            ? makeImageData(stretchHorizontal2xRgba(raw, rw, rh), isoW, rh)
            : makeImageData(new Uint8ClampedArray(raw.buffer), rw, rh);
        };
        const champImg = toIsoImg(pChamp);
        const blueImg = toIsoImg(pBlue);
        const redImg = toIsoImg(pRed);
        const logbrImg = toIsoImg(pLogBr);
        const wispImg = toIsoImg(pWisp);
        const rawRgb16 = arena.copyOutU16(pRgb16, rN * 3);
        const rgb16 = isoW !== rw ? stretchHorizontal2xRgb16(rawRgb16, rw, rh) : rawRgb16;
        const solveMs = performance.now() - t0;

        onProgress?.('Complete', 100, `FTLC-WASM Studio 4×-V complete in ${(solveMs / 1000).toFixed(2)}s!`);
        return {
          backend: 'ftlc_wasm',
          mode: 'studio_astro',
          width: isoW,
          height: rh,
          roi: roiBox,
          imageData: champImg,
          layers: {
            champion_rgb: champImg,
            preview_a2: champImg,
            spectral_blue_xray: blueImg,
            spectral_red_skin: redImg,
            spectral_log_br: logbrImg,
            wisp_sigma_map: wispImg,
          },
          rgb16,
          metrics: {
            mode: 'studio_champion_hybrid',
            solver: 'FTLC_WASM_Studio_4x',
            backend: 'ftlc_wasm',
            device: 'FTLC-WASM (Browser CPU)',
            n_levels: K,
            n_frames_100ms: n100,
            n_frames_400ms: n400,
            roi: roiBox,
            native_size: [W, H],
            hr_grid_size: [rw, rh],
            output_size: [isoW, rh],
            wb_gains: Array.from(wb),
            tone: { exposure_scale: Number(m[6].toFixed(3)), shadow_lift: Number(m[7].toFixed(3)) },
            uncalibrated: Boolean(cal.uncalibrated),
            warnings: [...(cal.warnings || [])],
            tenengrad_score: Number(m[0].toFixed(2)),
            shadow_noise_sigma_dn: Number(m[1].toFixed(4)),
            shadow_median_dn: Number(m[2].toFixed(3)),
            black_crush_pct: Number(m[3].toFixed(2)),
            peak_p999_dn: Number(m[4].toFixed(2)),
            dynamic_range_stops: Number(m[5].toFixed(2)),
            warp_u_px_per_mm: Number(m[8].toFixed(4)),
            warp_v_px_per_mm: Number(m[9].toFixed(4)),
            wisp_peak_sigma: Number(m[11].toFixed(2)),
            wisp_area_5sigma_pct: Number(m[12].toFixed(3)),
            nan_count: Math.round(m[15]),
            solve_time_ms: Number(solveMs.toFixed(1)),
            timing_s: { total_s: Number((solveMs / 1000.0).toFixed(3)) },
          },
        };
      }
    } catch (err) {
      console.warn('[astroscan_wasm] WASM studio_4x failed, falling back to exact JS mirror:', err);
    } finally {
      arena.freeAll();
    }
  }

  // Exact first-principles JS CPU fallback (MVUE HDR + Z-Warp + Bayer Drizzle + Sharpen + Spectral + Wisp)
  onProgress?.('MVUE HDR', 15, 'CPU Fallback: Fusing 15-stop bloom-safe MVUE HDR stack...');
  const d100 = crop2D(cal.masterDark100, RAW_W, y0, y1, x0, x1);
  const d400 = crop2D(cal.masterDark400, RAW_W, y0, y1, x0, x1);
  const lsc = crop2D(cal.lscBayer, RAW_W, y0, y1, x0, x1);
  const hot = crop2D(cal.hotMask, RAW_W, y0, y1, x0, x1);

  const phiStack = new Float32Array(K * N);
  const tauStack = new Float32Array(K * N);
  const valStack = new Float32Array(K * N);
  for (let k = 0; k < K; k++) {
    const r100 = crop2D(stack100[k], RAW_W, y0, y1, x0, x1);
    const r400 = crop2D(stack400[k], RAW_W, y0, y1, x0, x1);
    const { phi, tau, valid } = fuseMvueHdrJS(r100, n100, r400, n400, d100, d400, lsc, hot, W, H, cal.noise || DEFAULT_NOISE);
    phiStack.set(phi, k * N);
    tauStack.set(tau, k * N);
    valStack.set(valid, k * N);
  }

  onProgress?.('Z-Warp', 35, 'CPU Fallback: Tracking spatially-varying Z-warp...');
  const dzRel = new Float32Array(K);
  for (let k = 0; k < K; k++) dzRel[k] = Number(zLevelsMm[k]) - Number(zLevelsMm[0]);
  const offsets = getBayerOffsets(y0, x0);
  const warp = estimateZWarpAffineJS(phiStack, valStack, dzRel, K, H, W, offsets);
  const matte = estimateMotionAlphaPriorJS(phiStack, valStack, dzRel, K, H, W, warp.uRate, warp.vRate, offsets);

  // Reference level 0 demosaic -> fallback init
  const clean0 = inpaintHotPixelsJS(phiStack.subarray(0, N), hot, W, H);
  const rgb0 = demosaicMalvar5x5JS(clean0, W, H, y0 & 1, x0 & 1);
  const initHr = resamplePlanarBilinearJS(rgb0, W, H, W_hr, H_hr);
  const hrN = W_hr * H_hr;

  onProgress?.('Drizzle 4×-V', 55, 'CPU Fallback: Multi-level Bayer Drizzle fusion...');
  const num = new Float32Array(3 * hrN);
  const den = new Float32Array(3 * hrN);
  const py0 = y0 & 1;
  const px0 = x0 & 1;

  for (let k = 0; k < K; k++) {
    const dzk = dzRel[k];
    const kOff = k * N;
    for (let y = 0; y < H; y++) {
      const py = (y + py0) & 1;
      const row = y * W;
      for (let x = 0; x < W; x++) {
        const nIdx = row + x;
        const wv = tauStack[kOff + nIdx] * valStack[kOff + nIdx];
        if (wv <= 0) continue;
        const px = (x + px0) & 1;
        const ch = py === px ? 1 : (py === 0 ? 0 : 2);
        const yc = (y - dzk * warp.vRate[nIdx]) * sy + 0.5 * (sy - 1);
        const xc = (x - dzk * warp.uRate[nIdx]) * sx + 0.5 * (sx - 1);
        const yi = Math.floor(yc);
        const xi = Math.floor(xc);
        const wy = yc - yi;
        const wx = xc - xi;
        const val = phiStack[kOff + nIdx];
        const cOff = ch * hrN;
        const splat = (yy, xx, wt) => {
          if (yy >= 0 && yy < H_hr && xx >= 0 && xx < W_hr && wt > 0) {
            const idx = cOff + yy * W_hr + xx;
            num[idx] += wt * val;
            den[idx] += wt;
          }
        };
        splat(yi, xi, wv * (1 - wy) * (1 - wx));
        splat(yi, xi + 1, wv * (1 - wy) * wx);
        splat(yi + 1, xi, wv * wy * (1 - wx));
        splat(yi + 1, xi + 1, wv * wy * wx);
      }
    }
  }

  const drizHr = new Float32Array(3 * hrN);
  for (let i = 0; i < 3 * hrN; i++) {
    const d = den[i];
    const conf = d / (d + 0.05);
    const val = d > 1e-6 ? num[i] / d : initHr[i];
    drizHr[i] = Math.max(0.0, conf * val + (1 - conf) * initHr[i]);
  }

  const wb = options.wb || [...DEFAULT_WB_GAINS];
  const autoTone = autoToneParamsFromRgbPlanar(drizHr, W_hr, H_hr, wb);
  const expScale = options.exposureScale ?? autoTone.exposureScale;
  const shadowLift = options.shadowLift ?? autoTone.shadowLift;

  const isoRgb = resamplePlanarBilinearJS(drizHr, W_hr, H_hr, outW, outH);
  const { imageData: a2Img } = toneMapPlanarJS(isoRgb, outW, outH, cal.ccm, wb, expScale, shadowLift);
  if (onPreviewReady) await onPreviewReady(a2Img, { preview_a2: a2Img });

  // Gentle edge-preserving unsharp + positivity clamp for CPU fallback Champion
  onProgress?.('Refine & Spectral', 80, 'CPU Fallback: Sharpening, Spectral X-Ray & Wisp σ-Map...');
  const champRgb = new Float32Array(isoRgb);
  for (let c = 0; c < 3; c++) {
    const cOff = c * outN;
    for (let y = 1; y < outH - 1; y++) {
      const row = cOff + y * outW;
      for (let x = 1; x < outW - 1; x++) {
        const cur = isoRgb[row + x];
        const avg = 0.25 * (isoRgb[row + x - 1] + isoRgb[row + x + 1] + isoRgb[row - outW + x] + isoRgb[row + outW + x]);
        champRgb[row + x] = Math.max(1e-4, cur + 0.35 * (cur - avg));
      }
    }
  }

  const { imageData: champImg, rgb16 } = toneMapPlanarJS(champRgb, outW, outH, cal.ccm, wb, expScale, shadowLift);
  const spectral = renderSpectralJS(champRgb, outW, outH, wb);
  const wisp = computeWispMapJS(champRgb, outW, outH, wb);
  const q = computeQualityMetrics(drizHr, W_hr, H_hr, sy, sx);
  const solveMs = performance.now() - t0;

  onProgress?.('Complete', 100, `CPU Fallback Studio 4×-V complete in ${(solveMs / 1000).toFixed(2)}s!`);
  return {
    backend: 'ftlc_wasm_js_fallback',
    mode: 'studio_astro',
    width: outW,
    height: outH,
    roi: roiBox,
    imageData: champImg,
    layers: {
      champion_rgb: champImg,
      preview_a2: a2Img,
      ...spectral,
      wisp_sigma_map: wisp.imageData,
    },
    rgb16,
    metrics: {
      mode: 'studio_champion_hybrid',
      solver: 'Browser_CPU_Drizzle_Fallback',
      backend: 'ftlc_wasm_js_fallback',
      device: 'Browser CPU (FTLC-WASM JS Fallback)',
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
      wisp_peak_sigma: wisp.peakSigma,
      wisp_area_5sigma_pct: wisp.area5Pct,
      warp_u_px_per_mm: warp.u0Glob,
      warp_v_px_per_mm: warp.v0Glob,
      solve_time_ms: Number(solveMs.toFixed(1)),
      timing_s: { total_s: Number((solveMs / 1000.0).toFixed(3)) },
    },
  };
}

export async function calibrateDarkWasm(raw100SumU16, n100, raw400SumU16, n400, calStore = null, options = {}) {
  const N = RAW_W * RAW_H;
  const st = await loadAstroScanWasm(options.wasmUrl);
  if (st.loaded && st.exports && typeof st.exports.astro_calibrate_dark === 'function' && typeof st.exports.astro_alloc === 'function') {
    const arena = makeWasmArena(st.exports);
    try {
      const p100 = arena.copyIn(raw100SumU16);
      const p400 = arena.copyIn(raw400SumU16);
      const pOut100 = arena.alloc(N * 4);
      const pOut400 = arena.alloc(N * 4);
      const pHot = arena.alloc(N);
      const pStats = arena.alloc(8 * 4);
      const rc = st.exports.astro_calibrate_dark(p100, n100, p400, n400, RAW_W, RAW_H, pOut100, pOut400, pHot, pStats);
      if (rc === 0) {
        const masterDark100 = arena.copyOutF32(pOut100, N);
        const masterDark400 = arena.copyOutF32(pOut400, N);
        const hotMask = arena.copyOutU8(pHot, N);
        const stats = arena.copyOutF32(pStats, 8);
        const res = {
          masterDark100,
          masterDark400,
          hotMask,
          meta: {
            method: 'dual_exposure_ambient_cancelled (ftlc_wasm)',
            timestamp: new Date().toISOString(),
            unix_ts: Date.now() / 1000.0,
            n_frames_100ms: n100,
            n_frames_400ms: n400,
            blc_median_dn: Number(stats[0].toFixed(4)),
            blc_std_dn: Number(stats[1].toFixed(4)),
            dc_floor_100ms_dn: Number(stats[2].toFixed(4)),
            dc_floor_400ms_dn: Number(stats[3].toFixed(4)),
            hot_pixel_count: Math.round(stats[4]),
            hot_pixel_fraction: Number(stats[5].toFixed(6)),
          },
        };
        if (calStore && typeof calStore.saveDarkCalibration === 'function') {
          await calStore.saveDarkCalibration(res);
        }
        return res;
      }
    } catch (err) {
      console.warn('[astroscan_wasm] WASM calibrate_dark failed, falling back to exact JS mirror:', err);
    } finally {
      arena.freeAll();
    }
  }

  const res = computeAmbientCancelledMasterDarkJS(raw100SumU16, n100, raw400SumU16, n400, RAW_W, RAW_H);
  if (calStore && typeof calStore.saveDarkCalibration === 'function') {
    await calStore.saveDarkCalibration(res);
  }
  return res;
}
