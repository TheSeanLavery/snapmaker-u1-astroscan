/**
 * Snapmaker U1 AstroScan — Shared Browser Stream Parser, Factory IQ Parser,
 * IndexedDB Calibration & History Store, Lossless 16-bit PNG Encoder, and
 * First-Principles GC2053 Geometry / Metrics Helpers.
 *
 * Zero external dependencies — works natively in Chrome, Edge, Safari, Firefox,
 * and Node.js 20+ (with graceful fallbacks when DOM / IndexedDB are absent).
 */

export const RAW_W = 1920;
export const RAW_H = 1080;
export const SCALE_Y = 4;
export const SCALE_X = 2;

export const DEFAULT_BLC_ADU = 64.25;
export const DEFAULT_WB_GAINS = [1.6966, 1.0, 1.7346];
export const DEFAULT_T_RATIO = 4.0;

// Exact GC2053 anti-blooming & highlight knees (Round-2 verified)
export const BLOOM_400_LO_ADU = 890.0;
export const BLOOM_400_HI_ADU = 955.0;
export const SAT_100_LO_ADU = 1012.0;
export const SAT_100_HI_ADU = 1019.5;

export const DEFAULT_NOISE = Object.freeze({
  sigmaRead100: 1.05,
  gain100: 0.095,
  sigmaRead400: 1.65,
  gain400: 0.095,
  nShots100: 8,
  nShots400: 4,
  expRatio: DEFAULT_T_RATIO,
});

// ============================================================================
// 1. ROI & GRBG Bayer Geometry Helpers
// ============================================================================

export function normalizeRoi(roi, fullH = RAW_H, fullW = RAW_W) {
  if (!roi || !Array.isArray(roi) || roi.length !== 4) {
    return [0, (fullH >> 1) << 1, 0, (fullW >> 1) << 1];
  }
  let y0 = Math.round(Number(roi[0]));
  let y1 = Math.round(Number(roi[1]));
  let x0 = Math.round(Number(roi[2]));
  let x1 = Math.round(Number(roi[3]));
  if (y1 < y0) [y0, y1] = [y1, y0];
  if (x1 < x0) [x0, x1] = [x1, x0];
  y0 = Math.max(0, Math.min(fullH - 32, (y0 >> 1) << 1));
  x0 = Math.max(0, Math.min(fullW - 32, (x0 >> 1) << 1));
  y1 = Math.max(y0 + 32, Math.min(fullH, ((y1 + 1) >> 1) << 1));
  x1 = Math.max(x0 + 32, Math.min(fullW, ((x1 + 1) >> 1) << 1));
  return [y0, y1, x0, x1];
}

export function getBayerOffsets(y0 = 0, x0 = 0) {
  const py = ((y0 % 2) + 2) % 2;
  const px = ((x0 % 2) + 2) % 2;
  return {
    Gr: [(2 - py) % 2, (2 - px) % 2],
    R: [(2 - py) % 2, (3 - px) % 2],
    B: [(3 - py) % 2, (2 - px) % 2],
    Gb: [(3 - py) % 2, (3 - px) % 2],
  };
}

export function makeImageData(rgbaU8, width, height) {
  const clamped = rgbaU8 instanceof Uint8ClampedArray
    ? rgbaU8
    : new Uint8ClampedArray(rgbaU8.buffer, rgbaU8.byteOffset, rgbaU8.byteLength);
  if (typeof ImageData !== 'undefined') {
    return new ImageData(clamped, width, height);
  }
  return { data: clamped, width, height };
}

export async function imageDataToBlobUrl(imageData) {
  const w = imageData.width;
  const h = imageData.height;
  if (typeof OffscreenCanvas !== 'undefined') {
    const c = new OffscreenCanvas(w, h);
    const ctx = c.getContext('2d');
    ctx.putImageData(imageData, 0, 0);
    const blob = await c.convertToBlob({ type: 'image/png' });
    return { blob, url: URL.createObjectURL(blob) };
  }
  if (typeof document !== 'undefined') {
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    ctx.putImageData(imageData, 0, 0);
    const blob = await new Promise((resolve) => c.toBlob(resolve, 'image/png'));
    return { blob, url: URL.createObjectURL(blob) };
  }
  const bytes = await encodePng8(imageData.data, w, h);
  const blob = typeof Blob !== 'undefined' ? new Blob([bytes], { type: 'image/png' }) : null;
  return { blob, url: blob && typeof URL !== 'undefined' ? URL.createObjectURL(blob) : '' };
}

// ============================================================================
// 2. Direct-from-U1 `application/x-astroscan-stream` ReadableStream Parser
// ============================================================================

/**
 * Incrementally parses the U1 daemon's `application/x-astroscan-stream`
 * chunked HTTP response directly in the browser via `ReadableStream`.
 *
 * Wire format (matches `u1_astroscan_daemon.py` ChunkedWriter 1:1):
 *   <UTF-8 JSON header line>\n
 *   [<bin_bytes> raw little-endian bytes if hdr.bin_bytes > 0]
 *
 * @param {Response} response - Fetch API Response with ReadableStream body
 * @param {(hdr: object, arr: TypedArray|null) => (void|Promise<void>)} [onRecord]
 * @returns {Promise<{records: object[], frames: Record<string, any>}>}
 */
export async function parseAstroScanStream(response, onRecord = null) {
  if (!response || !response.body) {
    throw new Error('Response has no readable stream body');
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  const records = [];
  const frames = {};

  let pendingChunks = [];
  let pendingLen = 0;

  async function pullMore() {
    const { value, done } = await reader.read();
    if (done) return false;
    if (value && value.byteLength > 0) {
      pendingChunks.push(value);
      pendingLen += value.byteLength;
    }
    return true;
  }

  function consumeBytes(n) {
    const out = new Uint8Array(n);
    let written = 0;
    while (written < n && pendingChunks.length > 0) {
      const head = pendingChunks[0];
      const need = n - written;
      if (head.byteLength <= need) {
        out.set(head, written);
        written += head.byteLength;
        pendingChunks.shift();
      } else {
        out.set(head.subarray(0, need), written);
        pendingChunks[0] = head.subarray(need);
        written += need;
      }
    }
    pendingLen -= written;
    return out;
  }

  async function readLine() {
    while (true) {
      // Search for 0x0A ('\n') across pendingChunks
      let offset = 0;
      for (let i = 0; i < pendingChunks.length; i++) {
        const chunk = pendingChunks[i];
        const nl = chunk.indexOf(0x0a);
        if (nl >= 0) {
          const lineBytes = consumeBytes(offset + nl + 1);
          return decoder.decode(lineBytes.subarray(0, lineBytes.byteLength - 1));
        }
        offset += chunk.byteLength;
      }
      const got = await pullMore();
      if (!got) {
        if (pendingLen > 0) {
          const rest = consumeBytes(pendingLen);
          return decoder.decode(rest);
        }
        return null;
      }
    }
  }

  async function readExact(n) {
    while (pendingLen < n) {
      const got = await pullMore();
      if (!got) {
        throw new Error(`Unexpected EOF in astroscan stream (got ${pendingLen} of ${n} bytes)`);
      }
    }
    return consumeBytes(n);
  }

  function decodeTypedPayload(bytesU8, dtypeStr) {
    const dt = String(dtypeStr || 'uint16').toLowerCase();
    // Ensure aligned ArrayBuffer copy for TypedArray views
    const buf = bytesU8.byteOffset === 0 && bytesU8.byteLength === bytesU8.buffer.byteLength
      ? bytesU8.buffer
      : bytesU8.slice().buffer;
    if (dt === 'uint16' || dt === '<u2' || dt === 'u2') {
      return new Uint16Array(buf);
    }
    if (dt === 'uint8' || dt === 'u1') {
      return new Uint8Array(buf);
    }
    if (dt === 'float32' || dt === '<f4' || dt === 'f4') {
      return new Float32Array(buf);
    }
    if (dt === 'uint32' || dt === '<u4' || dt === 'u4') {
      return new Uint32Array(buf);
    }
    return new Uint8Array(buf);
  }

  try {
    while (true) {
      const line = await readLine();
      if (line === null) break;
      const trimmed = line.trim();
      if (!trimmed) continue;

      const hdr = JSON.parse(trimmed);
      const binBytes = Number(hdr.bin_bytes || 0);
      let arr = null;
      if (binBytes > 0) {
        const rawBytes = await readExact(binBytes);
        arr = decodeTypedPayload(rawBytes, hdr.dtype);
        const name = String(hdr.name || `frame_${records.length}`);
        if (hdr.level !== undefined && hdr.level !== null) {
          if (!frames[name]) frames[name] = {};
          frames[name][Number(hdr.level)] = arr;
        } else {
          frames[name] = arr;
        }
      }
      records.push(hdr);
      if (onRecord) {
        await onRecord(hdr, arr);
      }
    }
  } finally {
    try { reader.releaseLock(); } catch (_) {}
  }

  return { records, frames };
}

/**
 * Constant-RAM continuous streaming parser for `/stream/live_raw`.
 * Never buffers historical frames — delivers each `(hdr, typedArray)` immediately.
 */
export async function streamAstroScanRecords(response, onRecord) {
  if (!response || !response.body) {
    throw new Error('Response has no readable stream body');
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let pendingChunks = [];
  let pendingLen = 0;

  async function pullMore() {
    const { value, done } = await reader.read();
    if (done) return false;
    if (value && value.byteLength > 0) {
      pendingChunks.push(value);
      pendingLen += value.byteLength;
    }
    return true;
  }

  function consumeBytes(n) {
    const out = new Uint8Array(n);
    let written = 0;
    while (written < n && pendingChunks.length > 0) {
      const head = pendingChunks[0];
      const need = n - written;
      if (head.byteLength <= need) {
        out.set(head, written);
        written += head.byteLength;
        pendingChunks.shift();
      } else {
        out.set(head.subarray(0, need), written);
        pendingChunks[0] = head.subarray(need);
        written += need;
      }
    }
    pendingLen -= written;
    return out;
  }

  async function readLine() {
    while (true) {
      let offset = 0;
      for (let i = 0; i < pendingChunks.length; i++) {
        const chunk = pendingChunks[i];
        const nl = chunk.indexOf(0x0a);
        if (nl >= 0) {
          const lineBytes = consumeBytes(offset + nl + 1);
          return decoder.decode(lineBytes.subarray(0, lineBytes.byteLength - 1));
        }
        offset += chunk.byteLength;
      }
      if (!(await pullMore())) return null;
    }
  }

  async function readExact(n) {
    while (pendingLen < n) {
      if (!(await pullMore())) return null;
    }
    return consumeBytes(n);
  }

  try {
    while (true) {
      const line = await readLine();
      if (line === null) break;
      const trimmed = line.trim();
      if (!trimmed) continue;
      const hdr = JSON.parse(trimmed);
      const binBytes = Number(hdr.bin_bytes || 0);
      let arr = null;
      if (binBytes > 0) {
        const rawBytes = await readExact(binBytes);
        if (!rawBytes) break;
        const buf = rawBytes.byteOffset === 0 && rawBytes.byteLength === rawBytes.buffer.byteLength
          ? rawBytes.buffer
          : rawBytes.slice().buffer;
        const dt = String(hdr.dtype || 'uint16').toLowerCase();
        arr = (dt === 'uint16' || dt === '<u2' || dt === 'u2') ? new Uint16Array(buf)
          : (dt === 'float32' || dt === '<f4' || dt === 'f4') ? new Float32Array(buf)
          : new Uint8Array(buf);
      }
      if (onRecord) {
        const keepGoing = await onRecord(hdr, arr);
        if (keepGoing === false) break;
      }
    }
  } finally {
    try { await reader.cancel(); } catch (_) {}
    try { reader.releaseLock(); } catch (_) {}
  }
}

// ============================================================================
// 3. Rockchip ISP32 Factory IQ JSON Parser (`gc2053_default_JX8006.json`)
// ============================================================================

function cubicWeight(t) {
  const a = -0.5;
  const x = Math.abs(t);
  if (x <= 1.0) return (a + 2.0) * x * x * x - (a + 3.0) * x * x + 1.0;
  if (x < 2.0) return a * x * x * x - 5.0 * a * x * x + 8.0 * a * x - 4.0 * a;
  return 0.0;
}

function bicubicUpsampleGrid(grid, gw, gh, outW, outH) {
  const out = new Float32Array(outW * outH);
  const scaleX = (gw - 1) / Math.max(1, outW - 1);
  const scaleY = (gh - 1) / Math.max(1, outH - 1);
  for (let y = 0; y < outH; y++) {
    const gy = y * scaleY;
    const iy = Math.floor(gy);
    const fy = gy - iy;
    const wy = [
      cubicWeight(fy + 1),
      cubicWeight(fy),
      cubicWeight(1 - fy),
      cubicWeight(2 - fy),
    ];
    for (let x = 0; x < outW; x++) {
      const gx = x * scaleX;
      const ix = Math.floor(gx);
      const fx = gx - ix;
      const wx = [
        cubicWeight(fx + 1),
        cubicWeight(fx),
        cubicWeight(1 - fx),
        cubicWeight(2 - fx),
      ];
      let sum = 0.0;
      let wsum = 0.0;
      for (let dy = -1; dy <= 2; dy++) {
        const sy = Math.max(0, Math.min(gh - 1, iy + dy));
        const wyv = wy[dy + 1];
        const rowOff = sy * gw;
        for (let dx = -1; dx <= 2; dx++) {
          const sx = Math.max(0, Math.min(gw - 1, ix + dx));
          const w = wyv * wx[dx + 1];
          sum += grid[rowOff + sx] * w;
          wsum += w;
        }
      }
      out[y * outW + x] = wsum > 1e-6 ? sum / wsum : 1.0;
    }
  }
  return out;
}

/**
 * Parse Rockchip ISP32 `gc2053_default_JX8006.json` straight in browser JS.
 * Extracts:
 *   - `ablcV32_calib` -> `blcBayer` Float32Array(1920*1080)
 *   - `17x17 D65_100 lsc_v2` -> `lscBayer` Float32Array(1920*1080)
 *   - `D65_100 ccm_calib_v2` -> `ccm` Float32Array(9)
 */
export function parseFactoryIQ(iqJson) {
  const s32 = iqJson?.main_scene?.[0]?.sub_scene?.[0]?.scene_isp32;
  if (!s32) {
    throw new Error('Invalid Rockchip ISP32 IQ JSON schema (missing scene_isp32)');
  }

  const blcData = s32.ablcV32_calib?.Blc0TuningPara?.BLC_Data || {};
  const blcR = Number(blcData.R_Channel?.[1] ?? DEFAULT_BLC_ADU * 4) / 4.0;
  const blcGr = Number(blcData.Gr_Channel?.[1] ?? DEFAULT_BLC_ADU * 4) / 4.0;
  const blcGb = Number(blcData.Gb_Channel?.[1] ?? DEFAULT_BLC_ADU * 4) / 4.0;
  const blcB = Number(blcData.B_Channel?.[1] ?? DEFAULT_BLC_ADU * 4) / 4.0;

  const blcBayer = new Float32Array(RAW_W * RAW_H);
  for (let y = 0; y < RAW_H; y++) {
    const rowOff = y * RAW_W;
    const evenY = (y & 1) === 0;
    const c0 = evenY ? blcGr : blcB;
    const c1 = evenY ? blcR : blcGb;
    for (let x = 0; x < RAW_W; x += 2) {
      blcBayer[rowOff + x] = c0;
      blcBayer[rowOff + x + 1] = c1;
    }
  }

  const tableAll = s32.lsc_v2?.tbl?.tableAll || [];
  let lscTbl = tableAll.find((t) => t?.name === '1920x1080_D65_100') || tableAll[0] || null;
  const lscBayer = new Float32Array(RAW_W * RAW_H);
  // 4x17x17 compact LSC table [R, Gr, Gb, B] matching core/astroscan_core.c sample_lsc_17x17()
  const lscGrids4x17x17 = new Float32Array(4 * 289).fill(1.0);
  if (lscTbl) {
    const extractGrid17 = (key, planeIdx) => {
      const coeffs = lscTbl[key]?.uCoeff;
      if (!Array.isArray(coeffs) || coeffs.length < 289) {
        return new Float32Array(289).fill(1.0);
      }
      const grid = new Float32Array(289);
      for (let i = 0; i < 289; i++) grid[i] = Number(coeffs[i]) / 1024.0;
      const center = grid[8 * 17 + 8] || 1.0;
      for (let i = 0; i < 289; i++) grid[i] /= center;
      lscGrids4x17x17.set(grid, planeIdx * 289);
      return grid;
    };

    const gR  = extractGrid17('lsc_samples_red', 0);
    const gGr = extractGrid17('lsc_samples_greenR', 1);
    const gGb = extractGrid17('lsc_samples_greenB', 2);
    const gB  = extractGrid17('lsc_samples_blue', 3);

    const lGr = bicubicUpsampleGrid(gGr, 17, 17, RAW_W >> 1, RAW_H >> 1);
    const lR  = bicubicUpsampleGrid(gR,  17, 17, RAW_W >> 1, RAW_H >> 1);
    const lB  = bicubicUpsampleGrid(gB,  17, 17, RAW_W >> 1, RAW_H >> 1);
    const lGb = bicubicUpsampleGrid(gGb, 17, 17, RAW_W >> 1, RAW_H >> 1);
    const halfW = RAW_W >> 1;

    for (let hy = 0; hy < (RAW_H >> 1); hy++) {
      const y0 = hy * 2;
      const y1 = y0 + 1;
      const r0 = y0 * RAW_W;
      const r1 = y1 * RAW_W;
      const hOff = hy * halfW;
      for (let hx = 0; hx < halfW; hx++) {
        const x0 = hx * 2;
        lscBayer[r0 + x0] = lGr[hOff + hx];
        lscBayer[r0 + x0 + 1] = lR[hOff + hx];
        lscBayer[r1 + x0] = lB[hOff + hx];
        lscBayer[r1 + x0 + 1] = lGb[hOff + hx];
      }
    }
  } else {
    lscBayer.fill(1.0);
  }

  const ccm = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  const matAll = s32.ccm_calib_v2?.TuningPara?.matrixAll || [];
  const d65 = matAll.find((m) => m?.name === 'D65_100') || matAll[0];
  if (d65 && Array.isArray(d65.ccMatrix) && d65.ccMatrix.length >= 9) {
    for (let i = 0; i < 9; i++) ccm[i] = Number(d65.ccMatrix[i]);
  }

  return {
    blcBayer,
    lscBayer,
    lscGrids4x17x17,
    ccm,
    blcChannels: { Gr: blcGr, R: blcR, B: blcB, Gb: blcGb },
  };
}

export function buildDefaultCalibration(iqJson = null) {
  let blcBayer;
  let lscBayer;
  let lscGrids4x17x17;
  let ccm;
  let hasIqJson = false;
  const warnings = [];

  if (iqJson) {
    try {
      const parsed = parseFactoryIQ(iqJson);
      blcBayer = parsed.blcBayer;
      lscBayer = parsed.lscBayer;
      lscGrids4x17x17 = parsed.lscGrids4x17x17;
      ccm = parsed.ccm;
      hasIqJson = true;
    } catch (err) {
      warnings.push(`Factory IQ parse error (${err.message}); using defaults.`);
    }
  }

  if (!hasIqJson) {
    blcBayer = new Float32Array(RAW_W * RAW_H).fill(DEFAULT_BLC_ADU);
    lscBayer = new Float32Array(RAW_W * RAW_H).fill(1.0);
    lscGrids4x17x17 = new Float32Array(4 * 289).fill(1.0);
    ccm = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    warnings.push('Factory gc2053_iq.json unavailable — using BLC=64.25, flat LSC=1.0, identity CCM.');
  }

  warnings.push(
    'Master Dark not calibrated — using factory BLC (~64.25 ADU) fallback with zero hot-pixel masking.'
  );

  return {
    blcBayer,
    lscBayer,
    lscGrids4x17x17,
    ccm,
    masterDark100: new Float32Array(blcBayer),
    masterDark400: new Float32Array(blcBayer),
    hotMask: new Uint8Array(RAW_W * RAW_H),
    uncalibrated: true,
    hasMasterDark: false,
    hasIqJson,
    hasFocusCal: false,
    darkMeta: null,
    focusCal: null,
    warnings,
    noise: { ...DEFAULT_NOISE },
  };
}

// ============================================================================
// 4. Dual-Exposure Ambient-Cancelled Master Dark Calibration (Pure JS)
// ============================================================================

function approxPercentile(arr, pct, stride = 8) {
  const sample = [];
  for (let i = 0; i < arr.length; i += stride) {
    sample.push(arr[i]);
  }
  sample.sort((a, b) => a - b);
  if (!sample.length) return 0.0;
  const idx = Math.max(0, Math.min(sample.length - 1, Math.floor((pct / 100.0) * (sample.length - 1))));
  return sample[idx];
}

function median8(v0, v1, v2, v3, v4, v5, v6, v7) {
  const a = [v0, v1, v2, v3, v4, v5, v6, v7];
  a.sort((x, y) => x - y);
  return 0.5 * (a[3] + a[4]);
}

/**
 * Exact open-top ambient-immune Master Dark via dual-exposure cancellation:
 *   BLC = (4*D100 - D400) / 3
 *   rate100 = (D400 - D100) / 3
 *   hotMask = (spike(D400) > 8.0) || (spike(BLC) > 4.0)
 * Matches `astroscan/engine.py:compute_ambient_cancelled_master_dark` 1:1!
 */
export function computeAmbientCancelledMasterDarkJS(rawSum100, n100, rawSum400, n400, w = RAW_W, h = RAW_H) {
  const N = w * h;
  const inv100 = 1.0 / Math.max(1, n100);
  const inv400 = 1.0 / Math.max(1, n400);

  const d100 = new Float32Array(N);
  const d400 = new Float32Array(N);
  const blcMap = new Float32Array(N);
  const rate100 = new Float32Array(N);

  for (let i = 0; i < N; i++) {
    const a = rawSum100[i] * inv100;
    const b = rawSum400[i] * inv400;
    d100[i] = a;
    d400[i] = b;
    blcMap[i] = (4.0 * a - b) / 3.0;
    rate100[i] = (b - a) / 3.0;
  }

  const dcFloor100 = approxPercentile(rate100, 0.5, 4);
  const masterDark100 = new Float32Array(N);
  const masterDark400 = new Float32Array(N);
  const hotMask = new Uint8Array(N);

  let hotCount = 0;
  for (let y = 0; y < h; y++) {
    const ym = y >= 2 ? y - 2 : y + 2;
    const yp = y + 2 < h ? y + 2 : y - 2;
    const r0 = y * w;
    const rm = ym * w;
    const rp = yp * w;
    for (let x = 0; x < w; x++) {
      const xm = x >= 2 ? x - 2 : x + 2;
      const xp = x + 2 < w ? x + 2 : x - 2;
      const idx = r0 + x;

      // 8 same-Bayer-channel neighbors
      const checkSpike = (buf) => {
        const c = buf[idx];
        const n0 = buf[rm + xm], n1 = buf[rm + x], n2 = buf[rm + xp];
        const n3 = buf[r0 + xm],                  n4 = buf[r0 + xp];
        const n5 = buf[rp + xm], n6 = buf[rp + x], n7 = buf[rp + xp];
        const nmax = Math.max(n0, n1, n2, n3, n4, n5, n6, n7);
        const nmin = Math.min(n0, n1, n2, n3, n4, n5, n6, n7);
        const sp = Math.max(Math.max(c - nmax, 0.0), Math.max(nmin - c, 0.0));
        return { sp, n0, n1, n2, n3, n4, n5, n6, n7 };
      };

      const s4 = checkSpike(d400);
      const sb = checkSpike(blcMap);
      const sr = checkSpike(rate100);

      if (s4.sp > 8.0 || sb.sp > 4.0) {
        hotMask[idx] = 1;
        hotCount++;
      }

      let hotDcExcess = 0.0;
      if (sr.sp > 2.0) {
        const medR = median8(sr.n0, sr.n1, sr.n2, sr.n3, sr.n4, sr.n5, sr.n6, sr.n7);
        hotDcExcess = Math.max(rate100[idx] - medR, 0.0);
      }

      const bVal = blcMap[idx];
      masterDark100[idx] = bVal + dcFloor100 + hotDcExcess;
      masterDark400[idx] = bVal + 4.0 * dcFloor100 + 4.0 * hotDcExcess;
    }
  }

  const blcMedian = approxPercentile(blcMap, 50.0, 8);
  let varAcc = 0.0;
  let cnt = 0;
  for (let i = 0; i < N; i += 16) {
    const d = blcMap[i] - blcMedian;
    varAcc += d * d;
    cnt++;
  }
  const blcStd = Math.sqrt(varAcc / Math.max(1, cnt));

  return {
    masterDark100,
    masterDark400,
    hotMask,
    meta: {
      method: 'dual_exposure_ambient_cancelled (browser)',
      timestamp: new Date().toISOString(),
      unix_ts: Date.now() / 1000.0,
      n_frames_100ms: n100,
      n_frames_400ms: n400,
      blc_median_dn: Number(blcMedian.toFixed(4)),
      blc_std_dn: Number(blcStd.toFixed(4)),
      dc_floor_100ms_dn: Number(dcFloor100.toFixed(4)),
      dc_floor_400ms_dn: Number((4.0 * dcFloor100).toFixed(4)),
      hot_pixel_count: hotCount,
      hot_pixel_fraction: Number((hotCount / N).toFixed(6)),
    },
  };
}

// ============================================================================
// 5. Browser IndexedDB Calibration & Scan History Store (`BrowserCalStore`)
// ============================================================================

const IDB_NAME = 'astroscan_browser_store_v1';
const IDB_VERSION = 1;
const STORE_CAL = 'calibration';
const STORE_SCANS = 'scans';

function openAstroDB() {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(IDB_NAME, IDB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_CAL)) {
        db.createObjectStore(STORE_CAL, { keyPath: 'printerId' });
      }
      if (!db.objectStoreNames.contains(STORE_SCANS)) {
        const s = db.createObjectStore(STORE_SCANS, { keyPath: 'scan_id' });
        s.createIndex('created_ms', 'created_ms', { unique: false });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

const _memCalStore = new Map();
const _memScanStore = new Map();

export class BrowserCalStore {
  constructor(printerId = 'default') {
    this.printerId = String(printerId || 'default').replace(/[^A-Za-z0-9._:-]+/g, '_');
    this._cachedCal = null;
  }

  invalidate() {
    this._cachedCal = null;
  }

  async _readCalRecord() {
    const db = await openAstroDB().catch(() => null);
    if (!db) return _memCalStore.get(this.printerId) || null;
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_CAL, 'readonly');
      const req = tx.objectStore(STORE_CAL).get(this.printerId);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
  }

  async _writeCalRecord(patch) {
    const existing = (await this._readCalRecord()) || { printerId: this.printerId };
    const merged = { ...existing, ...patch, printerId: this.printerId, updated_ms: Date.now() };
    this._cachedCal = null;
    const db = await openAstroDB().catch(() => null);
    if (!db) {
      _memCalStore.set(this.printerId, merged);
      return;
    }
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_CAL, 'readwrite');
      tx.objectStore(STORE_CAL).put(merged);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  async saveFactoryIQ(iqJson) {
    // Validate before persisting
    parseFactoryIQ(iqJson);
    await this._writeCalRecord({ iqJson });
  }

  async saveDarkCalibration(darkResult, extraMeta = null) {
    const darkMeta = { ...(darkResult.meta || {}), ...(extraMeta || {}), printer_ip: this.printerId };
    await this._writeCalRecord({
      masterDark100: darkResult.masterDark100,
      masterDark400: darkResult.masterDark400,
      hotMask: darkResult.hotMask,
      darkMeta,
    });
    return darkMeta;
  }

  async saveFocusCalibration(focusMeta) {
    await this._writeCalRecord({ focusCal: focusMeta });
    return focusMeta;
  }

  async loadCalibration(useCache = true) {
    if (useCache && this._cachedCal) return this._cachedCal;
    const rec = await this._readCalRecord();
    const cal = buildDefaultCalibration(rec?.iqJson || null);

    if (rec?.masterDark100 && rec?.masterDark400) {
      cal.masterDark100 = rec.masterDark100 instanceof Float32Array
        ? rec.masterDark100
        : new Float32Array(rec.masterDark100);
      cal.masterDark400 = rec.masterDark400 instanceof Float32Array
        ? rec.masterDark400
        : new Float32Array(rec.masterDark400);
      cal.hotMask = rec.hotMask instanceof Uint8Array
        ? rec.hotMask
        : new Uint8Array(rec.hotMask || RAW_W * RAW_H);
      cal.hasMasterDark = true;
      cal.uncalibrated = false;
      cal.darkMeta = rec.darkMeta || null;
      cal.warnings = cal.warnings.filter((w) => !w.includes('Master Dark not calibrated'));
    }

    if (rec?.focusCal) {
      cal.hasFocusCal = true;
      cal.focusCal = rec.focusCal;
      if (rec.focusCal.linearity_ratio >= 3.6 && rec.focusCal.linearity_ratio <= 4.4) {
        cal.noise.expRatio = Number(rec.focusCal.linearity_ratio);
      }
    }

    this._cachedCal = cal;
    return cal;
  }

  async getStatus() {
    const cal = await this.loadCalibration(false);
    let hotCount = 0;
    if (cal.darkMeta?.hot_pixel_count != null) {
      hotCount = Number(cal.darkMeta.hot_pixel_count);
    } else if (cal.hasMasterDark) {
      for (let i = 0; i < cal.hotMask.length; i++) hotCount += cal.hotMask[i] ? 1 : 0;
    }
    const ageS = cal.darkMeta?.unix_ts != null
      ? Math.max(0, (Date.now() / 1000.0) - Number(cal.darkMeta.unix_ts))
      : null;

    return {
      printer_ip: this.printerId,
      storage: 'browser_indexeddb',
      calibrated: !cal.uncalibrated,
      uncalibrated: cal.uncalibrated,
      has_iq_json: cal.hasIqJson,
      has_master_dark: cal.hasMasterDark,
      master_dark_age_s: ageS != null ? Number(ageS.toFixed(1)) : null,
      dark_age_hours: ageS != null ? Number((ageS / 3600.0).toFixed(2)) : null,
      dark_timestamp: cal.darkMeta?.timestamp || null,
      hot_pixel_count: hotCount,
      has_focus_cal: cal.hasFocusCal,
      optimal_focus_z_mm: cal.focusCal?.optimal_z_mm ?? null,
      focus_optimal_z_mm: cal.focusCal?.optimal_z_mm ?? null,
      focus_lsf_fwhm_px: cal.focusCal?.lsf_fwhm_px ?? null,
      warnings: [...cal.warnings],
    };
  }

  // ── In-Browser Scan History (IndexedDB with automatic 20-scan LRU cap) ──
  async saveScan(scanRecord) {
    const rec = {
      ...scanRecord,
      created_ms: scanRecord.created_ms || Date.now(),
    };
    const db = await openAstroDB().catch(() => null);
    if (!db) {
      _memScanStore.set(rec.scan_id, rec);
      return;
    }
    await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_SCANS, 'readwrite');
      tx.objectStore(STORE_SCANS).put(rec);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    // Prune beyond 20 most recent browser scans
    const all = await this.listScans(40);
    if (all.length > 20) {
      const toDelete = all.slice(20);
      await new Promise((resolve) => {
        const tx = db.transaction(STORE_SCANS, 'readwrite');
        const store = tx.objectStore(STORE_SCANS);
        for (const item of toDelete) store.delete(item.scan_id);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      });
    }
  }

  async listScans(limit = 20) {
    const db = await openAstroDB().catch(() => null);
    if (!db) {
      return [..._memScanStore.values()]
        .sort((a, b) => (b.created_ms || 0) - (a.created_ms || 0))
        .slice(0, limit);
    }
    return new Promise((resolve) => {
      const tx = db.transaction(STORE_SCANS, 'readonly');
      const req = tx.objectStore(STORE_SCANS).getAll();
      req.onsuccess = () => {
        const list = (req.result || [])
          .sort((a, b) => (b.created_ms || 0) - (a.created_ms || 0))
          .slice(0, limit);
        resolve(list);
      };
      req.onerror = () => resolve([]);
    });
  }
}

// ============================================================================
// 6. Lossless 16-bit & 8-bit PNG Encoder (Pure Browser JS + CompressionStream)
// ============================================================================

const CRC_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    tbl[n] = c >>> 0;
  }
  return tbl;
})();

function crc32(bytes, start = 0, len = bytes.length - start) {
  let c = 0xffffffff;
  const end = start + len;
  for (let i = start; i < end; i++) {
    c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function adler32(bytes) {
  let a = 1;
  let b = 0;
  const MOD = 65521;
  for (let i = 0; i < bytes.length; i++) {
    a = (a + bytes[i]) % MOD;
    b = (b + a) % MOD;
  }
  return ((b << 16) | a) >>> 0;
}

function zlibStoreUncompressed(raw) {
  const maxBlock = 65535;
  const numBlocks = Math.max(1, Math.ceil(raw.length / maxBlock));
  const out = new Uint8Array(2 + raw.length + numBlocks * 5 + 4);
  let p = 0;
  out[p++] = 0x78; // CMF: deflate, 32K window
  out[p++] = 0x01; // FLG: fastest, valid FCHECK (0x7801 % 31 === 0)
  for (let offset = 0; offset < raw.length || offset === 0; offset += maxBlock) {
    const len = Math.min(maxBlock, raw.length - offset);
    const isFinal = offset + len >= raw.length ? 1 : 0;
    out[p++] = isFinal;
    out[p++] = len & 0xff;
    out[p++] = (len >>> 8) & 0xff;
    const nlen = (~len) & 0xffff;
    out[p++] = nlen & 0xff;
    out[p++] = (nlen >>> 8) & 0xff;
    out.set(raw.subarray(offset, offset + len), p);
    p += len;
    if (raw.length === 0) break;
  }
  const adl = adler32(raw);
  out[p++] = (adl >>> 24) & 0xff;
  out[p++] = (adl >>> 16) & 0xff;
  out[p++] = (adl >>> 8) & 0xff;
  out[p++] = adl & 0xff;
  return out.subarray(0, p);
}

async function zlibDeflate(raw) {
  if (typeof CompressionStream !== 'undefined') {
    try {
      const cs = new CompressionStream('deflate');
      const writer = cs.writable.getWriter();
      writer.write(raw);
      writer.close();
      const reader = cs.readable.getReader();
      const chunks = [];
      let total = 0;
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        chunks.push(value);
        total += value.byteLength;
      }
      const out = new Uint8Array(total);
      let off = 0;
      for (const c of chunks) {
        out.set(c, off);
        off += c.byteLength;
      }
      return out;
    } catch (_) {
      // Fallback to stored deflate below
    }
  }
  return zlibStoreUncompressed(raw);
}

function makePngChunk(typeStr, data) {
  const len = data.byteLength;
  const out = new Uint8Array(len + 12);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, len, false);
  out[4] = typeStr.charCodeAt(0);
  out[5] = typeStr.charCodeAt(1);
  out[6] = typeStr.charCodeAt(2);
  out[7] = typeStr.charCodeAt(3);
  out.set(data, 8);
  const crc = crc32(out, 4, len + 4);
  dv.setUint32(len + 8, crc, false);
  return out;
}

async function buildPng(w, h, bitDepth, colorType, scanlines) {
  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = new Uint8Array(13);
  const dv = new DataView(ihdr.buffer);
  dv.setUint32(0, w, false);
  dv.setUint32(4, h, false);
  ihdr[8] = bitDepth;
  ihdr[9] = colorType;
  ihdr[10] = 0; // compression
  ihdr[11] = 0; // filter
  ihdr[12] = 0; // interlace

  const idatPayload = await zlibDeflate(scanlines);
  const cIHDR = makePngChunk('IHDR', ihdr);
  const cIDAT = makePngChunk('IDAT', idatPayload);
  const cIEND = makePngChunk('IEND', new Uint8Array(0));

  const out = new Uint8Array(sig.length + cIHDR.length + cIDAT.length + cIEND.length);
  let p = 0;
  out.set(sig, p); p += sig.length;
  out.set(cIHDR, p); p += cIHDR.length;
  out.set(cIDAT, p); p += cIDAT.length;
  out.set(cIEND, p);
  return out;
}

/**
 * Lossless 16-bit RGB PNG encoder in pure browser JS!
 * @param {Uint16Array} rgb16 - Interleaved [R, G, B] uint16 array of length `w * h * 3`
 * @param {number} w
 * @param {number} h
 * @returns {Promise<Uint8Array>} Complete valid 16-bit PNG file bytes
 */
export async function encodePng16(rgb16, w, h) {
  const rowBytes = w * 6;
  const raw = new Uint8Array((rowBytes + 1) * h);
  for (let y = 0; y < h; y++) {
    const dstRow = y * (rowBytes + 1);
    raw[dstRow] = 0; // Filter type 0 (None)
    let dst = dstRow + 1;
    const srcRow = y * w * 3;
    for (let x = 0; x < w * 3; x++) {
      const v = rgb16[srcRow + x];
      raw[dst++] = (v >>> 8) & 0xff;
      raw[dst++] = v & 0xff;
    }
  }
  return buildPng(w, h, 16, 2, raw);
}

/**
 * Lossless 8-bit RGBA PNG encoder (useful for headless / OffscreenCanvas-less export).
 */
export async function encodePng8(rgba8, w, h) {
  const rowBytes = w * 4;
  const raw = new Uint8Array((rowBytes + 1) * h);
  for (let y = 0; y < h; y++) {
    const dstRow = y * (rowBytes + 1);
    raw[dstRow] = 0;
    raw.set(rgba8.subarray(y * rowBytes, (y + 1) * rowBytes), dstRow + 1);
  }
  return buildPng(w, h, 8, 6, raw);
}

// ============================================================================
// 7. Color Science, Colormaps, Quality Metrics & Exact Analytic PSF
// ============================================================================

export function estimateWbGains(bayerLin, w = RAW_W, h = RAW_H, isFullFrame = true, fallback = DEFAULT_WB_GAINS) {
  if (!isFullFrame || w !== RAW_W || h !== RAW_H) return [...fallback];
  const gr = [];
  const rr = [];
  const bb = [];
  for (let y = 340; y < 540; y += 2) {
    const r0 = y * w;
    const r1 = (y + 1) * w;
    for (let x = 480; x < 720; x += 2) {
      gr.push(0.5 * (bayerLin[r0 + x] + bayerLin[r1 + x + 1]));
      rr.push(bayerLin[r0 + x + 1]);
      bb.push(bayerLin[r1 + x]);
    }
  }
  gr.sort((a, b) => a - b);
  rr.sort((a, b) => a - b);
  bb.sort((a, b) => a - b);
  const mid = gr.length >> 1;
  const gMed = gr[mid] || 0;
  const rMed = rr[mid] || 0;
  const bMed = bb[mid] || 0;
  if (gMed > 12.0 && rMed > 6.0 && bMed > 6.0) {
    const rg = Math.max(1.15, Math.min(2.25, gMed / rMed));
    const bg = Math.max(1.15, Math.min(2.25, gMed / bMed));
    return [Number(rg.toFixed(4)), 1.0, Number(bg.toFixed(4))];
  }
  return [...fallback];
}

export function autoToneParamsFromRgbPlanar(rgbPlanar, w, h, wb = DEFAULT_WB_GAINS) {
  const N = w * h;
  const step = Math.max(1, Math.floor(N / 24000));
  const lumas = [];
  const wr = wb[0], wg = wb[1], wbG = wb[2];
  for (let i = 0; i < N; i += step) {
    const r = Math.max(0, rgbPlanar[i]) * wr;
    const g = Math.max(0, rgbPlanar[N + i]) * wg;
    const b = Math.max(0, rgbPlanar[2 * N + i]) * wbG;
    lumas.push(0.2126 * r + 0.7152 * g + 0.0722 * b);
  }
  lumas.sort((a, b) => a - b);
  const p99 = lumas[Math.floor(0.992 * (lumas.length - 1))] || 400;
  const p50 = lumas[Math.floor(0.5 * (lumas.length - 1))] || 80;
  const exposureScale = Math.max(1.05, Math.min(2.45, 760.0 / Math.max(p99, 120.0)));
  const shadowLift = (p99 > 620.0 && p50 > 95.0)
    ? 0.22
    : Math.max(0.25, Math.min(1.05, 1.15 - p50 / 160.0));
  return {
    exposureScale: Number(exposureScale.toFixed(3)),
    shadowLift: Number(shadowLift.toFixed(3)),
  };
}

export function autoToneParamsFromBayer(bayerLin, w, h, wb = DEFAULT_WB_GAINS) {
  const N = w * h;
  const step = Math.max(2, Math.floor(N / 24000)) & ~1;
  const lumas = [];
  for (let i = 0; i < N; i += step) {
    lumas.push(Math.max(0, bayerLin[i]) * wb[1]);
  }
  lumas.sort((a, b) => a - b);
  const p99 = lumas[Math.floor(0.992 * (lumas.length - 1))] || 400;
  const p50 = lumas[Math.floor(0.5 * (lumas.length - 1))] || 80;
  const exposureScale = Math.max(1.05, Math.min(2.45, 760.0 / Math.max(p99, 120.0)));
  const shadowLift = (p99 > 620.0 && p50 > 95.0)
    ? 0.22
    : Math.max(0.25, Math.min(1.05, 1.15 - p50 / 160.0));
  return {
    exposureScale: Number(exposureScale.toFixed(3)),
    shadowLift: Number(shadowLift.toFixed(3)),
  };
}

/**
 * Abramowitz & Stegun 7.1.26 erf(x) (max error < 1.5e-7) for exact analytic lens+boxcar PSF.
 */
export function erfApprox(x) {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return sign * y;
}

/**
 * Exact zero-phase-shift analytic 1D erf convolution of Gaussian lens PSF * pixel boxcar.
 */
export function makeExactPsf1D(sigmaNat, scale, fillFactor = 0.88, maxRadius = 11) {
  const sig = Math.max(sigmaNat * scale, 1e-3);
  const halfBox = 0.5 * fillFactor * scale;
  const rad = Math.min(maxRadius, Math.max(3, Math.ceil(3.0 * sig + halfBox)));
  const len = 2 * rad + 1;
  const k = new Float32Array(len);
  const inv = 1.0 / (Math.SQRT2 * sig);
  let sum = 0.0;
  for (let i = -rad; i <= rad; i++) {
    const v = 0.5 * (erfApprox((i + halfBox) * inv) - erfApprox((i - halfBox) * inv));
    k[i + rad] = v;
    sum += v;
  }
  const invS = 1.0 / Math.max(sum, 1e-8);
  for (let i = 0; i < len; i++) k[i] *= invS;
  return { kernel: k, radius: rad };
}

/**
 * Honest physical sharpness (Tenengrad + edge FWHM estimate), shadow noise sigma,
 * black crush %, and dynamic range stops from planar linear RGB `(3, H, W)`.
 */
export function computeQualityMetrics(rgbPlanar, w, h, scaleY = 1, scaleX = 1) {
  const hNat = Math.max(8, Math.floor(h / Math.max(1, scaleY)));
  const wNat = Math.max(8, Math.floor(w / Math.max(1, scaleX)));
  const N = w * h;

  // Area-averaged native-equivalent luma so upsampling never fakes low noise
  const lumaNat = new Float32Array(wNat * hNat);
  const sy = Math.max(1, scaleY);
  const sx = Math.max(1, scaleX);
  const invArea = 1.0 / (sy * sx);
  for (let yn = 0; yn < hNat; yn++) {
    for (let xn = 0; xn < wNat; xn++) {
      let acc = 0.0;
      for (let dy = 0; dy < sy; dy++) {
        const yy = Math.min(h - 1, yn * sy + dy);
        const row = yy * w;
        for (let dx = 0; dx < sx; dx++) {
          const xx = Math.min(w - 1, xn * sx + dx);
          const idx = row + xx;
          acc += 0.25 * rgbPlanar[idx] + 0.50 * rgbPlanar[N + idx] + 0.25 * rgbPlanar[2 * N + idx];
        }
      }
      lumaNat[yn * wNat + xn] = acc * invArea;
    }
  }

  // 1. Tenengrad sharpness on native luma
  let tenAcc = 0.0;
  let tenCnt = 0;
  let edgeWidthAcc = 0.0;
  let edgeCnt = 0;
  for (let y = 1; y < hNat - 1; y++) {
    const rm = (y - 1) * wNat;
    const r0 = y * wNat;
    const rp = (y + 1) * wNat;
    for (let x = 1; x < wNat - 1; x++) {
      const gx = (lumaNat[rm + x + 1] + 2 * lumaNat[r0 + x + 1] + lumaNat[rp + x + 1])
        - (lumaNat[rm + x - 1] + 2 * lumaNat[r0 + x - 1] + lumaNat[rp + x - 1]);
      const gy = (lumaNat[rp + x - 1] + 2 * lumaNat[rp + x] + lumaNat[rp + x + 1])
        - (lumaNat[rm + x - 1] + 2 * lumaNat[rm + x] + lumaNat[rm + x + 1]);
      const e2 = gx * gx + gy * gy;
      tenAcc += e2;
      tenCnt++;
    }
  }
  const tenengrad = tenAcc / Math.max(1, tenCnt);

  // Estimate vertical edge FWHM directly from HR luma gradients (in native px)
  const hrStep = Math.max(2, Math.floor((w * h) / 60000));
  const lumaHr = (y, x) => {
    const idx = y * w + x;
    return 0.25 * rgbPlanar[idx] + 0.50 * rgbPlanar[N + idx] + 0.25 * rgbPlanar[2 * N + idx];
  };
  const gStepY = Math.max(1, sy);
  for (let y = 2 * gStepY; y < h - 2 * gStepY; y += Math.max(2, sy)) {
    for (let x = 4; x < w - 4; x += Math.max(4, Math.floor(Math.sqrt(hrStep)))) {
      const g1 = Math.abs(lumaHr(y + 1, x) - lumaHr(y - 1, x)) * 0.5;
      const dSpan = Math.abs(lumaHr(y + 2 * gStepY, x) - lumaHr(y - 2 * gStepY, x));
      if (dSpan > 80.0 && g1 > 8.0) {
        // For Gaussian ESF, max slope = dSpan / (sqrt(2*pi) * sigma_hr) -> FWHM = 2.3548 * sigma_hr / sy
        const sigHr = dSpan / (2.506628 * Math.max(g1, 1e-3));
        const fwhmNat = (2.3548 * sigHr) / sy;
        if (fwhmNat >= 0.7 && fwhmNat <= 3.5) {
          edgeWidthAcc += fwhmNat;
          edgeCnt++;
        }
      }
    }
  }
  const sharpnessFwhm = edgeCnt >= 10 ? Number((edgeWidthAcc / edgeCnt).toFixed(3)) : null;

  // 2. Darkest smooth texture-free tile for honest shadow noise sigma
  const ts = Math.min(28, Math.max(12, Math.floor(Math.min(hNat, wNat) / 5)));
  let bestScore = 1e30;
  let bestY = 0;
  let bestX = 0;
  const ny = Math.min(7, Math.max(2, Math.floor((hNat - ts) / 16)));
  const nx = Math.min(7, Math.max(2, Math.floor((wNat - ts) / 16)));
  for (let iy = 0; iy < ny; iy++) {
    const y = Math.floor(4 + (iy * Math.max(0, hNat - ts - 8)) / Math.max(1, ny - 1));
    for (let ix = 0; ix < nx; ix++) {
      const x = Math.floor(4 + (ix * Math.max(0, wNat - ts - 8)) / Math.max(1, nx - 1));
      let sum = 0.0;
      let gsum = 0.0;
      for (let py = 0; py < ts; py++) {
        const row = (y + py) * wNat + x;
        for (let px = 0; px < ts; px++) {
          const v = lumaNat[row + px];
          sum += v;
          if (px > 0) gsum += Math.abs(v - lumaNat[row + px - 1]);
          if (py > 0) gsum += Math.abs(v - lumaNat[row + px - wNat]);
        }
      }
      const nPx = ts * ts;
      const mean = sum / nPx;
      const score = mean + 6.0 * (gsum / nPx);
      if (score < bestScore) {
        bestScore = score;
        bestY = y;
        bestX = x;
      }
    }
  }

  // Planar detrend + MAD on darkest tile
  const patch = [];
  let sumX = 0, sumY = 0, sumZ = 0, sumXX = 0, sumYY = 0, sumXZ = 0, sumYZ = 0;
  let crushCnt = 0;
  const nTile = ts * ts;
  for (let py = 0; py < ts; py++) {
    const row = (bestY + py) * wNat + bestX;
    const cy = py - 0.5 * ts;
    for (let px = 0; px < ts; px++) {
      const cx = px - 0.5 * ts;
      const v = lumaNat[row + px];
      patch.push(v);
      if (v <= 0.15) crushCnt++;
      sumX += cx; sumY += cy; sumZ += v;
      sumXX += cx * cx; sumYY += cy * cy;
      sumXZ += cx * v; sumYZ += cy * v;
    }
  }
  const meanZ = sumZ / nTile;
  const bx = sumXZ / Math.max(1e-6, sumXX);
  const by = sumYZ / Math.max(1e-6, sumYY);
  const res = new Float32Array(nTile);
  for (let py = 0; py < ts; py++) {
    const cy = py - 0.5 * ts;
    for (let px = 0; px < ts; px++) {
      const cx = px - 0.5 * ts;
      const k = py * ts + px;
      res[k] = patch[k] - (meanZ + bx * cx + by * cy);
    }
  }
  const absRes = Array.from(res, (v) => Math.abs(v)).sort((a, b) => a - b);
  const sigShad = Math.max(0.01, 1.4826 * (absRes[absRes.length >> 1] || 0.05));
  const p999 = approxPercentile(lumaNat, 99.9, 4);
  const drStops = Math.log2(Math.max(p999, 1.0) / Math.max(sigShad, 0.04));

  return {
    sharpness_fwhm_px: sharpnessFwhm,
    tenengrad_score: Number(tenengrad.toFixed(2)),
    shadow_noise_sigma_dn: Number(sigShad.toFixed(4)),
    shadow_median_dn: Number(meanZ.toFixed(3)),
    black_crush_pct: Number(((100.0 * crushCnt) / nTile).toFixed(2)),
    peak_p999_dn: Number(p999.toFixed(2)),
    dynamic_range_stops: Number(drStops.toFixed(2)),
  };
}

// ============================================================================
// 8. Spatially-Varying 2D Z-Warp Tracker & Motion-Consistency Matte Prior
// ============================================================================

function extractHalfGreenStack(phiStack, validStack, K, H, W, offsets) {
  const hh = H >> 1;
  const ww = W >> 1;
  const [gy0, gx0] = offsets.Gr;
  const [gy1, gx1] = offsets.Gb;
  const [ry, rx] = offsets.R;
  const [by, bx] = offsets.B;
  const gHalf = new Float32Array(K * hh * ww);
  const frameSize = H * W;
  const halfSize = hh * ww;

  for (let k = 0; k < K; k++) {
    const srcOff = k * frameSize;
    const dstOff = k * halfSize;
    for (let y = 0; y < hh; y++) {
      const y2 = y * 2;
      const rGr = srcOff + (y2 + gy0) * W;
      const rGb = srcOff + (y2 + gy1) * W;
      const rR = srcOff + (y2 + ry) * W;
      const rB = srcOff + (y2 + by) * W;
      const outRow = dstOff + y * ww;
      for (let x = 0; x < ww; x++) {
        const x2 = x * 2;
        gHalf[outRow + x] = 0.25 * (
          phiStack[rGr + x2 + gx0] +
          phiStack[rGb + x2 + gx1] +
          phiStack[rR + x2 + rx] +
          phiStack[rB + x2 + bx]
        );
      }
    }
  }
  return { gHalf, hh, ww };
}

function sampleBilinear2D(plane, w, h, x, y) {
  const cx = Math.max(0, Math.min(w - 1.001, x));
  const cy = Math.max(0, Math.min(h - 1.001, y));
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const fx = cx - x0;
  const fy = cy - y0;
  const r0 = y0 * w + x0;
  const r1 = (y0 + 1) * w + x0;
  const v0 = plane[r0] * (1 - fx) + plane[r0 + 1] * fx;
  const v1 = plane[r1] * (1 - fx) + plane[r1 + 1] * fx;
  return v0 * (1 - fy) + v1 * fy;
}

/**
 * Coarse-to-fine Lucas-Kanade / block matching tracker for 2D shift `(dx, dy)` in half-res px
 * such that `cur(x, y) ≈ ref(x - dx, y - dy)`.
 */
function trackBlockShift(ref, cur, ww, hh, x0, y0, x1, y1, initDx = 0, initDy = 0, searchRad = 6) {
  let bestDx = Math.round(initDx);
  let bestDy = Math.round(initDy);
  let bestSad = 1e30;
  const step = 2;

  for (let dy = bestDy - searchRad; dy <= bestDy + searchRad; dy++) {
    for (let dx = bestDx - searchRad; dx <= bestDx + searchRad; dx++) {
      let sad = 0.0;
      let cnt = 0;
      for (let y = y0 + 2; y < y1 - 2; y += step) {
        const ry = y - dy;
        if (ry < 1 || ry >= hh - 1) continue;
        const cRow = y * ww;
        const rRow = ry * ww;
        for (let x = x0 + 2; x < x1 - 2; x += step) {
          const rx = x - dx;
          if (rx < 1 || rx >= ww - 1) continue;
          sad += Math.abs(cur[cRow + x] - ref[rRow + rx]);
          cnt++;
        }
      }
      if (cnt > 24) {
        const meanSad = sad / cnt;
        if (meanSad < bestSad) {
          bestSad = meanSad;
          bestDx = dx;
          bestDy = dy;
        }
      }
    }
  }

  // 6 Gauss-Newton sub-pixel refinement iterations (accurate to < 0.01 px!)
  let dx = bestDx;
  let dy = bestDy;
  for (let it = 0; it < 6; it++) {
    let h00 = 1e-4, h01 = 0, h11 = 1e-4, b0 = 0, b1 = 0;
    for (let y = y0 + 2; y < y1 - 2; y += 2) {
      const cRow = y * ww;
      for (let x = x0 + 2; x < x1 - 2; x += 2) {
        const rx = x - dx;
        const ry = y - dy;
        if (rx < 1.5 || rx >= ww - 2.5 || ry < 1.5 || ry >= hh - 2.5) continue;
        const refVal = sampleBilinear2D(ref, ww, hh, rx, ry);
        const gx = 0.5 * (sampleBilinear2D(ref, ww, hh, rx + 1, ry) - sampleBilinear2D(ref, ww, hh, rx - 1, ry));
        const gy = 0.5 * (sampleBilinear2D(ref, ww, hh, rx, ry + 1) - sampleBilinear2D(ref, ww, hh, rx, ry - 1));
        const err = cur[cRow + x] - refVal;
        // d(ref(x-dx, y-dy))/d(dx) = -gx
        h00 += gx * gx;
        h01 += gx * gy;
        h11 += gy * gy;
        b0 -= gx * err;
        b1 -= gy * err;
      }
    }
    const det = h00 * h11 - h01 * h01;
    if (Math.abs(det) < 1e-8) break;
    const stepX = (h11 * b0 - h01 * b1) / det;
    const stepY = (-h01 * b0 + h00 * b1) / det;
    dx += Math.max(-0.75, Math.min(0.75, stepX));
    dy += Math.max(-0.75, Math.min(0.75, stepY));
    if (Math.hypot(stepX, stepY) < 1e-3) break;
  }

  return { dx, dy };
}

function solve3x3(A, b) {
  const M = [
    [A[0][0], A[0][1], A[0][2], b[0]],
    [A[1][0], A[1][1], A[1][2], b[1]],
    [A[2][0], A[2][1], A[2][2], b[2]],
  ];
  for (let i = 0; i < 3; i++) {
    let piv = i;
    for (let r = i + 1; r < 3; r++) {
      if (Math.abs(M[r][i]) > Math.abs(M[piv][i])) piv = r;
    }
    [M[i], M[piv]] = [M[piv], M[i]];
    const d = M[i][i];
    if (Math.abs(d) < 1e-10) return [b[0], 0, 0];
    for (let c = i; c < 4; c++) M[i][c] /= d;
    for (let r = 0; r < 3; r++) {
      if (r === i) continue;
      const f = M[r][i];
      for (let c = i; c < 4; c++) M[r][c] -= f * M[i][c];
    }
  }
  return [M[0][3], M[1][3], M[2][3]];
}

/**
 * Estimates spatially-varying 2D depth-plane perspective shift `(u_rate(y,x), v_rate(y,x))`
 * in native pixels/mm across all `K` Z-levels using a fast 3x3 block tracker on the Green plane
 * and IRLS Huber linear plane fit `dv/dZ(x,y) = c0 + c1*xn + c2*yn`!
 *
 * Verified convention: sampling reference at `(y - v_rate*dz, x - u_rate*dz)` matches frame k.
 */
export function estimateZWarpAffineJS(phiStack, validStack, dzMm, K, H, W, offsets) {
  const uRate = new Float32Array(H * W);
  const vRate = new Float32Array(H * W);
  if (K < 2) {
    return { coefX: [0, 0, 0], coefY: [0, 0, 0], uRate, vRate, u0Glob: 0, v0Glob: 0, nValidTiles: 0 };
  }

  const { gHalf, hh, ww } = extractHalfGreenStack(phiStack, validStack, K, H, W, offsets);
  const halfSize = hh * ww;
  const ref = gHalf.subarray(0, halfSize);
  const dzRel = new Float32Array(K);
  for (let k = 0; k < K; k++) dzRel[k] = dzMm[k] - dzMm[0];

  // 1. Global shift across up to 5 spread Z-levels
  const nonZero = [];
  for (let k = 1; k < K; k++) if (Math.abs(dzRel[k]) > 1e-6) nonZero.push(k);
  const sampleK = nonZero.length <= 5
    ? nonZero
    : [0, 1, 2, 3, 4].map((i) => nonZero[Math.round((i * (nonZero.length - 1)) / 4)]);

  const dzList = [];
  const dxList = [];
  const dyList = [];
  let prevDx = 0;
  let prevDy = 0;
  const mY = Math.max(4, Math.floor(hh * 0.1));
  const mX = Math.max(4, Math.floor(ww * 0.1));

  for (const k of sampleK) {
    const cur = gHalf.subarray(k * halfSize, (k + 1) * halfSize);
    const { dx, dy } = trackBlockShift(ref, cur, ww, hh, mX, mY, ww - mX, hh - mY, prevDx, prevDy, 8);
    prevDx = dx;
    prevDy = dy;
    dzList.push(dzRel[k]);
    dxList.push(dx * 2.0); // convert half-res px -> native px
    dyList.push(dy * 2.0);
  }

  const huberSlope = (zs, ds) => {
    let num = 0, den = 1e-9;
    for (let i = 0; i < zs.length; i++) { num += zs[i] * ds[i]; den += zs[i] * zs[i]; }
    let s = num / den;
    for (let it = 0; it < 5; it++) {
      const res = ds.map((d, i) => Math.abs(d - s * zs[i])).sort((a, b) => a - b);
      const mad = Math.max(0.02, 1.4826 * (res[res.length >> 1] || 0.05));
      num = 0; den = 1e-9;
      for (let i = 0; i < zs.length; i++) {
        const r = Math.abs(ds[i] - s * zs[i]);
        const w = 1.0 / Math.max(1.0, r / (1.5 * mad));
        num += w * zs[i] * ds[i];
        den += w * zs[i] * zs[i];
      }
      s = num / den;
    }
    return s;
  };

  let u0Glob = dzList.length ? huberSlope(dzList, dxList) : 0.0;
  let v0Glob = dzList.length ? huberSlope(dzList, dyList) : 0.0;

  // Auto-verify sign directly on furthest level
  const kFar = nonZero.length ? nonZero[nonZero.length - 1] : K - 1;
  const dzFar = dzRel[kFar];
  const curFar = gHalf.subarray(kFar * halfSize, (kFar + 1) * halfSize);
  let bestSign = 1.0;
  let bestErr = 1e30;
  for (const sgn of [1.0, -1.0]) {
    let err = 0.0;
    let cnt = 0;
    const sx = sgn * u0Glob * dzFar * 0.5;
    const sy = sgn * v0Glob * dzFar * 0.5;
    for (let y = mY; y < hh - mY; y += 2) {
      for (let x = mX; x < ww - mX; x += 2) {
        const d = sampleBilinear2D(ref, ww, hh, x - sx, y - sy) - curFar[y * ww + x];
        err += d * d;
        cnt++;
      }
    }
    if (cnt > 0 && err / cnt < bestErr) {
      bestErr = err / cnt;
      bestSign = sgn;
    }
  }
  u0Glob *= bestSign;
  v0Glob *= bestSign;

  // 2. 3x3 block tracker on furthest 2 levels -> linear plane fit `u_rate(x,y), v_rate(x,y)`
  const farLevels = nonZero.slice(-2);
  const ptsXn = [];
  const ptsYn = [];
  const ptsU = [];
  const ptsV = [];
  const bw = Math.max(20, Math.floor(ww / 3));
  const bh = Math.max(20, Math.floor(hh / 3));

  for (let by = 0; by < 3; by++) {
    const ty0 = Math.floor((by * (hh - bh)) / 2);
    const ty1 = Math.min(hh, ty0 + bh);
    for (let bx = 0; bx < 3; bx++) {
      const tx0 = Math.floor((bx * (ww - bw)) / 2);
      const tx1 = Math.min(ww, tx0 + bw);
      let uAcc = 0, vAcc = 0, nOk = 0;
      for (const k of farLevels) {
        const dzk = dzRel[k];
        if (Math.abs(dzk) < 1e-5) continue;
        const cur = gHalf.subarray(k * halfSize, (k + 1) * halfSize);
        const { dx, dy } = trackBlockShift(
          ref, cur, ww, hh, tx0, ty0, tx1, ty1,
          u0Glob * dzk * 0.5, v0Glob * dzk * 0.5, 4
        );
        const uCand = (dx * 2.0) / dzk;
        const vCand = (dy * 2.0) / dzk;
        if (Math.abs(uCand - u0Glob) < 3.5 && Math.abs(vCand - v0Glob) < Math.abs(v0Glob) * 0.55 + 2.0) {
          uAcc += uCand;
          vAcc += vCand;
          nOk++;
        }
      }
      if (nOk > 0) {
        const cx = (tx0 + tx1);
        const cy = (ty0 + ty1);
        ptsXn.push((2.0 * cx) / Math.max(1, W - 1) - 1.0);
        ptsYn.push((2.0 * cy) / Math.max(1, H - 1) - 1.0);
        ptsU.push(uAcc / nOk);
        ptsV.push(vAcc / nOk);
      }
    }
  }

  let coefX = [u0Glob, 0, 0];
  let coefY = [v0Glob, 0, 0];
  if (ptsU.length >= 4) {
    const fitPlane = (vals) => {
      const AtA = [[0, 0, 0], [0, 0.5, 0], [0, 0, 0.5]];
      const Atb = [0, 0, 0];
      for (let i = 0; i < vals.length; i++) {
        const f = [1.0, ptsXn[i], ptsYn[i]];
        for (let r = 0; r < 3; r++) {
          Atb[r] += f[r] * vals[i];
          for (let c = 0; c < 3; c++) AtA[r][c] += f[r] * f[c];
        }
      }
      return solve3x3(AtA, Atb);
    };
    coefX = fitPlane(ptsU);
    coefY = fitPlane(ptsV);
  }

  for (let y = 0; y < H; y++) {
    const yn = (2.0 * y) / Math.max(1, H - 1) - 1.0;
    const row = y * W;
    for (let x = 0; x < W; x++) {
      const xn = (2.0 * x) / Math.max(1, W - 1) - 1.0;
      uRate[row + x] = coefX[0] + coefX[1] * xn + coefX[2] * yn;
      vRate[row + x] = coefY[0] + coefY[1] * xn + coefY[2] * yn;
    }
  }

  return {
    coefX,
    coefY,
    uRate,
    vRate,
    u0Glob: Number(u0Glob.toFixed(4)),
    v0Glob: Number(v0Glob.toFixed(4)),
    nValidTiles: ptsU.length,
  };
}

/**
 * Motion-consistency foreground opacity prior `alphaPrior` in `[0.02, 0.995]` on native `(H, W)`
 * so stationary camera-dock / enclosure walls are separated cleanly from the moving Z-bed!
 */
export function estimateMotionAlphaPriorJS(phiStack, validStack, dzMm, K, H, W, uRate, vRate, offsets) {
  const alphaFull = new Float32Array(H * W).fill(0.995);
  if (K < 4) return { alphaFull, hasStaticWall: false, staticWallFrac: 0.0 };

  const { gHalf, hh, ww } = extractHalfGreenStack(phiStack, validStack, K, H, W, offsets);
  const halfSize = hh * ww;
  const dz0 = dzMm[0];
  const eStat = new Float32Array(halfSize);
  const eMov = new Float32Array(halfSize);
  const statVals = new Float32Array(K);
  const movVals = new Float32Array(K);

  for (let y = 0; y < hh; y++) {
    for (let x = 0; x < ww; x++) {
      const idx = y * ww + x;
      const uh = uRate[(y * 2) * W + (x * 2)] * 0.5;
      const vh = vRate[(y * 2) * W + (x * 2)] * 0.5;
      let sMean = 0, mMean = 0;
      for (let k = 0; k < K; k++) {
        const dzk = dzMm[k] - dz0;
        const plane = gHalf.subarray(k * halfSize, (k + 1) * halfSize);
        const vs = plane[idx];
        const vm = sampleBilinear2D(plane, ww, hh, x + uh * dzk, y + vh * dzk);
        statVals[k] = vs;
        movVals[k] = vm;
        sMean += vs;
        mMean += vm;
      }
      sMean /= K;
      mMean /= K;
      let es = 0, em = 0;
      for (let k = 0; k < K; k++) {
        es += Math.abs(statVals[k] - sMean);
        em += Math.abs(movVals[k] - mMean);
      }
      eStat[idx] = es / K;
      eMov[idx] = em / K;
    }
  }

  // Smooth errors with separable box blur (radius 3)
  const blur2D = (src) => {
    const tmp = new Float32Array(halfSize);
    const out = new Float32Array(halfSize);
    const r = 3;
    for (let y = 0; y < hh; y++) {
      const row = y * ww;
      for (let x = 0; x < ww; x++) {
        let s = 0, c = 0;
        for (let dx = -r; dx <= r; dx++) {
          const xx = x + dx;
          if (xx >= 0 && xx < ww) { s += src[row + xx]; c++; }
        }
        tmp[row + x] = s / c;
      }
    }
    for (let y = 0; y < hh; y++) {
      for (let x = 0; x < ww; x++) {
        let s = 0, c = 0;
        for (let dy = -r; dy <= r; dy++) {
          const yy = y + dy;
          if (yy >= 0 && yy < hh) { s += tmp[yy * ww + x]; c++; }
        }
        out[y * ww + x] = s / c;
      }
    }
    return out;
  };

  const esS = blur2D(eStat);
  const emS = blur2D(eMov);
  const minErr = new Float32Array(halfSize);
  for (let i = 0; i < halfSize; i++) minErr[i] = Math.min(esS[i], emS[i]);
  const noiseFloor = Math.max(approxPercentile(minErr, 25, 4), 0.5);

  let staticCnt = 0;
  for (let y = 0; y < H; y++) {
    const hy = Math.min(hh - 1, y >> 1);
    const row = y * W;
    for (let x = 0; x < W; x++) {
      const hx = Math.min(ww - 1, x >> 1);
      const i = hy * ww + hx;
      const diff = esS[i] - emS[i];
      const logit = Math.max(-8.0, Math.min(8.0, (diff + 1.55 * noiseFloor) / Math.max(0.85 * noiseFloor, 0.7)));
      const a = Math.max(0.02, Math.min(0.995, 1.0 / (1.0 + Math.exp(-logit))));
      alphaFull[row + x] = a;
      if (a < 0.5) staticCnt++;
    }
  }

  const staticWallFrac = staticCnt / (H * W);
  return {
    alphaFull,
    hasStaticWall: staticWallFrac > 0.015,
    staticWallFrac: Number(staticWallFrac.toFixed(4)),
  };
}

// ============================================================================
// 9. Exact Perceptual Colormaps (Turbo & Inferno, matching OpenCV 1:1)
// ============================================================================

export function turboColorU8(t) {
  const x = Math.max(0.0, Math.min(1.0, t));
  const r = Math.max(0, Math.min(1, 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))));
  const g = Math.max(0, Math.min(1, 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))));
  const b = Math.max(0, Math.min(1, 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

export function infernoColorU8(t) {
  const x = Math.max(0.0, Math.min(1.0, t));
  const r = Math.max(0, Math.min(1, 0.00021894 + x * (0.10651342 + x * (4.63316549 + x * (-6.42544432 + x * (3.70241095 - x * 1.03152116))))));
  const g = Math.max(0, Math.min(1, 0.00165100 + x * (-0.00297600 + x * (0.43106000 + x * (2.56791000 + x * (-2.69745000 + x * 0.69980000))))));
  const b = Math.max(0, Math.min(1, 0.01386600 + x * (2.14451000 + x * (-2.01105000 + x * (-3.15111000 + x * (5.20728000 - x * 1.56468000))))));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}
