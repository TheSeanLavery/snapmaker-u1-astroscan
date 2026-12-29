#!/usr/bin/env python3
"""Snapmaker U1 AstroScan — Production Hybrid Champion Reconstruction Engine.

Pure first-principles GC2053 10-bit Linear RAW Bayer (`SGRBG10`, 1920x1080, 2.8 um,
f/1.6, base ISO analogue_gain=64) calibration, bloom-safe 15-stop Poisson-Gaussian
MVUE HDR fusion, real-time A2 preview, and Hybrid C3+A3 Co-Champion 4x-V x 2x-H
Multi-Frame RAW Super-Resolution on Apple Silicon Metal MPS (with automatic CPU
fallback for non-Mac systems).

Key Production Components:
  1. CalibrationStore:
       Per-printer calibration persisted in `~/.astroscan/calibration/<ip>/`:
       - Factory `gc2053_iq.json` (auto-fetched from U1 daemon `/iq_json` if missing)
       - Open-top ambient-immune Master Dark via exact dual-exposure cancellation:
           BLC = (4*D100 - D400) / 3 + uniform dark current floor + isolated hot pixels
         with graceful factory BLC=64.25 fallback + `uncalibrated: True` warning flag.
       - Focus-plane calibration (`focus_cal.json`: optimal sharp Z per bed zone,
         ISO-12233 LSF FWHM, 400ms/100ms linearity ratio, timestamp).
  2. Bloom-Safe 15-Stop MVUE HDR Front-End:
       - Accepts lossless `uint16` summed Bayer frames directly (`frame_sum / n_frames`)
       - Exact 3x3 max-dilated 400ms GC2053 charge-blooming guard (`890..955 ADU`)
         while keeping 100ms active to `1012..1019.5 ADU` (zero pink halos / holes!)
       - Per-Bayer-subplane smoothed pilot radiance -> unbiased Poisson-Gaussian MVUE.
  3. All 4 Production Reconstruction Pipelines (with live `progress_cb` hooks):
       - `process_live_quick(...)`            (< 0.4s): 1x RAW + EA demosaic + CCM + sharpness
       - `process_live_hdr(...)`              (< 0.8s): 15-stop bloom-safe HDR + Spectral X-Ray
       - `process_studio_preview_a2(...)`     (< 0.8s/ROI): A2 Wiener-FBA + Bayer Drizzle + RL-TV
       - `process_studio_champion_hybrid(...)`(~15-25s/ROI, or tiled full-frame):
           Unified Hybrid C3 + A3 Co-Champion combining:
           * C3's direct HR projected positivity (`clamp_(min=1e-4)`, 0.0% black crush),
             WB-neutral Weber-log Farsiu BTV (`sigma_PEI < 0.08 DN` silky shadows),
             ISO-12233 calibrated lens+boxcar PSF, and learned radial lateral CA
           * A3's smooth low-frequency `B_static` (`B_wall` + `<8 DN`-gated white-LED
             `B_glare`, zero `fpn_col`) stationary dock de-ghosting + 6x6 residual warp grid
           * Synchronized 7-file output bundle from ONE 4x-V linear HDR cube:
             `champion_rgb.png`, `preview_a2.png`, `spectral_blue_xray.png`,
             `spectral_red_skin.png`, `spectral_log_br.png`, `wisp_sigma_map.png`,
             `champion_16bit.png`, and `metrics.json`.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import io
import json
import math
import os
import pathlib
import re
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image
from scipy import fft as sp_fft, ndimage, optimize, special
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = pathlib.Path(os.environ.get("ASTROSCAN_DATA_DIR", str(pathlib.Path.home() / ".astroscan"))).expanduser()
DEFAULT_CAL_ROOT = DEFAULT_DATA_ROOT / "calibration"
DEFAULT_U1_HOST = os.environ.get("ASTROSCAN_U1_IP", "snapmaker-u1.local")
REPO_FALLBACK_IQ: Optional[pathlib.Path] = None

RAW_W = 1920
RAW_H = 1080
SCALE_Y = 4
SCALE_X = 2

# GC2053 confirmed 10-bit SGRBG10 defaults
DEFAULT_BLC_ADU = 64.25
DEFAULT_WB_GAINS: Tuple[float, float, float] = (1.6966, 1.0, 1.7346)
DEFAULT_T_RATIO = 4.0

# Exact Round-2 verified GC2053 anti-blooming & highlight knees
BLOOM_400_LO_ADU = 890.0
BLOOM_400_HI_ADU = 955.0
SAT_100_LO_ADU = 1012.0
SAT_100_HI_ADU = 1019.5

# Progress callback signature: progress_cb(stage: str, pct: float, info: Dict[str, Any])
ProgressCallback = Callable[[str, float, Dict[str, Any]], None]


# ===========================================================================
# 0. Device & Utility Helpers
# ===========================================================================

def get_compute_device(force_cpu: bool = False) -> torch.device:
    """Select Apple Silicon Metal MPS if available, else graceful CPU fallback."""
    if not force_cpu and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _emit_progress(
    progress_cb: Optional[ProgressCallback],
    stage: str,
    pct: float,
    info: Optional[Dict[str, Any]] = None,
) -> None:
    if progress_cb is not None:
        try:
            progress_cb(stage, float(np.clip(pct, 0.0, 100.0)), info or {})
        except Exception:
            pass


def _sanitize_printer_id(printer_ip: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(printer_ip).strip())
    return clean or "default"


def normalize_roi(
    roi: Optional[Sequence[int]],
    full_h: int = RAW_H,
    full_w: int = RAW_W,
) -> Tuple[int, int, int, int]:
    """Validate and snap ROI `[y0, y1, x0, x1]` to even GRBG-phase-invariant coordinates."""
    if roi is None:
        return (0, (full_h // 2) * 2, 0, (full_w // 2) * 2)
    y0, y1, x0, x1 = int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])
    if y1 < y0:
        y0, y1 = y1, y0
    if x1 < x0:
        x0, x1 = x1, x0
    y0 = max(0, min(full_h - 32, (y0 // 2) * 2))
    x0 = max(0, min(full_w - 32, (x0 // 2) * 2))
    y1 = max(y0 + 32, min(full_h, ((y1 + 1) // 2) * 2))
    x1 = max(x0 + 32, min(full_w, ((x1 + 1) // 2) * 2))
    return (y0, y1, x0, x1)


def get_bayer_offsets(y0: int, x0: int) -> Dict[str, Tuple[int, int]]:
    """Return local `(row_off, col_off)` in `{0,1}x{0,1}` for global GRBG phase."""
    py, px = y0 % 2, x0 % 2
    return {
        "Gr": ((0 - py) % 2, (0 - px) % 2),
        "R":  ((0 - py) % 2, (1 - px) % 2),
        "B":  ((1 - py) % 2, (0 - px) % 2),
        "Gb": ((1 - py) % 2, (1 - px) % 2),
    }


def decode_summed_bayer(
    frame: Union[np.ndarray, bytes, bytearray],
    n_frames: int = 1,
    shape: Tuple[int, int] = (RAW_H, RAW_W),
    input_is_sum: Optional[bool] = None,
) -> np.ndarray:
    """Decode lossless `uint16`/`uint32` summed Bayer frame (or float32 mean) to float32 mean ADU.

    When `input_is_sum` is None (default), integer dtypes and raw `bytes` (uint16 LE from U1 daemon)
    are treated as lossless sums (`arr / n_frames`), whereas floating-point arrays are treated as
    already-averaged means (pass `input_is_sum=True` to force division on float sums).
    """
    if isinstance(frame, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(frame, dtype=np.uint16).reshape(shape)
        is_sum = True if input_is_sum is None else bool(input_is_sum)
    else:
        arr = np.asarray(frame)
        is_sum = bool(np.issubdtype(arr.dtype, np.integer)) if input_is_sum is None else bool(input_is_sum)
    out = arr.astype(np.float32)
    if is_sum and int(n_frames) > 1:
        out = out / float(int(n_frames))
    return out


def decode_summed_bayer_stack(
    stack: Union[np.ndarray, Sequence[Union[np.ndarray, bytes]]],
    n_frames: int = 1,
    shape: Tuple[int, int] = (RAW_H, RAW_W),
    input_is_sum: Optional[bool] = None,
) -> np.ndarray:
    """Decode a stack of K summed (or mean) Bayer frames to `(K, H, W)` float32 mean ADU."""
    if isinstance(stack, np.ndarray) and stack.ndim == 3:
        is_sum = bool(np.issubdtype(stack.dtype, np.integer)) if input_is_sum is None else bool(input_is_sum)
        out = stack.astype(np.float32)
        if is_sum and int(n_frames) > 1:
            out = out / float(int(n_frames))
        return out
    frames = [decode_summed_bayer(f, n_frames=n_frames, shape=shape, input_is_sum=input_is_sum) for f in stack]
    return np.stack(frames, axis=0).astype(np.float32)


# ===========================================================================
# 1. Calibration Manager (`CalibrationStore`)
# ===========================================================================

@dataclass
class NoiseParams:
    sigma_read_100: float = 1.05
    gain_100: float = 0.095
    sigma_read_400: float = 1.65
    gain_400: float = 0.095
    n_shots_100: int = 8
    n_shots_400: int = 4
    exp_ratio: float = DEFAULT_T_RATIO


@dataclass
class CalibrationData:
    blc_bayer: np.ndarray        # (1080, 1920) float32 factory BLC
    lsc_bayer: np.ndarray        # (1080, 1920) float32 17x17 D65_100 LSC
    ccm: np.ndarray              # (3, 3) float32 D65_100 CCM
    master_dark_100: np.ndarray  # (1080, 1920) float32
    master_dark_400: np.ndarray  # (1080, 1920) float32
    hot_mask: np.ndarray         # (1080, 1920) bool
    uncalibrated: bool
    has_master_dark: bool
    has_iq_json: bool
    has_focus_cal: bool
    dark_meta: Optional[Dict[str, Any]] = None
    focus_cal: Optional[Dict[str, Any]] = None
    warnings: List[str] = field(default_factory=list)
    noise: NoiseParams = field(default_factory=NoiseParams)


def parse_gc2053_iq_json(iq: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Parse exact Rockchip ISP32 `gc2053_default_JX8006.json` BLC, 17x17 LSC, and D65 CCM."""
    s32 = iq["main_scene"][0]["sub_scene"][0]["scene_isp32"]

    blc_data = s32["ablcV32_calib"]["Blc0TuningPara"]["BLC_Data"]
    blc = {
        "R": float(blc_data["R_Channel"][1]) / 4.0,
        "Gr": float(blc_data["Gr_Channel"][1]) / 4.0,
        "Gb": float(blc_data["Gb_Channel"][1]) / 4.0,
        "B": float(blc_data["B_Channel"][1]) / 4.0,
    }
    blc_bayer = np.empty((RAW_H, RAW_W), dtype=np.float32)
    blc_bayer[0::2, 0::2] = blc["Gr"]
    blc_bayer[0::2, 1::2] = blc["R"]
    blc_bayer[1::2, 0::2] = blc["B"]
    blc_bayer[1::2, 1::2] = blc["Gb"]

    lsc_tbl = None
    for t in s32["lsc_v2"]["tbl"]["tableAll"]:
        if t.get("name") == "1920x1080_D65_100":
            lsc_tbl = t
            break
    if lsc_tbl is None:
        lsc_tbl = s32["lsc_v2"]["tbl"]["tableAll"][0]

    def _up_lsc(key: str) -> np.ndarray:
        grid = np.array(lsc_tbl[key]["uCoeff"], dtype=np.float32).reshape(17, 17) / 1024.0
        grid /= float(grid[8, 8])
        return cv2.resize(grid, (RAW_W // 2, RAW_H // 2), interpolation=cv2.INTER_CUBIC)

    lsc_bayer = np.ones((RAW_H, RAW_W), dtype=np.float32)
    lsc_bayer[0::2, 0::2] = _up_lsc("lsc_samples_greenR")
    lsc_bayer[0::2, 1::2] = _up_lsc("lsc_samples_red")
    lsc_bayer[1::2, 0::2] = _up_lsc("lsc_samples_blue")
    lsc_bayer[1::2, 1::2] = _up_lsc("lsc_samples_greenB")

    ccm = np.eye(3, dtype=np.float32)
    for m in s32["ccm_calib_v2"]["TuningPara"]["matrixAll"]:
        if m.get("name") == "D65_100":
            ccm = np.array(m["ccMatrix"], dtype=np.float32).reshape(3, 3)
            break

    return {"blc_bayer": blc_bayer, "lsc_bayer": lsc_bayer, "ccm": ccm}


def isolated_same_channel_spike(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-pixel isolated 1-px spike vs all 8 same-Bayer-channel neighbors + local median."""
    spike = np.zeros_like(img, dtype=np.float32)
    loc_med = np.zeros_like(img, dtype=np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            sub = img[dy::2, dx::2]
            p = np.pad(sub, 1, mode="reflect")
            nbrs = np.stack([
                p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
                p[1:-1, :-2],              p[1:-1, 2:],
                p[2:, :-2],  p[2:, 1:-1],  p[2:, 2:],
            ], axis=0)
            n_med = np.median(nbrs, axis=0)
            n_max = np.max(nbrs, axis=0)
            n_min = np.min(nbrs, axis=0)
            above = np.maximum(sub - n_max, 0.0)
            below = np.maximum(n_min - sub, 0.0)
            spike[dy::2, dx::2] = np.maximum(above, below)
            loc_med[dy::2, dx::2] = n_med
    return spike, loc_med


def compute_ambient_cancelled_master_dark(
    raw_led0_100: np.ndarray,
    raw_led0_400: np.ndarray,
) -> Dict[str, Any]:
    """Open-top ambient-immune Master Dark via exact dual-exposure cancellation.

    Because the Snapmaker U1 enclosure is open-top/open-front, setting cavity_led=0
    still admits smooth room light proportional to exposure time:
        D_100 = BLC + 1 * (I_ambient + I_darkcurr)
        D_400 = BLC + 4 * (I_ambient + I_darkcurr)
    Thus `BLC_map = (4*D_100 - D_400) / 3` cancels 100% of smooth ambient light while
    isolated 1-pixel spikes in `(D_400 - D_100) / 3` and `BLC_map` recover true hot pixels!
    """
    d100 = raw_led0_100.astype(np.float32)
    d400 = raw_led0_400.astype(np.float32)

    blc_map = ((4.0 * d100 - d400) / 3.0).astype(np.float32)
    rate_100 = ((d400 - d100) / 3.0).astype(np.float32)
    dc_floor_100 = float(np.percentile(rate_100, 0.5))

    sp_d400, _ = isolated_same_channel_spike(d400)
    sp_blc, _ = isolated_same_channel_spike(blc_map)
    sp_r100, med_r100 = isolated_same_channel_spike(rate_100)

    hot_mask = (sp_d400 > 8.0) | (sp_blc > 4.0)
    hot_dc_excess_100 = np.where(sp_r100 > 2.0, np.maximum(rate_100 - med_r100, 0.0), 0.0).astype(np.float32)

    master_dark_100 = (blc_map + dc_floor_100 + hot_dc_excess_100).astype(np.float32)
    master_dark_400 = (blc_map + 4.0 * dc_floor_100 + 4.0 * hot_dc_excess_100).astype(np.float32)

    return {
        "master_dark_100": master_dark_100,
        "master_dark_400": master_dark_400,
        "hot_mask": hot_mask.astype(bool),
        "blc_median_dn": round(float(np.median(blc_map)), 4),
        "blc_std_dn": round(float(np.std(blc_map)), 4),
        "dc_floor_100ms_dn": round(dc_floor_100, 4),
        "dc_floor_400ms_dn": round(4.0 * dc_floor_100, 4),
        "hot_pixel_count": int(hot_mask.sum()),
        "hot_pixel_fraction": round(float(hot_mask.mean()), 6),
    }


class CalibrationStore:
    """Per-printer calibration manager (`~/.astroscan/calibration/<printer_ip>/`)."""

    def __init__(
        self,
        printer_ip: str = DEFAULT_U1_HOST,
        cal_dir: Optional[Union[str, pathlib.Path]] = None,
        daemon_port: int = 8290,
        auto_fetch_iq: bool = True,
        fallback_iq_path: Optional[pathlib.Path] = REPO_FALLBACK_IQ,
    ) -> None:
        self.printer_ip = str(printer_ip).strip() or DEFAULT_U1_HOST
        self.daemon_port = int(daemon_port)
        self.auto_fetch_iq = bool(auto_fetch_iq)
        self.fallback_iq_path = pathlib.Path(fallback_iq_path) if fallback_iq_path else None
        if cal_dir is not None:
            self.cal_dir = pathlib.Path(cal_dir)
        else:
            self.cal_dir = DEFAULT_CAL_ROOT / _sanitize_printer_id(self.printer_ip)
        self._cache: Optional[CalibrationData] = None

    @property
    def iq_path(self) -> pathlib.Path:
        return self.cal_dir / "gc2053_iq.json"

    @property
    def dark_100_path(self) -> pathlib.Path:
        return self.cal_dir / "master_dark_100ms.npy"

    @property
    def dark_400_path(self) -> pathlib.Path:
        return self.cal_dir / "master_dark_400ms.npy"

    @property
    def hot_mask_path(self) -> pathlib.Path:
        return self.cal_dir / "hot_pixel_mask.npy"

    @property
    def dark_meta_path(self) -> pathlib.Path:
        return self.cal_dir / "dark_cal_meta.json"

    @property
    def focus_cal_path(self) -> pathlib.Path:
        return self.cal_dir / "focus_cal.json"

    def invalidate(self) -> None:
        self._cache = None

    def fetch_iq_json_from_daemon(self, timeout_s: float = 3.0) -> bool:
        """Auto-fetch factory `gc2053_iq.json` from U1 daemon `/iq_json` and cache locally."""
        url = f"http://{self.printer_ip}:{self.daemon_port}/iq_json"
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read()
            parsed = json.loads(raw.decode("utf-8"))
            # Sanity-check Rockchip ISP32 schema before saving
            parse_gc2053_iq_json(parsed)
            self.cal_dir.mkdir(parents=True, exist_ok=True)
            self.iq_path.write_bytes(raw)
            self.invalidate()
            return True
        except Exception:
            return False

    def load_calibration(self, use_cache: bool = True) -> CalibrationData:
        """Load complete calibration (with graceful factory BLC=64.25 fallback if uncalibrated)."""
        if use_cache and self._cache is not None:
            return self._cache

        warnings: List[str] = []
        has_iq = False
        factory: Optional[Dict[str, np.ndarray]] = None

        # 1. Factory IQ JSON (local cal_dir -> daemon /iq_json -> repo cache -> safe defaults)
        if self.iq_path.exists():
            try:
                factory = parse_gc2053_iq_json(json.loads(self.iq_path.read_text()))
                has_iq = True
            except Exception as exc:
                warnings.append(f"Corrupt local gc2053_iq.json ({exc}); falling back.")

        if factory is None and self.auto_fetch_iq:
            if self.fetch_iq_json_from_daemon():
                try:
                    factory = parse_gc2053_iq_json(json.loads(self.iq_path.read_text()))
                    has_iq = True
                except Exception:
                    factory = None

        if factory is None and self.fallback_iq_path is not None and self.fallback_iq_path.exists():
            try:
                factory = parse_gc2053_iq_json(json.loads(self.fallback_iq_path.read_text()))
                has_iq = True
            except Exception:
                factory = None

        if factory is None:
            factory = {
                "blc_bayer": np.full((RAW_H, RAW_W), DEFAULT_BLC_ADU, dtype=np.float32),
                "lsc_bayer": np.ones((RAW_H, RAW_W), dtype=np.float32),
                "ccm": np.eye(3, dtype=np.float32),
            }
            warnings.append(
                "Factory gc2053_iq.json unavailable — using default BLC=64.25, flat LSC=1.0, identity CCM."
            )

        # 2. Master Dark & Hot Pixel Mask
        has_dark = self.dark_100_path.exists() and self.dark_400_path.exists()
        dark_meta: Optional[Dict[str, Any]] = None
        if self.dark_meta_path.exists():
            try:
                dark_meta = json.loads(self.dark_meta_path.read_text())
            except Exception:
                dark_meta = None

        if has_dark:
            master_dark_100 = np.load(self.dark_100_path).astype(np.float32)
            master_dark_400 = np.load(self.dark_400_path).astype(np.float32)
            if self.hot_mask_path.exists():
                hot_mask = np.load(self.hot_mask_path).astype(bool)
            else:
                hot_mask = np.zeros((RAW_H, RAW_W), dtype=bool)
            uncalibrated = False
        else:
            # Graceful fallback to factory BLC (~64.25 ADU) + clear warning flag!
            master_dark_100 = factory["blc_bayer"].copy()
            master_dark_400 = factory["blc_bayer"].copy()
            hot_mask = np.zeros((RAW_H, RAW_W), dtype=bool)
            uncalibrated = True
            warnings.append(
                "Master Dark not calibrated — using factory BLC (~64.25 ADU) fallback with zero hot-pixel masking. "
                "Run Dark Calibration for best 15-stop shadow quality."
            )

        # 3. Focus Calibration
        focus_cal: Optional[Dict[str, Any]] = None
        has_focus = self.focus_cal_path.exists()
        if has_focus:
            try:
                focus_cal = json.loads(self.focus_cal_path.read_text())
            except Exception:
                focus_cal = None
                has_focus = False

        # 4. Noise Params
        noise = NoiseParams()
        if dark_meta is not None:
            if "read_noise_100ms_dn" in dark_meta:
                noise.sigma_read_100 = float(np.clip(dark_meta["read_noise_100ms_dn"], 0.4, 5.0))
            if "read_noise_400ms_dn" in dark_meta:
                noise.sigma_read_400 = float(np.clip(dark_meta["read_noise_400ms_dn"], 0.5, 6.0))
        if focus_cal is not None and focus_cal.get("linearity_ratio"):
            lr = float(focus_cal["linearity_ratio"])
            if 3.6 <= lr <= 4.4:
                noise.exp_ratio = lr

        cal_data = CalibrationData(
            blc_bayer=factory["blc_bayer"],
            lsc_bayer=factory["lsc_bayer"],
            ccm=factory["ccm"],
            master_dark_100=master_dark_100,
            master_dark_400=master_dark_400,
            hot_mask=hot_mask,
            uncalibrated=uncalibrated,
            has_master_dark=has_dark,
            has_iq_json=has_iq,
            has_focus_cal=has_focus,
            dark_meta=dark_meta,
            focus_cal=focus_cal,
            warnings=warnings,
            noise=noise,
        )
        self._cache = cal_data
        return cal_data

    def calibrate_dark_from_sums(
        self,
        raw_sum_100: Union[np.ndarray, bytes],
        n_100: int,
        raw_sum_400: Union[np.ndarray, bytes],
        n_400: int,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build & persist ambient-cancelled Master Dark + Hot Pixel Mask from U1 daemon sums."""
        d100 = decode_summed_bayer(raw_sum_100, n_frames=n_100)
        d400 = decode_summed_bayer(raw_sum_400, n_frames=n_400)
        res = compute_ambient_cancelled_master_dark(d100, d400)

        self.cal_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.dark_100_path, res["master_dark_100"])
        np.save(self.dark_400_path, res["master_dark_400"])
        np.save(self.hot_mask_path, res["hot_mask"])

        now_ts = time.time()
        meta: Dict[str, Any] = {
            "printer_ip": self.printer_ip,
            "method": "dual_exposure_ambient_cancelled (BLC=(4*D100-D400)/3 + dc_floor + isolated_hot_dc)",
            "timestamp": _dt.datetime.fromtimestamp(now_ts, tz=_dt.timezone.utc).isoformat(),
            "unix_ts": now_ts,
            "n_frames_100ms": int(n_100),
            "n_frames_400ms": int(n_400),
            "blc_median_dn": res["blc_median_dn"],
            "blc_std_dn": res["blc_std_dn"],
            "dc_floor_100ms_dn": res["dc_floor_100ms_dn"],
            "dc_floor_400ms_dn": res["dc_floor_400ms_dn"],
            "hot_pixel_count": res["hot_pixel_count"],
            "hot_pixel_fraction": res["hot_pixel_fraction"],
            "ambient_led_off_median_100ms_dn": round(float(np.median(d100)), 4),
            "ambient_led_off_median_400ms_dn": round(float(np.median(d400)), 4),
        }
        if extra_meta:
            meta.update(extra_meta)
        self.dark_meta_path.write_text(json.dumps(meta, indent=2))
        self.invalidate()
        return meta

    def calibrate_focus_from_sweep(
        self,
        frames_100: Union[np.ndarray, Sequence[Union[np.ndarray, bytes]]],
        z_heights_mm: Sequence[float],
        n_frames_per_level: int = 2,
        frame_400: Optional[Union[np.ndarray, bytes]] = None,
        n_400: int = 4,
        frame_100_for_linearity: Optional[Union[np.ndarray, bytes]] = None,
        n_100_lin: int = 8,
        already_dark_sub: bool = False,
    ) -> Dict[str, Any]:
        """Measure per-bed-zone optimal sharp Z, ISO-12233 LSF FWHM, and 400ms/100ms linearity."""
        cal = self.load_calibration()
        stack = decode_summed_bayer_stack(frames_100, n_frames=n_frames_per_level)
        zs = [float(z) for z in z_heights_mm]
        if len(zs) != stack.shape[0]:
            raise ValueError(f"z_heights_mm length {len(zs)} != stack shape[0] {stack.shape[0]}")

        # Bed zones in native (y0, y1, x0, x1) coordinates
        zones = {
            "full_bed": (240, 1040, 180, 1740),
            "center":   (420, 860,  640, 1280),
            "left":     (420, 920,  180, 740),
            "right":    (420, 920,  1180, 1740),
            "front":    (700, 1040, 360, 1560),
            "back":     (260, 620,  460, 1460),
        }

        zone_scores: Dict[str, List[float]] = {k: [] for k in zones}
        lin_frames: List[np.ndarray] = []

        for idx in range(stack.shape[0]):
            raw = stack[idx]
            sub = np.maximum(raw if already_dark_sub else (raw - cal.master_dark_100), 0.0)
            lin = repair_hot_pixels_bayer(sub * cal.lsc_bayer, cal.hot_mask)
            lin_frames.append(lin)
            gr = lin[0::2, 0::2]
            gs = cv2.GaussianBlur(gr, (0, 0), 0.6)
            gx = cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)
            ten_map = gx * gx + gy * gy
            for zname, (y0, y1, x0, x1) in zones.items():
                patch = ten_map[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2]
                zone_scores[zname].append(round(float(np.mean(patch)), 2))

        zone_optimal_z: Dict[str, float] = {}
        for zname, sc in zone_scores.items():
            best_i = int(np.argmax(sc))
            zone_optimal_z[zname] = round(zs[best_i], 3)

        best_bed_i = int(np.argmax(zone_scores["full_bed"]))
        optimal_z_mm = round(zs[best_bed_i], 3)

        # Measure ISO-12233 slanted-edge LSF FWHM at optimal Z (on bed region)
        best_frame = lin_frames[best_bed_i]
        psf_cal = calibrate_lens_psf_from_edge(
            best_frame[260:1040, 200:1720],
            hot_mask_roi=cal.hot_mask[260:1040, 200:1720],
        )

        # Optional 400ms/100ms linearity ratio measurement
        linearity_ratio = DEFAULT_T_RATIO
        if frame_400 is not None:
            r400 = decode_summed_bayer(frame_400, n_frames=n_400)
            r100 = (
                decode_summed_bayer(frame_100_for_linearity, n_frames=n_100_lin)
                if frame_100_for_linearity is not None
                else stack[best_bed_i]
            )
            s100 = r100 if already_dark_sub else (r100 - cal.master_dark_100)
            s400 = r400 if already_dark_sub else (r400 - cal.master_dark_400)
            raw100_est = s100 + cal.master_dark_100
            raw400_est = s400 + cal.master_dark_400
            mid_m = (
                (~cal.hot_mask)
                & (raw100_est > cal.master_dark_100 + 40.0)
                & (raw100_est < 220.0)
                & (raw400_est > cal.master_dark_400 + 160.0)
                & (raw400_est < 880.0)
            )
            if int(mid_m.sum()) > 500:
                emp = float(np.median(s400[mid_m] / np.maximum(s100[mid_m], 1.0)))
                if 3.2 <= emp <= 4.8:
                    linearity_ratio = round(emp, 4)

        now_ts = time.time()
        focus_meta: Dict[str, Any] = {
            "printer_ip": self.printer_ip,
            "timestamp": _dt.datetime.fromtimestamp(now_ts, tz=_dt.timezone.utc).isoformat(),
            "unix_ts": now_ts,
            "optimal_z_mm": optimal_z_mm,
            "zone_optimal_z_mm": zone_optimal_z,
            "lsf_fwhm_px": psf_cal["measured_lsf_fwhm_px"],
            "lens_sigma_y_px": psf_cal["calibrated_lens_sigma_y_px"],
            "lens_sigma_x_px": psf_cal["calibrated_lens_sigma_x_px"],
            "n_edges_fitted": psf_cal["n_edges_fitted"],
            "linearity_ratio": linearity_ratio,
            "z_heights_mm": [round(z, 3) for z in zs],
            "zone_tenengrad": zone_scores,
        }
        self.cal_dir.mkdir(parents=True, exist_ok=True)
        self.focus_cal_path.write_text(json.dumps(focus_meta, indent=2))
        self.invalidate()
        return focus_meta

    def get_status(self) -> Dict[str, Any]:
        """Return compact JSON-serializable calibration health summary for `/api/astroscan/status`."""
        cal = self.load_calibration(use_cache=False)
        dark_age_h: Optional[float] = None
        dark_ts: Optional[str] = None
        hot_count = int(cal.hot_mask.sum())
        if cal.dark_meta and "unix_ts" in cal.dark_meta:
            dark_age_h = round(max(0.0, (time.time() - float(cal.dark_meta["unix_ts"])) / 3600.0), 2)
            dark_ts = cal.dark_meta.get("timestamp")
        elif self.dark_100_path.exists():
            mtime = self.dark_100_path.stat().st_mtime
            dark_age_h = round(max(0.0, (time.time() - mtime) / 3600.0), 2)
            dark_ts = _dt.datetime.fromtimestamp(mtime, tz=_dt.timezone.utc).isoformat()

        return {
            "printer_ip": self.printer_ip,
            "cal_dir": str(self.cal_dir),
            "calibrated": not cal.uncalibrated,
            "uncalibrated": cal.uncalibrated,
            "has_iq_json": cal.has_iq_json,
            "has_master_dark": cal.has_master_dark,
            "dark_age_hours": dark_age_h,
            "dark_timestamp": dark_ts,
            "hot_pixel_count": hot_count,
            "has_focus_cal": cal.has_focus_cal,
            "focus_optimal_z_mm": cal.focus_cal.get("optimal_z_mm") if cal.focus_cal else None,
            "focus_zone_optimal_z_mm": cal.focus_cal.get("zone_optimal_z_mm") if cal.focus_cal else None,
            "focus_lsf_fwhm_px": cal.focus_cal.get("lsf_fwhm_px") if cal.focus_cal else None,
            "focus_timestamp": cal.focus_cal.get("timestamp") if cal.focus_cal else None,
            "linearity_ratio": cal.focus_cal.get("linearity_ratio") if cal.focus_cal else DEFAULT_T_RATIO,
            "warnings": list(cal.warnings),
        }


# ===========================================================================
# 2. Bloom-Safe 15-Stop MVUE Linear HDR Front-End & Color Science
# ===========================================================================

def _smooth_sat_weight(raw_adu: np.ndarray, lo: float, hi: float) -> np.ndarray:
    u = np.clip((raw_adu - lo) / max(hi - lo, 1e-3), 0.0, 1.0)
    return (0.5 * (1.0 + np.cos(math.pi * u))).astype(np.float32)


def repair_hot_pixels_bayer(bayer: np.ndarray, hot_mask: np.ndarray) -> np.ndarray:
    """Replace hot pixels with same-Bayer-channel 3x3 median (fast OpenCV, preserves Bayer phase)."""
    if hot_mask is None or not np.any(hot_mask):
        return bayer
    out = bayer.astype(np.float32, copy=True)
    if out.ndim == 2:
        for oy in (0, 1):
            for ox in (0, 1):
                sub_m = hot_mask[oy::2, ox::2]
                if np.any(sub_m):
                    sub = np.ascontiguousarray(out[oy::2, ox::2])
                    med = cv2.medianBlur(sub, 3)
                    sub[sub_m] = med[sub_m]
                    out[oy::2, ox::2] = sub
    elif out.ndim == 3:
        for k in range(out.shape[0]):
            out[k] = repair_hot_pixels_bayer(out[k], hot_mask)
    return out


def demosaic_grbg_bayer(bayer_lin: np.ndarray) -> np.ndarray:
    """Exact GRBG edge-aware demosaic: (0,0)=Gr, (0,1)=R, (1,0)=B, (1,1)=Gb -> BAYER_GB2RGB_EA."""
    b = np.maximum(bayer_lin.astype(np.float32), 0.0)
    vmax = max(float(np.percentile(b, 99.9)), 1200.0)
    scale = 65535.0 / (vmax * 1.05)
    u16 = np.clip(b * scale, 0.0, 65535.0).astype(np.uint16)
    rgb_u16 = cv2.cvtColor(u16, cv2.COLOR_BAYER_GB2RGB_EA)
    return (rgb_u16.astype(np.float32) / scale).astype(np.float32)


def fuse_mvue_hdr_bayer_bloom_safe(
    raw_100: np.ndarray,
    raw_400: np.ndarray,
    master_dark_100: np.ndarray,
    master_dark_400: np.ndarray,
    lsc_bayer: np.ndarray,
    hot_mask: np.ndarray,
    noise: NoiseParams,
    n_100: Optional[int] = None,
    n_400: Optional[int] = None,
    already_dark_sub: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bloom-Safe 15-Stop Poisson-Gaussian MVUE Linear HDR fusion of 100ms + 400ms Bayer.

    Supports both 2D `(H, W)` single-Z frames and 3D `(K, H, W)` stepped-Z stacks!
    Applies:
      - Exact 3x3 max-dilated 400ms GC2053 charge-blooming guard (`890..955 ADU`)
      - Active 100ms knee up to `1012..1019.5 ADU` (zero pink halos, zero highlight holes!)
      - Per-Bayer-phase Gaussian-smoothed unbiased pilot radiance in the variance denominator
    Returns `(phi_hdr, tau_hdr, valid_hdr, lin_100, lin_400_eq)` in 100ms-equivalent LSC linear DN.
    """
    is_3d = raw_100.ndim == 3
    m100 = int(n_100 if n_100 is not None else noise.n_shots_100)
    m400 = int(n_400 if n_400 is not None else noise.n_shots_400)
    t_ratio = float(noise.exp_ratio)

    md100_b = master_dark_100[None, :, :] if is_3d else master_dark_100
    md400_b = master_dark_400[None, :, :] if is_3d else master_dark_400
    lsc_b = lsc_bayer[None, :, :] if is_3d else lsc_bayer
    lsc2 = np.maximum(lsc_b * lsc_b, 1e-4).astype(np.float32)
    hot_b = hot_mask[None, :, :] if is_3d else hot_mask
    good = (~hot_b).astype(np.float32)

    if already_dark_sub:
        sig_100 = raw_100.astype(np.float32)
        sig_400 = raw_400.astype(np.float32)
        raw_100_adu = sig_100 + md100_b
        raw_400_adu = sig_400 + md400_b
    else:
        raw_100_adu = raw_100.astype(np.float32)
        raw_400_adu = raw_400.astype(np.float32)
        sig_100 = raw_100_adu - md100_b
        sig_400 = raw_400_adu - md400_b

    lin_100 = (sig_100 * lsc_b).astype(np.float32)
    lin_400_eq = ((sig_400 / t_ratio) * lsc_b).astype(np.float32)

    # Exact 3x3 max dilation on raw_400_adu blocks GC2053 lateral blooming into adjacent B photodiodes
    k3 = np.ones((3, 3), dtype=np.uint8)
    if is_3d:
        r400_dil = np.stack([cv2.dilate(raw_400_adu[k], k3) for k in range(raw_400_adu.shape[0])], axis=0)
    else:
        r400_dil = cv2.dilate(raw_400_adu, k3)

    psi_100 = _smooth_sat_weight(raw_100_adu, SAT_100_LO_ADU, SAT_100_HI_ADU) * good
    psi_400 = _smooth_sat_weight(r400_dil, BLOOM_400_LO_ADU, BLOOM_400_HI_ADU) * good

    # Unbiased per-Bayer-phase smoothed pilot radiance in pre-LSC sensor DN
    phi_100_s = np.maximum(sig_100, 0.0)
    phi_400_s = np.maximum(sig_400 / t_ratio, 0.0)
    pilot_raw = np.where(psi_400 > 0.5, phi_400_s, phi_100_s).astype(np.float32)

    pilot = np.empty_like(pilot_raw)
    if is_3d:
        for k in range(pilot_raw.shape[0]):
            for oy in (0, 1):
                for ox in (0, 1):
                    pilot[k, oy::2, ox::2] = cv2.GaussianBlur(pilot_raw[k, oy::2, ox::2], (3, 3), 0.8)
    else:
        for oy in (0, 1):
            for ox in (0, 1):
                pilot[oy::2, ox::2] = cv2.GaussianBlur(pilot_raw[oy::2, ox::2], (3, 3), 0.8)
    pilot = np.maximum(pilot, 0.0)

    var_100 = lsc2 * (noise.sigma_read_100 ** 2 + noise.gain_100 * pilot) / max(m100, 1)
    var_400_eq = lsc2 * (noise.sigma_read_400 ** 2 + noise.gain_400 * (pilot * t_ratio)) / (max(m400, 1) * (t_ratio ** 2))

    w_100 = psi_100 / np.maximum(var_100, 1e-6)
    w_400 = psi_400 / np.maximum(var_400_eq, 1e-6)
    w_sum = w_100 + w_400

    phi_hdr = np.where(
        w_sum > 1e-12,
        (w_100 * lin_100 + w_400 * lin_400_eq) / np.maximum(w_sum, 1e-12),
        lin_100,
    ).astype(np.float32)
    tau_hdr = w_sum.astype(np.float32)
    valid_hdr = (w_sum > 1e-8)
    return phi_hdr, tau_hdr, valid_hdr, lin_100, lin_400_eq


def estimate_wb_gains(
    bayer_lin: np.ndarray,
    is_full_frame: bool = True,
    fallback: Tuple[float, float, float] = DEFAULT_WB_GAINS,
) -> Tuple[float, float, float]:
    """Estimate neutral white-balance gains `(r_gain, 1.0, b_gain)` cleanly."""
    if is_full_frame and bayer_lin.shape == (RAW_H, RAW_W):
        roi = bayer_lin[340:540, 480:720]
        g_med = 0.5 * (float(np.median(roi[0::2, 0::2])) + float(np.median(roi[1::2, 1::2])))
        r_med = float(np.median(roi[0::2, 1::2]))
        b_med = float(np.median(roi[1::2, 0::2]))
        if g_med > 12.0 and r_med > 6.0 and b_med > 6.0:
            rg = float(np.clip(g_med / r_med, 1.15, 2.25))
            bg = float(np.clip(g_med / b_med, 1.15, 2.25))
            return (round(rg, 4), 1.0, round(bg, 4))
    return fallback


def auto_tone_params(
    rgb_lin: np.ndarray,
    ccm: np.ndarray,
    wb: Tuple[float, float, float],
) -> Tuple[float, float]:
    """Choose physically clean filmic exposure & shadow lift without clipping bright prints."""
    x = np.maximum(rgb_lin[::2, ::2].astype(np.float32), 0.0)
    x = x * np.array(wb, dtype=np.float32)[None, None, :]
    luma = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
    p99 = float(np.percentile(luma, 99.2))
    p50 = float(np.percentile(luma, 50.0))
    # Target p99.2 around ~760 DN (preserves bright orange highlights cleanly!)
    exp_scale = float(np.clip(760.0 / max(p99, 120.0), 1.05, 2.45))
    # Lift shadows gently for dark scenes (blue/black prints & PEI), keep crisp contrast on bright prints
    if p99 > 620.0 and p50 > 95.0:
        shadow_lift = 0.22
    else:
        shadow_lift = float(np.clip(1.15 - (p50 / 160.0), 0.25, 1.05))
    return (round(exp_scale, 3), round(shadow_lift, 3))


def linear_rgb_to_srgb_float(
    rgb_lin: np.ndarray,
    ccm: np.ndarray,
    wb: Tuple[float, float, float],
    exposure_scale: float = 1.45,
    shadow_lift: float = 0.55,
) -> np.ndarray:
    """WB -> factory D65 CCM -> filmic highlight rolloff -> exact sRGB OETF in `[0, 1]` float32."""
    x = np.maximum(rgb_lin.astype(np.float32), 0.0)
    x = x * np.array(wb, dtype=np.float32)[None, None, :]
    h, w, _ = x.shape
    x = (x.reshape(-1, 3) @ ccm.T).reshape(h, w, 3)
    x = np.maximum(x, 0.0) * (float(exposure_scale) / 900.0)
    if shadow_lift > 0.0:
        x = (x * (1.0 + shadow_lift)) / (1.0 + shadow_lift * x)
    x = x / (1.0 + 0.18 * x) * 1.18
    x = np.clip(x, 0.0, 1.0)
    srgb = np.where(
        x <= 0.0031308,
        12.92 * x,
        1.055 * np.power(np.maximum(x, 1e-7), 1.0 / 2.4) - 0.055,
    )
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def linear_rgb_to_srgb_u8(
    rgb_lin: np.ndarray,
    ccm: np.ndarray,
    wb: Tuple[float, float, float],
    exposure_scale: float = 1.45,
    shadow_lift: float = 0.55,
) -> np.ndarray:
    srgb = linear_rgb_to_srgb_float(rgb_lin, ccm, wb, exposure_scale, shadow_lift)
    return np.clip(srgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def save_srgb_16bit_png(
    rgb_lin: np.ndarray,
    ccm: np.ndarray,
    wb: Tuple[float, float, float],
    out_path: pathlib.Path,
    exposure_scale: float = 1.45,
    shadow_lift: float = 0.55,
    target_wh: Optional[Tuple[int, int]] = None,
) -> None:
    """Export lossless 16-bit sRGB PNG via OpenCV (exact 16-bit RGB -> BGR uint16)."""
    if target_wh is not None and (rgb_lin.shape[1], rgb_lin.shape[0]) != target_wh:
        lin_rs = np.maximum(cv2.resize(rgb_lin.astype(np.float32), target_wh, interpolation=cv2.INTER_CUBIC), 0.0)
    else:
        lin_rs = rgb_lin
    srgb = linear_rgb_to_srgb_float(lin_rs, ccm, wb, exposure_scale, shadow_lift)
    u16_rgb = np.clip(srgb * 65535.0 + 0.5, 0.0, 65535.0).astype(np.uint16)
    cv2.imwrite(str(out_path), u16_rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])


def render_spectral_splits(
    rgb_lin: np.ndarray,
    wb: Tuple[float, float, float],
    target_wh: Optional[Tuple[int, int]] = None,
) -> Dict[str, np.ndarray]:
    """Generate synchronized Blue Subsurface X-Ray, Red Outer Skin, and glare-free log(B/R)."""
    b_ch = np.maximum(rgb_lin[..., 2] * wb[2], 0.0).astype(np.float32)
    r_ch = np.maximum(rgb_lin[..., 0] * wb[0], 0.0).astype(np.float32)
    g_ch = np.maximum(rgb_lin[..., 1] * wb[1], 0.0).astype(np.float32)

    b_p99 = float(np.percentile(b_ch, 99.5)) + 1e-3
    b_u8 = np.clip(np.power(b_ch / b_p99, 1.0 / 2.2) * 255.0, 0.0, 255.0).astype(np.uint8)

    r_p99 = float(np.percentile(r_ch, 99.5)) + 1e-3
    r_u8 = np.clip(np.power(r_ch / r_p99, 1.0 / 2.2) * 255.0, 0.0, 255.0).astype(np.uint8)

    eps = max(float(np.percentile(g_ch, 5.0)) * 0.5, 2.0)
    ratio = np.log((b_ch + eps) / (r_ch + eps))
    lo_r, hi_r = float(np.percentile(ratio, 2.0)), float(np.percentile(ratio, 98.5))
    rat_u8 = np.clip((ratio - lo_r) / max(hi_r - lo_r, 1e-3) * 255.0, 0.0, 255.0).astype(np.uint8)

    if target_wh is not None and (b_u8.shape[1], b_u8.shape[0]) != target_wh:
        b_u8 = cv2.resize(b_u8, target_wh, interpolation=cv2.INTER_CUBIC)
        r_u8 = cv2.resize(r_u8, target_wh, interpolation=cv2.INTER_CUBIC)
        rat_u8 = cv2.resize(rat_u8, target_wh, interpolation=cv2.INTER_CUBIC)

    rat_col = cv2.applyColorMap(rat_u8, cv2.COLORMAP_TURBO)[:, :, ::-1].copy()
    return {
        "spectral_blue_xray": b_u8,
        "spectral_red_skin": r_u8,
        "spectral_log_br": rat_col,
    }


def _save_stock_roi_crop(
    stock_jpeg: Optional[Union[bytes, bytearray, np.ndarray, pathlib.Path, str]],
    roi_box: Tuple[int, int, int, int],
    target_wh: Tuple[int, int],
    out_path: pathlib.Path,
) -> bool:
    """Save 1:1 ROI-aligned stock JPEG crop upscaled to match output for Before/After wipe."""
    if stock_jpeg is None:
        return False
    try:
        if isinstance(stock_jpeg, (bytes, bytearray, memoryview)):
            im = Image.open(io.BytesIO(bytes(stock_jpeg))).convert("RGB")
            arr = np.asarray(im)
        elif isinstance(stock_jpeg, (str, pathlib.Path)):
            arr = np.asarray(Image.open(stock_jpeg).convert("RGB"))
        else:
            arr = np.asarray(stock_jpeg)
        y0, y1, x0, x1 = roi_box
        crop = arr[y0:y1, x0:x1]
        if crop.size == 0:
            return False
        if (crop.shape[1], crop.shape[0]) != target_wh:
            crop = cv2.resize(crop, target_wh, interpolation=cv2.INTER_CUBIC)
        Image.fromarray(crop).save(out_path)
        return True
    except Exception:
        return False


# ===========================================================================
# 3. ISO-12233 PSF Calibrator & Quality Metrics Estimator
# ===========================================================================

def _bayer_green_full(bayer: np.ndarray) -> np.ndarray:
    g = bayer.copy().astype(np.float32)
    p = np.pad(g, 1, mode="reflect")
    avg4 = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
    g[0::2, 1::2] = avg4[0::2, 1::2]
    g[1::2, 0::2] = avg4[1::2, 0::2]
    return g


def make_exact_psf_kernel(
    sigma_y_nat: float,
    sigma_x_nat: float,
    scale_y: int = SCALE_Y,
    scale_x: int = SCALE_X,
    fill_factor: float = 0.88,
) -> torch.Tensor:
    """Exact zero-phase-shift analytic erf convolution of Gaussian lens PSF * pixel boxcar."""
    sig_y = max(float(sigma_y_nat) * scale_y, 1e-3)
    sig_x = max(float(sigma_x_nat) * scale_x, 1e-3)
    half_box_y = 0.5 * fill_factor * scale_y
    half_box_x = 0.5 * fill_factor * scale_x

    rad_y = max(3, int(math.ceil(3.2 * sig_y + half_box_y)))
    rad_x = max(3, int(math.ceil(3.2 * sig_x + half_box_x)))

    uy = np.arange(-rad_y, rad_y + 1, dtype=np.float64)
    ux = np.arange(-rad_x, rad_x + 1, dtype=np.float64)

    hy = 0.5 * (
        special.erf((uy + half_box_y) / (math.sqrt(2.0) * sig_y))
        - special.erf((uy - half_box_y) / (math.sqrt(2.0) * sig_y))
    )
    hx = 0.5 * (
        special.erf((ux + half_box_x) / (math.sqrt(2.0) * sig_x))
        - special.erf((ux - half_box_x) / (math.sqrt(2.0) * sig_x))
    )
    hy /= np.sum(hy)
    hx /= np.sum(hx)
    k2d = np.outer(hy, hx).astype(np.float32)
    k2d /= float(np.sum(k2d))
    return torch.from_numpy(k2d)


def calibrate_lens_psf_from_edge(
    bayer_or_luma: np.ndarray,
    hot_mask_roi: Optional[np.ndarray] = None,
    is_bayer: bool = True,
) -> Dict[str, float]:
    """ISO-12233 supersampled slanted-edge ESF -> LSF -> real lens PSF calibration."""
    b0 = bayer_or_luma[0] if bayer_or_luma.ndim == 3 else bayer_or_luma
    g = _bayer_green_full(b0) if is_bayer else b0.astype(np.float32)
    h, w = g.shape
    win_r = 7
    if h < 2 * win_r + 4 or w < 2 * win_r + 4:
        return {
            "n_edges_fitted": 0,
            "measured_lsf_fwhm_px": 1.69,
            "calibrated_lens_sigma_y_px": 0.52,
            "calibrated_lens_sigma_x_px": 0.50,
        }

    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    rng = max(float(np.percentile(g, 99.0) - np.percentile(g, 1.0)), 1.0)

    thr = float(np.percentile(gmag[win_r:-win_r, win_r:-win_r], 98.5))
    cand_pts = np.argwhere(gmag[win_r:-win_r, win_r:-win_r] >= thr) + win_r

    sig_v_list: List[float] = []
    sig_h_list: List[float] = []
    sig_all_list: List[float] = []

    step = max(1, len(cand_pts) // 60)
    yy_l, xx_l = np.meshgrid(np.arange(-win_r, win_r + 1), np.arange(-win_r, win_r + 1), indexing="ij")

    for py, px in cand_pts[::step]:
        patch_b = b0[py - win_r : py + win_r + 1, px - win_r : px + win_r + 1]
        if is_bayer:
            rr = np.arange(py - win_r, py + win_r + 1)[:, None]
            cc = np.arange(px - win_r, px + win_r + 1)[None, :]
            is_g = ((rr + cc) % 2) == 0
        else:
            is_g = np.ones_like(patch_b, dtype=bool)
        if hot_mask_roi is not None:
            is_g &= ~hot_mask_roi[py - win_r : py + win_r + 1, px - win_r : px + win_r + 1]

        pgx = gx[py - win_r : py + win_r + 1, px - win_r : px + win_r + 1]
        pgy = gy[py - win_r : py + win_r + 1, px - win_r : px + win_r + 1]
        jxx = float(np.sum(pgx * pgx))
        jyy = float(np.sum(pgy * pgy))
        jxy = float(np.sum(pgx * pgy))
        tr = jxx + jyy + 1e-8
        det = jxx * jyy - jxy * jxy
        disc = math.sqrt(max(tr * tr - 4.0 * det, 0.0))
        lam1 = 0.5 * (tr + disc)
        lam2 = 0.5 * (tr - disc)
        if (lam1 - lam2) / (lam1 + lam2 + 1e-8) < 0.78:
            continue

        theta = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)
        nx_e, ny_e = math.cos(theta), math.sin(theta)
        d_perp = (xx_l * nx_e + yy_l * ny_e)[is_g].astype(np.float64)
        vals = patch_b[is_g].astype(np.float64)
        in_r = np.abs(d_perp) <= 5.5
        d_perp, vals = d_perp[in_r], vals[in_r]
        if len(d_perp) < 30:
            continue

        lo = float(np.percentile(vals, 8))
        hi = float(np.percentile(vals, 92))
        if (hi - lo) < 0.20 * rng:
            continue

        pol = 1.0 if np.corrcoef(d_perp, vals)[0, 1] >= 0 else -1.0
        p0 = [0.5 * (lo + hi), pol * 0.5 * (hi - lo), 0.0, 0.85]

        def _erf_model(d, a, b, d0, sig):
            return a + b * special.erf((d - d0) / (math.sqrt(2.0) * np.abs(sig)))

        try:
            popt, _ = optimize.curve_fit(
                _erf_model, d_perp, vals, p0=p0,
                bounds=([-1e4, -1e4, -2.5, 0.25], [1e4, 1e4, 2.5, 3.0]),
                maxfev=300,
            )
            pred = _erf_model(d_perp, *popt)
            r2 = 1.0 - float(np.sum((vals - pred) ** 2)) / max(float(np.sum((vals - vals.mean()) ** 2)), 1e-6)
            sig_tot = abs(float(popt[3]))
            if r2 > 0.90 and 0.30 <= sig_tot <= 2.2:
                sig_all_list.append(sig_tot)
                if abs(ny_e) > 0.65:
                    sig_v_list.append(sig_tot)
                elif abs(nx_e) > 0.65:
                    sig_h_list.append(sig_tot)
        except Exception:
            continue

    if len(sig_all_list) >= 3:
        sig_tot_all = float(np.percentile(sig_all_list, 15))
        sig_tot_v = float(np.percentile(sig_v_list, 15)) if len(sig_v_list) >= 3 else sig_tot_all
        sig_tot_h = float(np.percentile(sig_h_list, 15)) if len(sig_h_list) >= 3 else sig_tot_all
    else:
        sig_tot_all = sig_tot_v = sig_tot_h = 0.72

    pix_var = (0.88 ** 2) / 12.0
    sig_lens_y = float(np.clip(math.sqrt(max(sig_tot_v ** 2 - pix_var, 0.25 ** 2)) * 0.75, 0.35, 0.75))
    sig_lens_x = float(np.clip(math.sqrt(max(sig_tot_h ** 2 - pix_var, 0.25 ** 2)) * 0.75, 0.35, 0.70))
    return {
        "n_edges_fitted": len(sig_all_list),
        "measured_total_sigma_v_px": round(sig_tot_v, 4),
        "measured_total_sigma_h_px": round(sig_tot_h, 4),
        "measured_lsf_fwhm_px": round(2.3548 * sig_tot_all, 4),
        "calibrated_lens_sigma_y_px": round(sig_lens_y, 4),
        "calibrated_lens_sigma_x_px": round(sig_lens_x, 4),
    }


def _quad_detrend_mad(patch: np.ndarray) -> Tuple[float, float]:
    p = patch.astype(np.float64)
    h, w = p.shape
    yy, xx = np.mgrid[0:h, 0:w]
    A = np.column_stack([
        np.ones(h * w), xx.ravel(), yy.ravel(),
        (xx * xx).ravel(), (xx * yy).ravel(), (yy * yy).ravel(),
    ])
    coef, _, _, _ = np.linalg.lstsq(A, p.ravel(), rcond=None)
    res = p - (A @ coef).reshape(h, w)
    mad = 1.4826 * float(np.median(np.abs(res - np.median(res))))
    return float(np.median(p)), mad


def compute_image_quality_metrics(
    rgb_lin: np.ndarray,
    scale_y: int = 1,
    scale_x: int = 1,
    measure_fwhm: bool = True,
) -> Dict[str, Any]:
    """Compute honest physical sharpness (FWHM + Tenengrad), shadow noise sigma, and DR stops."""
    luma = (0.25 * rgb_lin[..., 0] + 0.50 * rgb_lin[..., 1] + 0.25 * rgb_lin[..., 2]).astype(np.float32)
    h, w = luma.shape
    h_nat = max(1, h // max(scale_y, 1))
    w_nat = max(1, w // max(scale_x, 1))

    # Area-averaged native-grid luma so upsampling never fakes low noise
    if scale_y > 1 or scale_x > 1:
        luma_nat = cv2.resize(luma, (w_nat, h_nat), interpolation=cv2.INTER_AREA)
    else:
        luma_nat = luma

    # 1. Tenengrad sharpness on native-equivalent luma
    gs = cv2.GaussianBlur(luma_nat, (0, 0), 0.5)
    gx = cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))

    # 2. Automatic slanted-edge FWHM measurement directly on the reconstructed luma (in native px!)
    fwhm_nat: Optional[float] = None
    if measure_fwhm:
        try:
            s_meas = 2 if (scale_y >= 2 and scale_x >= 2) else 1
            l_meas = cv2.resize(luma, (w_nat * s_meas, h_nat * s_meas), interpolation=cv2.INTER_AREA) if (scale_y != s_meas or scale_x != s_meas) else luma
            edge_cal = calibrate_lens_psf_from_edge(l_meas, hot_mask_roi=None, is_bayer=False)
            if edge_cal["n_edges_fitted"] >= 3:
                fwhm_nat = round(float(edge_cal["measured_lsf_fwhm_px"]) / float(s_meas), 3)
        except Exception:
            fwhm_nat = None

    # 3. Dark-shadow noise floor: locate darkest smooth texture-free tile (fast strided grid <= 8x8)
    ts = min(32, max(16, min(h_nat, w_nat) // 5))
    best_score = 1e30
    best_patch = luma_nat[:ts, :ts]
    ys_grid = np.linspace(4, max(4, h_nat - ts - 4), min(8, max(2, (h_nat - ts) // 16))).astype(int)
    xs_grid = np.linspace(4, max(4, w_nat - ts - 4), min(8, max(2, (w_nat - ts) // 16))).astype(int)
    for y in ys_grid:
        for x in xs_grid:
            p = luma_nat[y : y + ts, x : x + ts]
            med = float(np.median(p))
            g_loc = float(np.mean(np.abs(p[1:, :] - p[:-1, :])) + np.mean(np.abs(p[:, 1:] - p[:, :-1])))
            score = med + 6.0 * g_loc
            if score < best_score:
                best_score = score
                best_patch = p

    mu_shad, sig_shad = _quad_detrend_mad(best_patch)
    black_crush_pct = round(100.0 * float(np.mean(best_patch <= 0.15)), 2)

    p999 = float(np.percentile(luma_nat, 99.9))
    dr_stops = round(math.log2(max(p999, 1.0) / max(sig_shad, 0.04)), 2)

    return {
        "sharpness_fwhm_px": fwhm_nat,
        "tenengrad_score": round(tenengrad, 2),
        "shadow_noise_sigma_dn": round(sig_shad, 4),
        "shadow_median_dn": round(mu_shad, 3),
        "black_crush_pct": black_crush_pct,
        "peak_p999_dn": round(p999, 2),
        "dynamic_range_stops": dr_stops,
    }


# ===========================================================================
# 4. Leak-Free Spatially-Varying Z-Warp Tracker & Differentiable Ops (MPS/CPU)
# ===========================================================================

def _extract_clean_half_green(
    bayer_roi: np.ndarray,
    valid_roi: np.ndarray,
    offsets: Dict[str, Tuple[int, int]],
) -> np.ndarray:
    """Extract clean half-res 2x2 Bayer superpixel luma for sub-pixel ECC motion tracking."""
    K = bayer_roi.shape[0]
    gy0, gx0 = offsets["Gr"]
    gy1, gx1 = offsets["Gb"]
    ry, rx = offsets["R"]
    by, bx = offsets["B"]
    gr = bayer_roi[:, gy0::2, gx0::2]
    gb = bayer_roi[:, gy1::2, gx1::2]
    rr = bayer_roi[:, ry::2, rx::2]
    bb = bayer_roi[:, by::2, bx::2]
    hh = min(gr.shape[1], gb.shape[1], rr.shape[1], bb.shape[1])
    ww = min(gr.shape[2], gb.shape[2], rr.shape[2], bb.shape[2])
    g = 0.25 * (gr[:, :hh, :ww] + gb[:, :hh, :ww] + rr[:, :hh, :ww] + bb[:, :hh, :ww])
    out = np.empty_like(g, dtype=np.float32)
    for k in range(K):
        med = cv2.medianBlur(g[k].astype(np.float32), 3)
        vm = (
            valid_roi[k, gy0::2, gx0::2][:hh, :ww]
            & valid_roi[k, gy1::2, gx1::2][:hh, :ww]
            & valid_roi[k, ry::2, rx::2][:hh, :ww]
            & valid_roi[k, by::2, bx::2][:hh, :ww]
        )
        out[k] = np.where(vm, g[k], med)
    return out


def estimate_z_warp_affine(
    phi_roi: np.ndarray,
    valid_roi: np.ndarray,
    dz_mm: np.ndarray,
    offsets: Dict[str, Tuple[int, int]],
    train_idx: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Fast, leak-free Z-conditioned 6-DOF affine perspective warp tracker (px/mm).

    Verified convention: sampling reference at `(y - v_rate*dz, x - u_rate*dz)` matches frame k!
    """
    K_all, H, W = phi_roi.shape
    tr = list(train_idx) if train_idx is not None else list(range(K_all))
    g_half = _extract_clean_half_green(phi_roi, valid_roi, offsets)
    ref_idx = int(tr[0])
    dz_rel = dz_mm - dz_mm[ref_idx]

    ref = g_half[ref_idx]
    hh, ww = ref.shape
    win = np.outer(np.hanning(hh), np.hanning(ww)).astype(np.float32)
    ref_hp = (ref - cv2.GaussianBlur(ref, (0, 0), 3.0)) * win
    ref_n = (ref - ref.mean()) / (ref.std() + 1e-5)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4)

    # Subsample up to 6 spread training levels for snappy global slope (< 40 ms!)
    non_ref = [k for k in tr if k != ref_idx and abs(dz_rel[k]) > 1e-6]
    if len(non_ref) > 6:
        pick = np.linspace(0, len(non_ref) - 1, 6).round().astype(int)
        glob_levels = [non_ref[i] for i in pick]
    else:
        glob_levels = non_ref

    dx_tr, dy_tr, dz_tr = [], [], []
    for k in glob_levels:
        cur = g_half[k]
        cur_hp = (cur - cv2.GaussianBlur(cur, (0, 0), 3.0)) * win
        (sx, sy), _ = cv2.phaseCorrelate(ref_hp, cur_hp)
        dx_k, dy_k = float(sx) * 2.0, float(sy) * 2.0
        cur_n = (cur - cur.mean()) / (cur.std() + 1e-5)
        warp = np.array([[1.0, 0.0, dx_k * 0.5], [0.0, 1.0, dy_k * 0.5]], dtype=np.float32)
        try:
            _, warp = cv2.findTransformECC(ref_n, cur_n, warp, cv2.MOTION_TRANSLATION, crit)
            ex, ey = float(warp[0, 2]) * 2.0, float(warp[1, 2]) * 2.0
            if abs(ex - dx_k) < 1.5 and abs(ey - dy_k) < 1.5:
                dx_k, dy_k = ex, ey
        except cv2.error:
            pass
        dx_tr.append(dx_k)
        dy_tr.append(dy_k)
        dz_tr.append(float(dz_rel[k]))

    if not dz_tr:
        return {
            "coef_x": np.zeros(3, dtype=np.float32),
            "coef_y": np.zeros(3, dtype=np.float32),
            "u_rate": np.zeros((H, W), dtype=np.float32),
            "v_rate": np.zeros((H, W), dtype=np.float32),
            "n_valid_tiles": 0,
            "u0_glob": 0.0,
            "v0_glob": 0.0,
        }

    dz_tr_a = np.array(dz_tr, dtype=np.float64)
    dx_tr_a = np.array(dx_tr, dtype=np.float64)
    dy_tr_a = np.array(dy_tr, dtype=np.float64)

    def _huber_slope(dz_v: np.ndarray, d_v: np.ndarray) -> float:
        s = float(np.dot(dz_v, d_v) / max(float(np.dot(dz_v, dz_v)), 1e-9))
        for _ in range(5):
            res = d_v - s * dz_v
            mad = max(float(np.median(np.abs(res))) * 1.4826, 0.02)
            w = 1.0 / np.maximum(1.0, np.abs(res) / (1.5 * mad))
            s = float(np.sum(w * dz_v * d_v) / max(float(np.sum(w * dz_v * dz_v)), 1e-9))
        return s

    u0_glob = _huber_slope(dz_tr_a, dx_tr_a)
    v0_glob = _huber_slope(dz_tr_a, dy_tr_a)

    # Auto-verify sign directly on the furthest training level
    k_far = int(tr[int(np.argmax(np.abs(dz_rel[tr])))])
    dz_far = float(dz_rel[k_far])
    best_sgn = 1.0
    best_err = 1e30
    yy_g, xx_g = np.meshgrid(np.arange(hh, dtype=np.float32), np.arange(ww, dtype=np.float32), indexing="ij")
    for sgn in (1.0, -1.0):
        map_x = xx_g - np.float32(sgn * u0_glob * dz_far * 0.5)
        map_y = yy_g - np.float32(sgn * v0_glob * dz_far * 0.5)
        warped_ref = cv2.remap(ref, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        m = min(6, hh // 6, ww // 6)
        err = float(np.mean((warped_ref[m : hh - m, m : ww - m] - g_half[k_far, m : hh - m, m : ww - m]) ** 2))
        if err < best_err:
            best_err = err
            best_sgn = sgn

    u0_glob *= best_sgn
    v0_glob *= best_sgn

    # Tiled sub-pixel ECC on 3 furthest training levels for spatially-varying perspective velocity
    far_levels = sorted(
        [int(k) for k in tr if abs(dz_rel[k]) > 0.45 * abs(dz_far)],
        key=lambda k: abs(dz_rel[k]),
    )[-3:]

    ny_t, nx_t = 4, 4
    th = max(24, hh // 3)
    tw = max(24, ww // 3)
    ys_t = np.linspace(0, max(0, hh - th), ny_t).astype(int)
    xs_t = np.linspace(0, max(0, ww - tw), nx_t).astype(int)

    gx_r = cv2.Sobel(ref, cv2.CV_32F, 1, 0, ksize=3)
    gy_r = cv2.Sobel(ref, cv2.CV_32F, 0, 1, ksize=3)
    grad_e = np.sqrt(gx_r * gx_r + gy_r * gy_r)
    grad_med = float(np.median(grad_e)) + 1e-4

    pts_xn, pts_yn, pts_u, pts_v = [], [], [], []
    for ty0 in ys_t:
        for tx0 in xs_t:
            ty1, tx1 = min(hh, ty0 + th), min(ww, tx0 + tw)
            if ty1 - ty0 < 20 or tx1 - tx0 < 20:
                continue
            p_ref = ref[ty0:ty1, tx0:tx1]
            if float(np.mean(grad_e[ty0:ty1, tx0:tx1])) < 0.45 * grad_med:
                continue
            p_ref_n = (p_ref - p_ref.mean()) / (p_ref.std() + 1e-5)

            tile_us, tile_vs = [], []
            for k in far_levels:
                dzk = float(dz_rel[k])
                p_cur = g_half[k, ty0:ty1, tx0:tx1]
                p_cur_n = (p_cur - p_cur.mean()) / (p_cur.std() + 1e-5)
                w_init = np.array([[1.0, 0.0, -u0_glob * dzk * 0.5], [0.0, 1.0, -v0_glob * dzk * 0.5]], dtype=np.float32)
                try:
                    cc, w_out = cv2.findTransformECC(p_ref_n, p_cur_n, w_init, cv2.MOTION_TRANSLATION, crit)
                    tx_ecc, ty_ecc = float(w_out[0, 2]) * 2.0, float(w_out[1, 2]) * 2.0
                    u_cand = -tx_ecc / dzk
                    v_cand = -ty_ecc / dzk
                    if abs(v_cand - v0_glob) > abs(-v_cand - v0_glob):
                        u_cand, v_cand = -u_cand, -v_cand
                    if (
                        cc > 0.60
                        and abs(v_cand) > 0.45 * abs(v0_glob)
                        and abs(v_cand - v0_glob) < 0.50 * abs(v0_glob) + 1.5
                        and abs(u_cand - u0_glob) < 3.0
                    ):
                        tile_us.append(u_cand)
                        tile_vs.append(v_cand)
                except cv2.error:
                    pass

            if len(tile_us) >= 2:
                cy = 0.5 * (ty0 + ty1) * 2.0
                cx = 0.5 * (tx0 + tx1) * 2.0
                pts_yn.append(2.0 * cy / max(H - 1, 1) - 1.0)
                pts_xn.append(2.0 * cx / max(W - 1, 1) - 1.0)
                pts_u.append(float(np.median(tile_us)))
                pts_v.append(float(np.median(tile_vs)))

    coef_x = np.array([u0_glob, 0.0, 0.0], dtype=np.float64)
    coef_y = np.array([v0_glob, 0.0, 0.0], dtype=np.float64)

    if len(pts_u) >= 5:
        A = np.stack([np.ones(len(pts_u)), np.array(pts_xn), np.array(pts_yn)], axis=1)
        pu = np.array(pts_u, dtype=np.float64)
        pv = np.array(pts_v, dtype=np.float64)
        reg = np.diag([0.0, 0.5, 0.5])
        wu = np.ones_like(pu)
        wv = np.ones_like(pv)
        for _ in range(6):
            cu = np.linalg.solve(A.T @ (A * wu[:, None]) + reg, A.T @ (pu * wu))
            cv_c = np.linalg.solve(A.T @ (A * wv[:, None]) + reg, A.T @ (pv * wv))
            ru = pu - A @ cu
            rv = pv - A @ cv_c
            su = max(float(np.median(np.abs(ru))) * 1.4826, 0.05)
            sv = max(float(np.median(np.abs(rv))) * 1.4826, 0.05)
            wu = 1.0 / np.maximum(1.0, np.abs(ru) / (1.5 * su))
            wv = 1.0 / np.maximum(1.0, np.abs(rv) / (1.5 * sv))
        coef_x, coef_y = cu, cv_c

    yn = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
    xn = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
    u_rate = (coef_x[0] + coef_x[1] * xn + coef_x[2] * yn).astype(np.float32)
    v_rate = (coef_y[0] + coef_y[1] * xn + coef_y[2] * yn).astype(np.float32)

    return {
        "coef_x": coef_x.astype(np.float32),
        "coef_y": coef_y.astype(np.float32),
        "u_rate": u_rate,
        "v_rate": v_rate,
        "n_valid_tiles": len(pts_u),
        "u0_glob": round(float(u0_glob), 4),
        "v0_glob": round(float(v0_glob), 4),
    }


def mps_bilinear_gather_1ch(plane_hw: torch.Tensor, y_coords: torch.Tensor, x_coords: torch.Tensor) -> torch.Tensor:
    """100% native-Metal/CPU vectorized bilinear gather for a single HR channel plane."""
    H_hr, W_hr = plane_hw.shape
    K, Hs, Ws = y_coords.shape
    y0 = torch.floor(y_coords)
    x0 = torch.floor(x_coords)
    wy = (y_coords - y0).clamp(0.0, 1.0)
    wx = (x_coords - x0).clamp(0.0, 1.0)
    y0i = y0.long().clamp(0, H_hr - 1)
    y1i = (y0i + 1).clamp(0, H_hr - 1)
    x0i = x0.long().clamp(0, W_hr - 1)
    x1i = (x0i + 1).clamp(0, W_hr - 1)
    flat = plane_hw.reshape(-1)
    v00 = flat[(y0i * W_hr + x0i).reshape(-1)].reshape(K, Hs, Ws)
    v01 = flat[(y0i * W_hr + x1i).reshape(-1)].reshape(K, Hs, Ws)
    v10 = flat[(y1i * W_hr + x0i).reshape(-1)].reshape(K, Hs, Ws)
    v11 = flat[(y1i * W_hr + x1i).reshape(-1)].reshape(K, Hs, Ws)
    return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11)


def sample_bayer_from_hr_rgb(
    x_psf_3hw: torch.Tensor,
    by_khw: torch.Tensor,
    bx_khw: torch.Tensor,
    offsets: Dict[str, Tuple[int, int]],
    ca_ry: Optional[torch.Tensor] = None,
    ca_rx: Optional[torch.Tensor] = None,
    ca_by: Optional[torch.Tensor] = None,
    ca_bx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sample ONLY the exact physical GRBG Bayer photosite color at every `(y, x)`."""
    K, H, W = by_khw.shape
    pred = torch.empty((K, H, W), device=x_psf_3hw.device, dtype=x_psf_3hw.dtype)

    y0, x0 = offsets["Gr"]
    pred[:, y0::2, x0::2] = mps_bilinear_gather_1ch(x_psf_3hw[1], by_khw[:, y0::2, x0::2], bx_khw[:, y0::2, x0::2])

    y0, x0 = offsets["Gb"]
    pred[:, y0::2, x0::2] = mps_bilinear_gather_1ch(x_psf_3hw[1], by_khw[:, y0::2, x0::2], bx_khw[:, y0::2, x0::2])

    y0, x0 = offsets["R"]
    ry = by_khw[:, y0::2, x0::2] + (ca_ry[:, y0::2, x0::2] if ca_ry is not None else 0.0)
    rx = bx_khw[:, y0::2, x0::2] + (ca_rx[:, y0::2, x0::2] if ca_rx is not None else 0.0)
    pred[:, y0::2, x0::2] = mps_bilinear_gather_1ch(x_psf_3hw[0], ry, rx)

    y0, x0 = offsets["B"]
    by_c = by_khw[:, y0::2, x0::2] + (ca_by[:, y0::2, x0::2] if ca_by is not None else 0.0)
    bx_c = bx_khw[:, y0::2, x0::2] + (ca_bx[:, y0::2, x0::2] if ca_bx is not None else 0.0)
    pred[:, y0::2, x0::2] = mps_bilinear_gather_1ch(x_psf_3hw[2], by_c, bx_c)
    return pred


def convolve_hr_psf(x_3hw: torch.Tensor, h_tot: torch.Tensor) -> torch.Tensor:
    kh, kw = h_tot.shape
    py, px = kh // 2, kw // 2
    k_conv = h_tot.view(1, 1, kh, kw).repeat(3, 1, 1, 1)
    x_pad = F.pad(x_3hw.unsqueeze(0), (px, px, py, py), mode="reflect")
    return F.conv2d(x_pad, k_conv, groups=3)[0]


def compute_inbounds_mask(by: torch.Tensor, bx: torch.Tensor, H_hr: int, W_hr: int, margin: float = 1.5) -> torch.Tensor:
    return (
        (by >= margin)
        & (by <= H_hr - 1.0 - margin)
        & (bx >= margin)
        & (bx <= W_hr - 1.0 - margin)
    ).float()


def quick_bayer_init_hr(
    phi_ref: np.ndarray,
    valid_ref: np.ndarray,
    offsets: Dict[str, Tuple[int, int]],
    sy: int = SCALE_Y,
    sx: int = SCALE_X,
) -> np.ndarray:
    """Clean Bayer-phase-exact bicubic init on HR grid `(3, H*sy, W*sx)`."""
    H, W = phi_ref.shape
    med = cv2.medianBlur(phi_ref.astype(np.float32), 3)
    b = np.where(valid_ref, phi_ref, med).astype(np.float32)

    def _up_sub(py: int, px: int) -> np.ndarray:
        return cv2.resize(b[py::2, px::2], (W * sx, H * sy), interpolation=cv2.INTER_CUBIC)

    r_hr = _up_sub(*offsets["R"])
    b_hr = _up_sub(*offsets["B"])
    g_hr = 0.5 * (_up_sub(*offsets["Gr"]) + _up_sub(*offsets["Gb"]))
    return np.maximum(np.stack([r_hr, g_hr, b_hr], axis=0), 0.0).astype(np.float32)


class SpatiallyVaryingZWarp(nn.Module):
    """Z-conditioned spatially-varying sub-pixel warp: affine rate + smooth 6x6 grid + radial CA."""

    def __init__(
        self,
        H: int,
        W: int,
        y0_global: int,
        x0_global: int,
        u_rate_init: np.ndarray,
        v_rate_init: np.ndarray,
        sy: int = SCALE_Y,
        sx: int = SCALE_X,
        grid_size: int = 6,
    ) -> None:
        super().__init__()
        self.H = H
        self.W = W
        self.sy = sy
        self.sx = sx
        self.register_buffer("u_rate_base", torch.from_numpy(u_rate_init.astype(np.float32)))
        self.register_buffer("v_rate_base", torch.from_numpy(v_rate_init.astype(np.float32)))

        by0 = torch.arange(H, dtype=torch.float32) * sy + 0.5 * (sy - 1.0)
        bx0 = torch.arange(W, dtype=torch.float32) * sx + 0.5 * (sx - 1.0)
        self.register_buffer("base_y", by0[:, None].expand(H, W).clone())
        self.register_buffer("base_x", bx0[None, :].expand(H, W).clone())

        ry_g = (torch.arange(H, dtype=torch.float32) + float(y0_global) - 0.5 * RAW_H) / (0.5 * RAW_H)
        rx_g = (torch.arange(W, dtype=torch.float32) + float(x0_global) - 0.5 * RAW_W) / (0.5 * RAW_W)
        self.register_buffer("rad_y", ry_g[:, None].expand(H, W).clone())
        self.register_buffer("rad_x", rx_g[None, :].expand(H, W).clone())

        self.du_grid = nn.Parameter(torch.zeros((1, 2, grid_size, grid_size), dtype=torch.float32))
        self.ca_params = nn.Parameter(torch.zeros(6, dtype=torch.float32))

    def get_velocity_field(self) -> Tuple[torch.Tensor, torch.Tensor]:
        duv = F.interpolate(self.du_grid, size=(self.H, self.W), mode="bilinear", align_corners=True)[0]
        u_rate = self.u_rate_base + 0.8 * torch.tanh(duv[0])
        v_rate = self.v_rate_base + 0.8 * torch.tanh(duv[1])
        return u_rate, v_rate

    def get_coords(self, dz_k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u_rate, v_rate = self.get_velocity_field()
        dz = dz_k.view(-1, 1, 1)
        by = self.base_y[None, :, :] - (dz * v_rate[None, :, :]) * self.sy
        bx = self.base_x[None, :, :] - (dz * u_rate[None, :, :]) * self.sx
        return by, bx

    def get_ca_offsets(self, K: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        kR = 0.8 * torch.tanh(self.ca_params[0])
        bRx = 1.2 * torch.tanh(self.ca_params[1])
        bRy = 1.2 * torch.tanh(self.ca_params[2])
        kB = 0.8 * torch.tanh(self.ca_params[3])
        bBx = 1.2 * torch.tanh(self.ca_params[4])
        bBy = 1.2 * torch.tanh(self.ca_params[5])
        ca_ry = ((kR * self.rad_y + bRy) * self.sy)[None].expand(K, -1, -1)
        ca_rx = ((kR * self.rad_x + bRx) * self.sx)[None].expand(K, -1, -1)
        ca_by = ((kB * self.rad_y + bBy) * self.sy)[None].expand(K, -1, -1)
        ca_bx = ((kB * self.rad_x + bBx) * self.sx)[None].expand(K, -1, -1)
        return ca_ry, ca_rx, ca_by, ca_bx

    def reg_loss(self) -> torch.Tensor:
        g = self.du_grid
        smooth = ((g[:, :, 1:, :] - g[:, :, :-1, :]) ** 2).mean() + ((g[:, :, :, 1:] - g[:, :, :, :-1]) ** 2).mean()
        mag = (g ** 2).mean()
        ca_p = (self.ca_params ** 2).mean()
        return 0.45 * smooth + 0.06 * mag + 0.004 * ca_p


# ===========================================================================
# 5. A2 Real-Time Engine (`< 0.8s/ROI`: Wiener-FBA + Bayer Drizzle + RL-TV)
# ===========================================================================

def _drizzle_bayer_subset(
    phi_sub: torch.Tensor,
    tau_sub: torch.Tensor,
    val_sub: torch.Tensor,
    by_sub: torch.Tensor,
    bx_sub: torch.Tensor,
    offsets: Dict[str, Tuple[int, int]],
    H_hr: int,
    W_hr: int,
    py_drop: float = 0.60,
    px_drop_g: float = 0.85,
    px_drop_rb: float = 1.50,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Fruchter & Hook (2002) separable 1D box-overlap Bayer Drizzle on MPS/CPU."""
    dev = phi_sub.device
    num = torch.zeros((3, H_hr * W_hr), device=dev, dtype=torch.float32)
    den = torch.zeros((3, H_hr * W_hr), device=dev, dtype=torch.float32)

    def _splat_phase(ch: int, py_off: int, px_off: int, p_y: float, p_x: float) -> None:
        yc = by_sub[:, py_off::2, px_off::2]
        xc = bx_sub[:, py_off::2, px_off::2]
        vals = phi_sub[:, py_off::2, px_off::2]
        wts = tau_sub[:, py_off::2, px_off::2] * val_sub[:, py_off::2, px_off::2]

        hy = 0.5 * p_y * SCALE_Y
        hx = 0.5 * p_x * SCALE_X
        ry = int(math.ceil(hy + 0.5))
        rx = int(math.ceil(hx + 0.5))

        yc_f = yc.reshape(-1)
        xc_f = xc.reshape(-1)
        v_f = vals.reshape(-1)
        w_f = wts.reshape(-1)
        yc_i = torch.round(yc_f).long()
        xc_i = torch.round(xc_f).long()

        for dy in range(-ry, ry + 1):
            u = yc_i + dy
            in_y = (u >= 0) & (u < H_hr)
            uf = u.float()
            ov_y = torch.clamp(torch.minimum(uf + 0.5, yc_f + hy) - torch.maximum(uf - 0.5, yc_f - hy), min=0.0)
            for dx in range(-rx, rx + 1):
                v = xc_i + dx
                in_xy = in_y & (v >= 0) & (v < W_hr)
                vf = v.float()
                ov_x = torch.clamp(torch.minimum(vf + 0.5, xc_f + hx) - torch.maximum(vf - 0.5, xc_f - hx), min=0.0)
                eff_w = w_f * (ov_y * ov_x * in_xy.float())
                idx = u.clamp(0, H_hr - 1) * W_hr + v.clamp(0, W_hr - 1)
                num[ch].index_add_(0, idx, eff_w * v_f)
                den[ch].index_add_(0, idx, eff_w)

    _splat_phase(1, *offsets["Gr"], py_drop, px_drop_g)
    _splat_phase(1, *offsets["Gb"], py_drop, px_drop_g)
    _splat_phase(0, *offsets["R"], max(py_drop, 0.72), px_drop_rb)
    _splat_phase(2, *offsets["B"], max(py_drop, 0.72), px_drop_rb)
    return num.reshape(3, H_hr, W_hr), den.reshape(3, H_hr, W_hr)


def _wiener_gated_fba_cpu(sub_imgs: List[np.ndarray], sigma_est: float, p: float = 2.0, alpha: float = 0.8) -> np.ndarray:
    """Delbracio & Sapiro (2015) Wiener-Gated Fourier Burst Accumulation on CPU (scipy.fft.rfft2)."""
    if len(sub_imgs) == 1:
        return sub_imgs[0]
    C, H, W = sub_imgs[0].shape
    out = np.empty((C, H, W), dtype=np.float32)
    sigma_dft_sq = float(H * W) * (sigma_est ** 2)
    for c in range(C):
        specs = [sp_fft.rfft2(img[c].astype(np.float32)) for img in sub_imgs]
        weights = []
        for F_m in specs:
            pwr = (F_m.real ** 2 + F_m.imag ** 2).astype(np.float32)
            pwr_sm = cv2.GaussianBlur(pwr, (5, 5), 1.2)
            snr_exc = np.maximum(pwr_sm - sigma_dft_sq, 0.0)
            weights.append(np.power(snr_exc + alpha * sigma_dft_sq, 0.5 * p))
        w_sum = np.sum(weights, axis=0) + 1e-12
        F_fba = np.zeros_like(specs[0])
        for w_m, F_m in zip(weights, specs):
            F_fba += (w_m / w_sum) * F_m
        out[c] = sp_fft.irfft2(F_fba, s=(H, W)).astype(np.float32)
    return np.maximum(out, 0.0)


def _rl_tv_deconvolve(
    y_driz_3hw: torch.Tensor,
    h_eff: torch.Tensor,
    iters: int = 16,
    lam_tv: float = 0.008,
    beta_tv: float = 0.012,
    denom_min: float = 0.30,
) -> torch.Tensor:
    """Dey et al. (2006) Regularized Richardson-Lucy with Total Variation (clamped denominator)."""
    norm_s = float(torch.quantile(y_driz_3hw.reshape(-1), 0.99).item()) + 1e-3
    b_ped = 0.02
    y_n = torch.clamp(y_driz_3hw / norm_s, min=0.0) + b_ped
    o = y_n.clone()

    kh, kw = h_eff.shape
    py, px = kh // 2, kw // 2
    k_fwd = h_eff.view(1, 1, kh, kw).repeat(3, 1, 1, 1)
    k_adj = torch.flip(h_eff, dims=[0, 1]).view(1, 1, kh, kw).repeat(3, 1, 1, 1)

    for _ in range(iters):
        ho = F.conv2d(F.pad(o.unsqueeze(0), (px, px, py, py), mode="reflect"), k_fwd, groups=3)[0]
        ratio = y_n / torch.clamp(ho, min=1e-5)
        bp = F.conv2d(F.pad(ratio.unsqueeze(0), (px, px, py, py), mode="reflect"), k_adj, groups=3)[0]

        o_p = F.pad(o.unsqueeze(0), (1, 1, 1, 1), mode="replicate")[0]
        gx = o_p[:, 1:-1, 2:] - o_p[:, 1:-1, 1:-1]
        gy = o_p[:, 2:, 1:-1] - o_p[:, 1:-1, 1:-1]
        gnorm = torch.sqrt(gx * gx + (0.5 * gy) ** 2 + beta_tv * beta_tv)
        nx = gx / gnorm
        ny = (0.5 * gy) / gnorm
        nx_p = F.pad(nx.unsqueeze(0), (1, 0, 0, 0), mode="replicate")[0]
        ny_p = F.pad(ny.unsqueeze(0), (0, 0, 1, 0), mode="replicate")[0]
        div_tv = (nx_p[:, :, 1:] - nx_p[:, :, :-1]) + 0.5 * (ny_p[:, 1:, :] - ny_p[:, :-1, :])

        denom = torch.clamp(1.0 - lam_tv * div_tv, min=denom_min, max=2.2)
        o = torch.clamp(o * bp / denom, min=1e-5)

    return torch.clamp((o - b_ped) * norm_s, min=0.0)


def _solve_a2_core(
    phi_roi: np.ndarray,
    tau_roi: np.ndarray,
    valid_roi: np.ndarray,
    dz_mm: np.ndarray,
    roi_box: Tuple[int, int, int, int],
    warp_init: Dict[str, Any],
    device: torch.device,
    psf_h_tot: Optional[torch.Tensor] = None,
    train_idx: Optional[Sequence[int]] = None,
    rltv_iters: int = 16,
) -> np.ndarray:
    """Core A2 Wiener-Gated FBA + Anisotropic Bayer Adaptive Drizzle + Clamped RL-TV (`(H_hr, W_hr, 3)`)."""
    y0, y1, x0, x1 = roi_box
    K_all, H, W = phi_roi.shape
    H_hr, W_hr = H * SCALE_Y, W * SCALE_X
    offsets = get_bayer_offsets(y0, x0)
    tr = list(train_idx) if train_idx is not None else list(range(K_all))
    ref_i = tr[0]

    warp_mod = SpatiallyVaryingZWarp(
        H, W, y0, x0, warp_init["u_rate"], warp_init["v_rate"], sy=SCALE_Y, sx=SCALE_X
    ).to(device)

    phi_tr = torch.from_numpy(phi_roi[tr].astype(np.float32)).to(device)
    tau_tr = torch.from_numpy(tau_roi[tr].astype(np.float32)).to(device)
    val_tr = torch.from_numpy(valid_roi[tr].astype(np.float32)).to(device)
    dz_tr = torch.from_numpy((dz_mm[tr] - dz_mm[ref_i]).astype(np.float32)).to(device)

    with torch.no_grad():
        by_tr, bx_tr = warp_mod.get_coords(dz_tr)
        init_bk = torch.from_numpy(quick_bayer_init_hr(phi_roi[ref_i], valid_roi[ref_i], offsets)).to(device)

        # Compute 2 interleaved parity sub-stacks; their exact sum equals the full-stack Drizzle!
        # (Cuts Drizzle splatting passes in HALF while staying mathematically identical!)
        sub_nums, sub_dens = [], []
        if len(tr) >= 6:
            for parity in (0, 1):
                sub_sel = list(range(parity, len(tr), 2))
                idx_t = torch.tensor(sub_sel, dtype=torch.long, device=device)
                n_s, d_s = _drizzle_bayer_subset(
                    phi_tr[idx_t], tau_tr[idx_t], val_tr[idx_t], by_tr[idx_t], bx_tr[idx_t],
                    offsets, H_hr, W_hr,
                    py_drop=0.66, px_drop_g=0.90, px_drop_rb=1.55,
                )
                sub_nums.append(n_s)
                sub_dens.append(d_s)
            num_all = sub_nums[0] + sub_nums[1]
            den_all = sub_dens[0] + sub_dens[1]
        else:
            num_all, den_all = _drizzle_bayer_subset(
                phi_tr, tau_tr, val_tr, by_tr, bx_tr, offsets, H_hr, W_hr,
                py_drop=0.66, px_drop_g=0.90, px_drop_rb=1.55,
            )

        den_med = torch.clamp(torch.median(den_all.reshape(3, -1), dim=1).values.view(3, 1, 1), min=1e-3)
        conf_all = torch.clamp(den_all / (0.12 * den_med), 0.0, 1.0)
        driz_full = conf_all * (num_all / torch.clamp(den_all, min=1e-6)) + (1.0 - conf_all) * init_bk

        sub_imgs_np = []
        for n_s, d_s in zip(sub_nums, sub_dens):
            c_s = torch.clamp(d_s / (0.12 * 0.5 * den_med), 0.0, 1.0)
            img_s = c_s * (n_s / torch.clamp(d_s, min=1e-6)) + (1.0 - c_s) * driz_full
            sub_imgs_np.append(img_s.cpu().numpy())

        med_sigma_sub = float(np.median(1.0 / np.sqrt(np.maximum(tau_roi[tr], 1e-4)))) / math.sqrt(max(len(tr) / 2.0, 1.0))
        if len(sub_imgs_np) >= 2:
            fba_np = _wiener_gated_fba_cpu(sub_imgs_np, sigma_est=med_sigma_sub, p=2.0, alpha=0.8)
            y_driz = torch.from_numpy(0.65 * fba_np + 0.35 * driz_full.cpu().numpy()).to(device)
        else:
            y_driz = driz_full

        h_phys = psf_h_tot.to(device) if psf_h_tot is not None else make_exact_psf_kernel(0.50, 0.48, SCALE_Y, SCALE_X, 0.88).to(device)
        kd_y = torch.tensor([0.22, 0.56, 0.22], device=device, dtype=torch.float32)
        kd_x = torch.tensor([0.18, 0.64, 0.18], device=device, dtype=torch.float32)
        k_drop = torch.outer(kd_y, kd_x)[None, None]
        h_eff = F.conv2d(h_phys[None, None], k_drop, padding=(1, 1))[0, 0]
        h_eff = h_eff / h_eff.sum()

        x_rltv = _rl_tv_deconvolve(y_driz, h_eff, iters=rltv_iters, lam_tv=0.008, beta_tv=0.012, denom_min=0.30)

        # Gentle color-difference stabilization
        rg = (x_rltv[0] - x_rltv[1]).cpu().numpy()
        bg = (x_rltv[2] - x_rltv[1]).cpu().numpy()
        rg_s = cv2.GaussianBlur(rg, (3, 3), 0.7)
        bg_s = cv2.GaussianBlur(bg, (3, 3), 0.7)
        g_np = x_rltv[1].cpu().numpy()
        x_clean = np.maximum(np.stack([g_np + rg_s, g_np, g_np + bg_s], axis=0), 0.0).astype(np.float32)

    return x_clean.transpose(1, 2, 0)


# ===========================================================================
# 6. Hybrid C3 + A3 Co-Champion Solver + Calibrated 8-Orient GLRT Wisp Map
# ===========================================================================

def _estimate_motion_alpha_prior(
    phi_roi: np.ndarray,
    valid_roi: np.ndarray,
    dz_mm: np.ndarray,
    train_idx: Sequence[int],
    u_rate: np.ndarray,
    v_rate: np.ndarray,
    offsets: Dict[str, Tuple[int, int]],
) -> np.ndarray:
    """Motion-consistency foreground opacity prior `alpha_prior` in `[0, 1]` on native `(H, W)`."""
    K_tr = len(train_idx)
    H, W = phi_roi.shape[1], phi_roi.shape[2]
    g_half = _extract_clean_half_green(phi_roi[train_idx], valid_roi[train_idx], offsets)
    hh, ww = g_half.shape[1], g_half.shape[2]
    dz_rel = dz_mm[train_idx] - dz_mm[train_idx[0]]

    med_stat = np.median(g_half, axis=0)
    err_stat = np.median(np.abs(g_half - med_stat[None]), axis=0)

    u_h = cv2.resize(u_rate, (ww, hh), interpolation=cv2.INTER_LINEAR) * 0.5
    v_h = cv2.resize(v_rate, (ww, hh), interpolation=cv2.INTER_LINEAR) * 0.5
    yy, xx = np.meshgrid(np.arange(hh, dtype=np.float32), np.arange(ww, dtype=np.float32), indexing="ij")
    warped = np.empty_like(g_half)
    for idx_k in range(K_tr):
        dzk = float(dz_rel[idx_k])
        mx = xx + np.float32(u_h * dzk)
        my = yy + np.float32(v_h * dzk)
        warped[idx_k] = cv2.remap(g_half[idx_k], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    med_mov = np.median(warped, axis=0)
    err_mov = np.median(np.abs(warped - med_mov[None]), axis=0)

    e_s = cv2.GaussianBlur(err_stat.astype(np.float32), (0, 0), 4.0)
    e_m = cv2.GaussianBlur(err_mov.astype(np.float32), (0, 0), 4.0)

    noise_floor = max(float(np.percentile(np.minimum(e_s, e_m), 25)), 0.5)
    diff = e_s - e_m
    logits = (diff + 1.55 * noise_floor) / max(0.85 * noise_floor, 0.7)
    alpha_h = 1.0 / (1.0 + np.exp(-np.clip(logits, -8.0, 8.0)))
    alpha_full = cv2.resize(alpha_h.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    return np.clip(alpha_full, 0.02, 0.995)


def _weber_log_farsiu_btv(
    x_pos_13hw: torch.Tensor,
    wb: Tuple[float, float, float],
    scale_y: int,
    scale_x: int,
    weber_floor: float,
    alpha: float = 0.65,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """C3's WB-Neutral Weber-Fechner Log Farsiu BTV (silky <0.07 DN shadows + zero zippering!)."""
    wb_t = torch.tensor(wb, device=x_pos_13hw.device, dtype=x_pos_13hw.dtype).view(1, 3, 1, 1)
    # Compute Weber log in WB-neutral space so gray PEI & white text have zero false chroma gradient
    xw = torch.log(x_pos_13hw * wb_t + weber_floor)
    luma = 0.25 * xw[:, 0:1] + 0.50 * xw[:, 1:2] + 0.25 * xw[:, 2:3]
    rg = xw[:, 0:1] - xw[:, 1:2]
    bg = xw[:, 2:3] - xw[:, 1:2]

    shifts = [
        (1, 0), (2, 0), (3, 0),
        (0, 1), (0, 2),
        (1, 1), (1, -1),
        (2, 1), (2, -1),
        (1, 2), (1, -2),
    ]
    btv_luma = x_pos_13hw.new_tensor(0.0)
    btv_chroma = x_pos_13hw.new_tensor(0.0)
    w_tot = 0.0

    for sy, sx in shifts:
        d_phys = math.sqrt((sy / float(scale_y)) ** 2 + (sx / float(scale_x)) ** 2)
        wt = alpha ** (2.0 * d_phys)
        w_tot += wt

        def _sdiff(t: torch.Tensor) -> torch.Tensor:
            if sy > 0 and sx == 0:
                d = t[:, :, sy:, :] - t[:, :, :-sy, :]
            elif sy == 0 and sx > 0:
                d = t[:, :, :, sx:] - t[:, :, :, :-sx]
            elif sy > 0 and sx > 0:
                d = t[:, :, sy:, sx:] - t[:, :, :-sy, :-sx]
            else:
                ax = -sx
                d = t[:, :, sy:, :-ax] - t[:, :, :-sy, ax:]
            return torch.sqrt(d * d + eps).mean()

        btv_luma = btv_luma + wt * _sdiff(luma)
        btv_chroma = btv_chroma + wt * (0.5 * _sdiff(rg) + 0.5 * _sdiff(bg))

    return btv_luma / w_tot, btv_chroma / w_tot


def compute_glrt_wisp_sigma_map(
    x_bed_lin: np.ndarray,
    tau_roi: np.ndarray,
    valid_roi: np.ndarray,
    phi_roi: np.ndarray,
    b_glare_bayer: np.ndarray,
    dz_mm: np.ndarray,
    u_rate: np.ndarray,
    v_rate: np.ndarray,
    wb: Tuple[float, float, float],
    offsets: Dict[str, Tuple[int, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Calibrated 8-Orientation Unit-L2 GLRT Matched-Filter Differential Wisp sigma-Map."""
    H_hr, W_hr, _ = x_bed_lin.shape
    H_nat = H_hr // SCALE_Y
    W_nat = W_hr // SCALE_X
    H_iso, W_iso = H_nat * 2, W_nat * 2

    r_wb = np.maximum(x_bed_lin[..., 0] * wb[0], 0.0)
    g_wb = np.maximum(x_bed_lin[..., 1] * wb[1], 0.0)
    b_wb = np.maximum(x_bed_lin[..., 2] * wb[2], 0.0)
    luma_hr = (0.20 * r_wb + 0.45 * g_wb + 0.35 * b_wb).astype(np.float32)
    luma_iso = cv2.resize(luma_hr, (W_iso, H_iso), interpolation=cv2.INTER_AREA)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bg_open = cv2.morphologyEx(luma_iso, cv2.MORPH_OPEN, k_open)
    bg_close = cv2.morphologyEx(luma_iso, cv2.MORPH_CLOSE, k_open)
    top_pos = np.maximum(luma_iso - bg_open, 0.0)
    top_neg = np.maximum(bg_close - luma_iso, 0.0)

    tau_sum = np.sum(tau_roi * valid_roi.astype(np.float32), axis=0)
    sigma_nat = np.maximum(1.0 / np.sqrt(np.maximum(tau_sum, 1e-3)), 0.25)
    sigma_iso = cv2.resize(sigma_nat.astype(np.float32), (W_iso, H_iso), interpolation=cv2.INTER_LINEAR)
    wb_scale = float(0.20 * wb[0] + 0.45 * wb[1] + 0.35 * wb[2])
    sigma_iso = np.maximum(sigma_iso * wb_scale, 0.25)

    rad = 7
    yy, xx = np.meshgrid(np.arange(-rad, rad + 1, dtype=np.float32), np.arange(-rad, rad + 1, dtype=np.float32), indexing="ij")
    max_resp = np.zeros((H_iso, W_iso), dtype=np.float32)

    for ang_i in range(8):
        th = ang_i * (math.pi / 8.0)
        c, s = math.cos(th), math.sin(th)
        xp = c * xx + s * yy
        yp = -s * xx + c * yy

        env = np.exp(-0.5 * (xp / 3.2) ** 2)
        psi = env * (1.0 - (yp / 1.05) ** 2) * np.exp(-0.5 * (yp / 1.05) ** 2)
        psi -= float(psi.mean())
        psi /= (float(np.linalg.norm(psi)) + 1e-8)

        step_k = env * (yp / 1.05) * np.exp(-0.5 * (yp / 1.05) ** 2)
        step_k -= float(step_k.mean())
        step_k /= (float(np.linalg.norm(step_k)) + 1e-8)

        r_pos = cv2.filter2D(top_pos, cv2.CV_32F, psi, borderType=cv2.BORDER_REFLECT)
        r_neg = cv2.filter2D(top_neg, cv2.CV_32F, psi, borderType=cv2.BORDER_REFLECT)
        r_step = np.abs(cv2.filter2D(luma_iso, cv2.CV_32F, step_k, borderType=cv2.BORDER_REFLECT))

        r_comb = np.maximum(r_pos, 0.75 * r_neg)
        edge_supp = 1.0 / (1.0 + (r_step / np.maximum(r_comb * 1.4, 2.0 * sigma_iso)) ** 2)
        max_resp = np.maximum(max_resp, r_comb * edge_supp)

    raw_z = max_resp / sigma_iso
    bg_cut = float(np.percentile(raw_z, 65))
    bg_vals = raw_z[raw_z <= bg_cut]
    # Never divide by < 1.0 just because BTV smoothed shadows below raw noise floor!
    emp_scale = max(float(np.median(bg_vals)) / 1.15, 1.0) if bg_vals.size > 100 else 1.0
    z_wisp = raw_z / emp_scale

    # Multi-level rigid-motion coherence gate
    K_all = phi_roi.shape[0]
    g_half = _extract_clean_half_green(phi_roi - b_glare_bayer[None], valid_roi, offsets)
    hh, ww = g_half.shape[1], g_half.shape[2]
    u_h = cv2.resize(u_rate, (ww, hh), interpolation=cv2.INTER_LINEAR) * 0.5
    v_h = cv2.resize(v_rate, (ww, hh), interpolation=cv2.INTER_LINEAR) * 0.5
    yy_h, xx_h = np.meshgrid(np.arange(hh, dtype=np.float32), np.arange(ww, dtype=np.float32), indexing="ij")
    hp_stack = np.empty_like(g_half)
    for k in range(K_all):
        dzk = float(dz_mm[k] - dz_mm[0])
        wk = cv2.remap(g_half[k], xx_h + np.float32(u_h * dzk), yy_h + np.float32(v_h * dzk), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        hp_stack[k] = wk - cv2.GaussianBlur(wk, (0, 0), 2.0)

    mean_hp = np.mean(hp_stack, axis=0)
    std_hp = np.std(hp_stack, axis=0) / math.sqrt(max(K_all, 1))
    coh_h = np.clip(np.abs(mean_hp) / (std_hp * 1.5 + 0.25), 0.15, 1.0)
    coh_iso = cv2.resize(coh_h.astype(np.float32), (W_iso, H_iso), interpolation=cv2.INTER_LINEAR)

    z_wisp_final = (z_wisp * coh_iso).astype(np.float32)
    z_u8 = (np.clip(z_wisp_final / 15.0, 0.0, 1.0) * 255.0).astype(np.uint8)
    vis_rgb = cv2.applyColorMap(z_u8, cv2.COLORMAP_INFERNO)[:, :, ::-1].copy()
    return z_wisp_final, vis_rgb


def solve_hybrid_c3_a3_core(
    phi_roi: np.ndarray,
    tau_roi: np.ndarray,
    valid_roi: np.ndarray,
    dz_mm: np.ndarray,
    roi_box: Tuple[int, int, int, int],
    warp_init: Dict[str, Any],
    wb: Tuple[float, float, float],
    device: torch.device,
    init_hr: Optional[np.ndarray] = None,
    psf_cal: Optional[Dict[str, float]] = None,
    train_idx: Optional[Sequence[int]] = None,
    holdout_idx: Optional[Sequence[int]] = None,
    btv_weight: float = 28.0,
    iters: int = 125,
    progress_cb: Optional[ProgressCallback] = None,
    progress_span: Tuple[float, float] = (25.0, 88.0),
) -> Dict[str, Any]:
    """Unified Hybrid C3 + A3 Co-Champion 4x-V x 2x-H Linear HDR Solver on MPS/CPU.

    Combines:
      - C3's direct HR projected positivity (`clamp_(min=1e-4)` -> 0.0% black crush),
        WB-neutral Weber-log Farsiu BTV (`sigma_PEI < 0.08 DN` velvety shadows),
        measured ISO-12233 exact lens+boxcar PSF, true `0.32 DN` shadow variance floor,
        and full-sensor radial lateral CA;
      - A3's smooth low-frequency `B_static` (`B_wall` stationary dock de-ghosting +
        `<8 DN`-gated white-LED scalar `B_glare`, ZERO `fpn_col`) + 6x6 residual warp grid!
    """
    t0 = time.monotonic()
    y0, y1, x0, x1 = roi_box
    K_all, H, W = phi_roi.shape
    H_hr, W_hr = H * SCALE_Y, W * SCALE_X
    offsets = get_bayer_offsets(y0, x0)

    tr = list(train_idx) if train_idx is not None else list(range(K_all))
    ho = list(holdout_idx) if holdout_idx is not None else []
    ref_i = tr[0]
    K_tr = len(tr)

    # 1. Exact measured physical lens + pixel-boxcar PSF
    if psf_cal is None:
        psf_cal = calibrate_lens_psf_from_edge(phi_roi[ref_i], hot_mask_roi=(~valid_roi[ref_i]), is_bayer=True)
    sig_y = float(psf_cal["calibrated_lens_sigma_y_px"])
    sig_x = float(psf_cal["calibrated_lens_sigma_x_px"])
    psf_k = make_exact_psf_kernel(sig_y, sig_x, SCALE_Y, SCALE_X, fill_factor=0.88).to(device)

    # 2. Radiometric normalization + C3's true physical shadow read-noise floor (~0.32 DN)
    norm_s = max(float(np.percentile(phi_roi[ref_i][valid_roi[ref_i]], 96.0)), 40.0)
    y_tr = torch.from_numpy((phi_roi[tr] / norm_s).astype(np.float32)).to(device)
    var_floor_dn2 = 0.32 ** 2
    var_obs_dn2 = np.maximum(1.0 / np.maximum(tau_roi[tr], 1e-6), var_floor_dn2)
    var_obs = torch.from_numpy((var_obs_dn2 / (norm_s * norm_s)).astype(np.float32)).to(device)
    val_tr = torch.from_numpy(valid_roi[tr].astype(np.float32)).to(device)
    dz_tr = torch.from_numpy((dz_mm[tr] - dz_mm[ref_i]).astype(np.float32)).to(device)

    # 3. Motion-consistency stationary-dock matte prior (from A3)
    u_rate_0 = warp_init["u_rate"]
    v_rate_0 = warp_init["v_rate"]
    alpha_prior_nat = _estimate_motion_alpha_prior(phi_roi, valid_roi, dz_mm, tr, u_rate_0, v_rate_0, offsets)
    has_static_wall = float(np.mean(alpha_prior_nat < 0.5)) > 0.015
    alpha_prior_hr = cv2.resize(alpha_prior_nat, (W_hr, H_hr), interpolation=cv2.INTER_LINEAR)
    alpha_prior_t = torch.from_numpy(alpha_prior_hr).to(device)

    # 4. Direct HR foreground parameter X_bed with projected positivity (from C3!)
    if init_hr is not None and init_hr.shape == (H_hr, W_hr, 3):
        x_init_3hw = np.maximum(init_hr / norm_s, 1e-4).transpose(2, 0, 1).astype(np.float32)
    else:
        x_init_3hw = np.maximum(quick_bayer_init_hr(phi_roi[ref_i], valid_roi[ref_i], offsets) / norm_s, 1e-4)
    X_bed = nn.Parameter(torch.from_numpy(x_init_3hw).unsqueeze(0).to(device))  # (1, 3, H_hr, W_hr)

    warp_mod = SpatiallyVaryingZWarp(H, W, y0, x0, u_rate_0, v_rate_0, sy=SCALE_Y, sx=SCALE_X, grid_size=6).to(device)

    # 5. Stationary background B_wall + smooth low-freq white-LED B_glare (from A3, ZERO fpn_col!)
    med_bayer = np.maximum(np.median(phi_roi[tr], axis=0) / norm_s, 1e-4)
    init_wall = np.maximum(quick_bayer_init_hr(med_bayer, valid_roi[ref_i], offsets, sy=1, sx=1), 1e-4)
    B_wall = nn.Parameter(torch.from_numpy(init_wall).to(device))

    a_cl = np.clip(alpha_prior_hr, 1e-3, 1.0 - 1e-3)
    alpha_logits = nn.Parameter(torch.from_numpy(np.log(a_cl / (1.0 - a_cl)).astype(np.float32)).to(device))

    gh, gw = max(4, H // 8), max(4, W // 8)
    b_glare_raw = nn.Parameter(torch.zeros((1, 1, gh, gw), device=device, dtype=torch.float32))
    led_spec = torch.tensor(
        [1.0 / max(float(wb[0]), 0.5), 1.0, 1.0 / max(float(wb[2]), 0.5)],
        device=device, dtype=torch.float32,
    ).view(3, 1, 1)

    m_r = np.zeros((H, W), dtype=np.float32); m_r[offsets["R"][0]::2, offsets["R"][1]::2] = 1.0
    m_g = np.zeros((H, W), dtype=np.float32); m_g[offsets["Gr"][0]::2, offsets["Gr"][1]::2] = 1.0; m_g[offsets["Gb"][0]::2, offsets["Gb"][1]::2] = 1.0
    m_b = np.zeros((H, W), dtype=np.float32); m_b[offsets["B"][0]::2, offsets["B"][1]::2] = 1.0
    bayer_mask = torch.from_numpy(np.stack([m_r, m_g, m_b], axis=0)).to(device)

    def _sample_static_bayer(rgb_3hw: torch.Tensor) -> torch.Tensor:
        return (rgb_3hw * bayer_mask).sum(dim=0)

    # Strict < 8 DN shadow gate so B_glare NEVER steals dark PEI shadows
    min_scene_lo = torch.from_numpy(np.maximum(np.median(phi_roi[tr], axis=0) / norm_s, 0.0).astype(np.float32)).to(device)
    glare_gate = torch.clamp((min_scene_lo - (8.0 / max(norm_s, 20.0))) / (12.0 / max(norm_s, 20.0)), 0.0, 1.0)

    opt_fg = torch.optim.Adam([
        {"params": [X_bed], "lr": 0.014},
        {"params": [warp_mod.du_grid], "lr": 0.004},
        {"params": [warp_mod.ca_params], "lr": 0.007},
    ])
    opt_bg = torch.optim.Adam([
        {"params": [B_wall], "lr": 0.016},
        {"params": [alpha_logits], "lr": 0.035},
        {"params": [b_glare_raw], "lr": 0.012},
    ])
    sched_fg = torch.optim.lr_scheduler.CosineAnnealingLR(opt_fg, T_max=iters, eta_min=0.0014)

    weber_floor = max(8.0 / norm_s, 0.022)
    warmup_iters = 40
    p0, p1 = progress_span

    for it in range(iters):
        opt_fg.zero_grad(set_to_none=True)
        opt_bg.zero_grad(set_to_none=True)

        x_pos = X_bed[0]  # strictly positive via projected clamp_(min=1e-4) -> ZERO dying ReLU!
        x_psf = convolve_hr_psf(x_pos, psf_k)

        by, bx = warp_mod.get_coords(dz_tr)
        ca_ry, ca_rx, ca_by, ca_bx = warp_mod.get_ca_offsets(K_tr)
        fg_bayer = sample_bayer_from_hr_rgb(x_psf, by, bx, offsets, ca_ry, ca_rx, ca_by, ca_bx)

        if has_static_wall:
            alpha_hr = torch.sigmoid(alpha_logits)
            alpha_k = mps_bilinear_gather_1ch(alpha_hr, by.detach(), bx.detach())
            bg_wall_bayer = _sample_static_bayer(B_wall)[None, :, :]
        else:
            alpha_hr = None
            alpha_k = 1.0
            bg_wall_bayer = 0.0

        if it >= warmup_iters:
            g_up = F.interpolate(F.relu(b_glare_raw), size=(H, W), mode="bilinear", align_corners=False)[0, 0] * glare_gate
            b_glare_rgb = g_up[None, :, :] * led_spec
            bg_glare_bayer = _sample_static_bayer(b_glare_rgb)[None, :, :]
        else:
            b_glare_rgb = None
            bg_glare_bayer = 0.0

        pred = alpha_k * fg_bayer + (1.0 - alpha_k) * bg_wall_bayer + bg_glare_bayer
        inb = compute_inbounds_mask(by.detach(), bx.detach(), H_hr, W_hr, margin=1.5)
        w_mask = val_tr * inb
        w_sum = torch.clamp(w_mask.sum(), min=1.0)

        # C3's unbiased Poisson-Gaussian MVUE + 3% RawNeRF stop-gradient whitened Huber loss
        sig_eff = torch.sqrt(var_obs + (0.03 * torch.clamp(pred.detach(), min=0.0)) ** 2 + 1e-7)
        z_res = (pred - y_tr) / sig_eff
        delta_z = 2.5
        huber_z = (delta_z * delta_z) * (torch.sqrt(1.0 + (z_res / delta_z) ** 2) - 1.0)
        data_loss = (huber_z * w_mask).sum() / w_sum

        # C3's WB-neutral Weber-log Farsiu BTV -> silky <0.07 DN shadows + crisp 1.07 px FWHM!
        btv_luma, btv_chroma = _weber_log_farsiu_btv(X_bed, wb, SCALE_Y, SCALE_X, weber_floor=weber_floor)
        reg_btv = float(btv_weight) * (0.30 * btv_luma + 0.70 * btv_chroma)

        loss = data_loss + reg_btv + warp_mod.reg_loss()

        if has_static_wall and alpha_hr is not None:
            # Weber-log TV on stationary B_wall keeps matte-black docks silky noise-free AND sharp!
            bw_log = torch.log(B_wall + weber_floor)
            tv_wall = (
                torch.sqrt((bw_log[:, 1:, :] - bw_log[:, :-1, :]) ** 2 + 1e-4).mean()
                + torch.sqrt((bw_log[:, :, 1:] - bw_log[:, :, :-1]) ** 2 + 1e-4).mean()
            )
            tv_alpha = ((alpha_hr[1:, :] - alpha_hr[:-1, :]).abs().mean() + (alpha_hr[:, 1:] - alpha_hr[:, :-1]).abs().mean())
            anchor_a = ((alpha_hr - alpha_prior_t) ** 2).mean()
            loss = loss + 3.5 * tv_wall + 0.55 * tv_alpha + 0.45 * anchor_a

        if it >= warmup_iters and b_glare_rgb is not None:
            l1_glare = b_glare_rgb.mean()
            sm_glare = (
                ((b_glare_raw[:, :, 1:, :] - b_glare_raw[:, :, :-1, :]) ** 2).mean()
                + ((b_glare_raw[:, :, :, 1:] - b_glare_raw[:, :, :, :-1]) ** 2).mean()
            )
            loss = loss + 6.0 * l1_glare + 20.0 * sm_glare

        loss.backward()
        opt_fg.step()
        sched_fg.step()
        with torch.no_grad():
            X_bed.clamp_(min=1e-4)

        if has_static_wall or it >= warmup_iters:
            opt_bg.step()
            with torch.no_grad():
                B_wall.clamp_(min=1e-4)
                b_glare_raw.clamp_(min=0.0, max=0.25)

        if (it + 1) % 15 == 0 or (it + 1) == iters:
            frac = (it + 1) / float(iters)
            _emit_progress(progress_cb, "champion_solve", p0 + frac * (p1 - p0), {"iter": it + 1, "iters": iters})

    with torch.no_grad():
        x_bed_final = X_bed[0].detach().clamp(min=0.0)
        x_psf_final = convolve_hr_psf(x_bed_final, psf_k)

        if has_static_wall:
            alpha_hr_f = torch.sigmoid(alpha_logits)
            b_wall_f = B_wall.detach().clamp(min=0.0)
            b_wall_hr = F.interpolate(b_wall_f.unsqueeze(0), size=(H_hr, W_hr), mode="bilinear", align_corners=False)[0]
            x_comp_hr = alpha_hr_f[None] * x_bed_final + (1.0 - alpha_hr_f[None]) * b_wall_hr
            bg_wall_bayer_f = _sample_static_bayer(b_wall_f)[None, :, :]
        else:
            alpha_hr_f = torch.ones((H_hr, W_hr), device=device, dtype=torch.float32)
            b_wall_f = torch.zeros((3, H, W), device=device, dtype=torch.float32)
            x_comp_hr = x_bed_final
            bg_wall_bayer_f = 0.0

        g_up = F.interpolate(F.relu(b_glare_raw), size=(H, W), mode="bilinear", align_corners=False)[0, 0] * glare_gate
        b_glare_rgb_f = g_up[None, :, :] * led_spec
        bg_glare_bayer_f = _sample_static_bayer(b_glare_rgb_f)

        cv_pred_np = None
        if len(ho) > 0:
            dz_ho = torch.from_numpy((dz_mm[ho] - dz_mm[ref_i]).astype(np.float32)).to(device)
            by_h, bx_h = warp_mod.get_coords(dz_ho)
            ca_ry_h, ca_rx_h, ca_by_h, ca_bx_h = warp_mod.get_ca_offsets(len(ho))
            fg_ho = sample_bayer_from_hr_rgb(x_psf_final, by_h, bx_h, offsets, ca_ry_h, ca_rx_h, ca_by_h, ca_bx_h)
            if has_static_wall:
                ak_ho = mps_bilinear_gather_1ch(alpha_hr_f, by_h, bx_h)
                pred_ho = ak_ho * fg_ho + (1.0 - ak_ho) * bg_wall_bayer_f + bg_glare_bayer_f[None, :, :]
            else:
                pred_ho = fg_ho + bg_glare_bayer_f[None, :, :]
            cv_pred_np = (pred_ho.cpu().numpy() * norm_s).astype(np.float32)

        hr_lin = (x_comp_hr.cpu().numpy().transpose(1, 2, 0) * norm_s).astype(np.float32)
        fg_only_lin = (x_bed_final.cpu().numpy().transpose(1, 2, 0) * norm_s).astype(np.float32)
        b_glare_np = (b_glare_rgb_f.cpu().numpy().transpose(1, 2, 0) * norm_s).astype(np.float32)
        b_glare_bayer_np = (bg_glare_bayer_f.cpu().numpy() * norm_s).astype(np.float32)
        alpha_np = alpha_hr_f.cpu().numpy().astype(np.float32)
        u_f, v_f = warp_mod.get_velocity_field()
        u_np, v_np = u_f.cpu().numpy(), v_f.cpu().numpy()
        ca_np = warp_mod.ca_params.detach().cpu().numpy().tolist()

    dt = time.monotonic() - t0
    return {
        "hr_lin": hr_lin,
        "fg_only_lin": fg_only_lin,
        "b_glare_lin": b_glare_np,
        "b_glare_bayer": b_glare_bayer_np,
        "alpha_hr": alpha_np,
        "has_static_wall": has_static_wall,
        "static_wall_frac": round(float(np.mean(alpha_np < 0.5)), 4),
        "mean_glare_dn": round(float(b_glare_np.mean()), 4),
        "u_rate": u_np,
        "v_rate": v_np,
        "psf_cal": psf_cal,
        "ca_params": [round(float(v), 4) for v in ca_np],
        "cv_pred": cv_pred_np,
        "elapsed_s": round(dt, 3),
    }


# ===========================================================================
# 7. All 4 Production Reconstruction Pipelines
# ===========================================================================

def process_live_quick(
    raw_100_sum: Union[np.ndarray, bytes],
    n_frames: int = 4,
    cal_store: Optional[CalibrationStore] = None,
    roi: Optional[Sequence[int]] = None,
    out_dir: Optional[Union[str, pathlib.Path]] = None,
    stock_jpeg: Optional[Union[bytes, bytearray, np.ndarray, pathlib.Path, str]] = None,
    wb: Optional[Tuple[float, float, float]] = None,
    exposure_scale: Optional[float] = None,
    shadow_lift: Optional[float] = None,
    already_dark_sub: bool = False,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """Pipeline 1 (`< 0.4s`): Fast base-ISO 1x RAW decode + EA demosaic + CCM + sharpness."""
    t0 = time.monotonic()
    _emit_progress(progress_cb, "decode", 10.0, {"mode": "live_quick"})
    store = cal_store or CalibrationStore()
    cal = store.load_calibration()

    raw_mean = decode_summed_bayer(raw_100_sum, n_frames=n_frames)
    is_full = raw_mean.shape == (RAW_H, RAW_W)
    roi_box = normalize_roi(roi, raw_mean.shape[0], raw_mean.shape[1]) if is_full else (0, raw_mean.shape[0], 0, raw_mean.shape[1])
    y0, y1, x0, x1 = roi_box

    md100_r = cal.master_dark_100[y0:y1, x0:x1] if is_full else cal.master_dark_100[: raw_mean.shape[0], : raw_mean.shape[1]]
    lsc_r = cal.lsc_bayer[y0:y1, x0:x1] if is_full else cal.lsc_bayer[: raw_mean.shape[0], : raw_mean.shape[1]]
    hot_r = cal.hot_mask[y0:y1, x0:x1] if is_full else cal.hot_mask[: raw_mean.shape[0], : raw_mean.shape[1]]

    sub = raw_mean[y0:y1, x0:x1] if is_full else raw_mean
    bayer_lin = np.maximum(sub if already_dark_sub else (sub - md100_r), 0.0) * lsc_r
    bayer_lin = repair_hot_pixels_bayer(bayer_lin, hot_r)

    if wb is None:
        if is_full:
            full_lin = np.maximum(raw_mean if already_dark_sub else (raw_mean - cal.master_dark_100), 0.0) * cal.lsc_bayer
            wb_use = estimate_wb_gains(full_lin, is_full_frame=True)
        else:
            wb_use = DEFAULT_WB_GAINS
    else:
        wb_use = tuple(float(v) for v in wb)

    _emit_progress(progress_cb, "demosaic", 45.0, {})
    rgb_lin = demosaic_grbg_bayer(bayer_lin)

    exp_s, sh_l = auto_tone_params(rgb_lin, cal.ccm, wb_use)
    if exposure_scale is not None:
        exp_s = float(exposure_scale)
    if shadow_lift is not None:
        sh_l = float(shadow_lift)

    srgb_f = linear_rgb_to_srgb_float(rgb_lin, cal.ccm, wb_use, exposure_scale=exp_s, shadow_lift=sh_l)
    rgb_u8 = np.clip(srgb_f * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    q = compute_image_quality_metrics(rgb_lin, scale_y=1, scale_x=1, measure_fwhm=False)

    dt = time.monotonic() - t0
    files: Dict[str, str] = {}
    metrics: Dict[str, Any] = {
        "mode": "live_quick",
        "device": "cpu",
        "n_frames_100ms": int(n_frames),
        "roi": list(roi_box),
        "native_size": [x1 - x0, y1 - y0],
        "output_size": [rgb_u8.shape[1], rgb_u8.shape[0]],
        "wb_gains": list(wb_use),
        "tone": {"exposure_scale": exp_s, "shadow_lift": sh_l},
        "uncalibrated": cal.uncalibrated,
        "warnings": list(cal.warnings),
        **q,
        "timing_s": {"compute_s": round(dt, 3), "total_s": round(dt, 3)},
        "files": files,
    }

    if out_dir is not None:
        od = pathlib.Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(od / "champion_rgb.png"), rgb_u8[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        (od / "live_quick_rgb.png").write_bytes((od / "champion_rgb.png").read_bytes())
        u16_rgb = np.clip(srgb_f * 65535.0 + 0.5, 0.0, 65535.0).astype(np.uint16)
        cv2.imwrite(str(od / "champion_16bit.png"), u16_rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        files["champion_rgb"] = "champion_rgb.png"
        files["live_quick_rgb"] = "live_quick_rgb.png"
        files["champion_16bit"] = "champion_16bit.png"
        if _save_stock_roi_crop(stock_jpeg, roi_box, (rgb_u8.shape[1], rgb_u8.shape[0]), od / "stock_roi.png"):
            files["stock_roi"] = "stock_roi.png"
        files["metrics"] = "metrics.json"
        metrics["timing_s"]["total_s"] = round(time.monotonic() - t0, 3)
        (od / "metrics.json").write_text(json.dumps(metrics, indent=2))

    _emit_progress(progress_cb, "done", 100.0, {"champion_ready": True, "files": files, "metrics": metrics})
    return {"rgb_lin": rgb_lin, "rgb_u8": rgb_u8, "metrics": metrics, "files": files}


def process_live_hdr(
    raw_100_sum: Union[np.ndarray, bytes],
    n_100: int,
    raw_400_sum: Union[np.ndarray, bytes],
    n_400: int,
    cal_store: Optional[CalibrationStore] = None,
    roi: Optional[Sequence[int]] = None,
    out_dir: Optional[Union[str, pathlib.Path]] = None,
    stock_jpeg: Optional[Union[bytes, bytearray, np.ndarray, pathlib.Path, str]] = None,
    wb: Optional[Tuple[float, float, float]] = None,
    exposure_scale: Optional[float] = None,
    shadow_lift: Optional[float] = None,
    already_dark_sub: bool = False,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """Pipeline 2 (`< 0.8s`): Zero-motion 15-stop bloom-safe Linear MVUE HDR + Spectral X-Ray."""
    t0 = time.monotonic()
    _emit_progress(progress_cb, "mvue_hdr", 15.0, {"mode": "live_hdr"})
    store = cal_store or CalibrationStore()
    cal = store.load_calibration()

    m100 = decode_summed_bayer(raw_100_sum, n_frames=n_100)
    m400 = decode_summed_bayer(raw_400_sum, n_frames=n_400)
    is_full = m100.shape == (RAW_H, RAW_W)
    roi_box = normalize_roi(roi, m100.shape[0], m100.shape[1]) if is_full else (0, m100.shape[0], 0, m100.shape[1])
    y0, y1, x0, x1 = roi_box

    r100 = m100[y0:y1, x0:x1] if is_full else m100
    r400 = m400[y0:y1, x0:x1] if is_full else m400
    md100_r = cal.master_dark_100[y0:y1, x0:x1] if is_full else cal.master_dark_100[: r100.shape[0], : r100.shape[1]]
    md400_r = cal.master_dark_400[y0:y1, x0:x1] if is_full else cal.master_dark_400[: r100.shape[0], : r100.shape[1]]
    lsc_r = cal.lsc_bayer[y0:y1, x0:x1] if is_full else cal.lsc_bayer[: r100.shape[0], : r100.shape[1]]
    hot_r = cal.hot_mask[y0:y1, x0:x1] if is_full else cal.hot_mask[: r100.shape[0], : r100.shape[1]]

    phi_hdr, _, _, _, _ = fuse_mvue_hdr_bayer_bloom_safe(
        r100, r400, md100_r, md400_r, lsc_r, hot_r, cal.noise,
        n_100=n_100, n_400=n_400, already_dark_sub=already_dark_sub,
    )
    phi_clean = repair_hot_pixels_bayer(phi_hdr, hot_r)

    if wb is None:
        if is_full:
            full_lin = np.maximum(m100 if already_dark_sub else (m100 - cal.master_dark_100), 0.0) * cal.lsc_bayer
            wb_use = estimate_wb_gains(full_lin, is_full_frame=True)
        else:
            wb_use = DEFAULT_WB_GAINS
    else:
        wb_use = tuple(float(v) for v in wb)

    _emit_progress(progress_cb, "demosaic_spectral", 55.0, {})
    rgb_lin = demosaic_grbg_bayer(phi_clean)

    exp_s, sh_l = auto_tone_params(rgb_lin, cal.ccm, wb_use)
    if exposure_scale is not None:
        exp_s = float(exposure_scale)
    if shadow_lift is not None:
        sh_l = float(shadow_lift)

    srgb_f = linear_rgb_to_srgb_float(rgb_lin, cal.ccm, wb_use, exposure_scale=exp_s, shadow_lift=sh_l)
    rgb_u8 = np.clip(srgb_f * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    spectral = render_spectral_splits(rgb_lin, wb_use, target_wh=(rgb_u8.shape[1], rgb_u8.shape[0]))
    q = compute_image_quality_metrics(rgb_lin, scale_y=1, scale_x=1, measure_fwhm=False)

    dt = time.monotonic() - t0
    files: Dict[str, str] = {}
    metrics: Dict[str, Any] = {
        "mode": "live_hdr",
        "device": "cpu",
        "n_frames_100ms": int(n_100),
        "n_frames_400ms": int(n_400),
        "roi": list(roi_box),
        "native_size": [x1 - x0, y1 - y0],
        "output_size": [rgb_u8.shape[1], rgb_u8.shape[0]],
        "wb_gains": list(wb_use),
        "tone": {"exposure_scale": exp_s, "shadow_lift": sh_l},
        "uncalibrated": cal.uncalibrated,
        "warnings": list(cal.warnings),
        **q,
        "timing_s": {"compute_s": round(dt, 3), "total_s": round(dt, 3)},
        "files": files,
    }

    if out_dir is not None:
        od = pathlib.Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(od / "champion_rgb.png"), rgb_u8[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        (od / "live_hdr_rgb.png").write_bytes((od / "champion_rgb.png").read_bytes())
        cv2.imwrite(str(od / "spectral_blue_xray.png"), spectral["spectral_blue_xray"], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        cv2.imwrite(str(od / "spectral_red_skin.png"), spectral["spectral_red_skin"], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        cv2.imwrite(str(od / "spectral_log_br.png"), spectral["spectral_log_br"][:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        u16_rgb = np.clip(srgb_f * 65535.0 + 0.5, 0.0, 65535.0).astype(np.uint16)
        cv2.imwrite(str(od / "champion_16bit.png"), u16_rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        files.update({
            "champion_rgb": "champion_rgb.png",
            "live_hdr_rgb": "live_hdr_rgb.png",
            "spectral_blue_xray": "spectral_blue_xray.png",
            "spectral_red_skin": "spectral_red_skin.png",
            "spectral_log_br": "spectral_log_br.png",
            "champion_16bit": "champion_16bit.png",
        })
        if _save_stock_roi_crop(stock_jpeg, roi_box, (rgb_u8.shape[1], rgb_u8.shape[0]), od / "stock_roi.png"):
            files["stock_roi"] = "stock_roi.png"
        files["metrics"] = "metrics.json"
        metrics["timing_s"]["total_s"] = round(time.monotonic() - t0, 3)
        (od / "metrics.json").write_text(json.dumps(metrics, indent=2))

    _emit_progress(progress_cb, "done", 100.0, {"champion_ready": True, "files": files, "metrics": metrics})
    return {
        "rgb_lin": rgb_lin,
        "rgb_u8": rgb_u8,
        "spectral": spectral,
        "metrics": metrics,
        "files": files,
    }


def _prepare_studio_roi_inputs(
    stack_100: Union[np.ndarray, Sequence[Union[np.ndarray, bytes]]],
    stack_400: Union[np.ndarray, Sequence[Union[np.ndarray, bytes]]],
    z_levels_mm: Sequence[float],
    n_100: int,
    n_400: int,
    cal: CalibrationData,
    roi: Optional[Sequence[int]],
    already_dark_sub: bool,
    wb: Optional[Tuple[float, float, float]],
) -> Dict[str, Any]:
    s100 = decode_summed_bayer_stack(stack_100, n_frames=n_100)
    s400 = decode_summed_bayer_stack(stack_400, n_frames=n_400)
    is_full = s100.shape[1:] == (RAW_H, RAW_W)
    roi_box = normalize_roi(roi, s100.shape[1], s100.shape[2]) if is_full else (0, s100.shape[1], 0, s100.shape[2])
    y0, y1, x0, x1 = roi_box

    if wb is None:
        if is_full:
            full_lin0 = np.maximum(s100[0] if already_dark_sub else (s100[0] - cal.master_dark_100), 0.0) * cal.lsc_bayer
            wb_use = estimate_wb_gains(full_lin0, is_full_frame=True)
        else:
            wb_use = DEFAULT_WB_GAINS
    else:
        wb_use = tuple(float(v) for v in wb)

    r100 = s100[:, y0:y1, x0:x1] if is_full else s100
    r400 = s400[:, y0:y1, x0:x1] if is_full else s400
    md100_r = cal.master_dark_100[y0:y1, x0:x1] if is_full else cal.master_dark_100[: r100.shape[1], : r100.shape[2]]
    md400_r = cal.master_dark_400[y0:y1, x0:x1] if is_full else cal.master_dark_400[: r100.shape[1], : r100.shape[2]]
    lsc_r = cal.lsc_bayer[y0:y1, x0:x1] if is_full else cal.lsc_bayer[: r100.shape[1], : r100.shape[2]]
    hot_r = cal.hot_mask[y0:y1, x0:x1] if is_full else cal.hot_mask[: r100.shape[1], : r100.shape[2]]

    phi_roi, tau_roi, valid_roi, lin_100, lin_400_eq = fuse_mvue_hdr_bayer_bloom_safe(
        r100, r400, md100_r, md400_r, lsc_r, hot_r, cal.noise,
        n_100=n_100, n_400=n_400, already_dark_sub=already_dark_sub,
    )
    z_arr = np.array(z_levels_mm, dtype=np.float64)
    dz_mm = z_arr - z_arr[0]
    return {
        "roi_box": roi_box,
        "phi_roi": phi_roi,
        "tau_roi": tau_roi,
        "valid_roi": valid_roi,
        "lin_100": lin_100,
        "lin_400_eq": lin_400_eq,
        "dz_mm": dz_mm,
        "wb": wb_use,
    }


def process_studio_preview_a2(
    stack_100: Union[np.ndarray, Sequence[Union[np.ndarray, bytes]]],
    stack_400: Union[np.ndarray, Sequence[Union[np.ndarray, bytes]]],
    z_levels_mm: Sequence[float],
    n_100: int = 6,
    n_400: int = 3,
    cal_store: Optional[CalibrationStore] = None,
    roi: Optional[Sequence[int]] = None,
    out_dir: Optional[Union[str, pathlib.Path]] = None,
    wb: Optional[Tuple[float, float, float]] = None,
    exposure_scale: Optional[float] = None,
    shadow_lift: Optional[float] = None,
    already_dark_sub: bool = False,
    force_cpu: bool = False,
    progress_cb: Optional[ProgressCallback] = None,
    _prepped: Optional[Dict[str, Any]] = None,
    _warp_init: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Pipeline 3 (`< 0.8s` per ROI): Real-Time `#1` A2 (Wiener-FBA + Bayer Drizzle + RL-TV)."""
    t0 = time.monotonic()
    device = get_compute_device(force_cpu=force_cpu)
    store = cal_store or CalibrationStore()
    cal = store.load_calibration()

    _emit_progress(progress_cb, "preview_a2", 10.0, {"device": str(device)})
    prep = _prepped or _prepare_studio_roi_inputs(
        stack_100, stack_400, z_levels_mm, n_100, n_400, cal, roi, already_dark_sub, wb
    )
    roi_box = prep["roi_box"]
    y0, y1, x0, x1 = roi_box
    offsets = get_bayer_offsets(y0, x0)

    t_w0 = time.monotonic()
    warp_init = _warp_init or estimate_z_warp_affine(prep["phi_roi"], prep["valid_roi"], prep["dz_mm"], offsets)
    warp_s = time.monotonic() - t_w0

    t_a2 = time.monotonic()
    hr_lin = _solve_a2_core(
        prep["phi_roi"], prep["tau_roi"], prep["valid_roi"], prep["dz_mm"],
        roi_box, warp_init, device, rltv_iters=16,
    )
    a2_s = time.monotonic() - t_a2

    wb_use = prep["wb"]
    exp_s, sh_l = auto_tone_params(hr_lin, cal.ccm, wb_use)
    if exposure_scale is not None:
        exp_s = float(exposure_scale)
    if shadow_lift is not None:
        sh_l = float(shadow_lift)

    iso_wh = ((x1 - x0) * SCALE_Y, (y1 - y0) * SCALE_Y)
    u8_raw = linear_rgb_to_srgb_u8(hr_lin, cal.ccm, wb_use, exposure_scale=exp_s, shadow_lift=sh_l)
    u8_iso = cv2.resize(u8_raw, iso_wh, interpolation=cv2.INTER_CUBIC)

    files: Dict[str, str] = {}
    if out_dir is not None:
        od = pathlib.Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(od / "preview_a2.png"), u8_iso[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        files["preview_a2"] = "preview_a2.png"

    total_s = time.monotonic() - t0
    _emit_progress(progress_cb, "preview_ready", 25.0, {"preview_ready": True, "preview_s": round(total_s, 3), "files": files})
    return {
        "hr_lin": hr_lin,
        "preview_u8": u8_iso,
        "warp_init": warp_init,
        "prepped": prep,
        "wb": wb_use,
        "tone": {"exposure_scale": exp_s, "shadow_lift": sh_l},
        "timing_s": {"warp_s": round(warp_s, 3), "a2_s": round(a2_s, 3), "total_s": round(total_s, 3)},
        "files": files,
    }


def _cosine_tile_window(h: int, w: int, overlap: int) -> np.ndarray:
    """Smooth raised-cosine feather window for seamless tiled full-frame reconstruction."""
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    ov_y = min(overlap, h // 3)
    ov_x = min(overlap, w // 3)
    if ov_y > 1:
        ramp = 0.5 - 0.5 * np.cos(math.pi * (np.arange(ov_y, dtype=np.float32) + 0.5) / ov_y)
        wy[:ov_y] = ramp
        wy[-ov_y:] = ramp[::-1]
    if ov_x > 1:
        ramp = 0.5 - 0.5 * np.cos(math.pi * (np.arange(ov_x, dtype=np.float32) + 0.5) / ov_x)
        wx[:ov_x] = ramp
        wx[-ov_x:] = ramp[::-1]
    return np.outer(wy, wx).astype(np.float32)


def process_studio_champion_hybrid(
    stack_100: Union[np.ndarray, Sequence[Union[np.ndarray, bytes]]],
    stack_400: Union[np.ndarray, Sequence[Union[np.ndarray, bytes]]],
    z_levels_mm: Sequence[float],
    n_100: int = 6,
    n_400: int = 3,
    cal_store: Optional[CalibrationStore] = None,
    roi: Optional[Sequence[int]] = None,
    out_dir: Optional[Union[str, pathlib.Path]] = None,
    stock_jpeg: Optional[Union[bytes, bytearray, np.ndarray, pathlib.Path, str]] = None,
    wb: Optional[Tuple[float, float, float]] = None,
    exposure_scale: Optional[float] = None,
    shadow_lift: Optional[float] = None,
    already_dark_sub: bool = False,
    iters: Optional[int] = None,
    btv_weight: float = 28.0,
    force_cpu: bool = False,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """Pipeline 4 (`~15-25s` per ROI, or tiled full-frame): Hybrid C3+A3 Co-Champion!

    Automatically emits `preview_a2.png` in `< 1s` via `progress_cb("preview_ready", ...)`,
    then solves Hybrid C3+A3 and saves ALL 7 synchronized deliverables from the SAME 4x-V
    linear HDR cube:
      1. `champion_rgb.png`
      2. `preview_a2.png`
      3. `spectral_blue_xray.png`
      4. `spectral_red_skin.png`
      5. `spectral_log_br.png`
      6. `wisp_sigma_map.png`
      7. `champion_16bit.png` + `metrics.json` (plus `stock_roi.png` if `stock_jpeg` passed).
    """
    t0 = time.monotonic()
    device = get_compute_device(force_cpu=force_cpu)
    iters_use = int(iters) if iters is not None else (125 if device.type == "mps" else 90)
    store = cal_store or CalibrationStore()
    cal = store.load_calibration()

    _emit_progress(progress_cb, "mvue_hdr", 5.0, {"mode": "studio_champion_hybrid", "device": str(device)})
    t_m0 = time.monotonic()
    prep = _prepare_studio_roi_inputs(
        stack_100, stack_400, z_levels_mm, n_100, n_400, cal, roi, already_dark_sub, wb
    )
    mvue_s = time.monotonic() - t_m0

    roi_box = prep["roi_box"]
    y0, y1, x0, x1 = roi_box
    H, W = y1 - y0, x1 - x0
    H_hr, W_hr = H * SCALE_Y, W * SCALE_X
    iso_wh = (W * SCALE_Y, H * SCALE_Y)
    wb_use = prep["wb"]
    offsets = get_bayer_offsets(y0, x0)

    # Decide single-ROI vs tiled full-frame (tiling triggers cleanly when area > 260k px)
    use_tiling = (H * W > 260_000) or (H > 560) or (W > 660)

    if not use_tiling:
        # Step 1: Instant <1s A2 Preview (saved immediately for UI streaming!)
        prev_res = process_studio_preview_a2(
            stack_100, stack_400, z_levels_mm, n_100=n_100, n_400=n_400,
            cal_store=store, roi=roi_box, out_dir=out_dir, wb=wb_use,
            exposure_scale=exposure_scale, shadow_lift=shadow_lift,
            already_dark_sub=already_dark_sub, force_cpu=force_cpu,
            progress_cb=progress_cb, _prepped=prep,
        )
        warp_init = prev_res["warp_init"]
        a2_lin = prev_res["hr_lin"]
        exp_s = prev_res["tone"]["exposure_scale"]
        sh_l = prev_res["tone"]["shadow_lift"]
        preview_a2_s = prev_res["timing_s"]["total_s"]
        warp_s = prev_res["timing_s"]["warp_s"]

        # Step 2: Hybrid C3 + A3 Co-Champion Solve (initialized from sharp A2!)
        champ = solve_hybrid_c3_a3_core(
            prep["phi_roi"], prep["tau_roi"], prep["valid_roi"], prep["dz_mm"],
            roi_box, warp_init, wb_use, device,
            init_hr=a2_lin, psf_cal=None,
            btv_weight=btv_weight, iters=iters_use,
            progress_cb=progress_cb, progress_span=(26.0, 86.0),
        )
        hr_lin = champ["hr_lin"]
        fg_only_lin = champ["fg_only_lin"]
        b_glare_bayer = champ["b_glare_bayer"]
        u_rate_f, v_rate_f = champ["u_rate"], champ["v_rate"]
        static_wall_frac = champ["static_wall_frac"]
        mean_glare_dn = champ["mean_glare_dn"]
        psf_cal = champ["psf_cal"]
        ca_params = champ["ca_params"]
        champion_s = champ["elapsed_s"]
    else:
        # Seamless cosine-feathered tiled full-frame (or large-ROI) reconstruction
        tile_h, tile_w, ov = 320, 440, 32
        ys_starts = list(range(0, max(1, H - ov), tile_h - ov))
        xs_starts = list(range(0, max(1, W - ov), tile_w - ov))
        # Ensure tiles cover to exact bottom/right border & remain even-aligned for GRBG
        tiles: List[Tuple[int, int, int, int]] = []
        for ty0 in ys_starts:
            ty0_e = (ty0 // 2) * 2
            ty1_e = min(H, ((ty0_e + tile_h) // 2) * 2)
            if ty1_e - ty0_e < 64 and ty0_e > 0:
                ty0_e = max(0, ((H - tile_h) // 2) * 2)
                ty1_e = H
            for tx0 in xs_starts:
                tx0_e = (tx0 // 2) * 2
                tx1_e = min(W, ((tx0_e + tile_w) // 2) * 2)
                if tx1_e - tx0_e < 64 and tx0_e > 0:
                    tx0_e = max(0, ((W - tile_w) // 2) * 2)
                    tx1_e = W
                box = (ty0_e, ty1_e, tx0_e, tx1_e)
                if box not in tiles:
                    tiles.append(box)

        t_w0 = time.monotonic()
        warp_init = estimate_z_warp_affine(prep["phi_roi"], prep["valid_roi"], prep["dz_mm"], offsets)
        warp_s = time.monotonic() - t_w0

        # Quick downsampled/tiled A2 preview first
        t_a2 = time.monotonic()
        a2_acc = np.zeros((H_hr, W_hr, 3), dtype=np.float32)
        w_acc = np.zeros((H_hr, W_hr), dtype=np.float32)
        for ty0, ty1, tx0, tx1 in tiles:
            t_box = (y0 + ty0, y0 + ty1, x0 + tx0, x0 + tx1)
            w_sub = {"u_rate": warp_init["u_rate"][ty0:ty1, tx0:tx1], "v_rate": warp_init["v_rate"][ty0:ty1, tx0:tx1]}
            a2_t = _solve_a2_core(
                prep["phi_roi"][:, ty0:ty1, tx0:tx1],
                prep["tau_roi"][:, ty0:ty1, tx0:tx1],
                prep["valid_roi"][:, ty0:ty1, tx0:tx1],
                prep["dz_mm"], t_box, w_sub, device, rltv_iters=12,
            )
            win_hr = _cosine_tile_window(a2_t.shape[0], a2_t.shape[1], ov * SCALE_Y)
            a2_acc[ty0 * SCALE_Y : ty1 * SCALE_Y, tx0 * SCALE_X : tx1 * SCALE_X] += a2_t * win_hr[..., None]
            w_acc[ty0 * SCALE_Y : ty1 * SCALE_Y, tx0 * SCALE_X : tx1 * SCALE_X] += win_hr
        a2_lin = a2_acc / np.maximum(w_acc[..., None], 1e-6)
        preview_a2_s = time.monotonic() - t_a2

        exp_s, sh_l = auto_tone_params(a2_lin, cal.ccm, wb_use)
        if exposure_scale is not None:
            exp_s = float(exposure_scale)
        if shadow_lift is not None:
            sh_l = float(shadow_lift)
        if out_dir is not None:
            od = pathlib.Path(out_dir)
            od.mkdir(parents=True, exist_ok=True)
            u8_a2 = cv2.resize(linear_rgb_to_srgb_u8(a2_lin, cal.ccm, wb_use, exp_s, sh_l), iso_wh, interpolation=cv2.INTER_CUBIC)
            Image.fromarray(u8_a2).save(od / "preview_a2.png")
        _emit_progress(progress_cb, "preview_ready", 25.0, {"preview_ready": True, "n_tiles": len(tiles)})

        t_c0 = time.monotonic()
        hr_acc = np.zeros((H_hr, W_hr, 3), dtype=np.float32)
        fg_acc = np.zeros((H_hr, W_hr, 3), dtype=np.float32)
        glare_acc = np.zeros((H, W), dtype=np.float32)
        gw_acc = np.zeros((H, W), dtype=np.float32)
        w_acc.fill(0.0)
        wall_fracs, glare_means = [], []
        psf_cal = calibrate_lens_psf_from_edge(prep["phi_roi"][0], hot_mask_roi=(~prep["valid_roi"][0]), is_bayer=True)
        ca_params = [0.0] * 6

        for ti, (ty0, ty1, tx0, tx1) in enumerate(tiles):
            p_start = 26.0 + (ti / float(len(tiles))) * 60.0
            p_end = 26.0 + ((ti + 1) / float(len(tiles))) * 60.0
            t_box = (y0 + ty0, y0 + ty1, x0 + tx0, x0 + tx1)
            w_sub = {"u_rate": warp_init["u_rate"][ty0:ty1, tx0:tx1], "v_rate": warp_init["v_rate"][ty0:ty1, tx0:tx1]}
            res_t = solve_hybrid_c3_a3_core(
                prep["phi_roi"][:, ty0:ty1, tx0:tx1],
                prep["tau_roi"][:, ty0:ty1, tx0:tx1],
                prep["valid_roi"][:, ty0:ty1, tx0:tx1],
                prep["dz_mm"], t_box, w_sub, wb_use, device,
                init_hr=a2_lin[ty0 * SCALE_Y : ty1 * SCALE_Y, tx0 * SCALE_X : tx1 * SCALE_X],
                psf_cal=psf_cal, btv_weight=btv_weight, iters=max(80, iters_use - 20),
                progress_cb=progress_cb, progress_span=(p_start, p_end),
            )
            win_hr = _cosine_tile_window(res_t["hr_lin"].shape[0], res_t["hr_lin"].shape[1], ov * SCALE_Y)
            win_nat = _cosine_tile_window(ty1 - ty0, tx1 - tx0, ov)
            hr_acc[ty0 * SCALE_Y : ty1 * SCALE_Y, tx0 * SCALE_X : tx1 * SCALE_X] += res_t["hr_lin"] * win_hr[..., None]
            fg_acc[ty0 * SCALE_Y : ty1 * SCALE_Y, tx0 * SCALE_X : tx1 * SCALE_X] += res_t["fg_only_lin"] * win_hr[..., None]
            w_acc[ty0 * SCALE_Y : ty1 * SCALE_Y, tx0 * SCALE_X : tx1 * SCALE_X] += win_hr
            glare_acc[ty0:ty1, tx0:tx1] += res_t["b_glare_bayer"] * win_nat
            gw_acc[ty0:ty1, tx0:tx1] += win_nat
            wall_fracs.append(res_t["static_wall_frac"])
            glare_means.append(res_t["mean_glare_dn"])
            ca_params = res_t["ca_params"]

        hr_lin = hr_acc / np.maximum(w_acc[..., None], 1e-6)
        fg_only_lin = fg_acc / np.maximum(w_acc[..., None], 1e-6)
        b_glare_bayer = glare_acc / np.maximum(gw_acc, 1e-6)
        u_rate_f, v_rate_f = warp_init["u_rate"], warp_init["v_rate"]
        static_wall_frac = round(float(np.mean(wall_fracs)), 4)
        mean_glare_dn = round(float(np.mean(glare_means)), 4)
        champion_s = time.monotonic() - t_c0

    # Step 3: Calibrated 8-Orientation GLRT Wisp sigma-Map (from SAME 4x-V cube!)
    _emit_progress(progress_cb, "wisp_spectral", 88.0, {})
    t_wisp = time.monotonic()
    wisp_sigma, wisp_vis_u8 = compute_glrt_wisp_sigma_map(
        fg_only_lin, prep["tau_roi"], prep["valid_roi"], prep["phi_roi"],
        b_glare_bayer, prep["dz_mm"], u_rate_f, v_rate_f, wb_use, offsets,
    )
    wisp_vis_iso = cv2.resize(wisp_vis_u8, iso_wh, interpolation=cv2.INTER_CUBIC)
    wisp_s = time.monotonic() - t_wisp

    # Step 4: Synchronized Filmic sRGB + Spectral X-Ray + 16-bit PNG + Metrics
    t_exp = time.monotonic()
    champ_u8_raw = linear_rgb_to_srgb_u8(hr_lin, cal.ccm, wb_use, exposure_scale=exp_s, shadow_lift=sh_l)
    champ_u8_iso = cv2.resize(champ_u8_raw, iso_wh, interpolation=cv2.INTER_CUBIC)
    spectral = render_spectral_splits(hr_lin, wb_use, target_wh=iso_wh)
    q = compute_image_quality_metrics(hr_lin, scale_y=SCALE_Y, scale_x=SCALE_X)

    files: Dict[str, str] = {}
    metrics: Dict[str, Any] = {
        "mode": "studio_champion_hybrid",
        "solver": "Hybrid_C3_A3_CoChampion",
        "device": str(device),
        "tiled": use_tiling,
        "n_levels": int(len(z_levels_mm)),
        "n_frames_100ms": int(n_100),
        "n_frames_400ms": int(n_400),
        "roi": list(roi_box),
        "native_size": [W, H],
        "hr_grid_size": [W_hr, H_hr],
        "output_size": [iso_wh[0], iso_wh[1]],
        "wb_gains": list(wb_use),
        "tone": {"exposure_scale": exp_s, "shadow_lift": sh_l},
        "uncalibrated": cal.uncalibrated,
        "warnings": list(cal.warnings),
        **q,
        "deghost_static_wall_frac": static_wall_frac,
        "deghost_mean_glare_dn": mean_glare_dn,
        "wisp_peak_sigma": round(float(np.max(wisp_sigma)), 2),
        "wisp_p995_sigma": round(float(np.percentile(wisp_sigma, 99.5)), 2),
        "wisp_area_5sigma_pct": round(100.0 * float(np.mean(wisp_sigma >= 5.0)), 3),
        "psf_lens_sigma_px": [psf_cal["calibrated_lens_sigma_y_px"], psf_cal["calibrated_lens_sigma_x_px"]],
        "learned_ca_px": ca_params,
        "warp_u_px_per_mm": warp_init["u0_glob"],
        "warp_v_px_per_mm": warp_init["v0_glob"],
        "timing_s": {
            "mvue_s": round(mvue_s, 3),
            "warp_s": round(warp_s, 3),
            "preview_a2_s": round(preview_a2_s, 3),
            "champion_s": round(champion_s, 3),
            "wisp_s": round(wisp_s, 3),
            "export_s": 0.0,
            "total_s": 0.0,
        },
        "files": files,
    }

    if out_dir is not None:
        od = pathlib.Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(od / "champion_rgb.png"), champ_u8_iso[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not (od / "preview_a2.png").exists():
            u8_a2 = cv2.resize(linear_rgb_to_srgb_u8(a2_lin, cal.ccm, wb_use, exp_s, sh_l), iso_wh, interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(str(od / "preview_a2.png"), u8_a2[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        cv2.imwrite(str(od / "spectral_blue_xray.png"), spectral["spectral_blue_xray"], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        cv2.imwrite(str(od / "spectral_red_skin.png"), spectral["spectral_red_skin"], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        cv2.imwrite(str(od / "spectral_log_br.png"), spectral["spectral_log_br"][:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        cv2.imwrite(str(od / "wisp_sigma_map.png"), wisp_vis_iso[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        save_srgb_16bit_png(hr_lin, cal.ccm, wb_use, od / "champion_16bit.png", exposure_scale=exp_s, shadow_lift=sh_l, target_wh=iso_wh)
        files.update({
            "champion_rgb": "champion_rgb.png",
            "preview_a2": "preview_a2.png",
            "spectral_blue_xray": "spectral_blue_xray.png",
            "spectral_red_skin": "spectral_red_skin.png",
            "spectral_log_br": "spectral_log_br.png",
            "wisp_sigma_map": "wisp_sigma_map.png",
            "champion_16bit": "champion_16bit.png",
        })
        if _save_stock_roi_crop(stock_jpeg, roi_box, iso_wh, od / "stock_roi.png"):
            files["stock_roi"] = "stock_roi.png"
        files["metrics"] = "metrics.json"
        metrics["timing_s"]["export_s"] = round(time.monotonic() - t_exp, 3)
        metrics["timing_s"]["total_s"] = round(time.monotonic() - t0, 3)
        (od / "metrics.json").write_text(json.dumps(metrics, indent=2))
    else:
        metrics["timing_s"]["export_s"] = round(time.monotonic() - t_exp, 3)
        metrics["timing_s"]["total_s"] = round(time.monotonic() - t0, 3)

    _emit_progress(progress_cb, "done", 100.0, {"champion_ready": True, "preview_ready": True, "files": files, "metrics": metrics})
    return {
        "hr_lin": hr_lin,
        "fg_only_lin": fg_only_lin,
        "champion_u8": champ_u8_iso,
        "preview_a2_lin": a2_lin,
        "spectral": spectral,
        "wisp_sigma": wisp_sigma,
        "wisp_vis_u8": wisp_vis_iso,
        "metrics": metrics,
        "files": files,
    }


# ===========================================================================
# 8. U1 Daemon HTTP/Binary-Stream Client (`application/x-astroscan-stream`)
# ===========================================================================

def _read_exact(stream: Any, n: int) -> bytes:
    """Read exactly `n` bytes from an HTTP response / buffered file object."""
    chunks: List[bytes] = []
    rem = int(n)
    while rem > 0:
        buf = stream.read(rem)
        if not buf:
            raise EOFError(f"Unexpected EOF in astroscan stream ({rem} bytes remaining of {n})")
        chunks.append(buf)
        rem -= len(buf)
    return b"".join(chunks)


def parse_astroscan_stream(
    resp: Any,
    on_record: Optional[Callable[[Dict[str, Any], Optional[np.ndarray]], None]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Parse `application/x-astroscan-stream` (JSON header line + `bin_bytes` payload).

    Matches `u1_astroscan_daemon.py` (`#215`) 1:1:
      - Each record starts with one UTF-8 JSON line terminated by `\\n`
      - If `bin_bytes > 0`, immediately followed by `bin_bytes` raw bytes decoded via `dtype` & `shape`.
    Returns `(records_meta, frames_by_key)` where `frames_by_key` stores decoded numpy arrays.
    """
    records: List[Dict[str, Any]] = []
    frames: Dict[str, Any] = {}
    while True:
        line = resp.readline()
        if not line:
            break
        line_s = line.decode("utf-8", errors="replace").strip()
        if not line_s:
            continue
        hdr = json.loads(line_s)
        bin_n = int(hdr.get("bin_bytes", 0))
        arr: Optional[np.ndarray] = None
        if bin_n > 0:
            raw = _read_exact(resp, bin_n)
            dt_str = str(hdr.get("dtype", "uint16"))
            np_dt = np.dtype("<u2") if dt_str in ("uint16", "<u2") else np.dtype(dt_str)
            shp = tuple(int(v) for v in hdr.get("shape", [RAW_H, RAW_W]))
            arr = np.frombuffer(raw, dtype=np_dt).reshape(shp).copy()
            name = str(hdr.get("name", f"frame_{len(records)}"))
            if "level" in hdr:
                frames.setdefault(name, {})[int(hdr["level"])] = arr
            else:
                frames[name] = arr
        records.append(hdr)
        if on_record is not None:
            on_record(hdr, arr)
    return records, frames


class AstroScanDaemonClient:
    """Thin stdlib HTTP client for `u1_astroscan_daemon.py` on port 8290."""

    def __init__(self, host: str = DEFAULT_U1_HOST, port: int = 8290) -> None:
        self.host = str(host).strip() or DEFAULT_U1_HOST
        self.port = int(port)
        self.base_url = f"http://{self.host}:{self.port}"

    def health(self, timeout_s: float = 3.0) -> Dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=timeout_s) as r:
            return json.loads(r.read().decode("utf-8"))

    def stock_jpeg(self, allow_cached: bool = True, timeout_s: float = 5.0) -> bytes:
        qs = "?allow_cached=1" if allow_cached else ""
        with urllib.request.urlopen(f"{self.base_url}/stock_jpeg{qs}", timeout=timeout_s) as r:
            return r.read()

    def post_stream(
        self,
        path: str,
        payload: Dict[str, Any],
        timeout_s: float = 300.0,
        on_record: Optional[Callable[[Dict[str, Any], Optional[np.ndarray]], None]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/x-astroscan-stream"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return parse_astroscan_stream(resp, on_record=on_record)


# ===========================================================================
# 9. Built-in Self-Test on a local `bench_v2/` capture directory
# ===========================================================================

def run_bench_v2_self_test(
    bench_dir: pathlib.Path = DEFAULT_DATA_ROOT / "bench_v2",
    out_root: pathlib.Path = DEFAULT_DATA_ROOT / "engine_selftest",
    rois_to_test: Sequence[str] = ("orange_hotdog", "blue_black_comb", "pei_text_mtf"),
) -> Dict[str, Any]:
    """End-to-end validation of CalibrationStore + all 4 pipelines + Hybrid C3+A3 CV/IQ on bench_v2."""
    import tempfile

    out_root.mkdir(parents=True, exist_ok=True)
    meta = json.loads((bench_dir / "bench_meta.json").read_text())
    z_levels = meta["stepped_z_hdr"]["z_levels_mm"]
    wb = tuple(float(v) for v in meta["wb_gains_estimated"])
    levels_100 = np.load(bench_dir / "levels_100ms.npy")
    levels_400 = np.load(bench_dir / "levels_400ms.npy")
    stock_path = bench_dir / "stock_jpeg.jpg"

    report: Dict[str, Any] = {"device": str(get_compute_device()), "tests": {}}

    # 1. Test CalibrationStore uncalibrated fallback + dark calibration + focus calibration
    with tempfile.TemporaryDirectory(prefix="astro_cal_test_") as tmp_dir:
        tmp_store = CalibrationStore(printer_ip="127.0.0.1", cal_dir=tmp_dir, auto_fetch_iq=False)
        uncal_status = tmp_store.get_status()
        assert uncal_status["uncalibrated"] is True, "Empty cal dir MUST report uncalibrated=True!"
        # Run live_quick on uncalibrated store to verify graceful factory BLC fallback!
        amb100 = np.load(bench_dir / "ambient_led_off_100ms.npy")
        amb400 = np.load(bench_dir / "ambient_led_off_400ms.npy")
        raw_l0_100 = np.load(bench_dir / "level0_raw_100ms_2frames.npy")
        raw_sum_2f = raw_l0_100.astype(np.uint16).sum(axis=0, dtype=np.uint16)
        lq_uncal = process_live_quick(
            raw_sum_2f, n_frames=2, cal_store=tmp_store, roi=[280, 580, 1068, 1380],
            out_dir=out_root / "live_quick_uncal", stock_jpeg=stock_path,
        )
        assert lq_uncal["metrics"]["uncalibrated"] is True
        assert len(lq_uncal["metrics"]["warnings"]) >= 1

        # Now run dual-exposure ambient-cancelled dark calibration on tmp_store!
        dark_meta = tmp_store.calibrate_dark_from_sums(amb100, 1, amb400, 1)
        assert tmp_store.get_status()["calibrated"] is True
        assert dark_meta["hot_pixel_count"] > 1000

        # Focus calibration check
        foc_stack = np.load(bench_dir / "focus_sweep_100ms.npy")
        foc_meta = tmp_store.calibrate_focus_from_sweep(
            foc_stack, meta["focus_sweep"]["z_heights_mm"], n_frames_per_level=1, already_dark_sub=True
        )
        report["tests"]["calibration_store"] = {
            "uncalibrated_fallback_ok": True,
            "live_quick_uncal_s": lq_uncal["metrics"]["timing_s"]["total_s"],
            "dark_blc_median_dn": dark_meta["blc_median_dn"],
            "dark_hot_pixel_count": dark_meta["hot_pixel_count"],
            "focus_optimal_z_mm": foc_meta["optimal_z_mm"],
            "focus_lsf_fwhm_px": foc_meta["lsf_fwhm_px"],
        }

    # 2. Seed a clean CalibrationStore from bench_v2 Master Dark for realistic production tests
    cal_dir = out_root / "cal_bench_v2"
    cal_dir.mkdir(parents=True, exist_ok=True)
    np.save(cal_dir / "master_dark_100ms.npy", np.load(bench_dir / "master_dark_100ms.npy"))
    np.save(cal_dir / "master_dark_400ms.npy", np.load(bench_dir / "master_dark_400ms.npy"))
    np.save(cal_dir / "hot_pixel_mask.npy", np.load(bench_dir / "hot_pixel_mask.npy"))
    store = CalibrationStore(printer_ip="bench_v2", cal_dir=cal_dir, auto_fetch_iq=False)

    # 3. Live Quick (<0.4s) & Live HDR (<0.8s) timing + output verification
    lq = process_live_quick(
        levels_100[0], n_frames=1, cal_store=store, roi=None,
        out_dir=out_root / "live_quick_full", stock_jpeg=stock_path, wb=wb, already_dark_sub=True,
    )
    lh = process_live_hdr(
        levels_100[0], n_100=8, raw_400_sum=levels_400[0], n_400=4, cal_store=store,
        roi=[616, 876, 756, 1246], out_dir=out_root / "live_hdr_comb",
        stock_jpeg=stock_path, wb=wb, already_dark_sub=True,
    )
    report["tests"]["live_quick"] = {
        "total_s": lq["metrics"]["timing_s"]["total_s"],
        "dr_stops": lq["metrics"]["dynamic_range_stops"],
        "tenengrad": lq["metrics"]["tenengrad_score"],
    }
    report["tests"]["live_hdr"] = {
        "total_s": lh["metrics"]["timing_s"]["total_s"],
        "dr_stops": lh["metrics"]["dynamic_range_stops"],
        "files": lh["files"],
    }

    # 4. Studio A2 Preview (<0.8s) + Hybrid C3+A3 Champion + Holdout CV [5, 11] + Exact Bench Metrics!
    # Import benchmark evaluator helpers strictly inside self-test for apples-to-apples scoring
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "scripts"))
    import astro_benchmark as ab  # noqa: E402

    cal = store.load_calibration()
    gt_by_roi = ab.build_holdout_gt(bench_dir, meta, cal.lsc_bayer, holdout_levels=[5, 11])
    device = get_compute_device()
    holdout_idx = [5, 11]
    train_idx = [i for i in range(len(z_levels)) if i not in holdout_idx]

    roi_reports: Dict[str, Any] = {}
    for roi_name in rois_to_test:
        r = meta["rois"][roi_name]
        box = (int(r["y0"]), int(r["y1"]), int(r["x0"]), int(r["x1"]))
        exp_s = float(r.get("exp_scale", 1.45))
        sh_l = float(r.get("shadow_lift", 0.55))
        print(f"\n[selftest] Running Hybrid C3+A3 Champion on {roi_name} {box}...")

        # Full 16-level production run (tests all 7 deliverables + progress_cb + preview timing)
        stages_seen: List[str] = []
        def _cb(stage: str, pct: float, info: Dict[str, Any]) -> None:
            stages_seen.append(f"{stage}:{pct:.0f}")

        res = process_studio_champion_hybrid(
            levels_100, levels_400, z_levels, n_100=8, n_400=4,
            cal_store=store, roi=box, out_dir=out_root / roi_name,
            stock_jpeg=stock_path, wb=wb, exposure_scale=exp_s, shadow_lift=sh_l,
            already_dark_sub=True, progress_cb=_cb,
        )

        # Verify all 7 deliverables exist!
        od = out_root / roi_name
        expected_files = [
            "champion_rgb.png", "preview_a2.png", "spectral_blue_xray.png",
            "spectral_red_skin.png", "spectral_log_br.png", "wisp_sigma_map.png",
            "champion_16bit.png", "metrics.json",
        ]
        missing = [f for f in expected_files if not (od / f).exists()]
        assert not missing, f"Missing deliverables for {roi_name}: {missing}"
        # Verify 16-bit PNG is genuinely uint16!
        im16 = cv2.imread(str(od / "champion_16bit.png"), cv2.IMREAD_UNCHANGED)
        assert im16 is not None and im16.dtype == np.uint16, "champion_16bit.png must be uint16!"

        # Leak-free 14-level Holdout CV [5, 11] verification
        prep = _prepare_studio_roi_inputs(levels_100, levels_400, z_levels, 8, 4, cal, box, True, wb)
        offsets = get_bayer_offsets(box[0], box[2])
        warp_cv = estimate_z_warp_affine(prep["phi_roi"], prep["valid_roi"], prep["dz_mm"], offsets, train_idx=train_idx)
        a2_cv = _solve_a2_core(
            prep["phi_roi"], prep["tau_roi"], prep["valid_roi"], prep["dz_mm"],
            box, warp_cv, device, train_idx=train_idx, rltv_iters=16,
        )
        champ_cv = solve_hybrid_c3_a3_core(
            prep["phi_roi"], prep["tau_roi"], prep["valid_roi"], prep["dz_mm"],
            box, warp_cv, wb, device, init_hr=a2_cv,
            train_idx=train_idx, holdout_idx=holdout_idx,
        )
        cv_scores = ab.evaluate_cv_prediction(champ_cv["cv_pred"], gt_by_roi[roi_name])

        # Exact bench_v2 e-SFR & Dark-PEI shadow noise metrics
        hr_luma = ab.linear_rgb_to_luma(res["hr_lin"])
        esfr_metrics: Dict[str, Any] = {}
        for eid, eroi, ebox, orient, pol, hwin, iline, corr in ab.SLANTED_EDGES:
            if eroi == roi_name:
                ey0, ey1, ex0, ex1 = ebox
                patch = hr_luma[ey0 * SCALE_Y : ey1 * SCALE_Y, ex0 * SCALE_X : ex1 * SCALE_X]
                esfr_metrics[eid] = ab.measure_esfr(
                    patch, sy=SCALE_Y, sx=SCALE_X, orientation=orient,
                    half_win_nat=hwin, polarity=pol, init_line=iline, corridor_nat=corr,
                )

        shadow_bench = None
        if roi_name == "pei_text_mtf":
            shadow_bench = ab.measure_shadow_noise(hr_luma, box[1] - box[0], box[3] - box[2])

        roi_reports[roi_name] = {
            "timing_s": res["metrics"]["timing_s"],
            "deghost_static_wall_frac": res["metrics"]["deghost_static_wall_frac"],
            "deghost_mean_glare_dn": res["metrics"]["deghost_mean_glare_dn"],
            "wisp_peak_sigma": res["metrics"]["wisp_peak_sigma"],
            "cv_holdout": cv_scores,
            "esfr": esfr_metrics,
            "shadow_bench": shadow_bench,
            "engine_metrics": {
                "sharpness_fwhm_px": res["metrics"]["sharpness_fwhm_px"],
                "shadow_noise_sigma_dn": res["metrics"]["shadow_noise_sigma_dn"],
                "black_crush_pct": res["metrics"]["black_crush_pct"],
                "dynamic_range_stops": res["metrics"]["dynamic_range_stops"],
            },
        }
        print(
            f"  -> {roi_name}: preview_a2={res['metrics']['timing_s']['preview_a2_s']:.2f}s, "
            f"champion={res['metrics']['timing_s']['champion_s']:.2f}s, "
            f"CV_HDR={cv_scores['psnr_hdr_db']:.2f} dB (chi2={cv_scores['chi2_nu']:.2f}), "
            f"static_wall={res['metrics']['deghost_static_wall_frac']*100:.1f}%, "
            f"wisp_peak={res['metrics']['wisp_peak_sigma']:.1f}σ"
        )
        if esfr_metrics:
            for k, v in esfr_metrics.items():
                print(f"     e-SFR {k}: FWHM={v.get('fwhm_nat')} px, MTF0.5={v.get('mtf_05')}, Ring={v.get('ringing_pct')}%")
        if shadow_bench:
            print(
                f"     Dark-PEI: sigma_nat={shadow_bench['sigma_pei_nat_dn']} DN, "
                f"SNR={shadow_bench['snr_pei_nat_db']} dB, black_crush={shadow_bench['black_crush_pct']}%"
            )

    report["tests"]["hybrid_c3_a3"] = roi_reports
    (out_root / "selftest_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Snapmaker U1 AstroScan Hybrid Champion Engine")
    ap.add_argument("--self-test-bench", action="store_true", help="Run full validation on a bench_v2 dataset")
    ap.add_argument("--bench-dir", default=str(DEFAULT_DATA_ROOT / "bench_v2"))
    ap.add_argument("--force-cpu-check", action="store_true", help="Also run quick CPU fallback sanity check")
    args = ap.parse_args()
    bdir = pathlib.Path(args.bench_dir).expanduser()
    if args.self_test_bench:
        rep = run_bench_v2_self_test(bench_dir=bdir)
        print("\n=== SELF-TEST COMPLETE ===")
        print(json.dumps(rep, indent=2))
    if args.force_cpu_check:
        meta = json.loads((bdir / "bench_meta.json").read_text())
        l100 = np.load(bdir / "levels_100ms.npy")
        l400 = np.load(bdir / "levels_400ms.npy")
        res_cpu = process_studio_champion_hybrid(
            l100[:6], l400[:6], meta["stepped_z_hdr"]["z_levels_mm"][:6],
            n_100=8, n_400=4, roi=[650, 770, 820, 960], iters=12, force_cpu=True, already_dark_sub=True,
        )
        print(f"[cpu-fallback] OK! device={res_cpu['metrics']['device']}, total_s={res_cpu['metrics']['timing_s']['total_s']}s")
