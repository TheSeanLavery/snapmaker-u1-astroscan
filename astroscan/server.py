#!/usr/bin/env python3
"""Standalone Companion Studio HTTP Server for Snapmaker U1 AstroScan.

Serves `astroscan/web/astroscan.html` and the `/api/astroscan/*` endpoints,
connecting to `u1_astroscan_daemon.py` on the Snapmaker U1 over LAN while
running 10-bit RAW Hybrid C3+A3 hyper-resolution on your Mac (Metal MPS),
PC (CUDA), or CPU.
"""

from __future__ import annotations

import base64
import json
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
import urllib.error
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlsplit

import numpy as np

from . import engine as ae

PKG_DIR = Path(__file__).resolve().parent
WEB_DIR = PKG_DIR / "web"

_ASTRO_LOCK = threading.RLock()
_ASTRO_MODES = ("live_quick", "live_hdr", "studio_astro", "calibrate_dark", "calibrate_focus")
_ASTRO_LAYER_FILES = (
    ("champion_rgb", "champion_rgb.png"),
    ("preview_a2", "preview_a2.png"),
    ("spectral_blue_xray", "spectral_blue_xray.png"),
    ("spectral_red_skin", "spectral_red_skin.png"),
    ("spectral_log_br", "spectral_log_br.png"),
    ("wisp_sigma_map", "wisp_sigma_map.png"),
)
_HOST_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def _parse_bool_flag(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off", ""):
        return False
    return default


def _clamp_roi(roi: Any):
    if roi is None:
        return None
    if not isinstance(roi, (list, tuple)) or len(roi) != 4:
        raise ValueError("roi must be null or [y0, y1, x0, x1]")
    y0, y1, x0, x1 = [int(round(float(v))) for v in roi]
    if y0 > y1:
        y0, y1 = y1, y0
    if x0 > x1:
        x0, x1 = x1, x0
    y0 = max(0, min(1080 - 64, (y0 // 2) * 2))
    x0 = max(0, min(1920 - 64, (x0 // 2) * 2))
    y1 = max(y0 + 64, min(1080, ((y1 + 1) // 2) * 2))
    x1 = max(x0 + 64, min(1920, ((x1 + 1) // 2) * 2))
    return [y0, y1, x0, x1]


def _http_err_msg(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        try:
            raw = exc.read().decode("utf-8", errors="ignore")
            obj = json.loads(raw)
            msg = obj.get("message") or obj.get("error") or raw[:200]
            return f"Daemon HTTP {exc.code}: {msg}"
        except Exception:
            return f"Daemon HTTP {exc.code}: {exc.reason}"
    return str(exc)


class AstroScanAppState:
    """Thread-safe state for the standalone AstroScan companion server."""

    def __init__(
        self,
        u1_ip: Optional[str] = None,
        u1_port: int = 8290,
        data_dir: Optional[Path] = None,
    ) -> None:
        self.data_dir = (
            Path(data_dir).expanduser().resolve()
            if data_dir is not None
            else Path(os.environ.get("ASTROSCAN_DATA_DIR", str(Path.home() / ".astroscan"))).expanduser().resolve()
        )
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.scans_dir = self.data_dir / "scans"
        self.scans_dir.mkdir(parents=True, exist_ok=True)
        self.cal_root = self.data_dir / "calibration"
        self.cal_root.mkdir(parents=True, exist_ok=True)
        self.config_path = self.data_dir / "config.json"

        saved = self._load_config()
        env_ip = os.environ.get("ASTROSCAN_U1_IP") or os.environ.get("U1_IP")
        self.u1_ip = str(u1_ip or env_ip or saved.get("u1_ip") or "snapmaker-u1.local").strip()
        self.u1_port = int(u1_port or saved.get("u1_port") or int(os.environ.get("ASTROSCAN_U1_PORT", "8290")))
        self._save_config()

        self.lock = threading.RLock()
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.active_job_id: Optional[str] = None
        self.max_jobs = 32

    def _load_config(self) -> Dict[str, Any]:
        if self.config_path.is_file():
            try:
                data = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {}

    def _save_config(self) -> None:
        try:
            self.config_path.write_text(
                json.dumps({"u1_ip": self.u1_ip, "u1_port": self.u1_port}, indent=2) + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass

    def set_printer(self, u1_ip: str, u1_port: Optional[int] = None) -> Dict[str, Any]:
        host = str(u1_ip or "").strip()
        if not host or not _HOST_RE.fullmatch(host):
            raise ValueError("Invalid printer IP or hostname")
        port = self.u1_port if u1_port is None else int(u1_port)
        if not (1 <= port <= 65535):
            raise ValueError("Port must be between 1 and 65535")
        with self.lock:
            if self.active_job_id is not None:
                raise RuntimeError("Cannot change printer target while a scan job is active")
            self.u1_ip = host
            self.u1_port = port
            self._save_config()
        return {"ok": True, "u1_ip": self.u1_ip, "u1_port": self.u1_port}

    def validate_cal_dir(self, raw_cal_dir: Any) -> Optional[Path]:
        if not raw_cal_dir:
            return None
        p = Path(str(raw_cal_dir)).expanduser().resolve()
        allowed_roots = [self.data_dir.resolve(), Path("/tmp").resolve(), Path(tempfile.gettempdir()).resolve()]
        if not any(p == r or p.is_relative_to(r) for r in allowed_roots):
            raise ValueError(f"cal_dir must reside under {self.data_dir} or /tmp")
        return p

    def make_cal_store(self, cal_dir: Optional[Path] = None, auto_fetch_iq: bool = True) -> ae.CalibrationStore:
        target = cal_dir if cal_dir is not None else (self.cal_root / ae._sanitize_printer_id(self.u1_ip))
        return ae.CalibrationStore(
            printer_ip=self.u1_ip,
            cal_dir=target,
            daemon_port=self.u1_port,
            auto_fetch_iq=auto_fetch_iq,
            fallback_iq_path=None,
        )

    def scan_urls(self, scan_id: str, scan_dir: Path):
        base = f"/api/astroscan/scans/{scan_id}"
        urls: Dict[str, str] = {}
        available_layers = []
        for key, fname in _ASTRO_LAYER_FILES:
            if (scan_dir / fname).is_file():
                urls[key] = f"{base}/{fname}"
                available_layers.append(key)
        if (scan_dir / "champion_16bit.png").is_file():
            urls["champion_16bit"] = f"{base}/champion_16bit.png"
        if (scan_dir / "metrics.json").is_file():
            urls["metrics"] = f"{base}/metrics.json"
        stock_before_is_cropped = False
        if (scan_dir / "stock_roi.png").is_file():
            urls["stock_before"] = f"{base}/stock_roi.png"
            stock_before_is_cropped = True
        elif (scan_dir / "stock_before.jpg").is_file():
            urls["stock_before"] = f"{base}/stock_before.jpg"
        return urls, available_layers, stock_before_is_cropped

    def job_snapshot(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                return None
            snap = dict(job)
        if snap.get("running") and snap.get("started_mono"):
            snap["elapsed_s"] = round(max(0.0, time.perf_counter() - snap["started_mono"]), 2)
        snap.pop("started_mono", None)
        return snap

    def update_job(self, job_id: str, **updates: Any) -> None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is not None:
                job.update(updates)
                if job.get("started_mono"):
                    job["elapsed_s"] = round(max(0.0, time.perf_counter() - job["started_mono"]), 2)

    def get_status(self, simulate_printing: bool = False, cal_dir: Optional[Path] = None) -> Dict[str, Any]:
        client = ae.AstroScanDaemonClient(host=self.u1_ip, port=self.u1_port)
        try:
            daemon = client.health(timeout_s=2.5)
            if not isinstance(daemon, dict):
                daemon = {"ok": False, "error": "Invalid daemon response"}
        except Exception as exc:
            daemon = {"ok": False, "error": str(exc)}

        try:
            cal_store = self.make_cal_store(cal_dir=cal_dir, auto_fetch_iq=bool(daemon.get("ok")))
            cal_status = cal_store.get_status()
            dark_h = cal_status.get("dark_age_hours")
            cal_status["master_dark_age_s"] = round(float(dark_h) * 3600.0, 1) if dark_h is not None else None
            cal_status["optimal_focus_z_mm"] = cal_status.get("focus_optimal_z_mm")
        except Exception as exc:
            cal_status = {"calibrated": False, "uncalibrated": True, "has_master_dark": False, "error": str(exc)}

        with self.lock:
            active_id = self.active_job_id
        active_job = self.job_snapshot(active_id) if active_id else None

        return {
            "ok": True,
            "u1_ip": self.u1_ip,
            "u1_port": self.u1_port,
            "data_dir": str(self.data_dir),
            "daemon": daemon,
            "calibration": cal_status,
            "active_job": active_job,
            "simulate_printing": bool(simulate_printing),
        }

    def list_scans(self, limit: int = 40):
        if not self.scans_dir.exists():
            return []
        entries = []
        for d in self.scans_dir.iterdir():
            if not d.is_dir() or d.name.startswith("."):
                continue
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", d.name):
                continue
            try:
                mtime = d.stat().st_mtime
            except OSError:
                continue
            entries.append((mtime, d.name, d))
        entries.sort(key=lambda x: (x[0], x[1]), reverse=True)

        out = []
        for mtime, scan_id, scan_dir in entries[:limit]:
            metrics, meta = {}, {}
            mf = scan_dir / "metrics.json"
            if mf.is_file():
                try:
                    metrics = json.loads(mf.read_text(encoding="utf-8"))
                except Exception:
                    pass
            smf = scan_dir / "scan_meta.json"
            if smf.is_file():
                try:
                    meta = json.loads(smf.read_text(encoding="utf-8"))
                except Exception:
                    pass
            urls, avail, is_cropped = self.scan_urls(scan_id, scan_dir)
            if not urls:
                continue
            thumb_url = urls.get("champion_rgb") or urls.get("preview_a2") or urls.get("stock_before") or ""
            out.append({
                "scan_id": scan_id,
                "mode": meta.get("mode") or metrics.get("mode") or "scan",
                "timestamp": meta.get("timestamp") or time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime)),
                "roi": meta.get("roi") if "roi" in meta else metrics.get("roi"),
                "thumb_url": thumb_url,
                "urls": urls,
                "available_layers": avail,
                "stock_before_is_cropped": is_cropped,
                "uncalibrated": bool(metrics.get("uncalibrated", meta.get("uncalibrated", False))),
                "metrics": metrics,
            })
        return out

    def run_worker(self, job_id: str, params: Dict[str, Any]) -> None:
        scan_id = params["scan_id"]
        mode = params["mode"]
        roi = params["roi"]
        n_levels = params["n_levels"]
        frames_quick = params["frames"]
        simulate_printing = params["simulate_printing"]
        cal_dir = params["cal_dir"]

        scan_dir = self.scans_dir / scan_id
        scan_dir.mkdir(parents=True, exist_ok=True)
        ts_str = time.strftime("%Y-%m-%d %H:%M:%S")

        def _save_meta(extra: Optional[Dict[str, Any]] = None) -> None:
            obj: Dict[str, Any] = {
                "scan_id": scan_id,
                "mode": mode,
                "timestamp": ts_str,
                "roi": roi,
                "n_levels": n_levels if mode == "studio_astro" else None,
            }
            if extra:
                obj.update(extra)
            try:
                (scan_dir / "scan_meta.json").write_text(json.dumps(obj, indent=2), encoding="utf-8")
            except Exception:
                pass

        _save_meta()

        try:
            client = ae.AstroScanDaemonClient(host=self.u1_ip, port=self.u1_port)
            cal_store = self.make_cal_store(cal_dir=cal_dir, auto_fetch_iq=True)
            stock_jpeg_bytes: Optional[bytes] = None

            def _extract_stock_jpeg(hdr: Dict[str, Any]) -> None:
                nonlocal stock_jpeg_bytes
                b64 = hdr.get("stock_jpeg_b64")
                if b64 and stock_jpeg_bytes is None:
                    try:
                        stock_jpeg_bytes = base64.b64decode(b64)
                        (scan_dir / "stock_before.jpg").write_bytes(stock_jpeg_bytes)
                    except Exception:
                        pass

            if mode == "live_quick":
                self.update_job(
                    job_id, stage="Capture", stage_idx=0, pct=12,
                    message=f"Capturing {frames_quick}× base-ISO 10-bit RAW on U1 (0 Z-move)...",
                )

                def on_rec(hdr, arr):
                    _extract_stock_jpeg(hdr)
                    if hdr.get("type") == "frame":
                        self.update_job(
                            job_id, stage="Stream", stage_idx=1, pct=48,
                            message="Streamed lossless uint16 Bayer sum from U1...",
                        )

                records, frames = client.post_stream(
                    "/capture/live_quick",
                    {
                        "frames": frames_quick,
                        "exp_rows": 3375,
                        "gain": 64,
                        "include_stock_jpeg": True,
                        "include_sat_map": False,
                        "simulate_printing": simulate_printing,
                    },
                    timeout_s=60.0,
                    on_record=on_rec,
                )
                meta_rec = next((r for r in records if r.get("type") == "meta"), {})
                n_f = int(meta_rec.get("n_frames") or frames_quick)
                if "sum_raw" not in frames:
                    raise RuntimeError("U1 daemon did not return sum_raw frame")

                self.update_job(job_id, stage="Reconstruct", stage_idx=2, pct=70, message="Demosaicing & tone-mapping 10-bit RAW...")
                res = ae.process_live_quick(
                    frames["sum_raw"],
                    n_frames=n_f,
                    cal_store=cal_store,
                    roi=roi,
                    out_dir=scan_dir,
                    stock_jpeg=stock_jpeg_bytes,
                )
                metrics = res.get("metrics") or {}
                urls, avail, is_cropped = self.scan_urls(scan_id, scan_dir)
                _save_meta({"uncalibrated": bool(metrics.get("uncalibrated", False))})
                self.update_job(
                    job_id, running=False, done=True, stage="Complete", stage_idx=4, pct=100,
                    message="Live Quick RAW complete.",
                    preview_ready=True, champion_ready=True,
                    urls=urls, available_layers=avail, stock_before_is_cropped=is_cropped,
                    metrics=metrics, uncalibrated=bool(metrics.get("uncalibrated", False)),
                )

            elif mode == "live_hdr":
                self.update_job(
                    job_id, stage="Capture", stage_idx=0, pct=10,
                    message="Capturing 15-stop HDR burst (8f@100ms + 4f@400ms, 0 Z-move)...",
                )

                def on_rec(hdr, arr):
                    _extract_stock_jpeg(hdr)
                    t = hdr.get("type")
                    if t == "frame":
                        nm = hdr.get("name", "")
                        pct = 38 if nm == "sum_100ms" else 62
                        self.update_job(
                            job_id, stage="Stream", stage_idx=1, pct=pct,
                            message=f"Streamed {nm} lossless uint16 Bayer sum...",
                        )
                    elif t == "progress":
                        self.update_job(job_id, stage="Capture", stage_idx=0, pct=26, message=str(hdr.get("message") or "Capturing HDR burst..."))

                records, frames = client.post_stream(
                    "/capture/live_hdr",
                    {
                        "frames_100": 8,
                        "frames_400": 4,
                        "include_stock_jpeg": True,
                        "include_sat_maps": False,
                        "simulate_printing": simulate_printing,
                    },
                    timeout_s=90.0,
                    on_record=on_rec,
                )
                meta_rec = next((r for r in records if r.get("type") == "meta"), {})
                n_100 = int(meta_rec.get("frames_100") or 8)
                n_400 = int(meta_rec.get("frames_400") or 4)
                if "sum_100ms" not in frames or "sum_400ms" not in frames:
                    raise RuntimeError("U1 daemon did not return both 100ms and 400ms HDR sums")

                self.update_job(job_id, stage="HDR + Spectral", stage_idx=3, pct=75, message="Fusing bloom-safe MVUE HDR & Spectral X-Ray...")
                res = ae.process_live_hdr(
                    frames["sum_100ms"], n_100,
                    frames["sum_400ms"], n_400,
                    cal_store=cal_store,
                    roi=roi,
                    out_dir=scan_dir,
                    stock_jpeg=stock_jpeg_bytes,
                )
                metrics = res.get("metrics") or {}
                urls, avail, is_cropped = self.scan_urls(scan_id, scan_dir)
                _save_meta({"uncalibrated": bool(metrics.get("uncalibrated", False))})
                self.update_job(
                    job_id, running=False, done=True, stage="Complete", stage_idx=4, pct=100,
                    message="Live 15-Stop HDR + Spectral X-Ray complete.",
                    preview_ready=True, champion_ready=True,
                    urls=urls, available_layers=avail, stock_before_is_cropped=is_cropped,
                    metrics=metrics, uncalibrated=bool(metrics.get("uncalibrated", False)),
                )

            elif mode == "studio_astro":
                self.update_job(
                    job_id, stage="Capture", stage_idx=0, pct=5,
                    message=f"Starting {n_levels}-level Z-stepped Studio 4×-V AstroScan...",
                )
                z_levels_seen: Dict[int, float] = {}

                def on_rec(hdr, arr):
                    _extract_stock_jpeg(hdr)
                    t = hdr.get("type")
                    if t == "level_done":
                        k = int(hdr.get("level", 0))
                        zk = hdr.get("z_mm")
                        if zk is not None:
                            z_levels_seen[k] = float(zk)
                        pct = 8.0 + 38.0 * ((k + 1) / max(1, n_levels))
                        z_txt = f" (Z={float(zk):.3f} mm)" if zk is not None else ""
                        self.update_job(
                            job_id, stage="Stream", stage_idx=1, pct=round(pct, 1),
                            message=f"Captured & streamed level {k + 1}/{n_levels}{z_txt}",
                        )
                    elif t == "progress" and "level" in hdr:
                        k = int(hdr.get("level", 0))
                        pct = 6.0 + 38.0 * ((k + 0.5) / max(1, n_levels))
                        self.update_job(
                            job_id, stage="Capture", stage_idx=0, pct=round(pct, 1),
                            message=f"Capturing Z-level {k + 1}/{n_levels}...",
                        )

                records, frames = client.post_stream(
                    "/capture/studio_astro",
                    {
                        "n_levels": n_levels,
                        "step_mm": 0.04,
                        "preload_mm": 0.8,
                        "frames_100": 6,
                        "frames_400": 3,
                        "include_stock_jpeg": True,
                        "include_level0_raw2": False,
                        "include_sat_maps": False,
                        "simulate_printing": simulate_printing,
                    },
                    timeout_s=360.0,
                    on_record=on_rec,
                )
                meta_rec = next((r for r in records if r.get("type") == "meta"), {})
                n_100 = int(meta_rec.get("frames_100") or 6)
                n_400 = int(meta_rec.get("frames_400") or 3)
                lvl_100 = frames.get("level_100ms") or {}
                lvl_400 = frames.get("level_400ms") or {}
                keys = sorted(set(lvl_100.keys()) & set(lvl_400.keys()))
                if len(keys) < 2:
                    raise RuntimeError(f"Insufficient studio Z-levels captured ({len(keys)})")
                stack_100 = [lvl_100[k] for k in keys]
                stack_400 = [lvl_400[k] for k in keys]
                meta_zs = meta_rec.get("z_levels_mm") or []
                z_levels_mm = [
                    z_levels_seen[k] if k in z_levels_seen else (float(meta_zs[k]) if k < len(meta_zs) else float(k) * 0.04)
                    for k in keys
                ]

                self.update_job(
                    job_id, stage="A2 Preview", stage_idx=2, pct=50,
                    message="Solving <1s A2 Instant Preview (Wiener-FBA + Drizzle)...",
                )

                def on_eng_progress(stage_name, pct_val, info=None):
                    info = info or {}
                    if stage_name == "preview_ready" or info.get("preview_ready"):
                        urls_p, avail_p, is_cropped_p = self.scan_urls(scan_id, scan_dir)
                        self.update_job(
                            job_id,
                            stage="Hybrid C3+A3",
                            stage_idx=3,
                            pct=60,
                            preview_ready=True,
                            urls=urls_p,
                            available_layers=avail_p,
                            stock_before_is_cropped=is_cropped_p,
                            message="A2 Instant Preview live! Solving Hybrid C3+A3 Co-Champion...",
                        )
                    else:
                        mapped = 50.0 + 0.48 * max(0.0, min(100.0, float(pct_val)))
                        st_idx = 2 if mapped < 60 else (3 if mapped < 92 else 4)
                        msg = str(info.get("message") or f"{stage_name} ({int(round(pct_val))}%)")
                        self.update_job(job_id, stage=str(stage_name), stage_idx=st_idx, pct=round(mapped, 1), message=msg)

                res = ae.process_studio_champion_hybrid(
                    stack_100,
                    stack_400,
                    z_levels_mm,
                    n_100=n_100,
                    n_400=n_400,
                    cal_store=cal_store,
                    roi=roi,
                    out_dir=scan_dir,
                    stock_jpeg=stock_jpeg_bytes,
                    progress_cb=on_eng_progress,
                )
                metrics = res.get("metrics") or {}
                urls, avail, is_cropped = self.scan_urls(scan_id, scan_dir)
                _save_meta({"uncalibrated": bool(metrics.get("uncalibrated", False))})
                self.update_job(
                    job_id, running=False, done=True, stage="Complete", stage_idx=4, pct=100,
                    message="Studio 4×-V Hybrid C3+A3 Champion + Spectral & Wisp maps complete!",
                    preview_ready=True, champion_ready=True,
                    urls=urls, available_layers=avail, stock_before_is_cropped=is_cropped,
                    metrics=metrics, uncalibrated=bool(metrics.get("uncalibrated", False)),
                )

            elif mode == "calibrate_dark":
                self.update_job(
                    job_id, stage="Capture", stage_idx=0, pct=15,
                    message="LED OFF — capturing 12f@100ms + 8f@400ms Master Dark on U1...",
                )

                def on_rec(hdr, arr):
                    if hdr.get("type") == "frame":
                        nm = hdr.get("name", "")
                        self.update_job(
                            job_id, stage="Stream", stage_idx=1, pct=45 if "100ms" in nm else 70,
                            message=f"Streamed {nm} dark frame sum...",
                        )

                records, frames = client.post_stream(
                    "/capture/calibrate",
                    {"kind": "dark", "dark_frames_100": 12, "dark_frames_400": 8, "simulate_printing": simulate_printing},
                    timeout_s=120.0,
                    on_record=on_rec,
                )
                meta_rec = next((r for r in records if r.get("type") == "meta"), {})
                n_100 = int(meta_rec.get("dark_frames_100") or 12)
                n_400 = int(meta_rec.get("dark_frames_400") or 8)
                if "dark_sum_100ms" not in frames or "dark_sum_400ms" not in frames:
                    raise RuntimeError("Daemon did not return both dark_sum_100ms and dark_sum_400ms")

                self.update_job(job_id, stage="Calibrate", stage_idx=3, pct=82, message="Computing dual-exposure ambient-cancelled Master Dark & hot-pixel mask...")
                t_cal0 = time.perf_counter()
                cal_res = cal_store.calibrate_dark_from_sums(frames["dark_sum_100ms"], n_100, frames["dark_sum_400ms"], n_400)
                try:
                    from PIL import Image as _PILImage
                    d100 = frames["dark_sum_100ms"].astype(np.float32) / max(1, n_100)
                    med = float(np.median(d100))
                    vis = np.clip((d100 - med + 4.0) * (255.0 / 24.0), 0, 255).astype(np.uint8)
                    rgb = np.stack([vis, np.clip(vis * 0.85, 0, 255).astype(np.uint8), np.clip(vis * 1.15, 0, 255).astype(np.uint8)], axis=-1)
                    _PILImage.fromarray(rgb, mode="RGB").save(scan_dir / "champion_rgb.png")
                except Exception:
                    pass
                metrics = {
                    "mode": "calibrate_dark",
                    "uncalibrated": False,
                    "hot_pixel_count": cal_res.get("hot_pixel_count"),
                    "blc_median_dn": cal_res.get("blc_median_dn"),
                    "shadow_noise_sigma_dn": cal_res.get("dark_rms_100ms_dn") or cal_res.get("read_noise_dn"),
                    "output_size": [1920, 1080],
                    "timing_s": {"total_s": round(time.perf_counter() - t_cal0, 3)},
                    "calibration_result": cal_res,
                }
                (scan_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
                urls, avail, is_cropped = self.scan_urls(scan_id, scan_dir)
                _save_meta({"roi": None, "uncalibrated": False})
                self.update_job(
                    job_id, running=False, done=True, stage="Complete", stage_idx=4, pct=100,
                    message=f"Master Dark calibrated! ({cal_res.get('hot_pixel_count', '?')} hot pixels mapped)",
                    roi=None, preview_ready=True, champion_ready=True,
                    urls=urls, available_layers=avail, stock_before_is_cropped=is_cropped,
                    metrics=metrics, uncalibrated=False,
                )

            elif mode == "calibrate_focus":
                self.update_job(job_id, stage="Capture", stage_idx=0, pct=10, message="Running 8-level coarse downward Z focus sweep (5 mm steps)...")
                z_seen: Dict[int, float] = {}

                def on_rec(hdr, arr):
                    if hdr.get("type") == "focus_level":
                        k = int(hdr.get("level", 0))
                        zk = hdr.get("z_mm")
                        if zk is not None:
                            z_seen[k] = float(zk)
                        self.update_job(
                            job_id, stage="Stream", stage_idx=1, pct=round(12 + 65 * ((k + 1) / 8.0), 1),
                            message=f"Focus sweep level {k + 1}/8 (Z={float(zk):.1f} mm)...",
                        )

                records, frames = client.post_stream(
                    "/capture/calibrate",
                    {"kind": "focus", "focus_levels": 8, "focus_step_mm": 5.0, "focus_frames_100": 2, "focus_include_frames": True, "simulate_printing": simulate_printing},
                    timeout_s=180.0,
                    on_record=on_rec,
                )
                fdict = frames.get("focus_sum_100ms") or {}
                keys = sorted(fdict.keys())
                if not keys:
                    raise RuntimeError("Daemon did not return focus_sum_100ms frames")
                f_list = [fdict[k] for k in keys]
                z_list = [z_seen.get(k, float(k) * 5.0) for k in keys]

                self.update_job(job_id, stage="Calibrate", stage_idx=3, pct=82, message="Solving optimal sharp focus plane & LSF FWHM...")
                t_cal0 = time.perf_counter()
                cal_res = cal_store.calibrate_focus_from_sweep(f_list, z_list, n_frames_per_level=2)
                best_z = cal_res.get("optimal_z_mm") or cal_res.get("focus_optimal_z_mm")
                best_idx = int(min(range(len(z_list)), key=lambda i: abs(z_list[i] - float(best_z)))) if (best_z is not None and z_list) else 0
                qres = ae.process_live_quick(f_list[best_idx], n_frames=2, cal_store=cal_store, roi=None, out_dir=scan_dir)
                metrics = dict(qres.get("metrics") or {})
                metrics.update({
                    "mode": "calibrate_focus",
                    "optimal_focus_z_mm": best_z,
                    "focus_lsf_fwhm_px": cal_res.get("lsf_fwhm_px") or cal_res.get("focus_lsf_fwhm_px"),
                    "sharpness_fwhm_px": cal_res.get("lsf_fwhm_px") or cal_res.get("focus_lsf_fwhm_px"),
                    "calibration_result": cal_res,
                    "timing_s": {"total_s": round(time.perf_counter() - t_cal0, 3)},
                })
                (scan_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
                urls, avail, is_cropped = self.scan_urls(scan_id, scan_dir)
                _save_meta({"roi": None, "uncalibrated": bool(metrics.get("uncalibrated", False))})
                self.update_job(
                    job_id, running=False, done=True, stage="Complete", stage_idx=4, pct=100,
                    message=f"Focus Plane calibrated! Optimal Z = {best_z} mm",
                    roi=None, preview_ready=True, champion_ready=True,
                    urls=urls, available_layers=avail, stock_before_is_cropped=is_cropped,
                    metrics=metrics, uncalibrated=bool(metrics.get("uncalibrated", False)),
                )
            else:
                raise ValueError(f"Unsupported AstroScan mode: {mode}")

        except Exception as exc:
            err_msg = _http_err_msg(exc)
            self.update_job(job_id, running=False, done=True, stage="Error", error=err_msg, message=err_msg)
        finally:
            with self.lock:
                if self.active_job_id == job_id:
                    self.active_job_id = None


def make_handler(app_state: AstroScanAppState):
    class AstroScanHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(WEB_DIR), **kwargs)

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj: Dict[str, Any], code: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self, max_bytes: int = 2 * 1024 * 1024) -> Optional[Dict[str, Any]]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json({"ok": False, "error": "Invalid Content-Length"}, code=400)
                return None
            if length < 0 or length > max_bytes:
                self._send_json({"ok": False, "error": "Invalid request size"}, code=413)
                return None
            if length == 0:
                return {}
            try:
                parsed = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception:
                self._send_json({"ok": False, "error": "Malformed JSON body"}, code=400)
                return None
            if not isinstance(parsed, dict):
                self._send_json({"ok": False, "error": "JSON body must be an object"}, code=400)
                return None
            return parsed

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                self.path = "/astroscan.html"
                return super().do_GET()

            if path == "/api/astroscan/status":
                try:
                    qs = parse_qs(urlsplit(self.path).query)
                    sim_p = _parse_bool_flag((qs.get("simulate_printing") or ["0"])[0], False)
                    cal_dir = app_state.validate_cal_dir((qs.get("cal_dir") or [None])[0])
                    return self._send_json(app_state.get_status(simulate_printing=sim_p, cal_dir=cal_dir))
                except ValueError as exc:
                    return self._send_json({"ok": False, "error": str(exc)}, code=400)
                except Exception as exc:
                    return self._send_json({"ok": False, "error": str(exc)}, code=500)

            if path == "/api/astroscan/live_preview.jpg":
                try:
                    jpg = ae.AstroScanDaemonClient(host=app_state.u1_ip, port=app_state.u1_port).stock_jpeg(allow_cached=True, timeout_s=4.0)
                except Exception:
                    jpg = None
                if not jpg:
                    return self.send_error(503, "No live U1 camera frame available")
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path == "/api/astroscan/scans":
                return self._send_json({"ok": True, "scans": app_state.list_scans()})

            m_aj = re.fullmatch(r"/api/astroscan/job/([A-Za-z0-9_.-]+)", path)
            if m_aj:
                snap = app_state.job_snapshot(m_aj.group(1))
                if snap is None:
                    return self._send_json({"ok": False, "error": "Unknown AstroScan job id"}, code=404)
                return self._send_json(snap)

            m_as = re.fullmatch(r"/api/astroscan/scans/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)", path)
            if m_as:
                scan_id, fname = m_as.group(1), m_as.group(2)
                if ".." in scan_id or ".." in fname:
                    return self.send_error(400, "Invalid path")
                scans_root = app_state.scans_dir.resolve()
                target = (scans_root / scan_id / fname).resolve()
                if not target.is_relative_to(scans_root) or not target.is_file():
                    return self.send_error(404, "Scan artifact not found")
                ext = target.suffix.lower()
                ctype = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".json": "application/json; charset=utf-8"}.get(ext)
                if not ctype:
                    return self.send_error(403, "Disallowed scan file type")
                qs = parse_qs(urlsplit(self.path).query)
                force_dl = _parse_bool_flag((qs.get("download") or ["0"])[0], False)
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                if force_dl:
                    self.send_header("Content-Disposition", f'attachment; filename="{scan_id}_{fname}"')
                self.send_header("Content-Length", str(target.stat().st_size))
                self.send_header("Cache-Control", "no-store" if ext == ".json" else "public, max-age=3600")
                self.end_headers()
                with target.open("rb") as f:
                    shutil.copyfileobj(f, self.wfile)
                return

            return super().do_GET()

        def do_POST(self) -> None:
            path = urlsplit(self.path).path
            if path == "/api/astroscan/config":
                body = self._read_json_body()
                if body is None:
                    return
                try:
                    res = app_state.set_printer(body.get("u1_ip", ""), body.get("u1_port"))
                    return self._send_json(res)
                except ValueError as exc:
                    return self._send_json({"ok": False, "error": str(exc)}, code=400)
                except RuntimeError as exc:
                    return self._send_json({"ok": False, "error": "busy", "message": str(exc)}, code=409)

            if path == "/api/astroscan/run":
                body = self._read_json_body()
                if body is None:
                    return
                qs = parse_qs(urlsplit(self.path).query)
                mode = str(body.get("mode") or (qs.get("mode") or ["live_quick"])[0]).strip().lower()
                if mode not in _ASTRO_MODES:
                    return self._send_json({"ok": False, "error": f"Invalid mode '{mode}'"}, code=400)
                try:
                    roi = _clamp_roi(body.get("roi"))
                    n_levels = max(4, min(20, int(body.get("n_levels", 12))))
                    frames_q = max(1, min(16, int(body.get("frames", 4))))
                    sim_p = _parse_bool_flag(body.get("simulate_printing", (qs.get("simulate_printing") or ["0"])[0]), False)
                    cal_dir = app_state.validate_cal_dir(body.get("cal_dir"))
                except (TypeError, ValueError) as exc:
                    return self._send_json({"ok": False, "error": str(exc)}, code=400)

                with app_state.lock:
                    if app_state.active_job_id is not None:
                        return self._send_json({"ok": False, "error": "busy", "message": "An AstroScan job is already running"}, code=409)

                requires_idle = mode in ("studio_astro", "calibrate_dark", "calibrate_focus")
                if requires_idle and sim_p:
                    return self._send_json(
                        {"ok": False, "error": "printer_busy_printing", "message": f"Mode '{mode}' is locked while printing (simulate_printing=1)."},
                        code=409,
                    )

                try:
                    daemon = ae.AstroScanDaemonClient(host=app_state.u1_ip, port=app_state.u1_port).health(timeout_s=2.5)
                except Exception as exc:
                    return self._send_json({"ok": False, "error": "daemon_unreachable", "message": f"U1 AstroScan daemon unreachable: {exc}"}, code=503)

                if daemon.get("busy"):
                    return self._send_json({"ok": False, "error": "daemon_busy", "message": "U1 AstroScan daemon is busy"}, code=409)
                if requires_idle:
                    pstate = str(daemon.get("print_state") or "").lower()
                    if daemon.get("printing_locked") or pstate in ("printing", "paused"):
                        return self._send_json({"ok": False, "error": "printer_busy_printing", "message": f"Printer state is '{pstate}'."}, code=409)
                    z_cur = daemon.get("z_mm")
                    if z_cur is not None:
                        z_f = float(z_cur)
                        if mode == "studio_astro" and (z_f + 0.8 + (n_levels - 1) * 0.04) >= 250.0:
                            return self._send_json({"ok": False, "error": "z_out_of_bounds", "message": f"Z drop from {z_f:.2f} mm exceeds 250.0 mm"}, code=409)
                        if mode == "calibrate_focus" and (z_f + 7 * 5.0) >= 250.0:
                            return self._send_json({"ok": False, "error": "z_out_of_bounds", "message": f"Focus sweep from {z_f:.2f} mm exceeds 250.0 mm"}, code=409)

                scan_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{mode}_{secrets.token_hex(2)}"
                job_id = scan_id
                with app_state.lock:
                    if app_state.active_job_id is not None:
                        return self._send_json({"ok": False, "error": "busy"}, code=409)
                    app_state.active_job_id = job_id
                    app_state.jobs[job_id] = {
                        "id": job_id,
                        "scan_id": scan_id,
                        "mode": mode,
                        "roi": roi,
                        "running": True,
                        "done": False,
                        "stage": "Capture",
                        "stage_idx": 0,
                        "pct": 2,
                        "message": f"Queued {mode}...",
                        "preview_ready": False,
                        "champion_ready": False,
                        "urls": {},
                        "available_layers": [],
                        "stock_before_is_cropped": False,
                        "metrics": {},
                        "uncalibrated": False,
                        "error": None,
                        "elapsed_s": 0.0,
                        "started_mono": time.perf_counter(),
                    }
                    while len(app_state.jobs) > app_state.max_jobs:
                        oldest = next(iter(app_state.jobs))
                        if oldest == job_id:
                            break
                        app_state.jobs.pop(oldest, None)

                t = threading.Thread(
                    target=app_state.run_worker,
                    args=(job_id, {
                        "scan_id": scan_id,
                        "mode": mode,
                        "roi": roi,
                        "n_levels": n_levels,
                        "frames": frames_q,
                        "simulate_printing": sim_p,
                        "cal_dir": cal_dir,
                    }),
                    daemon=True,
                )
                t.start()
                return self._send_json({"ok": True, "job_id": job_id, "scan_id": scan_id}, code=202)

            return self._send_json({"ok": False, "error": f"Unknown endpoint {path}"}, code=404)

    return AstroScanHandler


def serve(
    host: str = "127.0.0.1",
    port: int = 8280,
    u1_ip: Optional[str] = None,
    u1_port: int = 8290,
    data_dir: Optional[Path] = None,
) -> ThreadingHTTPServer:
    state = AstroScanAppState(u1_ip=u1_ip, u1_port=u1_port, data_dir=data_dir)
    srv = ThreadingHTTPServer((host, int(port)), make_handler(state))
    srv.app_state = state  # type: ignore[attr-defined]
    return srv
