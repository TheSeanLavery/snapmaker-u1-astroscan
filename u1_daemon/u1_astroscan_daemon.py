#!/usr/bin/env python3
"""Snapmaker U1 AstroScan On-Printer Capture Daemon (`u1_astroscan_daemon.py`).

Zero-dependency Python 3 stdlib (+ stock `v4l2-ctl` + `dd oflag=direct`, with
optional 4.6 KB `libba10_accum_aarch64.so` C accelerator) HTTP/1.1 JSON + binary
streaming service on port 8290.

Designed for strict 512 MB U1 RK3562 safety:
  - Resident memory (VmRSS) < 12 MB BEFORE, DURING, and AFTER captures
  - Runs at CPU nice=19 and I/O priority class=idle (IOPRIO_CLASS_IDLE)
  - Fits comfortably inside a 24 MB cgroup (`limits_enter astroscan 24M`)
  - NEVER writes to `/dev/shm`; uses `/userdata/.astroscan_tmp/` with
    `dd oflag=direct` + `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` and
    unconditional cleanup in `finally:` + SIGTERM/SIGINT handlers
  - NEVER moves XY, NEVER executes G28, hard-blocks Z moves while printing
    (or `?simulate_printing=1`) and verifies `Z + total_drop < 250.0 mm`
  - Guaranteed live camera auto-recovery (`S40rkaiq_3A` + `S99v4l2-mpp-mipi`)
    and `cavity_led` brightness restoration even on mid-capture client abort
"""

from __future__ import annotations

import array
import base64
import ctypes
import errno
import fcntl
import gc
import json
import math
import os
import re
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time

VERSION = "2.1.0"

# Sensor & RAW format constants (Snapmaker U1 RK3562 + GC2053 via rkcif /dev/video0)
RAW_W = 1920
RAW_H = 1080
RAW_STRIDE = 2560
RAW_PACKED_ROW = RAW_W * 5 // 4  # 2400 bytes
RAW_FRAME_BYTES = RAW_STRIDE * RAW_H  # 2,764,800 bytes (multiple of 4096 for O_DIRECT)
U16_FRAME_BYTES = RAW_W * RAW_H * 2  # 4,147,200 bytes
SAT_FRAME_BYTES = RAW_W * RAW_H  # 2,073,600 bytes
BAND_ROWS = 60  # 18 bands per 1080p frame -> < 0.5 MB peak working buffer!

# Confirmed GC2053 exposure timing (T_line = 29.6296 us/row; multiples of 225 rows = 0 PWM banding)
EXP_100MS_ROWS = 3375
VBLANK_100MS = 2300
EXP_400MS_ROWS = 13500
VBLANK_400MS = 12425
BASE_GAIN = 64
SAT_THRESHOLD_DN = 1020

# Printer Z safety limits
Z_MIN_SAFE_MM = 20.0
Z_MAX_SAFE_MM = 250.0

# Paths
TMP_DIR = "/userdata/.astroscan_tmp"
LATEST_DIR = "/userdata/astroscan/latest"
IQ_JSON_PATH = "/etc/iqfiles/gc2053_default_JX8006.json"
VIDEO_DEV = "/dev/video0"
SUBDEV_DEV = "/dev/v4l-subdev2"
MOONRAKER_HOST = "127.0.0.1"
MOONRAKER_PORT = 7125

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_web_dir() -> str:
    for cand in (
        "/usr/local/share/astroscan/web",
        os.path.join(_SCRIPT_DIR, "web"),
        os.path.abspath(os.path.join(_SCRIPT_DIR, "..", "astroscan", "web")),
    ):
        if os.path.isfile(os.path.join(cand, "astroscan.html")):
            return cand
    return "/usr/local/share/astroscan/web"


def _resolve_isp_tuner() -> str:
    for cand in (
        "/usr/local/bin/astroscan_tune_isp_hdr.py",
        os.path.abspath(os.path.join(_SCRIPT_DIR, "..", "paxx12_overlay", "tune_isp_hdr.py")),
    ):
        if os.path.isfile(cand):
            return cand
    return "/usr/local/bin/astroscan_tune_isp_hdr.py"


def _is_isp_hdr_enabled() -> bool:
    try:
        with open(IQ_JSON_PATH, "r", encoding="utf-8") as f:
            iq = json.load(f)
        return bool(iq["main_scene"][0]["sub_scene"][0]["scene_isp32"]["adrc_calib_v12_lite"]["DrcTuningPara"].get("Enable", 0))
    except Exception:
        return False


def _get_isp_preset_name() -> str:
    if not _is_isp_hdr_enabled():
        return "stock"
    try:
        with open("/userdata/astroscan/isp_preset.txt", "r", encoding="utf-8") as f:
            name = f.read().strip()
            if name:
                return name
    except Exception:
        pass
    return "balanced_hdr"


def _resolve_standalone_cli() -> str:
    for cand in (
        "/usr/local/bin/astroscan_u1_arm64",
        os.path.join(_SCRIPT_DIR, "astroscan_u1_arm64"),
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return "/usr/local/bin/astroscan_u1_arm64"


WEB_STATIC_ROUTES = {
    "/": ("astroscan.html", "text/html; charset=utf-8"),
    "/index.html": ("astroscan.html", "text/html; charset=utf-8"),
    "/astroscan.html": ("astroscan.html", "text/html; charset=utf-8"),
    "/astroscan_stream.mjs": ("astroscan_stream.mjs", "text/javascript; charset=utf-8"),
    "/astroscan_webgpu.mjs": ("astroscan_webgpu.mjs", "text/javascript; charset=utf-8"),
    "/astroscan_wasm.mjs": ("astroscan_wasm.mjs", "text/javascript; charset=utf-8"),
    "/astroscan_core.wasm": ("astroscan_core.wasm", "application/wasm"),
}

_SAFE_LATEST_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_LATEST_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".json": "application/json",
}

# Linux syscall numbers for ioprio_set / ioprio_get
_ARCH = os.uname().machine
if _ARCH in ("aarch64", "arm64"):
    _SYS_IOPRIO_SET = 30
    _SYS_IOPRIO_GET = 31
elif _ARCH in ("x86_64", "amd64"):
    _SYS_IOPRIO_SET = 251
    _SYS_IOPRIO_GET = 252
else:
    _SYS_IOPRIO_SET = -1
    _SYS_IOPRIO_GET = -1

_IOPRIO_WHO_PROCESS = 1
_IOPRIO_CLASS_NAMES = {0: "none", 1: "realtime", 2: "best-effort", 3: "idle"}

_LIBC = None
try:
    _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
except Exception:
    try:
        _LIBC = ctypes.CDLL(None, use_errno=True)
    except Exception:
        _LIBC = None


def log_event(tag: str, **fields) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if fields:
        kv = " ".join(f"{k}={v}" for k, v in fields.items())
        print(f"[{ts}] {tag} {kv}", flush=True)
    else:
        print(f"[{ts}] {tag}", flush=True)


def malloc_trim() -> None:
    gc.collect()
    if _LIBC is not None and hasattr(_LIBC, "malloc_trim"):
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass


def apply_low_priority() -> None:
    """Enforce CPU nice=19 and I/O priority class=idle (class 3, prio 0)."""
    try:
        cur_nice = os.nice(0)
        if cur_nice < 19:
            os.nice(19 - cur_nice)
    except Exception:
        pass
    if _LIBC is not None and _SYS_IOPRIO_SET >= 0:
        try:
            # IOPRIO_PRIO_VALUE(IOPRIO_CLASS_IDLE=3, data=0) = (3 << 13) | 0
            _LIBC.syscall(ctypes.c_long(_SYS_IOPRIO_SET), _IOPRIO_WHO_PROCESS, 0, (3 << 13) | 0)
        except Exception:
            pass


def get_ionice_info() -> tuple:
    """Return (label_str, class_int, prio_int)."""
    if _LIBC is not None and _SYS_IOPRIO_GET >= 0:
        try:
            res = int(_LIBC.syscall(ctypes.c_long(_SYS_IOPRIO_GET), _IOPRIO_WHO_PROCESS, 0))
            if res >= 0:
                cls = (res >> 13) & 0x7
                prio = res & 0x1FFF
                return (f"{_IOPRIO_CLASS_NAMES.get(cls, str(cls))}:{prio}", cls, prio)
        except Exception:
            pass
    return ("unknown", -1, -1)


def get_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024.0, 2)
    except Exception:
        pass
    return -1.0


def get_cgroup_info() -> tuple:
    """Return (cgroup_name, cgroup_mem_mb, cgroup_limit_mb)."""
    cg_path = ""
    try:
        with open("/proc/self/cgroup", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(":", 2)
                if len(parts) == 3 and parts[0] == "0":
                    cg_path = parts[2].lstrip("/")
                    break
    except Exception:
        pass

    mem_mb = -1.0
    lim_mb = -1.0
    if cg_path:
        base = os.path.join("/sys/fs/cgroup", cg_path)
        try:
            with open(os.path.join(base, "memory.current"), "r", encoding="utf-8") as f:
                mem_mb = round(int(f.read().strip()) / (1024.0 * 1024.0), 2)
        except Exception:
            pass
        try:
            with open(os.path.join(base, "memory.max"), "r", encoding="utf-8") as f:
                raw = f.read().strip()
                if raw != "max":
                    lim_mb = round(int(raw) / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    return (cg_path or "root", mem_mb, lim_mb)


def fadvise_dontneed(fd: int, offset: int, length: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass


def cleanup_tmp_dir(tmp_dir: str = TMP_DIR) -> None:
    try:
        if os.path.isdir(tmp_dir):
            for name in os.listdir(tmp_dir):
                p = os.path.join(tmp_dir, name)
                try:
                    if os.path.isfile(p) or os.path.islink(p):
                        os.unlink(p)
                except Exception:
                    pass
    except Exception:
        pass


def count_tmp_files(tmp_dir: str = TMP_DIR) -> int:
    try:
        if os.path.isdir(tmp_dir):
            return len(os.listdir(tmp_dir))
    except Exception:
        pass
    return 0


# ---------------------------------------------------------------------------
# Optional Tiny C Accelerator (4.6 KB libba10_accum_aarch64.so) + Pure-Python Fallback
# ---------------------------------------------------------------------------

class BA10Accelerator:
    def __init__(self) -> None:
        self.lib = None
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join(script_dir, "libba10_accum_aarch64.so"),
            "/usr/local/lib/libba10_accum_aarch64.so",
            "/usr/local/bin/libba10_accum_aarch64.so",
        ]
        for path in candidates:
            if os.path.isfile(path):
                try:
                    lib = ctypes.CDLL(path)
                    lib.ba10_accum_band.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_uint16,
                    ]
                    lib.ba10_accum_band.restype = ctypes.c_uint64

                    lib.ba10_unpack_band.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_void_p,
                    ]
                    lib.ba10_unpack_band.restype = None

                    lib.ba10_tenengrad_gr_band.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                    ]
                    lib.ba10_tenengrad_gr_band.restype = None

                    lib.ba10_dark_stats_band.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_double,
                        ctypes.c_void_p,
                    ]
                    lib.ba10_dark_stats_band.restype = None
                    self.lib = lib
                    break
                except Exception:
                    self.lib = None

    @property
    def loaded(self) -> bool:
        return self.lib is not None

    def accum_band(
        self,
        raw_buf: bytes,
        rows: int,
        out_sum: array.array,
        out_sat: array.array | None,
        out_sumsq: array.array | None,
        sat_thresh: int = SAT_THRESHOLD_DN,
    ) -> int:
        if self.lib is not None:
            raw_ptr = ctypes.c_char_p(raw_buf)
            sum_ptr = out_sum.buffer_info()[0]
            sat_ptr = out_sat.buffer_info()[0] if out_sat is not None else 0
            sq_ptr = out_sumsq.buffer_info()[0] if out_sumsq is not None else 0
            return int(
                self.lib.ba10_accum_band(
                    raw_ptr, rows, RAW_W, RAW_STRIDE, sum_ptr, sat_ptr, sq_ptr, sat_thresh
                )
            )
        # Pure-Python stdlib fallback
        sat_total = 0
        for r in range(rows):
            src_off = r * RAW_STRIDE
            dst_off = r * RAW_W
            for g in range(RAW_W // 4):
                o = src_off + g * 5
                b0 = raw_buf[o]
                b1 = raw_buf[o + 1]
                b2 = raw_buf[o + 2]
                b3 = raw_buf[o + 3]
                b4 = raw_buf[o + 4]
                p0 = b0 | ((b1 & 0x03) << 8)
                p1 = (b1 >> 2) | ((b2 & 0x0F) << 6)
                p2 = (b2 >> 4) | ((b3 & 0x3F) << 4)
                p3 = (b3 >> 6) | (b4 << 2)
                k = dst_off + g * 4
                out_sum[k] += p0
                out_sum[k + 1] += p1
                out_sum[k + 2] += p2
                out_sum[k + 3] += p3
                for idx, px in enumerate((p0, p1, p2, p3)):
                    if px >= sat_thresh:
                        sat_total += 1
                        if out_sat is not None:
                            out_sat[k + idx] += 1
                    if out_sumsq is not None:
                        out_sumsq[k + idx] += px * px
        return sat_total

    def unpack_band(self, raw_buf: bytes, rows: int, out_u16: array.array) -> None:
        if self.lib is not None:
            self.lib.ba10_unpack_band(
                ctypes.c_char_p(raw_buf), rows, RAW_W, RAW_STRIDE, out_u16.buffer_info()[0]
            )
            return
        for r in range(rows):
            src_off = r * RAW_STRIDE
            dst_off = r * RAW_W
            for g in range(RAW_W // 4):
                o = src_off + g * 5
                b0 = raw_buf[o]
                b1 = raw_buf[o + 1]
                b2 = raw_buf[o + 2]
                b3 = raw_buf[o + 3]
                b4 = raw_buf[o + 4]
                k = dst_off + g * 4
                out_u16[k] = b0 | ((b1 & 0x03) << 8)
                out_u16[k + 1] = (b1 >> 2) | ((b2 & 0x0F) << 6)
                out_u16[k + 2] = (b2 >> 4) | ((b3 & 0x3F) << 4)
                out_u16[k + 3] = (b3 >> 6) | (b4 << 2)

    def tenengrad_gr_band(
        self,
        sum_band: array.array,
        rows: int,
        y_start: int,
        n_frames: int,
        zone_sum: array.array,
        zone_cnt: array.array,
        center_sum: array.array,
        center_cnt: array.array,
    ) -> None:
        if self.lib is not None:
            self.lib.ba10_tenengrad_gr_band(
                sum_band.buffer_info()[0],
                rows,
                RAW_W,
                RAW_H,
                y_start,
                n_frames,
                zone_sum.buffer_info()[0],
                zone_cnt.buffer_info()[0],
                center_sum.buffer_info()[0],
                center_cnt.buffer_info()[0],
            )
            return
        inv_n2 = 1.0 / float(n_frames * n_frames)
        for ry in range(2, rows - 2, 2):
            y_abs = y_start + ry
            zy = min(2, (y_abs * 3) // RAW_H)
            in_cy = 360 <= y_abs < 960
            om = (ry - 2) * RAW_W
            o0 = ry * RAW_W
            op = (ry + 2) * RAW_W
            for rx in range(2, RAW_W - 2, 2):
                tl, tc, tr = sum_band[om + rx - 2], sum_band[om + rx], sum_band[om + rx + 2]
                ml, mr = sum_band[o0 + rx - 2], sum_band[o0 + rx + 2]
                bl, bc, br = sum_band[op + rx - 2], sum_band[op + rx], sum_band[op + rx + 2]
                gx = float((tr + 2 * mr + br) - (tl + 2 * ml + bl))
                gy = float((bl + 2 * bc + br) - (tl + 2 * tc + tr))
                e = (gx * gx + gy * gy) * inv_n2
                zx = min(2, (rx * 3) // RAW_W)
                zidx = zy * 3 + zx
                zone_sum[zidx] += e
                zone_cnt[zidx] += 1
                if in_cy and 480 <= rx < 1440:
                    center_sum[0] += e
                    center_cnt[0] += 1

    def dark_stats_band(
        self,
        sum_band: array.array,
        sumsq_band: array.array,
        rows: int,
        n_frames: int,
        hot_delta_dn: float,
        out_stats: array.array,
    ) -> None:
        if self.lib is not None:
            self.lib.ba10_dark_stats_band(
                sum_band.buffer_info()[0],
                sumsq_band.buffer_info()[0],
                rows,
                RAW_W,
                n_frames,
                hot_delta_dn,
                out_stats.buffer_info()[0],
            )
            return
        inv_n = 1.0 / float(n_frames)
        inv_nm1 = 1.0 / float(n_frames - 1) if n_frames > 1 else 0.0
        total = rows * RAW_W
        m_acc = 0.0
        v_acc = 0.0
        for i in range(total):
            s = float(sum_band[i])
            m_acc += s * inv_n
            if n_frames > 1:
                v = (float(sumsq_band[i]) - s * s * inv_n) * inv_nm1
                if v > 0.0:
                    v_acc += v
        hot_cnt = 0
        thr = hot_delta_dn * n_frames
        for r in range(2, rows - 2):
            om = (r - 2) * RAW_W
            o0 = r * RAW_W
            op = (r + 2) * RAW_W
            for c in range(2, RAW_W - 2):
                cur = float(sum_band[o0 + c])
                nbr = 0.25 * (
                    sum_band[om + c] + sum_band[op + c] + sum_band[o0 + c - 2] + sum_band[o0 + c + 2]
                )
                if cur - nbr > thr:
                    hot_cnt += 1
        out_stats[0] += m_acc
        out_stats[1] += v_acc
        out_stats[2] += float(hot_cnt)
        out_stats[3] += float(total)


ACCEL = BA10Accelerator()


# ---------------------------------------------------------------------------
# Minimal Zero-Bloat Local HTTP/1.1 Client (Moonraker & Local Stock JPEG)
# ---------------------------------------------------------------------------

def _http_request_local(
    host: str,
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
    content_type: str | None = None,
    timeout: float = 5.0,
) -> tuple:
    """Tiny raw-socket HTTP/1.1 request (avoids importing urllib/ssl/email -> saves 8 MB RSS!)."""
    s = socket.create_connection((host, port), timeout=timeout)
    try:
        s.settimeout(timeout)
        hdrs = [
            f"{method} {path} HTTP/1.1",
            f"Host: {host}:{port}",
            "Connection: close",
        ]
        if body is not None:
            hdrs.append(f"Content-Length: {len(body)}")
            if content_type:
                hdrs.append(f"Content-Type: {content_type}")
        req = ("\r\n".join(hdrs) + "\r\n\r\n").encode("ascii")
        s.sendall(req)
        if body:
            s.sendall(body)

        chunks = []
        while True:
            data = s.recv(65536)
            if not data:
                break
            chunks.append(data)
        raw = b"".join(chunks)
    finally:
        s.close()

    sep = raw.find(b"\r\n\r\n")
    if sep < 0:
        raise RuntimeError(f"Malformed HTTP response from {host}:{port}{path}")
    head_raw = raw[:sep].decode("iso-8859-1", errors="replace")
    resp_body = raw[sep + 4 :]
    lines = head_raw.split("\r\n")
    status_parts = lines[0].split(" ", 2)
    status_code = int(status_parts[1]) if len(status_parts) >= 2 else 0
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()

    if headers.get("transfer-encoding", "").lower() == "chunked":
        decoded = bytearray()
        pos = 0
        n = len(resp_body)
        while pos < n:
            nl = resp_body.find(b"\r\n", pos)
            if nl < 0:
                break
            sz_str = resp_body[pos:nl].split(b";", 1)[0].strip()
            sz = int(sz_str, 16)
            pos = nl + 2
            if sz == 0:
                break
            decoded.extend(resp_body[pos : pos + sz])
            pos += sz + 2
        resp_body = bytes(decoded)

    return status_code, headers, resp_body


class SafetyError(RuntimeError):
    pass


class ClientAbortError(RuntimeError):
    pass


def moonraker_query(timeout: float = 4.0) -> dict:
    """Query print_stats, toolhead, gcode_move, and cavity_led from local Moonraker."""
    path = "/printer/objects/query?print_stats&toolhead&gcode_move&led%20cavity_led"
    try:
        code, _, body = _http_request_local(MOONRAKER_HOST, MOONRAKER_PORT, "GET", path, timeout=timeout)
        if code != 200:
            raise RuntimeError(f"Moonraker HTTP {code}")
        data = json.loads(body.decode("utf-8"))
        st = data.get("result", {}).get("status", {})
        ps = st.get("print_stats", {})
        th = st.get("toolhead", {})
        gm = st.get("gcode_move", {})
        led = st.get("led cavity_led", {})
        color_data = led.get("color_data") or [[0.0, 0.0, 0.0, 1.0]]
        row0 = color_data[0] if color_data else [0.0, 0.0, 0.0, 1.0]
        # RGBW array: index 3 is WHITE channel on U1 cavity_led
        led_white = float(row0[3]) if len(row0) >= 4 else float(row0[0])
        pos = th.get("position") or [0.0, 0.0, 0.0, 0.0]
        gpos = gm.get("gcode_position") or pos
        return {
            "moonraker_ok": True,
            "print_state": str(ps.get("state", "unknown")).lower(),
            "z_mm": round(float(pos[2]), 4),
            "gcode_z_mm": round(float(gpos[2]), 4),
            "homed_axes": str(th.get("homed_axes", "")),
            "cavity_led": round(led_white, 4),
        }
    except Exception as e:
        return {
            "moonraker_ok": False,
            "moonraker_error": str(e),
            "print_state": "unknown",
            "z_mm": -1.0,
            "gcode_z_mm": -1.0,
            "homed_axes": "",
            "cavity_led": 1.0,
        }


def validate_safe_gcode(script: str) -> None:
    """Ironclad safety validator: NEVER G28, NEVER XY motion, Z strictly in [20, 250) mm."""
    for raw_line in script.splitlines():
        line = raw_line.split(";", 1)[0].strip().upper()
        if not line:
            continue
        cmd = line.split()[0]
        if cmd == "G28":
            raise SafetyError(f"SAFETY BLOCK: G28 is strictly forbidden ({raw_line})")
        if cmd in ("G0", "G1", "G2", "G3"):
            for tok in line.split()[1:]:
                if tok.startswith(("X", "Y", "I", "J")):
                    raise SafetyError(f"SAFETY BLOCK: XY motion is strictly forbidden ({raw_line})")
                if tok.startswith("Z"):
                    try:
                        zv = float(tok[1:])
                    except ValueError:
                        raise SafetyError(f"SAFETY BLOCK: Invalid Z token ({raw_line})")
                    if zv < Z_MIN_SAFE_MM or zv >= Z_MAX_SAFE_MM:
                        raise SafetyError(
                            f"SAFETY BLOCK: Z={zv:.3f} outside safe range [{Z_MIN_SAFE_MM}, {Z_MAX_SAFE_MM}) mm"
                        )


def moonraker_gcode(script: str, timeout: float = 45.0) -> None:
    validate_safe_gcode(script)
    payload = json.dumps({"script": script}).encode("utf-8")
    code, _, body = _http_request_local(
        MOONRAKER_HOST,
        MOONRAKER_PORT,
        "POST",
        "/printer/gcode/script",
        body=payload,
        content_type="application/json",
        timeout=timeout,
    )
    if code != 200:
        raise RuntimeError(f"Moonraker gcode failed HTTP {code}: {body[:200]!r}")


def set_cavity_led(white: float, settle_s: float = 0.35) -> None:
    w = max(0.0, min(1.0, float(white)))
    moonraker_gcode(f"SET_LED LED=cavity_led WHITE={w:.3f} SYNC=0", timeout=10.0)
    if settle_s > 0.0:
        time.sleep(settle_s)


def move_z_down_safe(target_z: float, feed_mm_min: float = 240.0, settle_s: float = 0.18) -> float:
    """Move bed monotonically downward in Z ONLY. NEVER XY. NEVER G28."""
    if target_z < Z_MIN_SAFE_MM or target_z >= Z_MAX_SAFE_MM:
        raise SafetyError(f"target Z={target_z:.4f} outside [{Z_MIN_SAFE_MM}, {Z_MAX_SAFE_MM}) mm")
    st = moonraker_query(timeout=4.0)
    if not st["moonraker_ok"]:
        raise RuntimeError(f"Moonraker unreachable before Z move: {st.get('moonraker_error')}")
    if st["print_state"] in ("printing", "paused"):
        raise SafetyError(f"Refusing Z move while printer state is {st['print_state']!r}")
    z_now = float(st["z_mm"])
    if target_z < z_now - 0.005:
        raise SafetyError(f"Non-monotonic upward Z move blocked: current={z_now:.4f} target={target_z:.4f}")
    lines = []
    if "z" not in st["homed_axes"].lower():
        lines.append(f"SET_KINEMATIC_POSITION Z={z_now:.4f}")
    lines += ["G90", f"G1 Z{target_z:.4f} F{float(feed_mm_min):.1f}", "M400"]
    moonraker_gcode("\n".join(lines), timeout=45.0)
    if settle_s > 0.0:
        time.sleep(settle_s)
    st_after = moonraker_query(timeout=4.0)
    return float(st_after["z_mm"]) if st_after["moonraker_ok"] else target_z


def fetch_stock_jpeg(
    timeout: float = 3.0,
    wait_for_ae: bool = False,
    last_restore_mono: float = 0.0,
    min_ae_bytes: int = 95000,
    max_ae_wait_s: float = 2.6,
) -> bytes | None:
    """Fetch a fresh JPEG snapshot from local stream-http (8080) or nginx /webcam/.

    When `wait_for_ae=True` (used right before capturing a Before/After stock JPEG,
    or briefly right after camera restart), waits for rkaiq_3A auto-exposure to
    converge after a recent daemon restart so back-to-back scans never capture a
    pitch-dark AE-ramp frame.
    """
    targets = [
        ("127.0.0.1", 8080, "/snapshot.jpg"),
        ("127.0.0.1", 80, "/webcam/snapshot.jpg"),
    ]

    def _grab_once() -> bytes | None:
        for host, port, path in targets:
            try:
                code, _, body = _http_request_local(host, port, "GET", path, timeout=timeout)
                if code == 200 and len(body) > 4096 and body[:2] == b"\xff\xd8":
                    return body
            except Exception:
                continue
        return None

    now = time.monotonic()
    since_restore = (now - last_restore_mono) if last_restore_mono > 0.0 else 999.0

    if wait_for_ae and since_restore < 2.2:
        # Give rkaiq_3A a short head-start if live cam was just restarted
        rem = 1.6 - since_restore
        if rem > 0.0:
            time.sleep(min(rem, 1.6))

    best_jpg = _grab_once()
    if not wait_for_ae:
        # Even for normal /stock_jpeg, if we just restarted cam (<2.2s ago) and got a
        # tiny dark AE-ramp frame (<75 KB), do a quick bounded retry (keeps abort recovery <3s).
        if since_restore < 2.2 and (best_jpg is None or len(best_jpg) < 75000):
            deadline = time.monotonic() + 1.1
            while time.monotonic() < deadline:
                time.sleep(0.25)
                cand = _grab_once()
                if cand is not None and (best_jpg is None or len(cand) > len(best_jpg)):
                    best_jpg = cand
                if best_jpg is not None and len(best_jpg) >= 75000:
                    break
        return best_jpg

    if best_jpg is not None and len(best_jpg) >= min_ae_bytes:
        return best_jpg

    # Retry until AE converges (or chamber genuinely dark -> return largest frame seen)
    deadline = time.monotonic() + max_ae_wait_s
    while time.monotonic() < deadline:
        time.sleep(0.3)
        cand = _grab_once()
        if cand is not None and (best_jpg is None or len(cand) > len(best_jpg)):
            best_jpg = cand
        if best_jpg is not None and len(best_jpg) >= min_ae_bytes:
            break
    return best_jpg


# ---------------------------------------------------------------------------
# Camera Stack Detection, Ownership Mutex & Guaranteed Auto-Recovery
# ---------------------------------------------------------------------------

def _is_proc_running(pattern: str) -> bool:
    """Pure /proc scan (zero fork, zero ps truncation) to check if a process is running."""
    pat_b = pattern.encode("utf-8", errors="ignore")
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/cmdline", "rb") as f:
                    cmd = f.read(512)
                if pat_b in cmd:
                    return True
            except OSError:
                continue
    except OSError:
        pass
    return False


def detect_camera_owner(paused_by_us: bool) -> tuple:
    """Return (owner_str, live_bool)."""
    if paused_by_us:
        return ("astroscan", False)
    if os.path.exists("/etc/init.d/S99v4l2-mpp-mipi") and _is_proc_running("capture-v4l2-raw-mpp"):
        return ("paxx12", True)
    if _is_proc_running("camera_server") or _is_proc_running("unisrv"):
        if os.path.exists("/etc/init.d/S99v4l2-mpp-mipi"):
            return ("paxx12_stopped", False)
        return ("stock", True)
    if os.path.exists("/etc/init.d/S99v4l2-mpp-mipi"):
        return ("paxx12_stopped", False)
    return ("none", False)


def _restore_child_priority_and_cgroup() -> None:
    """preexec_fn for restarting system camera services at normal priority & root cgroup."""
    try:
        os.setpriority(os.PRIO_PROCESS, 0, 0)
    except Exception:
        pass
    if _LIBC is not None and _SYS_IOPRIO_SET >= 0:
        try:
            _LIBC.syscall(ctypes.c_long(_SYS_IOPRIO_SET), _IOPRIO_WHO_PROCESS, 0, 0)
        except Exception:
            pass
    try:
        with open("/sys/fs/cgroup/cgroup.procs", "w", encoding="utf-8") as f:
            f.write(f"{os.getpid()}\n")
    except Exception:
        pass


def _run_service_cmd(cmd: str, timeout: float = 15.0) -> None:
    subprocess.run(
        cmd,
        shell=True,
        timeout=timeout,
        check=False,
        preexec_fn=_restore_child_priority_and_cgroup,
    )


class DaemonState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active_job: str | None = None
        self.camera_paused_by_us: bool = False
        self.stopped_paxx12: bool = False
        self.stopped_rkaiq: bool = False
        self.saved_led: float | None = None
        self.led_modified: bool = False
        self.last_stock_jpeg: bytes | None = None
        self.last_restore_mono: float = 0.0
        self.active_proc: subprocess.Popen | None = None
        self.proc_lock = threading.Lock()

    def kill_active_proc(self) -> None:
        with self.proc_lock:
            p = self.active_proc
            self.active_proc = None
        if p is not None and p.poll() is None:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
            try:
                p.wait(timeout=3)
            except Exception:
                pass

    def restore_camera_and_led(self, reason: str = "normal") -> None:
        """Idempotent, guaranteed recovery of temp files, LED, rkaiq_3A, and live camera."""
        self.kill_active_proc()
        cleanup_tmp_dir(TMP_DIR)

        if self.led_modified and self.saved_led is not None:
            prev = self.saved_led
            self.led_modified = False
            try:
                set_cavity_led(prev, settle_s=0.05)
                log_event("LED_RESTORED", white=f"{prev:.3f}", reason=reason)
            except Exception as e:
                log_event("LED_RESTORE_WARN", err=repr(str(e)))

        if self.camera_paused_by_us:
            self.camera_paused_by_us = False
            if self.stopped_rkaiq or os.path.exists("/etc/init.d/S40rkaiq_3A"):
                _run_service_cmd("/etc/init.d/S40rkaiq_3A start >/dev/null 2>&1 || true", timeout=10.0)
                self.stopped_rkaiq = False
                time.sleep(0.4)
            if self.stopped_paxx12 or os.path.exists("/etc/init.d/S99v4l2-mpp-mipi"):
                _run_service_cmd("/etc/init.d/S99v4l2-mpp-mipi start >/dev/null 2>&1 || true", timeout=15.0)
                self.stopped_paxx12 = False
            self.last_restore_mono = time.monotonic()
            log_event("CAMERA_RESTORED", reason=reason)

        malloc_trim()


STATE = DaemonState()


def _check_client_alive(sock: socket.socket | None) -> bool:
    """Non-blocking check whether HTTP client TCP peer has closed/reset the connection."""
    if sock is None:
        return True
    try:
        r, _, _ = select.select([sock], [], [], 0.0)
        if r:
            peek = sock.recv(1, socket.MSG_PEEK)
            if peek == b"":
                return False
    except OSError:
        return False
    return True


def _run_sh_checked(cmd: str, timeout: float = 15.0) -> str:
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"cmd failed ({r.returncode}): {cmd} | {r.stderr.strip()}")
    return r.stdout.strip()


def _get_sensor_ctrls() -> dict:
    out = _run_sh_checked(f"v4l2-ctl -d {SUBDEV_DEV} --get-ctrl=vertical_blanking,exposure,analogue_gain", timeout=5.0)
    vals = {}
    for line in out.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            vals[k.strip()] = int(v.strip())
    return vals


def set_sensor_controls(vblank: int, exposure: int, gain: int = BASE_GAIN) -> None:
    cur = _get_sensor_ctrls()
    cur_vb = cur.get("vertical_blanking", 0)
    if vblank >= cur_vb:
        _run_sh_checked(f"v4l2-ctl -d {SUBDEV_DEV} --set-ctrl=vertical_blanking={vblank}", timeout=5.0)
        _run_sh_checked(f"v4l2-ctl -d {SUBDEV_DEV} --set-ctrl=exposure={exposure}", timeout=5.0)
    else:
        _run_sh_checked(f"v4l2-ctl -d {SUBDEV_DEV} --set-ctrl=exposure={exposure}", timeout=5.0)
        _run_sh_checked(f"v4l2-ctl -d {SUBDEV_DEV} --set-ctrl=vertical_blanking={vblank}", timeout=5.0)
        _run_sh_checked(f"v4l2-ctl -d {SUBDEV_DEV} --set-ctrl=exposure={exposure}", timeout=5.0)
    _run_sh_checked(f"v4l2-ctl -d {SUBDEV_DEV} --set-ctrl=analogue_gain={gain}", timeout=5.0)
    chk = _get_sensor_ctrls()
    if (
        chk.get("vertical_blanking") != vblank
        or chk.get("exposure") != exposure
        or chk.get("analogue_gain") != gain
    ):
        raise RuntimeError(f"Sensor ctrl mismatch: wanted vb={vblank},exp={exposure},g={gain} got {chk}")


def pause_live_camera_for_raw() -> None:
    """Stop paxx12/rkaiq daemons cleanly and configure /dev/video0 for 10-bit BA10."""
    os.makedirs(TMP_DIR, exist_ok=True)
    cleanup_tmp_dir(TMP_DIR)

    if os.path.exists("/etc/init.d/S99v4l2-mpp-mipi"):
        STATE.stopped_paxx12 = True
        subprocess.run(
            "/etc/init.d/S99v4l2-mpp-mipi stop >/dev/null 2>&1 || true",
            shell=True,
            timeout=15,
            check=False,
        )
    if os.path.exists("/etc/init.d/S40rkaiq_3A"):
        STATE.stopped_rkaiq = True
        subprocess.run(
            "/etc/init.d/S40rkaiq_3A stop >/dev/null 2>&1 || true",
            shell=True,
            timeout=10,
            check=False,
        )
    STATE.camera_paused_by_us = True
    time.sleep(0.45)
    _run_sh_checked(
        f"v4l2-ctl -d {VIDEO_DEV} --set-fmt-video=width={RAW_W},height={RAW_H},pixelformat=BA10 >/dev/null",
        timeout=8.0,
    )


def capture_raw_to_disk(
    raw_path: str,
    vblank: int,
    exposure: int,
    gain: int,
    skip: int,
    count: int,
    client_sock: socket.socket | None,
) -> None:
    """Capture `count` BA10 frames directly onto `/userdata/.astroscan_tmp` via O_DIRECT.

    Polls `client_sock` every 120 ms so a mid-capture client disconnect aborts
    the capture immediately and triggers sub-2s camera recovery!
    """
    set_sensor_controls(vblank, exposure, gain)
    if os.path.exists(raw_path):
        os.unlink(raw_path)

    cmd = (
        f"v4l2-ctl -d {VIDEO_DEV} --stream-mmap=4 --stream-skip={skip} "
        f"--stream-count={count} --stream-to=- 2>/dev/null | "
        f"dd of={raw_path} bs={RAW_FRAME_BYTES} iflag=fullblock oflag=direct status=none"
    )
    proc = subprocess.Popen(
        ["sh", "-c", cmd],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    with STATE.proc_lock:
        STATE.active_proc = proc

    frame_s = (RAW_H + vblank) * 29.6296e-6
    deadline = time.monotonic() + max(15.0, (skip + count + 6) * frame_s + 10.0)

    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            if not _check_client_alive(client_sock):
                raise ClientAbortError("HTTP client disconnected during v4l2 capture")
            if time.monotonic() > deadline:
                raise RuntimeError("v4l2-ctl capture timed out")
            time.sleep(0.12)

        if rc != 0:
            err = ""
            if proc.stderr:
                try:
                    err = proc.stderr.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
            raise RuntimeError(f"v4l2-ctl/dd failed rc={rc}: {err}")
    except Exception:
        STATE.kill_active_proc()
        raise
    finally:
        with STATE.proc_lock:
            if STATE.active_proc is proc:
                STATE.active_proc = None
        if proc.stderr:
            try:
                proc.stderr.close()
            except Exception:
                pass

    exp_sz = count * RAW_FRAME_BYTES
    got_sz = os.path.getsize(raw_path) if os.path.exists(raw_path) else 0
    if got_sz != exp_sz:
        raise RuntimeError(f"Short RAW capture: got {got_sz} != expected {exp_sz}")


# ---------------------------------------------------------------------------
# Row-Band Streaming Accumulator (< 0.6 MB working RAM, POSIX_FADV_DONTNEED)
# ---------------------------------------------------------------------------

class ChunkedWriter:
    """HTTP/1.1 chunked transfer-encoding writer with record framing helpers."""

    def __init__(self, conn: socket.socket) -> None:
        self.conn = conn
        self.headers_sent = False
        self.closed = False

    def send_stream_headers(self) -> None:
        if self.headers_sent:
            return
        hdr = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: application/x-astroscan-stream\r\n"
            "Cache-Control: no-store\r\n"
            "X-Accel-Buffering: no\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode("ascii")
        self._sendall(hdr)
        self.headers_sent = True

    def _sendall(self, data: bytes | memoryview) -> None:
        try:
            self.conn.sendall(data)
        except (BrokenPipeError, ConnectionResetError, OSError) as e:
            raise ClientAbortError(f"Client socket write failed: {e}") from e

    def write_chunk(self, data: bytes | memoryview) -> None:
        if not data:
            return
        if not self.headers_sent:
            self.send_stream_headers()
        prefix = f"{len(data):x}\r\n".encode("ascii")
        self._sendall(prefix)
        self._sendall(data)
        self._sendall(b"\r\n")

    def write_record_header(self, obj: dict, bin_bytes: int = 0) -> None:
        rec = dict(obj)
        rec["bin_bytes"] = int(bin_bytes)
        line = (json.dumps(rec, separators=(",", ":")) + "\n").encode("utf-8")
        self.write_chunk(line)

    def write_json_record(self, obj: dict) -> None:
        self.write_record_header(obj, bin_bytes=0)

    def finish(self) -> None:
        if self.headers_sent and not self.closed:
            self.closed = True
            try:
                self._sendall(b"0\r\n\r\n")
            except ClientAbortError:
                pass


def stream_accumulated_burst(
    raw_path: str,
    n_frames: int,
    writer: ChunkedWriter,
    frame_meta: dict,
    include_sat_map: bool = False,
    compute_dark_stats: bool = False,
    compute_tenengrad: bool = False,
    sat_thresh: int = SAT_THRESHOLD_DN,
) -> dict:
    """Read `n_frames` BA10 frames from `raw_path` in 60-row bands, accumulate
    losslessly into `uint16`, stream directly onto HTTP socket, and return summary stats.

    Peak RAM for 1920x1080 across any N<=64 frames: ~0.6 MB!
    """
    fd = os.open(raw_path, os.O_RDONLY)
    sat_path = os.path.join(TMP_DIR, "sat_map.u8")
    sat_fd = -1
    if include_sat_map:
        if os.path.exists(sat_path):
            os.unlink(sat_path)
        sat_fd = os.open(sat_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)

    sat_total = 0
    zone_sum = array.array("d", [0.0] * 9)
    zone_cnt = array.array("Q", [0] * 9)
    center_sum = array.array("d", [0.0])
    center_cnt = array.array("Q", [0])
    dark_acc = array.array("d", [0.0, 0.0, 0.0, 0.0])  # mean_sum, var_sum, hot_cnt, total_px

    try:
        # Emit header for the streamed uint16 summed frame
        hdr = dict(frame_meta)
        hdr.setdefault("type", "frame")
        hdr["dtype"] = "uint16"
        hdr["shape"] = [RAW_H, RAW_W]
        hdr["n_frames"] = n_frames
        hdr["sat_threshold"] = sat_thresh
        writer.write_record_header(hdr, bin_bytes=U16_FRAME_BYTES)

        max_band_px = BAND_ROWS * RAW_W
        sum_band = array.array("H", [0]) * max_band_px
        sat_band = (array.array("B", [0]) * max_band_px) if include_sat_map else None
        sq_band = (array.array("I", [0]) * max_band_px) if compute_dark_stats else None

        for y0 in range(0, RAW_H, BAND_ROWS):
            rows = min(BAND_ROWS, RAW_H - y0)
            band_px = rows * RAW_W
            band_raw_bytes = rows * RAW_STRIDE

            ctypes.memset(sum_band.buffer_info()[0], 0, band_px * 2)
            if sat_band is not None:
                ctypes.memset(sat_band.buffer_info()[0], 0, band_px)
            if sq_band is not None:
                ctypes.memset(sq_band.buffer_info()[0], 0, band_px * 4)

            for f_idx in range(n_frames):
                off = f_idx * RAW_FRAME_BYTES + y0 * RAW_STRIDE
                raw_buf = os.pread(fd, band_raw_bytes, off)
                fadvise_dontneed(fd, off, band_raw_bytes)
                if len(raw_buf) != band_raw_bytes:
                    raise RuntimeError(f"Short band pread at frame {f_idx} y={y0}")
                sat_total += ACCEL.accum_band(raw_buf, rows, sum_band, sat_band, sq_band, sat_thresh)

            if compute_tenengrad:
                ACCEL.tenengrad_gr_band(
                    sum_band, rows, y0, n_frames, zone_sum, zone_cnt, center_sum, center_cnt
                )
            if compute_dark_stats and sq_band is not None:
                ACCEL.dark_stats_band(sum_band, sq_band, rows, n_frames, 8.0, dark_acc)

            # Stream this band's lossless uint16 bytes directly to HTTP client!
            writer.write_chunk(memoryview(sum_band).cast("B")[: band_px * 2])

            if sat_band is not None and sat_fd >= 0:
                os.write(sat_fd, memoryview(sat_band).cast("B")[:band_px])
                fadvise_dontneed(sat_fd, y0 * RAW_W, band_px)

        # If caller requested the per-pixel uint8 saturation map, stream it now in 128 KB chunks
        if include_sat_map and sat_fd >= 0:
            sat_hdr = {
                "type": "frame",
                "name": frame_meta.get("sat_name", "sat_map"),
                "dtype": "uint8",
                "shape": [RAW_H, RAW_W],
                "n_frames": n_frames,
                "sat_threshold": sat_thresh,
            }
            if "level" in frame_meta:
                sat_hdr["level"] = frame_meta["level"]
            writer.write_record_header(sat_hdr, bin_bytes=SAT_FRAME_BYTES)
            chunk_sz = 131072
            pos = 0
            while pos < SAT_FRAME_BYTES:
                n = min(chunk_sz, SAT_FRAME_BYTES - pos)
                buf = os.pread(sat_fd, n, pos)
                fadvise_dontneed(sat_fd, pos, n)
                writer.write_chunk(buf)
                pos += len(buf)
    finally:
        os.close(fd)
        if sat_fd >= 0:
            os.close(sat_fd)
        try:
            if os.path.exists(sat_path):
                os.unlink(sat_path)
        except Exception:
            pass

    stats: dict = {
        "sat_pixels_total": int(sat_total),
        "sat_frac": round(float(sat_total) / float(n_frames * RAW_W * RAW_H), 6),
    }
    if compute_tenengrad:
        tot_s = sum(zone_sum)
        tot_c = sum(zone_cnt)
        stats["tenengrad_full"] = round(tot_s / max(tot_c, 1), 2)
        stats["tenengrad_center"] = round(center_sum[0] / max(center_cnt[0], 1), 2)
        stats["zones_3x3"] = [
            round(zone_sum[i] / max(zone_cnt[i], 1), 2) for i in range(9)
        ]
    if compute_dark_stats and dark_acc[3] > 0:
        mean_dn = dark_acc[0] / dark_acc[3]
        mean_var = dark_acc[1] / dark_acc[3]
        stats["mean_dn"] = round(mean_dn, 4)
        stats["rms_read_noise_dn"] = round(math.sqrt(max(mean_var, 0.0)), 4)
        stats["hot_pixel_count_est"] = int(dark_acc[2])
    return stats


def stream_single_raw_frame(
    raw_path: str,
    frame_index: int,
    writer: ChunkedWriter,
    frame_meta: dict,
) -> None:
    """Stream one unaveraged unpacked uint16 frame from `raw_path` in 60-row bands."""
    fd = os.open(raw_path, os.O_RDONLY)
    try:
        hdr = dict(frame_meta)
        hdr.setdefault("type", "frame")
        hdr["dtype"] = "uint16"
        hdr["shape"] = [RAW_H, RAW_W]
        hdr["n_frames"] = 1
        writer.write_record_header(hdr, bin_bytes=U16_FRAME_BYTES)

        for y0 in range(0, RAW_H, BAND_ROWS):
            rows = min(BAND_ROWS, RAW_H - y0)
            band_raw_bytes = rows * RAW_STRIDE
            off = frame_index * RAW_FRAME_BYTES + y0 * RAW_STRIDE
            raw_buf = os.pread(fd, band_raw_bytes, off)
            fadvise_dontneed(fd, off, band_raw_bytes)
            out_u16 = array.array("H", [0]) * (rows * RAW_W)
            ACCEL.unpack_band(raw_buf, rows, out_u16)
            writer.write_chunk(memoryview(out_u16).cast("B"))
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Lightweight Raw-Socket HTTP/1.1 Server (Zero http.server/urllib bloat!)
# ---------------------------------------------------------------------------

def _send_response(
    conn: socket.socket,
    status_code: int,
    reason: str,
    content_type: str,
    body: bytes,
    extra_headers: dict | None = None,
) -> None:
    lines = [
        f"HTTP/1.1 {status_code} {reason}",
        f"Content-Type: {content_type}",
        f"Content-Length: {len(body)}",
        "Cache-Control: no-store",
        "Access-Control-Allow-Origin: *",
        "Access-Control-Allow-Methods: GET, POST, OPTIONS",
        "Access-Control-Allow-Headers: Content-Type",
        "Connection: close",
    ]
    if extra_headers:
        for k, v in extra_headers.items():
            lines.append(f"{k}: {v}")
    raw = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + body
    try:
        conn.sendall(raw)
    except OSError:
        pass


def _send_json(conn: socket.socket, status_code: int, reason: str, obj: dict) -> None:
    body = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
    _send_response(conn, status_code, reason, "application/json", body)


def _parse_query(qs: str) -> dict:
    out = {}
    if not qs:
        return out
    for part in qs.split("&"):
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
        else:
            k, v = part, ""
        out[k] = v
    return out


def _truthy(val) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return False


def _auto_vblank(exp_rows: int, vblank: int | None) -> int:
    if vblank is not None:
        return max(45, int(vblank))
    if exp_rows == EXP_100MS_ROWS:
        return VBLANK_100MS
    if exp_rows == EXP_400MS_ROWS:
        return VBLANK_400MS
    return max(45, int(exp_rows) - 1075)


def _read_http_request(conn: socket.socket) -> tuple | None:
    """Read HTTP/1.1 request line, headers, and optional body (capped at 256 KB)."""
    conn.settimeout(10.0)
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = conn.recv(4096)
        if not chunk:
            return None
        buf.extend(chunk)
        if len(buf) > 65536:
            return None
    sep = buf.find(b"\r\n\r\n")
    head_str = buf[:sep].decode("iso-8859-1", errors="replace")
    rest = bytes(buf[sep + 4 :])
    lines = head_str.split("\r\n")
    if not lines:
        return None
    req_parts = lines[0].split(" ")
    if len(req_parts) < 2:
        return None
    method = req_parts[0].upper()
    target = req_parts[1]
    if "?" in target:
        path, qs = target.split("?", 1)
    else:
        path, qs = target, ""
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()

    clen = int(headers.get("content-length", "0") or "0")
    if clen < 0 or clen > 262144:
        return (method, path, _parse_query(qs), headers, b"")
    body = bytearray(rest)
    while len(body) < clen:
        chunk = conn.recv(min(16384, clen - len(body)))
        if not chunk:
            break
        body.extend(chunk)
    return (method, path, _parse_query(qs), headers, bytes(body[:clen]))


# ---------------------------------------------------------------------------
# Endpoint Handlers
# ---------------------------------------------------------------------------

def handle_health(conn: socket.socket) -> None:
    mr = moonraker_query(timeout=3.0)
    ionice_str, ionice_cls, ionice_prio = get_ionice_info()
    cg_name, cg_mem, cg_lim = get_cgroup_info()
    cam_owner, cam_live = detect_camera_owner(STATE.camera_paused_by_us)
    pstate = mr["print_state"]
    web_dir = _resolve_web_dir()
    web_ui_ok = os.path.isfile(os.path.join(web_dir, "astroscan.html"))
    wasm_ok = os.path.isfile(os.path.join(web_dir, "astroscan_core.wasm"))
    cli_path = _resolve_standalone_cli()
    cli_ok = os.path.isfile(cli_path) and os.access(cli_path, os.X_OK)
    payload = {
        "ok": True,
        "version": VERSION,
        "pid": os.getpid(),
        "rss_mb": get_rss_mb(),
        "nice": os.nice(0),
        "ionice": ionice_str,
        "ionice_class": ionice_cls,
        "ionice_prio": ionice_prio,
        "cgroup": cg_name,
        "cgroup_mem_mb": cg_mem,
        "cgroup_limit_mb": cg_lim,
        "busy": STATE.active_job is not None,
        "active_job": STATE.active_job,
        "print_state": pstate,
        "printing_locked": pstate in ("printing", "paused"),
        "z_mm": mr["z_mm"],
        "homed_axes": mr["homed_axes"],
        "cavity_led": mr["cavity_led"],
        "camera_owner": cam_owner,
        "camera_live": cam_live,
        "iq_available": os.path.isfile(IQ_JSON_PATH),
        "accel_loaded": ACCEL.loaded,
        "web_ui_available": web_ui_ok,
        "wasm_available": wasm_ok,
        "standalone_cli_available": cli_ok,
        "isp_hdr_enabled": _is_isp_hdr_enabled(),
        "isp_preset": _get_isp_preset_name(),
        "isp_hdr_tuner_available": os.path.isfile(_resolve_isp_tuner()),
        "zero_pc_ready": bool(web_ui_ok),
        "tmp_dir": TMP_DIR,
        "tmp_files": count_tmp_files(TMP_DIR),
        "dev_shm_used_by_daemon": 0,
    }
    _send_json(conn, 200, "OK", payload)


def _stream_file_response(
    conn: socket.socket,
    file_path: str,
    content_type: str,
    cache_control: str = "no-store",
    head_only: bool = False,
) -> None:
    if not os.path.isfile(file_path):
        _send_json(conn, 404, "Not Found", {"ok": False, "error": "file_not_found"})
        return
    sz = os.path.getsize(file_path)
    hdr = (
        "HTTP/1.1 200 OK\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {sz}\r\n"
        f"Cache-Control: {cache_control}\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii")
    try:
        conn.sendall(hdr)
        if head_only:
            return
        fd = os.open(file_path, os.O_RDONLY)
        try:
            off = 0
            while off < sz:
                chunk = os.pread(fd, 65536, off)
                if not chunk:
                    break
                fadvise_dontneed(fd, off, len(chunk))
                conn.sendall(chunk)
                off += len(chunk)
        finally:
            os.close(fd)
    except OSError:
        pass


def handle_web_static(conn: socket.socket, path: str, head_only: bool = False) -> None:
    fname, mime = WEB_STATIC_ROUTES[path]
    web_dir = _resolve_web_dir()
    fpath = os.path.join(web_dir, fname)
    cache_ctrl = "public, max-age=300" if fname.endswith(".wasm") else "no-cache"
    _stream_file_response(conn, fpath, mime, cache_control=cache_ctrl, head_only=head_only)


def handle_latest_file(conn: socket.socket, rel_name: str, head_only: bool = False) -> None:
    if not rel_name or "/" in rel_name or "\\" in rel_name or ".." in rel_name or not _SAFE_LATEST_NAME_RE.match(rel_name):
        _send_json(conn, 400, "Bad Request", {"ok": False, "error": "invalid_filename"})
        return
    ext = os.path.splitext(rel_name)[1].lower()
    mime = _LATEST_MIME.get(ext)
    if not mime:
        _send_json(conn, 403, "Forbidden", {"ok": False, "error": "unsupported_file_type"})
        return
    fpath = os.path.join(LATEST_DIR, rel_name)
    _stream_file_response(conn, fpath, mime, cache_control="no-store", head_only=head_only)


def handle_iq_json(conn: socket.socket) -> None:
    if not os.path.isfile(IQ_JSON_PATH):
        _send_json(conn, 404, "Not Found", {"ok": False, "error": "iq_not_found", "path": IQ_JSON_PATH})
        return
    sz = os.path.getsize(IQ_JSON_PATH)
    hdr = (
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {sz}\r\n"
        "Cache-Control: max-age=3600\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii")
    try:
        conn.sendall(hdr)
        fd = os.open(IQ_JSON_PATH, os.O_RDONLY)
        try:
            off = 0
            while off < sz:
                chunk = os.pread(fd, 65536, off)
                if not chunk:
                    break
                fadvise_dontneed(fd, off, len(chunk))
                conn.sendall(chunk)
                off += len(chunk)
        finally:
            os.close(fd)
    except OSError:
        pass


def handle_webrtc(conn: socket.socket, body: bytes) -> None:
    """Zero-CPU WebRTC SDP/ICE signaling proxy to /tmp/capture-mipi-webrtc.sock (24.5 fps H.264)."""
    webrtc_sock = "/tmp/capture-mipi-webrtc.sock"
    if STATE.camera_paused_by_us or STATE.active_job is not None or not os.path.exists(webrtc_sock):
        _send_json(conn, 503, "Service Unavailable", {"ok": False, "error": "webrtc_unavailable"})
        return
    try:
        req_obj = json.loads(body.decode("utf-8"))
    except Exception as e:
        _send_json(conn, 400, "Bad Request", {"ok": False, "error": f"invalid_json: {e}"})
        return
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(5.0)
    try:
        sock.connect(webrtc_sock)
        sock.sendall((json.dumps(req_obj) + "\n").encode("utf-8"))
        resp = b""
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            resp += chunk
            if b"\n" in resp:
                break
        resp_obj = json.loads(resp.decode("utf-8").strip())
        _send_json(conn, 200, "OK", resp_obj)
    except Exception as e:
        _send_json(conn, 502, "Bad Gateway", {"ok": False, "error": f"webrtc_signaling_error: {e}"})
    finally:
        sock.close()


def handle_live_mjpeg(conn: socket.socket, query: dict) -> None:
    """Zero-CPU passthrough of the U1 hardware MPP 24.5 fps MJPEG socket with CORS + zero-lag drop."""
    mjpeg_sock = "/tmp/capture-mipi-mjpeg.sock"
    if STATE.camera_paused_by_us or STATE.active_job is not None or not os.path.exists(mjpeg_sock):
        _send_json(
            conn,
            503,
            "Service Unavailable",
            {"ok": False, "error": "live_mjpeg_unavailable", "active_job": STATE.active_job},
        )
        return

    try:
        fps_cap = float(query.get("fps", "0") or "0")
    except Exception:
        fps_cap = 0.0
    frame_interval = (1.0 / fps_cap) if fps_cap > 0.0 else 0.0

    src = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    src.settimeout(4.0)
    try:
        src.connect(mjpeg_sock)
    except OSError as e:
        src.close()
        _send_json(conn, 503, "Service Unavailable", {"ok": False, "error": f"mjpeg_connect_failed: {e}"})
        return

    try:
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 512 * 1024)
        conn.settimeout(6.0)
        hdr = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
            "Cache-Control: no-store, no-cache, must-revalidate\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        conn.sendall(hdr)

        buf = bytearray()
        last_sent = 0.0
        last_sent_sz = 262144
        siocoutq = 0x5411

        while not _SHUTDOWN_EVENT.is_set() and not STATE.camera_paused_by_us:
            try:
                chunk = src.recv(131072)
            except socket.timeout:
                if STATE.camera_paused_by_us:
                    break
                continue
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > 2 * 1024 * 1024:
                buf = buf[-262144:]

            while True:
                start = buf.find(b"\xff\xd8")
                if start == -1:
                    if len(buf) > 1:
                        del buf[:-1]
                    break
                end = buf.find(b"\xff\xd9", start + 2)
                if end == -1:
                    if start > 0:
                        del buf[:start]
                    break
                frame = bytes(buf[start : end + 2])
                del buf[: end + 2]

                now = time.monotonic()
                if frame_interval > 0.0 and (now - last_sent) < frame_interval:
                    continue
                # Zero-lag backpressure: allow up to 2 frames in TCP flight, drop older frames only if congested
                try:
                    outq = struct.unpack("I", fcntl.ioctl(conn.fileno(), siocoutq, b"\x00\x00\x00\x00"))[0]
                    if outq >= max(393216, 2 * last_sent_sz):
                        if last_sent > 0.0 and (now - last_sent) > 8.0:
                            return
                        continue
                except OSError:
                    pass

                part_hdr = (
                    f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(frame)}\r\n\r\n"
                ).encode("ascii")
                conn.sendall(part_hdr)
                conn.sendall(frame)
                conn.sendall(b"\r\n")
                last_sent = now
                last_sent_sz = len(part_hdr) + len(frame) + 2
    except (BrokenPipeError, ConnectionResetError, OSError, TimeoutError):
        pass
    finally:
        try:
            src.close()
        except Exception:
            pass


def handle_stock_jpeg(conn: socket.socket, query: dict) -> None:
    if STATE.camera_paused_by_us or STATE.active_job is not None:
        if _truthy(query.get("allow_cached")) and STATE.last_stock_jpeg:
            _send_response(
                conn,
                200,
                "OK",
                "image/jpeg",
                STATE.last_stock_jpeg,
                {"X-AstroScan-Cached": "1"},
            )
            return
        _send_json(
            conn,
            409,
            "Conflict",
            {"ok": False, "error": "busy", "active_job": STATE.active_job, "message": "Camera owned by active capture"},
        )
        return
    jpg = fetch_stock_jpeg(
        timeout=3.0,
        wait_for_ae=_truthy(query.get("wait_ae", False)),
        last_restore_mono=STATE.last_restore_mono,
    )
    if not jpg:
        _send_json(conn, 503, "Service Unavailable", {"ok": False, "error": "live_camera_unavailable"})
        return
    STATE.last_stock_jpeg = jpg
    _send_response(conn, 200, "OK", "image/jpeg", jpg)


def _merge_params(query: dict, body: bytes) -> dict:
    params = {}
    if body:
        try:
            parsed = json.loads(body.decode("utf-8"))
            if isinstance(parsed, dict):
                params.update(parsed)
        except Exception as e:
            raise ValueError(f"Invalid JSON body: {e}") from e
    for k, v in query.items():
        if k not in params:
            params[k] = v
    return params


def _prepare_led_if_needed(mr: dict, target_led: float | None, settle_s: float = 0.45) -> float:
    led_prev = float(mr.get("cavity_led", 1.0))
    STATE.saved_led = led_prev
    STATE.led_modified = False
    if target_led is not None and abs(led_prev - target_led) > 0.005:
        set_cavity_led(target_led, settle_s=settle_s)
        STATE.led_modified = True
    return led_prev


def handle_capture_live_quick(conn: socket.socket, params: dict) -> None:
    frames = int(params.get("frames", 4))
    if frames < 1 or frames > 16:
        _send_json(conn, 400, "Bad Request", {"ok": False, "error": "invalid_frames", "message": "frames must be 1..16"})
        return
    exp_rows = int(params.get("exp_rows", EXP_100MS_ROWS))
    vblank = _auto_vblank(exp_rows, params.get("vblank"))
    gain = int(params.get("gain", BASE_GAIN))
    skip = int(params.get("skip", 3))
    include_stock = _truthy(params.get("include_stock_jpeg", True))
    include_sat = _truthy(params.get("include_sat_map", False))
    sim_print = _truthy(params.get("simulate_printing", False))
    led_white = params.get("led_white", None)

    if not STATE.lock.acquire(blocking=False):
        _send_json(conn, 409, "Conflict", {"ok": False, "error": "busy", "active_job": STATE.active_job})
        return

    t0 = time.monotonic()
    STATE.active_job = "live_quick"
    raw_path = os.path.join(TMP_DIR, "live_quick.raw")
    writer = ChunkedWriter(conn)
    conn.settimeout(60.0)
    try:
        mr = moonraker_query(timeout=4.0)
        eff_state = "printing" if sim_print else mr["print_state"]
        # ZERO Z motion! Safe mid-print!
        # Save & restore cavity_led: if printing, never alter LED unless explicitly asked;
        # if idle and led_white specified (or <0.99? wait: boost to 1.0 if led_white is explicit,
        # or test save/restore safely by setting 1.0 when idle unless preserve_led=True!)
        preserve_led = _truthy(params.get("preserve_led", False))
        target_led = None
        if led_white is not None:
            target_led = float(led_white)
        elif not preserve_led and eff_state not in ("printing", "paused"):
            target_led = 1.0

        led_prev = _prepare_led_if_needed(mr, target_led, settle_s=0.35)
        stock_b64 = ""
        if include_stock:
            jpg = fetch_stock_jpeg(
                timeout=2.5,
                wait_for_ae=True,
                last_restore_mono=STATE.last_restore_mono,
            )
            if jpg:
                STATE.last_stock_jpeg = jpg
                stock_b64 = base64.b64encode(jpg).decode("ascii")

        log_event("CAPTURE_START", mode="live_quick", frames=frames, exp_rows=exp_rows, z_mm=mr["z_mm"])
        pause_live_camera_for_raw()

        writer.send_stream_headers()
        writer.write_json_record(
            {
                "type": "meta",
                "mode": "live_quick",
                "width": RAW_W,
                "height": RAW_H,
                "bayer": "GRBG",
                "n_frames": frames,
                "exp_rows": exp_rows,
                "vblank": vblank,
                "gain": gain,
                "z_mm": mr["z_mm"],
                "led_prev": led_prev,
                "print_state": eff_state,
                "stock_jpeg_b64": stock_b64,
            }
        )

        capture_raw_to_disk(raw_path, vblank, exp_rows, gain, skip, frames, conn)
        stats = stream_accumulated_burst(
            raw_path,
            frames,
            writer,
            frame_meta={
                "name": "sum_raw",
                "sat_name": "sat_raw",
                "exp_rows": exp_rows,
                "vblank": vblank,
                "gain": gain,
            },
            include_sat_map=include_sat,
        )
        if os.path.exists(raw_path):
            os.unlink(raw_path)

        elapsed = round(time.monotonic() - t0, 3)
        writer.write_json_record(
            {
                "type": "done",
                "ok": True,
                "mode": "live_quick",
                "sat_pixels_total": stats["sat_pixels_total"],
                "sat_frac": stats["sat_frac"],
                "elapsed_s": elapsed,
                "rss_mb": get_rss_mb(),
            }
        )
        writer.finish()
        log_event("CAPTURE_DONE", mode="live_quick", elapsed_s=elapsed, rss_mb=get_rss_mb())
    except ClientAbortError as e:
        log_event("CAPTURE_ABORTED", mode="live_quick", err=repr(str(e)))
    except Exception as e:
        log_event("CAPTURE_ERROR", mode="live_quick", err=repr(str(e)))
        if writer.headers_sent:
            try:
                writer.write_json_record({"type": "error", "ok": False, "error": str(e)})
                writer.finish()
            except Exception:
                pass
        else:
            _send_json(conn, 500, "Internal Server Error", {"ok": False, "error": str(e)})
    finally:
        STATE.restore_camera_and_led(reason="live_quick_finally")
        STATE.active_job = None
        STATE.lock.release()


def handle_capture_live_hdr(conn: socket.socket, params: dict) -> None:
    frames_100 = int(params.get("frames_100", 8))
    frames_400 = int(params.get("frames_400", 4))
    if not (1 <= frames_100 <= 32 and 1 <= frames_400 <= 16):
        _send_json(conn, 400, "Bad Request", {"ok": False, "error": "invalid_frame_counts"})
        return
    exp_100 = int(params.get("exp_100_rows", EXP_100MS_ROWS))
    vb_100 = _auto_vblank(exp_100, params.get("vblank_100"))
    exp_400 = int(params.get("exp_400_rows", EXP_400MS_ROWS))
    vb_400 = _auto_vblank(exp_400, params.get("vblank_400"))
    gain = int(params.get("gain", BASE_GAIN))
    skip = int(params.get("skip", 3))
    include_stock = _truthy(params.get("include_stock_jpeg", True))
    include_sat = _truthy(params.get("include_sat_maps", True))
    sim_print = _truthy(params.get("simulate_printing", False))
    preserve_led = _truthy(params.get("preserve_led", False))

    if not STATE.lock.acquire(blocking=False):
        _send_json(conn, 409, "Conflict", {"ok": False, "error": "busy", "active_job": STATE.active_job})
        return

    t0 = time.monotonic()
    STATE.active_job = "live_hdr"
    raw_path = os.path.join(TMP_DIR, "live_hdr.raw")
    writer = ChunkedWriter(conn)
    conn.settimeout(90.0)
    try:
        mr = moonraker_query(timeout=4.0)
        eff_state = "printing" if sim_print else mr["print_state"]
        target_led = None if (preserve_led or eff_state in ("printing", "paused")) else 1.0
        led_prev = _prepare_led_if_needed(mr, target_led, settle_s=0.35)

        stock_b64 = ""
        if include_stock:
            jpg = fetch_stock_jpeg(
                timeout=2.5,
                wait_for_ae=True,
                last_restore_mono=STATE.last_restore_mono,
            )
            if jpg:
                STATE.last_stock_jpeg = jpg
                stock_b64 = base64.b64encode(jpg).decode("ascii")

        log_event("CAPTURE_START", mode="live_hdr", f100=frames_100, f400=frames_400, z_mm=mr["z_mm"])
        pause_live_camera_for_raw()

        writer.send_stream_headers()
        writer.write_json_record(
            {
                "type": "meta",
                "mode": "live_hdr",
                "width": RAW_W,
                "height": RAW_H,
                "bayer": "GRBG",
                "frames_100": frames_100,
                "frames_400": frames_400,
                "exp_100_rows": exp_100,
                "vblank_100": vb_100,
                "exp_400_rows": exp_400,
                "vblank_400": vb_400,
                "gain": gain,
                "z_mm": mr["z_mm"],
                "led_prev": led_prev,
                "print_state": eff_state,
                "stock_jpeg_b64": stock_b64,
            }
        )

        # 100ms burst
        writer.write_json_record({"type": "progress", "stage": "capturing_100ms", "pct": 15})
        capture_raw_to_disk(raw_path, vb_100, exp_100, gain, skip, frames_100, conn)
        st100 = stream_accumulated_burst(
            raw_path,
            frames_100,
            writer,
            frame_meta={
                "name": "sum_100ms",
                "sat_name": "sat_100ms",
                "exp_rows": exp_100,
                "vblank": vb_100,
                "gain": gain,
            },
            include_sat_map=include_sat,
        )
        if os.path.exists(raw_path):
            os.unlink(raw_path)

        # 400ms burst (with 3-frame skip after exposure switch)
        writer.write_json_record({"type": "progress", "stage": "capturing_400ms", "pct": 60})
        capture_raw_to_disk(raw_path, vb_400, exp_400, gain, max(3, skip), frames_400, conn)
        st400 = stream_accumulated_burst(
            raw_path,
            frames_400,
            writer,
            frame_meta={
                "name": "sum_400ms",
                "sat_name": "sat_400ms",
                "exp_rows": exp_400,
                "vblank": vb_400,
                "gain": gain,
            },
            include_sat_map=include_sat,
        )
        if os.path.exists(raw_path):
            os.unlink(raw_path)

        elapsed = round(time.monotonic() - t0, 3)
        writer.write_json_record(
            {
                "type": "done",
                "ok": True,
                "mode": "live_hdr",
                "sat_pixels_100": st100["sat_pixels_total"],
                "sat_frac_100": st100["sat_frac"],
                "sat_pixels_400": st400["sat_pixels_total"],
                "sat_frac_400": st400["sat_frac"],
                "elapsed_s": elapsed,
                "rss_mb": get_rss_mb(),
            }
        )
        writer.finish()
        log_event("CAPTURE_DONE", mode="live_hdr", elapsed_s=elapsed, rss_mb=get_rss_mb())
    except ClientAbortError as e:
        log_event("CAPTURE_ABORTED", mode="live_hdr", err=repr(str(e)))
    except Exception as e:
        log_event("CAPTURE_ERROR", mode="live_hdr", err=repr(str(e)))
        if writer.headers_sent:
            try:
                writer.write_json_record({"type": "error", "ok": False, "error": str(e)})
                writer.finish()
            except Exception:
                pass
        else:
            _send_json(conn, 500, "Internal Server Error", {"ok": False, "error": str(e)})
    finally:
        STATE.restore_camera_and_led(reason="live_hdr_finally")
        STATE.active_job = None
        STATE.lock.release()


def handle_capture_studio_astro(conn: socket.socket, params: dict) -> None:
    n_levels = int(params.get("n_levels", 12))
    step_mm = float(params.get("step_mm", 0.0400))
    preload_mm = float(params.get("preload_mm", 0.80))
    frames_100 = int(params.get("frames_100", 6))
    frames_400 = int(params.get("frames_400", 3))
    exp_100 = int(params.get("exp_100_rows", EXP_100MS_ROWS))
    vb_100 = _auto_vblank(exp_100, params.get("vblank_100"))
    exp_400 = int(params.get("exp_400_rows", EXP_400MS_ROWS))
    vb_400 = _auto_vblank(exp_400, params.get("vblank_400"))
    gain = int(params.get("gain", BASE_GAIN))
    skip = int(params.get("skip", 3))
    feed_mm_min = float(params.get("feed_mm_min", 240.0))
    settle_s = float(params.get("settle_s", 0.18))
    include_stock = _truthy(params.get("include_stock_jpeg", True))
    include_l0_raw2 = _truthy(params.get("include_level0_raw2", False))
    include_sat = _truthy(params.get("include_sat_maps", False))
    sim_print = _truthy(params.get("simulate_printing", False))

    if not (1 <= n_levels <= 32) or step_mm < 0.0 or preload_mm < 0.0:
        _send_json(conn, 400, "Bad Request", {"ok": False, "error": "invalid_z_params"})
        return
    if not (1 <= frames_100 <= 32 and 0 <= frames_400 <= 16):
        _send_json(conn, 400, "Bad Request", {"ok": False, "error": "invalid_frame_counts"})
        return

    # Pre-flight safety check BEFORE acquiring camera!
    mr = moonraker_query(timeout=4.0)
    eff_state = "printing" if sim_print else mr["print_state"]
    if eff_state in ("printing", "paused"):
        _send_json(
            conn,
            409,
            "Conflict",
            {
                "ok": False,
                "error": "printer_busy_printing",
                "print_state": eff_state,
                "message": "studio_astro requires IDLE printer state (Z motion blocked while printing)",
            },
        )
        return
    if not mr["moonraker_ok"]:
        _send_json(conn, 503, "Service Unavailable", {"ok": False, "error": "moonraker_unreachable"})
        return

    z_init = float(mr["z_mm"])
    total_drop = preload_mm + (n_levels - 1) * step_mm
    z_final = round(z_init + total_drop, 4)
    if z_init < Z_MIN_SAFE_MM or z_final >= Z_MAX_SAFE_MM:
        _send_json(
            conn,
            409,
            "Conflict",
            {
                "ok": False,
                "error": "z_out_of_bounds",
                "z_mm": z_init,
                "total_drop_mm": round(total_drop, 4),
                "z_final_mm": z_final,
                "z_max_mm": Z_MAX_SAFE_MM,
                "message": f"Planned Z drop {z_init:.2f} -> {z_final:.2f} mm exceeds safe limit {Z_MAX_SAFE_MM} mm",
            },
        )
        return

    if not STATE.lock.acquire(blocking=False):
        _send_json(conn, 409, "Conflict", {"ok": False, "error": "busy", "active_job": STATE.active_job})
        return

    t0 = time.monotonic()
    STATE.active_job = "studio_astro"
    raw_path = os.path.join(TMP_DIR, "studio_level.raw")
    writer = ChunkedWriter(conn)
    conn.settimeout(300.0)
    try:
        # Re-check printer state under lock
        mr = moonraker_query(timeout=4.0)
        if sim_print or mr["print_state"] in ("printing", "paused"):
            _send_json(conn, 409, "Conflict", {"ok": False, "error": "printer_busy_printing"})
            return

        led_prev = _prepare_led_if_needed(mr, 1.0, settle_s=0.45)

        # Monotonic downward backlash preload (ZERO XY, NEVER G28)
        z0 = round(z_init + preload_mm, 4)
        if preload_mm > 0.0:
            z0_rep = move_z_down_safe(z0, feed_mm_min=feed_mm_min, settle_s=max(0.25, settle_s))
        else:
            z0_rep = z_init
        z_levels = [round(z0 + k * step_mm, 4) for k in range(n_levels)]

        # Grab apples-to-apples stock JPEG at z0 BEFORE stopping live cam
        stock_b64 = ""
        if include_stock:
            jpg = fetch_stock_jpeg(
                timeout=2.5,
                wait_for_ae=True,
                last_restore_mono=STATE.last_restore_mono,
            )
            if jpg:
                STATE.last_stock_jpeg = jpg
                stock_b64 = base64.b64encode(jpg).decode("ascii")

        log_event(
            "CAPTURE_START",
            mode="studio_astro",
            n_levels=n_levels,
            z0=z0,
            z_end=z_levels[-1],
            step_mm=step_mm,
        )
        pause_live_camera_for_raw()

        writer.send_stream_headers()
        writer.write_json_record(
            {
                "type": "meta",
                "mode": "studio_astro",
                "width": RAW_W,
                "height": RAW_H,
                "bayer": "GRBG",
                "n_levels": n_levels,
                "step_mm": step_mm,
                "preload_mm": preload_mm,
                "z_initial_mm": z_init,
                "z0_mm": z0,
                "z0_reported_mm": z0_rep,
                "z_levels_mm": z_levels,
                "frames_100": frames_100,
                "frames_400": frames_400,
                "exp_100_rows": exp_100,
                "vblank_100": vb_100,
                "exp_400_rows": exp_400,
                "vblank_400": vb_400,
                "gain": gain,
                "led_prev": led_prev,
                "print_state": mr["print_state"],
                "stock_jpeg_b64": stock_b64,
            }
        )

        reported_z = []
        for k, zk in enumerate(z_levels):
            if not _check_client_alive(conn):
                raise ClientAbortError("Client disconnected between studio_astro levels")
            if k > 0:
                zk_rep = move_z_down_safe(zk, feed_mm_min=feed_mm_min, settle_s=settle_s)
            else:
                zk_rep = z0_rep
            reported_z.append(zk_rep)

            log_event("LEVEL", idx=f"{k+1}/{n_levels}", z_mm=f"{zk:.4f}", rss_mb=get_rss_mb())
            writer.write_json_record(
                {
                    "type": "progress",
                    "level": k,
                    "n_levels": n_levels,
                    "z_mm": zk,
                    "z_reported_mm": zk_rep,
                    "stage": "capturing_level",
                    "pct": round(100.0 * k / max(n_levels, 1), 1),
                }
            )

            # 100ms burst at level k
            capture_raw_to_disk(raw_path, vb_100, exp_100, gain, skip, frames_100, conn)
            st100 = stream_accumulated_burst(
                raw_path,
                frames_100,
                writer,
                frame_meta={
                    "name": "level_100ms",
                    "sat_name": "level_sat_100ms",
                    "level": k,
                    "z_mm": zk,
                    "exp_rows": exp_100,
                    "vblank": vb_100,
                    "gain": gain,
                },
                include_sat_map=include_sat,
            )
            if k == 0 and include_l0_raw2 and frames_100 >= 2:
                for fi in (0, 1):
                    stream_single_raw_frame(
                        raw_path,
                        fi,
                        writer,
                        frame_meta={"name": f"level0_raw{fi}_100ms", "level": 0, "z_mm": zk, "exp_rows": exp_100},
                    )
            if os.path.exists(raw_path):
                os.unlink(raw_path)

            # 400ms burst at level k
            st400 = {"sat_pixels_total": 0, "sat_frac": 0.0}
            if frames_400 > 0:
                capture_raw_to_disk(raw_path, vb_400, exp_400, gain, max(3, skip), frames_400, conn)
                st400 = stream_accumulated_burst(
                    raw_path,
                    frames_400,
                    writer,
                    frame_meta={
                        "name": "level_400ms",
                        "sat_name": "level_sat_400ms",
                        "level": k,
                        "z_mm": zk,
                        "exp_rows": exp_400,
                        "vblank": vb_400,
                        "gain": gain,
                    },
                    include_sat_map=include_sat,
                )
                if k == 0 and include_l0_raw2 and frames_400 >= 2:
                    for fi in (0, 1):
                        stream_single_raw_frame(
                            raw_path,
                            fi,
                            writer,
                            frame_meta={"name": f"level0_raw{fi}_400ms", "level": 0, "z_mm": zk, "exp_rows": exp_400},
                        )
                if os.path.exists(raw_path):
                    os.unlink(raw_path)

            writer.write_json_record(
                {
                    "type": "level_done",
                    "level": k,
                    "n_levels": n_levels,
                    "z_mm": zk,
                    "z_reported_mm": zk_rep,
                    "sat_pixels_100": st100["sat_pixels_total"],
                    "sat_pixels_400": st400["sat_pixels_total"],
                    "pct": round(100.0 * (k + 1) / max(n_levels, 1), 1),
                    "rss_mb": get_rss_mb(),
                }
            )
            malloc_trim()

        elapsed = round(time.monotonic() - t0, 3)
        writer.write_json_record(
            {
                "type": "done",
                "ok": True,
                "mode": "studio_astro",
                "n_levels": n_levels,
                "z_levels_mm": z_levels,
                "z_levels_reported_mm": reported_z,
                "elapsed_s": elapsed,
                "rss_mb": get_rss_mb(),
            }
        )
        writer.finish()
        log_event("CAPTURE_DONE", mode="studio_astro", n_levels=n_levels, elapsed_s=elapsed, rss_mb=get_rss_mb())
    except ClientAbortError as e:
        log_event("CAPTURE_ABORTED", mode="studio_astro", err=repr(str(e)))
    except Exception as e:
        log_event("CAPTURE_ERROR", mode="studio_astro", err=repr(str(e)))
        if writer.headers_sent:
            try:
                writer.write_json_record({"type": "error", "ok": False, "error": str(e)})
                writer.finish()
            except Exception:
                pass
        else:
            _send_json(conn, 500, "Internal Server Error", {"ok": False, "error": str(e)})
    finally:
        STATE.restore_camera_and_led(reason="studio_astro_finally")
        STATE.active_job = None
        STATE.lock.release()


def handle_capture_calibrate(conn: socket.socket, params: dict) -> None:
    kind = str(params.get("kind", "dark")).strip().lower()
    if kind not in ("dark", "focus", "all"):
        _send_json(conn, 400, "Bad Request", {"ok": False, "error": "invalid_kind", "allowed": ["dark", "focus", "all"]})
        return
    dark_f100 = int(params.get("dark_frames_100", 12))
    dark_f400 = int(params.get("dark_frames_400", 8))
    focus_levels = int(params.get("focus_levels", 8))
    focus_step = float(params.get("focus_step_mm", 5.0))
    focus_f100 = int(params.get("focus_frames_100", 2))
    focus_include_frames = _truthy(params.get("focus_include_frames", True))
    sim_print = _truthy(params.get("simulate_printing", False))
    gain = int(params.get("gain", BASE_GAIN))
    skip = int(params.get("skip", 3))

    mr = moonraker_query(timeout=4.0)
    eff_state = "printing" if sim_print else mr["print_state"]
    if eff_state in ("printing", "paused"):
        _send_json(
            conn,
            409,
            "Conflict",
            {
                "ok": False,
                "error": "printer_busy_printing",
                "print_state": eff_state,
                "message": f"calibrate({kind}) requires IDLE printer state",
            },
        )
        return
    if not mr["moonraker_ok"]:
        _send_json(conn, 503, "Service Unavailable", {"ok": False, "error": "moonraker_unreachable"})
        return

    z_init = float(mr["z_mm"])
    if kind in ("focus", "all"):
        if focus_levels < 1 or focus_levels > 24 or focus_step <= 0.0:
            _send_json(conn, 400, "Bad Request", {"ok": False, "error": "invalid_focus_params"})
            return
        z_final = round(z_init + (focus_levels - 1) * focus_step, 4)
        if z_init < Z_MIN_SAFE_MM or z_final >= Z_MAX_SAFE_MM:
            _send_json(
                conn,
                409,
                "Conflict",
                {
                    "ok": False,
                    "error": "z_out_of_bounds",
                    "z_mm": z_init,
                    "z_final_mm": z_final,
                    "z_max_mm": Z_MAX_SAFE_MM,
                },
            )
            return

    if not STATE.lock.acquire(blocking=False):
        _send_json(conn, 409, "Conflict", {"ok": False, "error": "busy", "active_job": STATE.active_job})
        return

    t0 = time.monotonic()
    STATE.active_job = f"calibrate_{kind}"
    raw_path = os.path.join(TMP_DIR, "calibrate.raw")
    writer = ChunkedWriter(conn)
    conn.settimeout(240.0)
    try:
        led_prev = float(mr.get("cavity_led", 1.0))
        STATE.saved_led = led_prev
        STATE.led_modified = False

        log_event("CAPTURE_START", mode=f"calibrate_{kind}", z_mm=z_init)
        pause_live_camera_for_raw()

        writer.send_stream_headers()
        writer.write_json_record(
            {
                "type": "meta",
                "mode": "calibrate",
                "kind": kind,
                "width": RAW_W,
                "height": RAW_H,
                "bayer": "GRBG",
                "z_initial_mm": z_init,
                "led_prev": led_prev,
                "dark_frames_100": dark_f100,
                "dark_frames_400": dark_f400,
                "focus_levels": focus_levels if kind in ("focus", "all") else 0,
                "focus_step_mm": focus_step if kind in ("focus", "all") else 0.0,
            }
        )

        dark_summary = None
        if kind in ("dark", "all"):
            writer.write_json_record({"type": "progress", "stage": "dark_led_off", "pct": 5})
            set_cavity_led(0.0, settle_s=0.8)
            STATE.led_modified = True

            writer.write_json_record({"type": "progress", "stage": "dark_100ms", "pct": 15})
            capture_raw_to_disk(raw_path, VBLANK_100MS, EXP_100MS_ROWS, gain, skip, dark_f100, conn)
            st_d100 = stream_accumulated_burst(
                raw_path,
                dark_f100,
                writer,
                frame_meta={"name": "dark_sum_100ms", "exp_rows": EXP_100MS_ROWS, "vblank": VBLANK_100MS, "gain": gain},
                compute_dark_stats=True,
            )
            if os.path.exists(raw_path):
                os.unlink(raw_path)

            writer.write_json_record({"type": "progress", "stage": "dark_400ms", "pct": 55})
            capture_raw_to_disk(raw_path, VBLANK_400MS, EXP_400MS_ROWS, gain, max(3, skip), dark_f400, conn)
            st_d400 = stream_accumulated_burst(
                raw_path,
                dark_f400,
                writer,
                frame_meta={"name": "dark_sum_400ms", "exp_rows": EXP_400MS_ROWS, "vblank": VBLANK_400MS, "gain": gain},
                compute_dark_stats=True,
            )
            if os.path.exists(raw_path):
                os.unlink(raw_path)

            dark_summary = {
                "mean_100ms_dn": st_d100.get("mean_dn", 0.0),
                "rms_read_noise_100ms_dn": st_d100.get("rms_read_noise_dn", 0.0),
                "hot_pixels_100ms_est": st_d100.get("hot_pixel_count_est", 0),
                "mean_400ms_dn": st_d400.get("mean_dn", 0.0),
                "rms_read_noise_400ms_dn": st_d400.get("rms_read_noise_dn", 0.0),
                "hot_pixels_400ms_est": st_d400.get("hot_pixel_count_est", 0),
            }
            writer.write_json_record({"type": "dark_stats", **dark_summary})
            malloc_trim()

        focus_results = []
        best_focus = None
        if kind in ("focus", "all"):
            set_cavity_led(1.0, settle_s=0.6)
            STATE.led_modified = True

            for k in range(focus_levels):
                if not _check_client_alive(conn):
                    raise ClientAbortError("Client disconnected during focus sweep")
                zk = round(z_init + k * focus_step, 4)
                if k > 0:
                    zk_rep = move_z_down_safe(zk, feed_mm_min=360.0, settle_s=0.22)
                else:
                    zk_rep = z_init
                log_event("FOCUS_LEVEL", idx=f"{k+1}/{focus_levels}", z_mm=f"{zk:.3f}")
                writer.write_json_record(
                    {
                        "type": "progress",
                        "stage": "focus_level",
                        "level": k,
                        "n_levels": focus_levels,
                        "z_mm": zk,
                        "pct": round(100.0 * k / max(focus_levels, 1), 1),
                    }
                )
                capture_raw_to_disk(raw_path, VBLANK_100MS, EXP_100MS_ROWS, gain, skip, focus_f100, conn)
                if focus_include_frames:
                    st_f = stream_accumulated_burst(
                        raw_path,
                        focus_f100,
                        writer,
                        frame_meta={
                            "name": "focus_sum_100ms",
                            "level": k,
                            "z_mm": zk,
                            "exp_rows": EXP_100MS_ROWS,
                            "vblank": VBLANK_100MS,
                            "gain": gain,
                        },
                        compute_tenengrad=True,
                    )
                else:
                    # Compute sharpness without streaming 4.15 MB frame
                    st_f = _compute_tenengrad_only(raw_path, focus_f100)
                if os.path.exists(raw_path):
                    os.unlink(raw_path)

                entry = {
                    "level": k,
                    "z_mm": zk,
                    "z_reported_mm": zk_rep,
                    "tenengrad_full": st_f["tenengrad_full"],
                    "tenengrad_center": st_f["tenengrad_center"],
                    "zones_3x3": st_f["zones_3x3"],
                }
                focus_results.append(entry)
                writer.write_json_record({"type": "focus_level", **entry})
                malloc_trim()

            if focus_results:
                best_focus = max(focus_results, key=lambda r: r["tenengrad_center"])

        elapsed = round(time.monotonic() - t0, 3)
        done_rec = {
            "type": "done",
            "ok": True,
            "mode": "calibrate",
            "kind": kind,
            "elapsed_s": elapsed,
            "rss_mb": get_rss_mb(),
        }
        if dark_summary is not None:
            done_rec["dark_stats"] = dark_summary
        if focus_results:
            done_rec["focus_levels"] = focus_results
            done_rec["best_focus_z_mm"] = best_focus["z_mm"] if best_focus else z_init
            done_rec["best_focus_level"] = best_focus["level"] if best_focus else 0
        writer.write_json_record(done_rec)
        writer.finish()
        log_event("CAPTURE_DONE", mode=f"calibrate_{kind}", elapsed_s=elapsed, rss_mb=get_rss_mb())
    except ClientAbortError as e:
        log_event("CAPTURE_ABORTED", mode=f"calibrate_{kind}", err=repr(str(e)))
    except Exception as e:
        log_event("CAPTURE_ERROR", mode=f"calibrate_{kind}", err=repr(str(e)))
        if writer.headers_sent:
            try:
                writer.write_json_record({"type": "error", "ok": False, "error": str(e)})
                writer.finish()
            except Exception:
                pass
        else:
            _send_json(conn, 500, "Internal Server Error", {"ok": False, "error": str(e)})
    finally:
        STATE.restore_camera_and_led(reason=f"calibrate_{kind}_finally")
        STATE.active_job = None
        STATE.lock.release()


def _compute_tenengrad_only(raw_path: str, n_frames: int) -> dict:
    fd = os.open(raw_path, os.O_RDONLY)
    zone_sum = array.array("d", [0.0] * 9)
    zone_cnt = array.array("Q", [0] * 9)
    center_sum = array.array("d", [0.0])
    center_cnt = array.array("Q", [0])
    try:
        for y0 in range(0, RAW_H, BAND_ROWS):
            rows = min(BAND_ROWS, RAW_H - y0)
            band_px = rows * RAW_W
            band_raw_bytes = rows * RAW_STRIDE
            sum_band = array.array("H", [0]) * band_px
            for f_idx in range(n_frames):
                off = f_idx * RAW_FRAME_BYTES + y0 * RAW_STRIDE
                raw_buf = os.pread(fd, band_raw_bytes, off)
                fadvise_dontneed(fd, off, band_raw_bytes)
                ACCEL.accum_band(raw_buf, rows, sum_band, None, None, SAT_THRESHOLD_DN)
            ACCEL.tenengrad_gr_band(sum_band, rows, y0, n_frames, zone_sum, zone_cnt, center_sum, center_cnt)
    finally:
        os.close(fd)
    tot_s = sum(zone_sum)
    tot_c = sum(zone_cnt)
    return {
        "tenengrad_full": round(tot_s / max(tot_c, 1), 2),
        "tenengrad_center": round(center_sum[0] / max(center_cnt[0], 1), 2),
        "zones_3x3": [round(zone_sum[i] / max(zone_cnt[i], 1), 2) for i in range(9)],
    }


def _write_accumulated_u16_file(raw_path: str, n_frames: int, out_u16_path: str) -> dict:
    """Accumulate BA10 burst in 60-row bands into compact uint16 sum file (< 0.5 MB RAM)."""
    fd_in = os.open(raw_path, os.O_RDONLY)
    fd_out = os.open(out_u16_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    sat_total = 0
    try:
        out_off = 0
        for y0 in range(0, RAW_H, BAND_ROWS):
            rows = min(BAND_ROWS, RAW_H - y0)
            band_px = rows * RAW_W
            band_raw_bytes = rows * RAW_STRIDE
            sum_band = array.array("H", [0]) * band_px
            for f_idx in range(n_frames):
                off = f_idx * RAW_FRAME_BYTES + y0 * RAW_STRIDE
                raw_buf = os.pread(fd_in, band_raw_bytes, off)
                fadvise_dontneed(fd_in, off, band_raw_bytes)
                sat_total += ACCEL.accum_band(raw_buf, rows, sum_band, None, None, SAT_THRESHOLD_DN)
            raw_u16 = memoryview(sum_band).cast("B")
            os.pwrite(fd_out, raw_u16, out_off)
            fadvise_dontneed(fd_out, out_off, len(raw_u16))
            out_off += len(raw_u16)
    finally:
        os.close(fd_in)
        os.close(fd_out)
    return {
        "sat_pixels_total": int(sat_total),
        "sat_frac": round(float(sat_total) / float(max(n_frames, 1) * RAW_W * RAW_H), 6),
    }


def _normalize_standalone_roi(roi_val, for_studio: bool = False, cg_lim_mb: float = 0.0) -> list | None:
    """Validate/even-align [y0, y1, x0, x1] and enforce cgroup-safe studio ROI budget."""
    if roi_val is None and not for_studio:
        return None
    if isinstance(roi_val, (list, tuple)) and len(roi_val) == 4:
        try:
            y0, y1, x0, x1 = [int(round(float(v))) for v in roi_val]
        except Exception:
            y0, y1, x0, x1 = 300, 560, 780, 1040
    else:
        # Sensible center-bed ROI for standalone RK3562 4x-V Studio when user did not box an ROI
        y0, y1, x0, x1 = 300, 560, 780, 1040

    y0 = max(0, min(RAW_H - 32, (y0 // 2) * 2))
    x0 = max(0, min(RAW_W - 32, (x0 // 2) * 2))
    y1 = max(y0 + 32, min(RAW_H, ((y1 + 1) // 2) * 2))
    x1 = max(x0 + 32, min(RAW_W, ((x1 + 1) // 2) * 2))

    if for_studio:
        # Keep daemon (~11 MB) + astroscan_u1_arm64 (~166 B/px) comfortably inside cgroup!
        max_px = 65536 if (0.0 < cg_lim_mb <= 26.0) else 102400
        h = y1 - y0
        w = x1 - x0
        if h * w > max_px:
            scale = math.sqrt(float(max_px) / float(h * w))
            nh = max(32, (int(h * scale) // 2) * 2)
            nw = max(32, (int(w * scale) // 2) * 2)
            cy = (y0 + y1) // 2
            cx = (x0 + x1) // 2
            y0 = max(0, min(RAW_H - nh, ((cy - nh // 2) // 2) * 2))
            x0 = max(0, min(RAW_W - nw, ((cx - nw // 2) // 2) * 2))
            y1 = y0 + nh
            x1 = x0 + nw
    return [y0, y1, x0, x1]


def handle_render_standalone(conn: socket.socket, params: dict) -> None:
    """100% On-Printer Native FTLC ARM64 C render (`POST /render/standalone`).

    Captures RAW burst(s) directly to `/userdata/.astroscan_tmp/standalone/`,
    immediately restores the live camera stream, runs `astroscan_u1_arm64` at
    nice 19 / idle I/O to produce PNGs + `metrics.json` in `/userdata/astroscan/latest/`,
    and returns JSON pointing at `/latest/*.png`. Zero PC / zero browser GPU needed!
    """
    cli_path = _resolve_standalone_cli()
    if not (os.path.isfile(cli_path) and os.access(cli_path, os.X_OK)):
        _send_json(
            conn,
            501,
            "Not Implemented",
            {"ok": False, "error": "standalone_cli_missing", "path": cli_path},
        )
        return

    mode = str(params.get("mode", "live_hdr")).strip().lower()
    if mode not in ("live_quick", "live_hdr", "studio_astro"):
        _send_json(
            conn,
            400,
            "Bad Request",
            {"ok": False, "error": "invalid_mode", "allowed": ["live_quick", "live_hdr", "studio_astro"]},
        )
        return

    frames = int(params.get("frames", 4))
    frames_100 = int(params.get("frames_100", 6 if mode == "studio_astro" else 8))
    frames_400 = int(params.get("frames_400", 3 if mode == "studio_astro" else 4))
    n_levels = int(params.get("n_levels", 12))
    step_mm = float(params.get("step_mm", 0.0400))
    preload_mm = float(params.get("preload_mm", 0.80))
    iters = int(params.get("iters", 14))
    gain = int(params.get("gain", BASE_GAIN))
    skip = int(params.get("skip", 3))
    feed_mm_min = float(params.get("feed_mm_min", 240.0))
    settle_s = float(params.get("settle_s", 0.18))
    sim_print = _truthy(params.get("simulate_printing", False))
    preserve_led = _truthy(params.get("preserve_led", False))

    if not (1 <= frames <= 16 and 1 <= frames_100 <= 32 and 1 <= frames_400 <= 16):
        _send_json(conn, 400, "Bad Request", {"ok": False, "error": "invalid_frame_counts"})
        return
    if mode == "studio_astro" and (not (2 <= n_levels <= 24) or step_mm <= 0.0 or preload_mm < 0.0):
        _send_json(conn, 400, "Bad Request", {"ok": False, "error": "invalid_z_params"})
        return

    mr = moonraker_query(timeout=4.0)
    eff_state = "printing" if sim_print else mr["print_state"]
    if mode == "studio_astro":
        if eff_state in ("printing", "paused"):
            _send_json(
                conn,
                409,
                "Conflict",
                {
                    "ok": False,
                    "error": "printer_busy_printing",
                    "print_state": eff_state,
                    "message": "studio_astro requires IDLE printer state (Z motion blocked while printing)",
                },
            )
            return
        if not mr["moonraker_ok"]:
            _send_json(conn, 503, "Service Unavailable", {"ok": False, "error": "moonraker_unreachable"})
            return
        z_init = float(mr["z_mm"])
        total_drop = preload_mm + (n_levels - 1) * step_mm
        z_final = round(z_init + total_drop, 4)
        if z_init < Z_MIN_SAFE_MM or z_final >= Z_MAX_SAFE_MM:
            _send_json(
                conn,
                409,
                "Conflict",
                {
                    "ok": False,
                    "error": "z_out_of_bounds",
                    "z_mm": z_init,
                    "z_final_mm": z_final,
                    "z_max_mm": Z_MAX_SAFE_MM,
                },
            )
            return

    if not STATE.lock.acquire(blocking=False):
        _send_json(conn, 409, "Conflict", {"ok": False, "error": "busy", "active_job": STATE.active_job})
        return

    _, _, cg_lim_mb = get_cgroup_info()
    roi = _normalize_standalone_roi(params.get("roi"), for_studio=(mode == "studio_astro"), cg_lim_mb=cg_lim_mb)

    t0 = time.monotonic()
    STATE.active_job = f"standalone_{mode}"
    stage_dir = os.path.join(TMP_DIR, "standalone")
    raw_path = os.path.join(stage_dir, "capture.raw")
    conn.settimeout(360.0)
    try:
        shutil.rmtree(stage_dir, ignore_errors=True)
        os.makedirs(stage_dir, exist_ok=True)
        os.makedirs(LATEST_DIR, exist_ok=True)

        mr = moonraker_query(timeout=4.0)
        eff_state = "printing" if sim_print else mr["print_state"]
        if mode == "studio_astro" and eff_state in ("printing", "paused"):
            _send_json(conn, 409, "Conflict", {"ok": False, "error": "printer_busy_printing"})
            return

        target_led = None if (preserve_led or eff_state in ("printing", "paused")) else 1.0
        _prepare_led_if_needed(mr, target_led, settle_s=0.40)

        z_levels = []
        if mode == "studio_astro":
            z_init = float(mr["z_mm"])
            z0 = round(z_init + preload_mm, 4)
            if preload_mm > 0.0:
                move_z_down_safe(z0, feed_mm_min=feed_mm_min, settle_s=max(0.25, settle_s))
            z_levels = [round(z0 + k * step_mm, 4) for k in range(n_levels)]

        # Capture matching stock JPEG BEFORE pausing camera
        stock_saved = False
        jpg = fetch_stock_jpeg(timeout=2.5, wait_for_ae=True, last_restore_mono=STATE.last_restore_mono)
        if jpg:
            STATE.last_stock_jpeg = jpg
            with open(os.path.join(LATEST_DIR, "stock_before.jpg"), "wb") as sf:
                sf.write(jpg)
            stock_saved = True

        log_event("STANDALONE_CAPTURE_START", mode=mode, roi=roi, n_levels=(n_levels if mode == "studio_astro" else 1))
        pause_live_camera_for_raw()

        if mode == "live_quick":
            capture_raw_to_disk(raw_path, VBLANK_100MS, EXP_100MS_ROWS, gain, skip, frames, conn)
            p100 = os.path.join(stage_dir, "sum_100.bin")
            _write_accumulated_u16_file(raw_path, frames, p100)
            if os.path.exists(raw_path):
                os.unlink(raw_path)
        elif mode == "live_hdr":
            capture_raw_to_disk(raw_path, VBLANK_100MS, EXP_100MS_ROWS, gain, skip, frames_100, conn)
            p100 = os.path.join(stage_dir, "sum_100.bin")
            _write_accumulated_u16_file(raw_path, frames_100, p100)
            if os.path.exists(raw_path):
                os.unlink(raw_path)

            capture_raw_to_disk(raw_path, VBLANK_400MS, EXP_400MS_ROWS, gain, max(3, skip), frames_400, conn)
            p400 = os.path.join(stage_dir, "sum_400.bin")
            _write_accumulated_u16_file(raw_path, frames_400, p400)
            if os.path.exists(raw_path):
                os.unlink(raw_path)
        else:
            for k, zk in enumerate(z_levels):
                if k > 0:
                    move_z_down_safe(zk, feed_mm_min=feed_mm_min, settle_s=settle_s)
                capture_raw_to_disk(raw_path, VBLANK_100MS, EXP_100MS_ROWS, gain, skip, frames_100, conn)
                _write_accumulated_u16_file(raw_path, frames_100, os.path.join(stage_dir, f"level_{k}_100.bin"))
                if os.path.exists(raw_path):
                    os.unlink(raw_path)

                capture_raw_to_disk(raw_path, VBLANK_400MS, EXP_400MS_ROWS, gain, max(3, skip), frames_400, conn)
                _write_accumulated_u16_file(raw_path, frames_400, os.path.join(stage_dir, f"level_{k}_400.bin"))
                if os.path.exists(raw_path):
                    os.unlink(raw_path)
                malloc_trim()
            with open(os.path.join(stage_dir, "z_levels.txt"), "w", encoding="utf-8") as zf:
                for zk in z_levels:
                    zf.write(f"{zk:.5f}\n")

        t_cap = time.monotonic()
        # Restore live camera IMMEDIATELY before running on-printer C render!
        STATE.restore_camera_and_led(reason=f"standalone_{mode}_pre_render")
        malloc_trim()

        # Remove stale output images from previous standalone runs
        for stale in ("latest.png", "blue_xray.png", "red_skin.png", "log_br.png", "wisp_sigma.png", "metrics.json"):
            sp = os.path.join(LATEST_DIR, stale)
            if os.path.exists(sp):
                try:
                    os.unlink(sp)
                except OSError:
                    pass

        iq_arg = IQ_JSON_PATH if os.path.isfile(IQ_JSON_PATH) else "none"
        roi_args = [str(v) for v in roi] if roi is not None else []
        if mode == "live_quick":
            cmd = [cli_path, "quick", os.path.join(stage_dir, "sum_100.bin"), str(frames), iq_arg, os.path.join(LATEST_DIR, "latest.png")] + roi_args
        elif mode == "live_hdr":
            cmd = [
                cli_path, "hdr",
                os.path.join(stage_dir, "sum_100.bin"), str(frames_100),
                os.path.join(stage_dir, "sum_400.bin"), str(frames_400),
                iq_arg, LATEST_DIR,
            ] + roi_args
        else:
            cmd = [
                cli_path, "studio",
                stage_dir, str(n_levels), str(frames_100), str(frames_400),
                iq_arg, LATEST_DIR,
                str(roi[0]), str(roi[1]), str(roi[2]), str(roi[3]),
                "--iters", str(iters),
                "--zstep", f"{step_mm:.5f}",
            ]

        env = dict(os.environ)
        env["ASTRO_LOG_MEM"] = "1"
        log_event("STANDALONE_RENDER_START", mode=mode, roi=roi, rss_mb=get_rss_mb())
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=240)
        if proc.returncode != 0:
            err_msg = proc.stderr.decode("utf-8", errors="replace")[-400:]
            raise RuntimeError(f"astroscan_u1_arm64 exited {proc.returncode}: {err_msg}")

        cli_vmhwm_mb = None
        for line in proc.stderr.decode("utf-8", errors="replace").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    cli_vmhwm_mb = round(int(parts[1]) / 1024.0, 2)

        t_end = time.monotonic()
        cap_s = round(t_cap - t0, 3)
        ren_s = round(t_end - t_cap, 3)
        tot_s = round(t_end - t0, 3)

        metrics = {}
        metrics_path = os.path.join(LATEST_DIR, "metrics.json")
        if os.path.isfile(metrics_path):
            try:
                with open(metrics_path, "r", encoding="utf-8") as mf:
                    metrics = json.load(mf)
            except Exception:
                metrics = {}

        metrics.update(
            {
                "mode": mode,
                "backend": "on_printer_c",
                "device": "Snapmaker U1 RK3562 (FTLC ARM64 C)",
                "roi": roi,
                "capture_s": cap_s,
                "render_s": ren_s,
                "solve_time_ms": round(ren_s * 1000.0, 1),
                "cli_vmhwm_mb": cli_vmhwm_mb,
                "daemon_rss_mb": get_rss_mb(),
                "timing_s": {"capture_s": cap_s, "render_s": ren_s, "total_s": tot_s},
            }
        )

        ts_q = int(time.time() * 1000)
        layer_files = [
            ("champion_rgb", "latest.png"),
            ("spectral_blue_xray", "blue_xray.png"),
            ("spectral_red_skin", "red_skin.png"),
            ("spectral_log_br", "log_br.png"),
            ("wisp_sigma_map", "wisp_sigma.png"),
        ]
        urls = {}
        for key, fname in layer_files:
            if os.path.isfile(os.path.join(LATEST_DIR, fname)):
                urls[key] = f"/latest/{fname}?t={ts_q}"
        if stock_saved:
            urls["stock_before"] = f"/latest/stock_before.jpg?t={ts_q}"

        log_event(
            "STANDALONE_DONE",
            mode=mode,
            capture_s=cap_s,
            render_s=ren_s,
            cli_vmhwm_mb=cli_vmhwm_mb,
            rss_mb=get_rss_mb(),
        )
        _send_json(
            conn,
            200,
            "OK",
            {
                "ok": True,
                "mode": mode,
                "roi": roi,
                "elapsed_s": tot_s,
                "capture_s": cap_s,
                "render_s": ren_s,
                "cli_vmhwm_mb": cli_vmhwm_mb,
                "rss_mb": get_rss_mb(),
                "urls": urls,
                "metrics_url": f"/latest/metrics.json?t={ts_q}" if os.path.isfile(metrics_path) else None,
                "metrics": metrics,
            },
        )
    except Exception as e:
        log_event("STANDALONE_ERROR", mode=mode, err=repr(str(e)))
        _send_json(conn, 500, "Internal Server Error", {"ok": False, "error": str(e)})
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
        if STATE.camera_paused_by_us or STATE.led_modified or STATE.active_proc is not None:
            STATE.restore_camera_and_led(reason=f"standalone_{mode}_finally")
        malloc_trim()
        STATE.active_job = None
        STATE.lock.release()


def _read_exact_from_pipe(stream, n_bytes: int) -> bytes | None:
    """Read exactly n_bytes from a subprocess stdout pipe without extra copies."""
    buf = bytearray()
    while len(buf) < n_bytes:
        chunk = stream.read(n_bytes - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _stream_single_pipe_frame(
    proc_stdout,
    writer: ChunkedWriter,
    frame_meta: dict,
    conn: socket.socket,
) -> bool:
    """Read one BA10 frame from v4l2-ctl stdout in 60-row bands and stream uint16 directly (< 0.4 MB RAM)."""
    hdr = dict(frame_meta)
    hdr.setdefault("type", "frame")
    hdr["dtype"] = "uint16"
    hdr["shape"] = [RAW_H, RAW_W]
    hdr["n_frames"] = 1

    # Peek first band BEFORE emitting frame header so clean EOF ends stream without corrupt record
    first_rows = min(BAND_ROWS, RAW_H)
    first_raw = _read_exact_from_pipe(proc_stdout, first_rows * RAW_STRIDE)
    if first_raw is None:
        return False

    writer.write_record_header(hdr, bin_bytes=U16_FRAME_BYTES)
    out_u16 = array.array("H", [0]) * (BAND_ROWS * RAW_W)

    for y0 in range(0, RAW_H, BAND_ROWS):
        rows = min(BAND_ROWS, RAW_H - y0)
        if y0 == 0:
            raw_buf = first_raw
        else:
            raw_buf = _read_exact_from_pipe(proc_stdout, rows * RAW_STRIDE)
            if raw_buf is None:
                return False
        if rows != BAND_ROWS:
            out_u16 = array.array("H", [0]) * (rows * RAW_W)
        ACCEL.unpack_band(raw_buf, rows, out_u16)
        writer.write_chunk(memoryview(out_u16).cast("B"))
    return True


def handle_stream_live_raw(conn: socket.socket, params: dict) -> None:
    """Continuous Zero-Disk Live 10-bit RAW (`single`) or 15-Stop Dual-Exposure HDR (`hdr`) stream.

    SAFE MID-PRINT: Zero XY moves, zero Z moves, zero disk writes, zero `/dev/shm`.
    Streams `application/x-astroscan-stream` frames until client disconnects, then
    immediately terminates `v4l2-ctl` and restores stock `rkaiq_3A` + `S99v4l2-mpp-mipi`.
    """
    stream_mode = str(params.get("mode", "single")).strip().lower()
    if stream_mode not in ("single", "hdr"):
        _send_json(conn, 400, "Bad Request", {"ok": False, "error": "invalid_mode", "allowed": ["single", "hdr"]})
        return

    exp_single = int(params.get("exp_rows", 2250))  # 66.67ms = exact 300 Hz PWM harmonic (~7-10 fps)
    vb_single = _auto_vblank(exp_single, params.get("vblank"))
    gain_single = int(params.get("gain", 128))
    exp_100 = int(params.get("exp_100_rows", EXP_100MS_ROWS))
    vb_100 = _auto_vblank(exp_100, params.get("vblank_100"))
    exp_400 = int(params.get("exp_400_rows", EXP_400MS_ROWS))
    vb_400 = _auto_vblank(exp_400, params.get("vblank_400"))
    gain_hdr = int(params.get("gain_hdr", BASE_GAIN))
    max_frames = int(params.get("max_frames", 0))  # 0 = stream until client disconnects

    if not STATE.lock.acquire(blocking=False):
        _send_json(conn, 409, "Conflict", {"ok": False, "error": "busy", "active_job": STATE.active_job})
        return

    STATE.active_job = f"live_stream_{stream_mode}"
    writer = ChunkedWriter(conn)
    conn.settimeout(30.0)
    proc = None
    seq = 0
    try:
        log_event("LIVE_RAW_STREAM_START", mode=stream_mode, exp=exp_single if stream_mode == "single" else f"{exp_100}/{exp_400}")
        pause_live_camera_for_raw()

        # Configure V4L2 BA10 format once
        subprocess.run(
            ["v4l2-ctl", "-d", VIDEO_DEV, f"--set-fmt-video=width={RAW_W},height={RAW_H},pixelformat=BA10"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=5,
        )

        writer.send_stream_headers()
        writer.write_json_record(
            {
                "type": "meta",
                "mode": f"live_stream_{stream_mode}",
                "stream_mode": stream_mode,
                "width": RAW_W,
                "height": RAW_H,
                "bayer": "GRBG",
                "exp_rows": exp_single if stream_mode == "single" else exp_100,
                "exp_400_rows": exp_400 if stream_mode == "hdr" else 0,
                "gain": gain_single if stream_mode == "single" else gain_hdr,
            }
        )

        if stream_mode == "single":
            # Single persistent v4l2-ctl pipe -> zero fork-per-frame overhead, zero disk writes!
            subprocess.run(
                [
                    "v4l2-ctl", "-d", SUBDEV_DEV,
                    f"--set-ctrl=vertical_blanking={vb_single},exposure={exp_single},analogue_gain={gain_single}",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5,
            )
            cmd = [
                "v4l2-ctl", "-d", VIDEO_DEV,
                "--stream-mmap=3",
                "--stream-skip=2",
                "--stream-to=-",
            ]
            if max_frames > 0:
                cmd.append(f"--stream-count={max_frames}")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=262144)
            STATE.active_proc = proc
            while not _SHUTDOWN_EVENT.is_set():
                if not _check_client_alive(conn):
                    raise ClientAbortError("Client disconnected from live_raw single stream")
                t_f = time.monotonic()
                ok = _stream_single_pipe_frame(
                    proc.stdout,
                    writer,
                    {
                        "name": "live_raw",
                        "seq": seq,
                        "exp_rows": exp_single,
                        "gain": gain_single,
                        "ts": round(t_f, 3),
                    },
                    conn,
                )
                if not ok:
                    break
                seq += 1
                if max_frames > 0 and seq >= max_frames:
                    break
        else:
            # Dual-exposure 100ms + 400ms continuous 15-stop HDR stream (zero disk writes!)
            while not _SHUTDOWN_EVENT.is_set():
                if not _check_client_alive(conn):
                    raise ClientAbortError("Client disconnected from live_raw hdr stream")

                # Short 100ms frame
                subprocess.run(
                    [
                        "v4l2-ctl", "-d", SUBDEV_DEV,
                        f"--set-ctrl=vertical_blanking={vb_100},exposure={exp_100},analogue_gain={gain_hdr}",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                    timeout=5,
                )
                proc = subprocess.Popen(
                    ["v4l2-ctl", "-d", VIDEO_DEV, "--stream-mmap=3", "--stream-skip=2", "--stream-count=1", "--stream-to=-"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=262144,
                )
                STATE.active_proc = proc
                ok100 = _stream_single_pipe_frame(
                    proc.stdout,
                    writer,
                    {"name": "live_hdr_100", "seq": seq, "exp_rows": exp_100, "gain": gain_hdr},
                    conn,
                )
                try:
                    proc.wait(timeout=3)
                except Exception:
                    proc.kill()
                STATE.active_proc = None
                proc = None
                if not ok100:
                    break

                if not _check_client_alive(conn):
                    raise ClientAbortError("Client disconnected mid HDR pair")

                # Long 400ms frame (3-frame skip for clean GC2053 exposure settle)
                subprocess.run(
                    [
                        "v4l2-ctl", "-d", SUBDEV_DEV,
                        f"--set-ctrl=vertical_blanking={vb_400},exposure={exp_400},analogue_gain={gain_hdr}",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                    timeout=5,
                )
                proc = subprocess.Popen(
                    ["v4l2-ctl", "-d", VIDEO_DEV, "--stream-mmap=3", "--stream-skip=3", "--stream-count=1", "--stream-to=-"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=262144,
                )
                STATE.active_proc = proc
                ok400 = _stream_single_pipe_frame(
                    proc.stdout,
                    writer,
                    {"name": "live_hdr_400", "seq": seq, "exp_rows": exp_400, "gain": gain_hdr},
                    conn,
                )
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
                STATE.active_proc = None
                proc = None
                if not ok400:
                    break

                seq += 1
                if max_frames > 0 and seq >= max_frames:
                    break

        writer.write_json_record({"type": "done", "ok": True, "frames": seq, "rss_mb": get_rss_mb()})
        writer.finish()
        log_event("LIVE_RAW_STREAM_DONE", mode=stream_mode, frames=seq, rss_mb=get_rss_mb())
    except (ClientAbortError, BrokenPipeError, ConnectionResetError, OSError) as e:
        log_event("LIVE_RAW_STREAM_STOP", mode=stream_mode, frames=seq, reason=repr(str(e)))
    except Exception as e:
        log_event("LIVE_RAW_STREAM_ERR", mode=stream_mode, frames=seq, err=repr(str(e)))
        if not writer.headers_sent:
            _send_json(conn, 500, "Internal Server Error", {"ok": False, "error": str(e)})
    finally:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        STATE.active_proc = None
        STATE.restore_camera_and_led(reason=f"live_stream_{stream_mode}_finally")
        malloc_trim()
        STATE.active_job = None
        STATE.lock.release()


def handle_led(conn: socket.socket, method: str, params: dict) -> None:
    """Query (`GET /led`) or set (`POST /led` {value: 0.0..1.0}) chamber cavity_led brightness (safe mid-print)."""
    if method == "GET":
        mr = moonraker_query(timeout=3.0)
        _send_json(conn, 200, "OK", {"ok": True, "value": float(mr.get("cavity_led", 1.0))})
        return
    try:
        val = float(params.get("value", 1.0))
    except Exception:
        _send_json(conn, 400, "Bad Request", {"ok": False, "error": "invalid_led_value"})
        return
    val = max(0.0, min(1.0, val))
    try:
        set_cavity_led(val, settle_s=0.05)
        STATE.saved_led = val
        _send_json(conn, 200, "OK", {"ok": True, "value": round(val, 3)})
    except Exception as e:
        _send_json(conn, 500, "Internal Server Error", {"ok": False, "error": str(e)})


def handle_isp_hdr(conn: socket.socket, method: str, params: dict) -> None:
    """Query (`GET /isp_hdr`) or apply preset/toggle (`POST /isp_hdr`) for RK3562 ISP32 Hardware Live HDR."""
    tuner = _resolve_isp_tuner()
    if method == "GET":
        _send_json(
            conn,
            200,
            "OK",
            {
                "ok": True,
                "enabled": _is_isp_hdr_enabled(),
                "preset": _get_isp_preset_name(),
                "presets": ["balanced_hdr", "crisp_macro", "low_glare", "neutral_lab", "stock"],
                "tuner_available": os.path.isfile(tuner),
            },
        )
        return

    if not os.path.isfile(tuner):
        _send_json(conn, 501, "Not Implemented", {"ok": False, "error": "isp_tuner_missing"})
        return
    if not STATE.lock.acquire(blocking=False):
        _send_json(conn, 409, "Conflict", {"ok": False, "error": "busy", "active_job": STATE.active_job})
        return
    STATE.active_job = "isp_hdr_toggle"
    try:
        preset = params.get("preset")
        if preset is not None:
            preset = str(preset).strip().lower()
            if preset not in ("balanced_hdr", "crisp_macro", "low_glare", "neutral_lab", "stock"):
                _send_json(conn, 400, "Bad Request", {"ok": False, "error": "invalid_preset"})
                return
            cmd = ["/usr/bin/python3", tuner, "--preset", preset]
        else:
            enable = _truthy(params.get("enable", True))
            preset = "balanced_hdr" if enable else "stock"
            cmd = ["/usr/bin/python3", tuner, "--apply" if enable else "--revert"]

        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=25)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.decode("utf-8", errors="replace")[-300:])
        STATE.last_restore_mono = time.monotonic()
        _send_json(
            conn,
            200,
            "OK",
            {
                "ok": True,
                "enabled": _is_isp_hdr_enabled(),
                "preset": _get_isp_preset_name(),
                "message": f"Hardware ISP preset '{preset}' applied (15fps, 0% CPU)",
            },
        )
    except Exception as e:
        _send_json(conn, 500, "Internal Server Error", {"ok": False, "error": str(e)})
    finally:
        STATE.active_job = None
        STATE.lock.release()


def _handle_client(conn: socket.socket, _addr) -> None:
    try:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        req = _read_http_request(conn)
        if req is None:
            return
        method, path, query, _headers, body = req
        # Strip trailing slash except root
        if len(path) > 1 and path.endswith("/"):
            path = path[:-1]

        if method == "OPTIONS":
            _send_response(conn, 204, "No Content", "text/plain", b"")
            return

        if method in ("GET", "HEAD") and path in WEB_STATIC_ROUTES:
            handle_web_static(conn, path, head_only=(method == "HEAD"))
            return
        if method in ("GET", "HEAD") and path.startswith("/latest/"):
            handle_latest_file(conn, path[len("/latest/"):], head_only=(method == "HEAD"))
            return
        if method == "GET" and path == "/health":
            handle_health(conn)
            return
        if method == "GET" and path == "/iq_json":
            handle_iq_json(conn)
            return
        if method == "GET" and path == "/stock_jpeg":
            handle_stock_jpeg(conn, query)
            return
        if method == "GET" and path == "/live_mjpeg":
            handle_live_mjpeg(conn, query)
            return
        if method == "POST" and path == "/webrtc":
            handle_webrtc(conn, body)
            return
        if method in ("GET", "POST") and path == "/led":
            try:
                params = _merge_params(query, body)
            except ValueError as e:
                _send_json(conn, 400, "Bad Request", {"ok": False, "error": str(e)})
                return
            handle_led(conn, method, params)
            return
        if method in ("GET", "POST") and path == "/isp_hdr":
            try:
                params = _merge_params(query, body)
            except ValueError as e:
                _send_json(conn, 400, "Bad Request", {"ok": False, "error": str(e)})
                return
            handle_isp_hdr(conn, method, params)
            return
        if method in ("GET", "POST") and path == "/stream/live_raw":
            try:
                params = _merge_params(query, body)
            except ValueError as e:
                _send_json(conn, 400, "Bad Request", {"ok": False, "error": str(e)})
                return
            handle_stream_live_raw(conn, params)
            return

        if method == "POST" and path == "/render/standalone":
            try:
                params = _merge_params(query, body)
            except ValueError as e:
                _send_json(conn, 400, "Bad Request", {"ok": False, "error": str(e)})
                return
            handle_render_standalone(conn, params)
            return

        if method == "POST" and path.startswith("/capture/"):
            try:
                params = _merge_params(query, body)
            except ValueError as e:
                _send_json(conn, 400, "Bad Request", {"ok": False, "error": str(e)})
                return
            if path == "/capture/live_quick":
                handle_capture_live_quick(conn, params)
                return
            if path == "/capture/live_hdr":
                handle_capture_live_hdr(conn, params)
                return
            if path == "/capture/studio_astro":
                handle_capture_studio_astro(conn, params)
                return
            if path == "/capture/calibrate":
                handle_capture_calibrate(conn, params)
                return

        _send_json(conn, 404, "Not Found", {"ok": False, "error": "not_found", "method": method, "path": path})
    except Exception as e:
        log_event("HTTP_HANDLER_ERR", err=repr(str(e)))
        try:
            _send_json(conn, 500, "Internal Server Error", {"ok": False, "error": str(e)})
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Main Entrypoint & Signal Traps
# ---------------------------------------------------------------------------

_SHUTDOWN_EVENT = threading.Event()


def _signal_handler(signum, _frame) -> None:
    log_event("SIGNAL_RECEIVED", signum=signum)
    _SHUTDOWN_EVENT.set()
    if STATE.camera_paused_by_us or STATE.led_modified or STATE.active_proc is not None:
        STATE.restore_camera_and_led(reason=f"signal_{signum}")
    else:
        cleanup_tmp_dir(TMP_DIR)
    os._exit(0)


def parse_args(argv: list) -> tuple:
    bind = "0.0.0.0"
    port = 8290
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--bind", "-b") and i + 1 < len(argv):
            bind = argv[i + 1]
            i += 2
        elif a in ("--port", "-p") and i + 1 < len(argv):
            port = int(argv[i + 1])
            i += 2
        else:
            i += 1
    return bind, port


def main() -> None:
    bind, port = parse_args(sys.argv[1:])
    apply_low_priority()
    os.makedirs(TMP_DIR, exist_ok=True)
    cleanup_tmp_dir(TMP_DIR)

    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_IGN)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((bind, port))
    srv.listen(8)
    srv.settimeout(0.25)

    ionice_str, _, _ = get_ionice_info()
    cg_name, cg_mem, cg_lim = get_cgroup_info()
    malloc_trim()
    log_event(
        "ASTROSCAN_READY",
        bind=f"{bind}:{port}",
        pid=os.getpid(),
        rss_mb=get_rss_mb(),
        nice=os.nice(0),
        ionice=ionice_str,
        cgroup=cg_name,
        cgroup_limit_mb=cg_lim,
        accel=ACCEL.loaded,
    )

    try:
        while not _SHUTDOWN_EVENT.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                if _SHUTDOWN_EVENT.is_set():
                    break
                continue
            t = threading.Thread(target=_handle_client, args=(conn, addr), daemon=True)
            t.start()
    finally:
        srv.close()
        STATE.restore_camera_and_led(reason="server_shutdown")


if __name__ == "__main__":
    main()
