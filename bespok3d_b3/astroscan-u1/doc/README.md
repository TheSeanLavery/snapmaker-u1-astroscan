# U1 AstroScan (`astroscan-u1`)

Lightweight on-printer **10-bit Linear RAW Bayer (`SGRBG10` / `BA10`)** capture agent for Snapmaker U1.

## Highlights
- **Zero Python package dependencies** (pure Python 3 stdlib + optional 4.6 KB aarch64 C helper, zero `pip` on printer).
- **Ultra-low footprint**: `< 12 MB` RSS inside a `24 MB` cgroup, `nice 19`, `ionice` idle I/O, zero `/dev/shm` writes.
- **Ironclad print safety**: Queries local Moonraker (`127.0.0.1:7125`); never moves XY; never runs `G28`; blocks Z-stepped modes while printing while allowing zero-motion `live_quick` and `live_hdr`.
- **Automatic camera recovery**: Temporarily pauses live camera daemons only during capture and unconditionally restores `cavity_led`, `S40rkaiq_3A`, and `S99v4l2-mpp-mipi` even on client abort or `SIGTERM`.

## Companion Engine
Pair with the Mac/PC GPU AstroScan companion (`http://<host>:8280/astroscan.html`) for instant `< 1s` `A2` previews and Hybrid `C3+A3` `4×`-V super-resolution, 15-stop HDR, Blue/Red spectral X-ray, and Wisp σ-maps.
