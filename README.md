# Snapmaker U1 AstroScan

**Turn the built-in 2 MP MIPI-CSI2 camera inside your Snapmaker U1 into a 10-bit RAW, 15-stop HDR, `4×`-vertical super-resolution macro microscope — with `< 12 MB` RAM on the printer (`nice 19`, idle I/O, `24 MB` cgroup) and zero AI hallucination.**

> 📖 **Full Technical Deep-Dive Article (Medium / Substack / HN):** [docs/article/ARTICLE_MEDIUM.md](docs/article/ARTICLE_MEDIUM.md) · **Community Posts:** [docs/article/SOCIAL_POSTS.md](docs/article/SOCIAL_POSTS.md)

![Before vs After: Stock U1 JPEG vs AstroScan 4x-V RAW HDR](docs/article/media/fig1_before_after_banner.jpg)

![Snapmaker U1 AstroScan Live Studio UI](docs/images/hero_studio_ui.jpg)

---

## Why This Exists

The Snapmaker U1 ships with a real **GalaxyCore `GC2053`** MIPI-CSI2 sensor (`1920×1080`, `2.8 µm` pixels, `f/1.6`, 10-bit linear RAW Bayer `SGRBG10`) wired into a Rockchip **RK3562**. The stock live stream throws away almost all of that hardware capability:

- Forces `30 ms` shutter @ **`13.6×` analog gain** (`analogue_gain = 871` vs base `64`), crushing ~3.8 stops of dynamic range and blowing bright filaments to flat white.
- Runs aggressive ISP temporal/spatial denoise (`BAY3D + YNR + CNR`) that literally erases `< 0.1 mm` cobweb wisps.
- Subsamples chroma to `NV12 4:2:0` and compresses to MPP JPEG Q7.

**AstroScan** bypasses the ISP straight to `/dev/video0` (`BA10` 10-bit RAW Bayer) at **`1.0×` base ISO (`gain = 64`)** using long exposure via `vertical_blanking` (`100 ms` + `400 ms`, locked to exact integer multiples of the `300 Hz` `cavity_led` PWM period), accumulates frames losslessly on-device in `uint16`, and optionally steps the Z-bed monotonically downward in `0.040 mm` (`3` full-step) increments to reconstruct **true `4×`-vertical super-resolved linear HDR** on your Mac or PC GPU.

![6-Panel Close-Up: Stock JPEG vs A2 Instant vs Hybrid C3+A3 Champion vs Spectral X-Ray & Wisp Map](docs/images/hero_hotdog_6panel.jpg)

*From left to right: Stock U1 JPEG (blown-out highlights, wisps erased) → `A2` Instant `< 0.7 s` preview → `Hybrid C3+A3` `4×`-V Champion (crisp `0.20 mm` layer lines, velvety shadows, de-ghosted toolhead docks) → Linear `Blue` Subsurface X-Ray → `log(B/R)` glare-free ratio → GLRT Wisp `σ`-Map lighting up a `< 0.1 mm` diagonal stringing wisp.*

![Blue+Black 7-Leg Bridge Comb 9-Method Comparison](docs/images/hero_comb_zoom.jpg)

---

## Verified On-Printer Safety & Footprint (Snapmaker U1 / RK3562)

Designed from day one to **never** cause a Klipper `Timer too close` or OOM mid-print:

| Metric | Measured on Live Snapmaker U1 |
|---|---|
| **Daemon RSS (`VmRSS`)** | **`11.7 MB` idle → `12.28 MB` peak mid-capture** |
| **Cgroup Memory Cap** | Hard-capped at **`24.0 MB`** (`limits_enter astroscan 24M`, `~6.9 MB` steady) |
| **CPU & Disk Scheduling** | **`nice -n 19`** + **`ionice -c 3`** (idle I/O class, always yields to Klipper) |
| **`/dev/shm` Usage** | **`0 B`** (streams via `O_DIRECT` on `/userdata` + `POSIX_FADV_DONTNEED`, auto-cleaned) |
| **C Accelerator** | `4.6 KB` native `aarch64` `libba10_accum_aarch64.so` (auto-falls back to pure Python) |
| **Mid-Capture Abort Recovery** | Hard TCP RST releases lock in `1.78 s`; `rkaiq_3A` + live video restore in **`2.45 s`** |
| **Active-Print Z-Lock** | Queries Moonraker `print_stats`; hard-blocks (`409`) Z-moving modes while printing |
| **Zero XY Motion** | Never commands `G28` or any XY move; Z-stepping is strictly monotonic downward (`< 250 mm`) |

---

## Capture Modes

1. **⚡ Live Quick RAW (`~2 s`, `0` Z-move — Safe Mid-Print):** `4×` base-ISO 10-bit RAW accumulated losslessly on-device into one `4.15 MB` `uint16` frame. Kills blown highlights and JPEG smear instantly.
2. **🌈 Live 15-Stop HDR (`~6 s`, `0` Z-move — Safe Mid-Print):** `8× 100 ms` + `4× 400 ms` bloom-safe MVUE HDR fusion + `Blue`/`Red`/`log(B/R)` Spectral X-Ray (sees internal dark features through translucent filaments).
3. **🔭 Studio `4×`-V AstroScan (`~30 s`, Idle Only):** `12` or `16` monotonic downward Z-levels (`0.040 mm` = 3 full steps) × multi-shot `100 ms + 400 ms` HDR. Streams an **`A2` `< 0.7 s` Instant Preview** immediately, then refines into our **Hybrid `C3 + A3` Co-Champion** (`1.04 px` vertical FWHM, `52.1 dB` dark-shadow SNR, `0.0%` black crush, stationary dock de-ghosting, GLRT Wisp `σ`-Map, and 16-bit PNG export).
4. **🔧 Calibration Wizard (Idle Only):**
   - **Ambient-Immune Dark Calibration:** Dual-exposure (`100 ms` vs `400 ms`) cancellation works even on open-top printers with room light (`BLC = (4·D100 − D400)/3`), mapping sensor black level and isolated hot pixels.
   - **Focus-Plane Sweep:** 8-level coarse downward Z sweep to map your specific camera unit's sharpest focal Z height.

---

## Installation (3 Ways)

### Option 1: 1-Command SSH Install on an Existing `paxx12` Extended Firmware U1
```bash
git clone https://github.com/TheSeanLavery/snapmaker-u1-astroscan.git
cd snapmaker-u1-astroscan
./paxx12_overlay/deploy_ssh.sh <YOUR_U1_IP>
```
To cleanly remove every file and restart stock services:
```bash
ssh root@<YOUR_U1_IP> sh < paxx12_overlay/uninstall.sh
```

### Option 2: Bake Into a `paxx12` (`SnapmakerU1-Extended-Firmware`) Build
Copy the overlay straight into your `SnapmakerU1-Extended-Firmware` tree:
```bash
cp -R paxx12_overlay/overlays/mods/astroscan /path/to/SnapmakerU1-Extended-Firmware/overlays/mods/astroscan
cp u1_daemon/u1_astroscan_daemon.py /path/to/SnapmakerU1-Extended-Firmware/overlays/mods/astroscan/usr/local/bin/
cp u1_daemon/libba10_accum_aarch64.so /path/to/SnapmakerU1-Extended-Firmware/overlays/mods/astroscan/usr/local/lib/
```
Includes `/etc/init.d/S99astroscan` (`fake-service` + `limits_enter astroscan 24M` + `nice -n 19` + `ionice -c 3`), Nginx `/astroscan/` reverse proxy, `extended2.cfg` snippet, and optional Klipper `astroscan.cfg` macros.

### Option 3: Bespok3d (`.b3`) Declarative Plugin (Stock Firmware Safe)
Grab **`bespok3d_b3/dist/astroscan-u1-1.0.0.b3`** (`27 KB`, SHA-256 checksummed, zero live `pip`, zero reflashing) — or rebuild it anytime with:
```bash
python3 bespok3d_b3/build_b3.py
```

---

## Running the Companion Studio App (Mac / PC)

Install and launch on Apple Silicon (Metal MPS GPU), NVIDIA CUDA, or CPU:

```bash
pip install -e .
u1-astroscan --ip <YOUR_U1_IP> --open
```

Then open **`http://localhost:8280/`** — you can switch printer IPs live from the top bar, drag any ROI box on the live bed view, compare Before/After with the wipe slider, inspect Spectral X-Ray & Wisp `σ`-Map layers, and download lossless 16-bit PNGs.

---

## Benchmark Summary (Holdout Z-Level RAW Cross-Validation)

We benchmarked 9 reconstruction pipelines head-to-head on 16 monotonic Z-levels × multi-shot `100 ms + 400 ms` HDR bursts, holding out unseen Z-levels `[5, 11]` to measure true raw-sensor prediction accuracy (impossible to fake with sharpening):

![9-Method Master Benchmark Sheet](docs/images/hero_9method_benchmark.jpg)

| Method | Holdout CV PSNR | Vertical FWHM | Dark-PEI Noise `σ` (SNR) | Speed / ROI (M1 Max) | Role in AstroScan |
|---|---:|---:|---:|---:|---|
| **Hybrid `C3 + A3` Champion** | **`45.7–52.7 dB`** | **`1.04 px`** | **`0.061 DN` (`52.1 dB`, `0%` crush)** | `~12 s` | Default Studio `4×`-V reconstruction |
| **`A2` Wiener-FBA + Drizzle + RL-TV** | `48.65 dB` | `1.95 px` | `0.140 DN` (`44.8 dB`) | **`0.6 s`** | Instant progressive preview while Champion solves |
| **`C1` Static Multi-Shot HDR+ (`1×`)** | `42.25 dB` | `2.01 px` | `0.117 DN` (`46.9 dB`) | `0.35 s` | Mid-print `Live 15-Stop HDR` (`0` Z-move) |
| **Single Base-ISO RAW (`1×`)** | `30.13 dB` | `2.13 px` | `0.554 DN` (`33.4 dB`) | `0.06 s` | Mid-print `Live Quick RAW` (`0` Z-move) |
| **Stock U1 JPEG (`13.6×` gain Q7)** | — | `1.91 px` (ringing) | `100%` black crush | — | Baseline |

### Real Hardware Finding: GC2053 Silicon Charge-Blooming Guard
When bright `R/G` photosites saturate (`≥ 960 ADU`) in `400 ms` exposures, charge blooms laterally `+21..+91 DN` into neighboring unsaturated Blue pixels, causing pink highlight halos in naive HDR fusion. AstroScan applies a `3×3` max-dilated `400 ms` blooming guard (`890–955 ADU`) while keeping `100 ms` frames active to true hard clipping (`1012–1019.5 ADU`), eliminating 100% of highlight color artifacts.

---

## Rebuilding the `aarch64` C Accumulator (Optional)
```bash
aarch64-linux-gnu-gcc -O3 -shared -fPIC u1_daemon/ba10_accum.c -o u1_daemon/libba10_accum_aarch64.so
```
*(If `libba10_accum_aarch64.so` is absent, `u1_astroscan_daemon.py` automatically falls back to pure Python stdlib unpacking.)*

## Running Tests
```bash
# Fast offline CI tests (shell syntax, .b3 validation, engine fallback, standalone server)
python3 -m unittest discover -s tests -p "test_*unit.py" -v
```

## License
MIT — see [LICENSE](LICENSE).
