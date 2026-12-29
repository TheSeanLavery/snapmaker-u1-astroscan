# Ready-to-Post Social & Community Blurbs for Snapmaker U1 AstroScan

---

## 1. Reddit (`r/3Dprinting`, `r/klippers`, `r/snapmaker`) — Image Post + Comment

**Title:**
> I turned my Snapmaker U1's $5 built-in webcam into a 4× super-resolution macro microscope using 10-bit RAW + astrophotography Z-bed stepping (zero AI, <12 MB RAM on printer, open-source!)

**Images to upload (carousel order):**
1. `docs/article/media/fig1_before_after_banner.jpg`
2. `docs/article/media/fig2_pipeline_progression.jpg`
3. `docs/article/media/fig4_silicon_blooming_discovery.jpg`
4. `docs/article/media/fig5_spectral_xray_and_wisp_radar.jpg`
5. `docs/article/media/fig3_how_z_oversampling_works.jpg`

**Top-level comment:**
> I was tired of my Snapmaker U1's stock webcam blowing bright filaments out to flat white and completely erasing `<0.1 mm` stringing wisps, so I dug into the Linux camera stack and discovered it's actually a real **GalaxyCore GC2053 `f/1.6` 10-bit MIPI-CSI2 sensor** (`1920×1080`, `2.8 µm` pixels) wired into a Rockchip RK3562!
>
> The stock pipeline runs it at `13.6×` analog gain (to hold 30 fps) with aggressive ISP denoising (`BAY3D + YNR`) + `NV12 4:2:0` + JPEG Q7 — which throws away ~3.8 stops of dynamic range and deletes fine wisps.
>
> **How AstroScan fixes it (100% physics, zero generative AI):**
> - Pulls true **10-bit linear RAW Bayer (`BA10`)** off `/dev/video0` at **`1.0×` base ISO (`gain=64`)** using long exposure (`100 ms + 400 ms` locked to integer multiples of the `300 Hz` chamber LED PWM so there's zero flicker) + the printer's own factory `17×17` LSC & CCM calibration tables.
> - **Astrophotography Z-Bed Super-Sampling:** Steps the bed monotonically downward in **`0.040 mm` (`3` full steps)** increments across 16 Z-levels (`+0.8 mm` backlash preload, zero XY motion). Because the `f/1.6` lens's diffraction limit is `6.4×` higher than the pixel pitch, oversampling across the Bayer grid recovers **100% true un-interpolated Green** and cuts measured vertical edge FWHM in half (`2.13 px → 1.04 px`), resolving individual `0.20 mm` layer lines and `<0.05 mm` wisps!
> - **Bonus silicon discovery:** Saturated `R/G` photodiodes in `400 ms` frames laterally bloom `+21..+91 DN` into neighboring unsaturated Blue pixels (causing pink halos in naive HDR) — fixed with a `3×3` max-dilated blooming guard (`+18.7 dB` holdout RAW CV recovery!).
> - **Built safe for Klipper:** On-printer daemon runs at **`nice 19`**, **`ionice -c 3` (idle I/O)**, hard-capped in a **`24 MB` cgroup (`12.0 MB` actual RSS, `0 B` in `/dev/shm`)**, hard-blocks Z-motion if a print is running (`live_quick` & `live_hdr` still work mid-print with 0 Z-move!), and auto-recovers live video in `2.45 s` even on a hard disconnect.
>
> Packaged as a drop-in **`paxx12` Extended Firmware mod**, a **`27 KB` Bespok3d (`.b3`) plugin**, and a Mac/PC Companion Studio app (Metal MPS / CUDA / CPU):
> - Repo: https://github.com/TheSeanLavery/snapmaker-u1-astroscan
> - Release `v1.0.0` (`.b3` + `paxx12` overlay): https://github.com/TheSeanLavery/snapmaker-u1-astroscan/releases/tag/v1.0.0
> - Full deep-dive writeup: `docs/article/ARTICLE_MEDIUM.md`

---

## 2. Hacker News ("Show HN")

**Title:**
> Show HN: Turning a $5 3D-printer webcam into a 4× super-res microscope with Z-bed astrophotography

**URL:** `https://github.com/TheSeanLavery/snapmaker-u1-astroscan`

**First Comment:**
> Hi HN! I built AstroScan for the Snapmaker U1 (RK3562 + MIPI-CSI2 GalaxyCore GC2053 `f/1.6` 10-bit RAW sensor) after getting frustrated that the built-in webcam smeared away `<0.1 mm` stringing wisps and blew out highlights.
>
> Instead of throwing an AI upscaler at a compressed JPEG, this pulls 10-bit linear RAW Bayer (`BA10`) directly from Rockchip's `rkcif` (`/dev/video0`) at base ISO (`gain=64`) using `vertical_blanking` for `100 ms + 400 ms` PWM-locked exposures, and uses the printer's own Z leadscrew (`0.040 mm` = 3 full steps, monotonic downward after `+0.8 mm` backlash preload) to sub-pixel oversample the Bayer grid across 16 Z-levels.
>
> A few fun engineering details from building it:
> 1. **Non-gameable benchmark:** We benchmarked 9 physics-pure methods (Wronski SIGGRAPH 2019 anisotropic kernel regression, Farsiu L1/BTV + measured PSF, Wiener-FBA + Drizzle + RL-TV, blind 2D PSF, foreground/background separation) by holding out Z-levels `[5, 11]` and scoring raw 10-bit Bayer prediction error (`+21.4 dB` over single RAW; `2.13 px → 1.04 px` ISO-12233 vertical FWHM).
> 2. **Silicon charge-blooming:** In `400 ms` frames, saturated R/G photodiodes (`>=960 ADU`) bleed `+21..+91 DN` laterally into adjacent unsaturated Blue pixels. A `3×3` max-dilated blooming guard completely eliminated the pink halos (`+18.7 dB` on highlights).
> 3. **Embedded safety:** The on-printer daemon stays at `~12 MB` RSS inside a `24 MB` cgroup (`nice 19`, `ionice -c 3`, `O_DIRECT` onto eMMC, `0 B` `/dev/shm`, `4.6 KB` `aarch64` C accumulator), never moves XY, blocks Z-moves whenever Klipper `print_stats` is active, and auto-restores the live stream in `< 2.5 s` on TCP RST.
>
> Packaged for `paxx12` Extended Firmware, Bespok3d (`.b3`), and a local Metal/CUDA/CPU Companion Studio app. Would love feedback — especially from folks porting the same Z-stepping RAW idea to Raspberry Pi / other Klipper printers!

---

## 3. X / Twitter Thread (5 Short Posts)

**Tweet 1 (attach `fig1_before_after_banner.jpg`):**
> I turned my 3D printer's $5 built-in webcam into a 4× super-resolution macro microscope — with ZERO generative AI.
>
> Turns out the Snapmaker U1 hides a real 10-bit MIPI-CSI2 `f/1.6` sensor… and a 3D printer already has a sub-micron Z-stage bolted right under it. 🧵👇

**Tweet 2 (attach `fig2_pipeline_progression.jpg`):**
> Why stock printer webcams look like potatoes:
> • `13.6×` analog gain to hold 30 fps (blows out highlights, crushes black PLA)
> • ISP temporal denoise literally erases `<0.1 mm` stringing wisps
> • `4:2:0` chroma + JPEG Q7
>
> Step 1: Bypass the ISP to `/dev/video0` for 10-bit RAW at `1.0×` base ISO + 15-stop HDR.

**Tweet 3 (attach `fig3_how_z_oversampling_works.jpg`):**
> Step 2: Astrophotography physics.
>
> Moving the bed downward by `0.04 mm` (`3` full stepper steps) shifts the print ~`0.25 px` across the Bayer grid. Across 16 Z-levels × multi-shot HDR, we recover 100% un-interpolated Green and cut vertical edge FWHM in half (`2.13 px → 1.04 px`), pulling `0.20 mm` layer lines out of thin air.

**Tweet 4 (attach `fig4_silicon_blooming_discovery.jpg`):**
> Funniest hardware bug along the way:
>
> In `400 ms` HDR frames, saturated orange Red/Green pixels bled `+21..+91 DN` of charge laterally into neighboring unsaturated Blue pixels — painting neon-pink halos on the print!
>
> One `3×3` max-dilated blooming guard fixed it (`+18.7 dB` holdout RAW accuracy!).

**Tweet 5 (attach `fig5_spectral_xray_and_wisp_radar.jpg`):**
> Bonus from linear 10-bit RAW:
> • Blue channel X-rays translucent blue PLA to expose buried black circuits
> • GLRT filtering lights up `<0.05 mm` wisps at `1000σ`
> • Runs on the U1 in **`12 MB` RAM (`nice 19`, idle I/O, 24 MB cgroup)**
>
> Open-sourced (`paxx12` mod + `27 KB` Bespok3d `.b3` + Mac/PC app):
> https://github.com/TheSeanLavery/snapmaker-u1-astroscan
