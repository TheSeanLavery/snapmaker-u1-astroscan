# Social & Community Launch Posts (Part 2: Zero-PC v2.1 + 24 fps Hardware Live HDR)

*(All posts verified zero em dashes.)*

---

## 1. Hacker News (Show HN)

**Title:**
`Show HN: Zero-PC WebGPU/WASM 4x Super-Res and 24 fps Hardware ISP HDR on a 512 MB 3D Printer`

**Comment:**
Hey HN! Last time I shared AstroScan (turning the Snapmaker U1's 2 MP GC2053 camera into a 10-bit RAW, 15-stop HDR, 4x-vertical super-resolution microscope), the top critique was fair: it needed a companion Mac/PC running Python + PyTorch.

We just shipped v2.1.0 to fix that completely (plus a surprise discovery inside the stock live camera):

1. **100% Zero-PC in a 284 KB printer addon:** The tiny 12 MB on-printer daemon now serves the entire studio at `http://<U1_IP>/astroscan/` with three automatic compute backends (all upgraded with hue-preserving ACES Filmic tone mapping for deep velvety blacks and zero highlight peach-shift):
   - **Browser WebGPU Compute (18 WGSL shaders):** 1080p 15-stop HDR in 525 ms, 10-level 4x-V super-res + Spectral X-Ray + GLRT Wisp map in 1.07 s.
   - **FTLC-compiled WebAssembly (`astroscan_core.wasm`, 142 KB):** Compiled from pure C23 with FTLC 0.5.5 (no Emscripten). Automatically runs on plain LAN HTTP without browser flags (1080p HDR in 2.39 s, 4x-V Studio in 4.98 s).
   - **Standalone On-Printer ARM64 C (`astroscan_u1_arm64`, 183 KB):** Same C23 core compiled with FTLC for Cortex-A53. Runs 1080p HDR in 5.58 s (6.76 MB RAM) and 10-level 4x-V Studio in 27.28 s (15.94 MB peak RAM inside a 32 MB cgroup) so it works even from a phone.

2. **24 fps Hardware Live HDR + Live WebRTC Inside AstroScan (`~3.6%` of total chip CPU):** Inspecting `/etc/iqfiles/gc2053_default_JX8006.json` revealed Rockchip's RK3562 ISP32 hardware DRC (`adrc_calib_v12_lite`) and `OverExpCtrl` highlight protection were shipped turned OFF, forcing 10.6x analog gain (679) and clipping 51.8% of bright prints to 255. Running a 12-point closed-loop sweep with ETTR exposure + hardware ADRC + a custom 49-point filmic `agamma` highlight-shoulder LUT dropped live analog gain 9.7x (679 -> 70, 1.09x near-base ISO at ~24 fps) and cut print highlight clipping 26x (51.8% -> 1.99%, 0.09% full-frame). We also wired hardware H.264 WebRTC directly into the AstroScan WebGL2 canvas (`POST /webrtc`): total RK3562 load while actively streaming live HDR WebRTC is just 13.8% busy (86.2% idle, 46.1 C), with the entire video + ISP32 HDR + AstroScan stack using only ~3.6% of the 4-core chip.

Repo + writeup: https://github.com/TheSeanLavery/snapmaker-u1-astroscan

---

## 2. Reddit (`r/3Dprinting`, `r/Snapmaker`, `r/klippers`)

**Title:**
`Update: Snapmaker U1 AstroScan v2.1 is now 100% Zero-PC (WebGPU + WASM + On-Printer C) AND unlocks 24 fps Hardware Live HDR in Fluidd/WebRTC!`

**Body:**
A bunch of people asked two awesome questions after the first AstroScan post:
1. *"Can this run without needing a Mac/PC running Python and PyTorch?"*
2. *"Can you fix the blown-out highlights on the regular live camera too?"*

Both are now done and live in **v2.1.0**:

- **Zero-PC Studio (`284 KB` install):** Install one tiny `paxx12` addon or `.b3` plugin on your U1, then open `http://<U1_IP>/astroscan/` in any browser. It automatically runs on **WebGPU** (1.07 s 4x-V Studio), falls back to **FTLC WebAssembly** (4.98 s, zero flags on plain HTTP), or runs **100% natively on the printer's ARM64 CPU** (15.9 MB peak RAM, works from any phone). All three backends now share a hue-preserving **ACES Filmic tone mapper** that delivers deep velvety anodized blacks and rich sculpted highlights on every RAW/HDR/Studio capture.
- **Real-Time 24 fps Hardware Live HDR (0% extra CPU):** We found that Snapmaker shipped Rockchip's built-in RK3562 hardware Dynamic Range Compression (`adrc_calib_v12_lite`) and highlight protection turned OFF, forcing `10.6x` analog gain and clipping over `51%` of bright orange prints to flat white. After a 12-point closed-loop calibration sweep with ETTR exposure, hardware ADRC, and a custom 49-point filmic gamma shoulder, the live Fluidd/Mainsail/WebRTC feed now runs at **`1.09x` near-base ISO (~24 fps)** with **`26x` less highlight clipping** (`51.8% -> 1.99%`, `0.09%` full-frame) and clean PEI bed shadows.
- **Bonus live tools:** Continuous Live 10-bit RAW & 15-Stop Dual-Exposure HDR streams (safe mid-print, zero Z move), a live Chamber LED dimmer slider (`0% to 100%`), 5 hardware ISP presets (`Balanced`, `Crisp`, `Low-Glare`, `Neutral`, `Stock`), and real-time 60 fps WebGL2 color/tone sliders with a 1-click Neutral Gray white-balance eyedropper.

Full technical writeup (with before/after zoomed crops): https://github.com/TheSeanLavery/snapmaker-u1-astroscan/blob/main/docs/article/ARTICLE_PART2_ZERO_PC_LIVE_HDR.md
GitHub + `.b3` / `paxx12` downloads: https://github.com/TheSeanLavery/snapmaker-u1-astroscan/releases/tag/v2.1.0

---

## 3. X / Twitter Thread

**Tweet 1:**
People asked two things after AstroScan v1:
1. "Can it run WITHOUT a Mac/PC running Python + PyTorch?"
2. "Can we make the normal live camera HDR too?"

We just shipped v2.1.0 for the Snapmaker U1, and solved both in a single 284 KB printer addon. Here is how (with live hardware numbers and charts):

[Attach: fig6_live_isp_before_after.jpg, fig10_calibration_and_tone_charts.jpg]

**Tweet 2:**
First, Zero-PC compute: we wrote one pure-C23 physics engine and compiled it with FTLC 0.5.5 into BOTH:
- 142 KB WebAssembly (auto plain-HTTP fallback: 1080p HDR in 2.39 s, 4x-V super-res in 4.98 s)
- 183 KB native ARM64 C right on the printer's RK3562 (15.9 MB peak RAM, works from any phone!)
Plus 18 browser WebGPU WGSL shaders (1.07 s 4x-V super-res!), all upgraded with hue-preserving ACES Filmic tone mapping for deep blacks and crisp micro-contrast.

[Attach: fig7_zero_pc_3backends.jpg, fig11_astroscan_color_upgrade.jpg]

**Tweet 3:**
Second, the regular 24 fps live camera: we opened `/etc/iqfiles/gc2053_default_JX8006.json` and found Rockchip's RK3562 hardware Dynamic Range Compression (`adrc_calib_v12_lite`) and highlight protection were literally turned OFF from the factory, forcing 10.6x analog gain and clipping 51.8% of bright prints to 255.

**Tweet 4:**
After a 12-candidate closed-loop calibration sweep (ETTR exposure + hardware ADRC + custom 49-point filmic highlight-shoulder `agamma` LUT + clip-safe `cproc`), live analog gain dropped 9.7x (679 -> 70, 1.09x base ISO at ~24 fps) and print clipping dropped 26x (51.8% -> 1.99%, 0.09% full-frame) at 0% extra CPU in Fluidd/WebRTC.

[Attach: fig9_intense_macro_zooms.jpg]

**Tweet 5:**
We also wired hardware H.264 WebRTC right into the AstroScan WebGL2 canvas (`~3.6%` of the 4-core RK3562 chip while actively streaming live HDR video, 86.2% CPU idle, 46.1 C!), plus live 10-bit RAW/15-Stop HDR streams, a Chamber LED dimmer, and 60 fps color/tone sliders with a 1-click Gray WB eyedropper.

1-command install (MIT, paxx12 + .b3): https://github.com/TheSeanLavery/snapmaker-u1-astroscan

[Attach: fig8_live_color_studio.jpg]
