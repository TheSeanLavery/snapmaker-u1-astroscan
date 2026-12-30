# Zero-PC 4x Super-Resolution and 24 fps Hardware Live HDR on a 512 MB 3D Printer

*How we eliminated the companion PC with WebGPU, FTLC WebAssembly, and native ARM64 C, then uncovered a hidden hardware HDR pipeline inside the Snapmaker U1's stock live camera.*

![Snapmaker U1 Real-Time Hardware ISP32 Live HDR: Before vs After](media/fig6_live_isp_before_after.jpg)

---

Right after we published [Part 1 of Snapmaker U1 AstroScan](ARTICLE_MEDIUM.md), where we turned the U1's built-in 2 MP GC2053 camera into a 10-bit RAW, 15-stop HDR, 4x-vertical super-resolution microscope, the very first question from another firmware developer cut straight to the point:

> *"This is cool, but it cannot run on the printer, right? People need a Mac or a GPU PC running Python and PyTorch."*

He was completely right. In v1.0, the printer ran a tiny 12 MB capture daemon, while a Python + PyTorch server on a Mac did all the heavy reconstruction math. That was great for proving the physics, but terrible for friction. If someone installs a `paxx12` addon or a Bespok3d `.b3` plugin on their printer, they expect to open a browser tab at `http://<printer-ip>/astroscan/` and have everything just work.

And then a second question came up right behind it:

> *"Okay, AstroScan scans look awesome. Can we make the regular live camera HDR too, and stop it from blowing out bright prints?"*

That kicked off a wild two-part engineering sprint. By the end of it, we had solved **both** problems:

1. **100% Zero-PC AstroScan (`v2.1.0`)**: One `277 KB` package installed on the printer now serves the entire Studio UI directly from the U1, automatically running the exact same physics reconstruction across **Browser WebGPU Compute**, **FTLC-compiled WebAssembly**, or **100% standalone native ARM64 C right on the printer's Cortex-A53**.
2. **Real-Time `24 fps` Hardware Live HDR at `0%` Extra CPU**: By inspecting the Rockchip RK3562 ISP configuration and running a closed-loop hardware calibration sweep, we dropped the live camera's analog gain by **`9.7x`** (`10.6x` ISO down to `1.09x` near-base ISO) and slashed highlight clipping **`26x`** on bright prints (`51.8%` down to `1.99%`, and `0.09%` full-frame) inside Fluidd, Mainsail, and WebRTC.

Here is how every piece works under the hood.

---

## Part 1: Killing the Companion PC (Three Compute Backends in 277 KB)

To remove Python and PyTorch without sacrificing a single physical guarantee (no AI hallucination, exact GC2053 charge-blooming guard, 15-stop MVUE HDR fusion, Hybrid `C3 + A3` 4x-V super-resolution, Spectral X-Ray, and GLRT Wisp sigma-maps), we split the compute problem into three tiers served directly by the tiny on-printer daemon (`u1_astroscan_daemon.py` at `11.8 MB` idle RSS, `nice 19`, `ionice -c 3`):

![Zero-PC AstroScan v2 Across 3 Automatic Backends](media/fig7_zero_pc_3backends.jpg)

### 1. Browser WebGPU Compute (`18` WGSL Shaders, Zero Local Server)
Every modern laptop or desktop (macOS Metal, Windows Direct3D 12, Linux Vulkan) already has a fast GPU sitting inside the user's browser. We ported the entire AstroScan pipeline into **18 pure WGSL compute shaders** (`astroscan_webgpu.mjs`):

- `preprocessBayer` (Master Dark subtraction + 17x17 bicubic Lens Shading Correction)
- `dilateMax3x3` + `pilotSmoothBayer` + `mvueHdrFuse` (our exact GC2053 890 to 955 ADU charge-blooming guard and Poisson-Gaussian MVUE HDR solver)
- `demosaicMalvar5x5` (edge-preserving 5x5 Malvar-He-Cutler Bayer demosaic)
- Stage A `A2` Bayer Drizzle + 10-iteration Richardson-Lucy TV instant preview
- Stage B full **Hybrid `C3 + A3`** forward/adjoint Z-stepped super-resolution with Weber-log Farsiu Bilateral Total Variation and stationary toolhead-dock de-ghosting
- Spectral X-Ray (`Blue` subsurface, `Red` outer skin, `log(B/R)` glare-free) and 8-orientation GLRT Wisp sigma-map

The U1 streams raw accumulated `uint16` frames over chunked HTTP directly to the browser, which stores Master Dark calibrations and scan history locally in IndexedDB and exports lossless 16-bit PNGs client-side.

Measured live on an Apple Silicon browser talking straight to `http://192.168.0.230/astroscan/` with zero local server:
- **Full `1920x1080` Live 15-Stop HDR:** **`525 ms`** (`11.7 stops` dynamic range, `0.278 DN` shadow noise)
- **10-Level Studio 4x-V (`320x320` -> `1280x1280` + Spectral + Wisp Map):** **`1.07 seconds`** (`1.91 px` FWHM, `179.4 sigma` wisp peak, `6.8%` dock de-ghosting)

### 2. Automatic FTLC WebAssembly Fallback (`140 KB`, Zero Browser Flags)
There is one real-world browser quirk that trips up LAN WebGPU apps: Chrome, Edge, and Safari only expose `navigator.gpu` on secure origins (`https://` or `localhost`). When a user types `http://192.168.0.230/astroscan/` on their home LAN, `navigator.gpu` is hidden.

Rather than telling users to mess with browser flags or self-signed certificates, we wrote a single, zero-dependency pure-C23 implementation of the complete AstroScan physics engine (`core/astroscan_core.c`) and compiled it to WebAssembly (`wasm32-wasi`) using **FTLC (`0.5.5`, Faster Than Light Compiler)**.

No Emscripten toolchain, no 4 MB JS glue bloat. The entire compiled module (`astroscan_core.wasm`) is **`140 KB`** and boots in any browser with a tiny 15-line WASI proxy. On plain `http://<U1_IP>/astroscan/`, AstroScan detects that WebGPU is unavailable and drops seamlessly into FTLC-WASM:
- **Full `1920x1080` Live 15-Stop HDR:** **`2.39 seconds`** (`11.8 stops` DR, `0.257 DN` shadow noise)
- **10-Level Studio 4x-V (`320x320` -> `1280x1280` + all 5 overlays):** **`4.98 seconds`** (`10.3 stops` DR, `175.8 sigma` wisp peak)

### 3. 100% Standalone On-Printer Native ARM64 C (`184 KB`, Works From Any Phone)
What if you are checking your print from an older phone, a tablet, or a Klipper macro with zero client compute?

We compiled the **exact same `core/astroscan_core.c`** using FTLC's native ARM64 Linux backend (`ftlc-a64-linux`) into a **`184 KB`** standalone binary (`astroscan_u1_arm64`) with an embedded streaming CRC32 + Adler32 PNG-24 writer (`< 64 KB` RAM per open PNG) and `posix_fadvise(POSIX_FADV_DONTNEED)` strip-by-strip eMMC streaming.

When you select **On-Printer C** (`POST /render/standalone`), the U1 daemon captures the RAW bursts to `/userdata/.astroscan_tmp`, **immediately restores the live Fluidd camera stream**, and then runs `astroscan_u1_arm64` at `nice 19` and `ionice -c 3` inside the strict `32 MB` cgroup:

| Mode (On-Printer RK3562 Cortex-A53) | Render Time | Peak C Engine RAM (`VmHWM`) | Outputs |
|---|---:|---:|---|
| **Live Quick (`1920x1080`)** | **`3.02 s`** | **`1.77 MB`** | `latest.png` |
| **Live 15-Stop HDR (`1920x1080`)** | **`5.38 s`** | **`6.88 MB`** | 4 PNGs (RGB + 3 Spectral) + `metrics.json` |
| **Studio 4x-V (`12` levels, `320x320` -> `640x1280`)** | **`27.89 s`** | **`15.68 MB`** | 5 PNGs (4x-V RGB + 3 Spectral + Wisp Map), `0.0%` black crush, `9/9` valid warp tiles |

Even during a full 12-level super-resolution solve right on the 512 MB printer, total memory stays safely inside the cgroup cap with **`0 B`** in `/dev/shm` and zero impact on Klipper.

---

## Part 2: Making the Regular Live Camera True HDR at 24 fps (0% Extra CPU)

Once the Zero-PC studio was flying, we turned to the user's next challenge: **why does the normal Fluidd/WebRTC live camera look so blown out on bright filaments, and can we make the regular live view HDR?**

First, we checked the sensor hardware directly via `v4l2-ctl -d /dev/v4l-subdev2 --list-subdev-mbus-codes`. The GalaxyCore `GC2053` only supports single-exposure linear 10-bit readout (`MEDIA_BUS_FMT_SGRBG10_1X10`). It does not have dual-line DOL-HDR silicon readout.

So at first glance, it looked like the regular live stream was stuck. Then we opened `/etc/iqfiles/gc2053_default_JX8006.json` on the printer and inspected Rockchip's **RK3562 ISP32** tuning blocks. What we found was wild:

1. **Hardware Dynamic Range Compression was completely turned OFF.** Inside `adrc_calib_v12_lite`, Snapmaker shipped `"Enable": 0` with flat `DrcGain = 1.0` across every light level. The RK3562 has dedicated real-time local tone-mapping silicon sitting completely idle.
2. **Auto-Exposure highlight protection was turned OFF.** Inside `LinearAeCtrl`, `OverExpCtrl.Enable` was `0`, and `AecFrameRateMode.isFpsFix` was locked to `1` (`25 fps`). Worse, the exposure `Route` capped shutter speed at `30 ms` until analog gain hit `8x`. In our chamber, the live camera was sitting at **`exposure = 1013` (`30.0 ms`) and `analogue_gain = 679` (`10.6x` ISO!)**, throwing away over 3 full stops of real sensor headroom.
3. **Our first naive fix exposed a sneaky ISP pipeline trap.** When we first turned on `adrc_calib_v12_lite` (`DrcGain = 3.0`, `Evbias = -0.60`), the live image immediately looked cleaner in the shadows and dropped gain to `274`. However, when we measured the actual pixel histogram on our orange skateboarding hotdog print under `100%` LED light, **`51.84%` of the hotdog's Red channel was still hard-clipped to `255`!**

### Why Naive ADRC Still Clipped Highlights (And How Closed-Loop Calibration Fixed It)

Measuring the real pixel data instead of guessing revealed two root causes:

- First, even at `Evbias = -0.60`, the sensor was still running at **`4.3x` analog gain** (`274`), meaning bright prints under the overhead LED bar were already saturating the sensor's Red channel before the ISP even saw the frame.
- Second, in Rockchip's ISP32 pipeline, hardware **`cproc` (contrast/saturation)** runs *after* **`agamma_calib_v11`**. Setting `cproc.contrast` above `128` took highlights that our gamma curve had carefully rolled off below `245` and stretched them right back into flat `255` white-out.

So we built a closed-loop hardware optimizer (`tune_isp_hdr.py`) and swept **12 live camera configurations** across three rounds at `100%` chamber LED brightness, scoring every run quantitatively (per-channel hotdog highlight clipping `>= 252`, full-frame clip %, shadow crush %, dark Textured PEI median brightness) and visually auditing 1:1 zoomed crops of the print after every round.

The winning recipe combines four hardware blocks working in harmony inside the RK3562 silicon:

1. **Aggressive ETTR Auto-Exposure (`OverExpCtrl` + `Evbias = -2.85` + `DySetpoint` scaling):** Instead of exposing for the dark black printer chassis and sacrificing the print to white clipping, AE now protects highlights first. Live sensor analog gain plummeted **`9.7x`** from **`679` (`10.6x` ISO) down to `70` (`1.09x` near-base ISO!)** at **`41.7 ms` shutter (`~24 fps`)** with 60 Hz anti-flicker locked cleanly to the `300 Hz` `cavity_led` PWM harmonic.
2. **Hardware Local ADRC (`adrc_calib_v12_lite`, `DrcGain = 5.8`, `LocalWeit = 0.92`, `LoLitContrast = 0.28`):** Because the raw sensor frame now arrives clean at `1.09x` base ISO with zero clipped highlights and almost no sensor read noise, the RK3562's hardware DRC silicon can safely lift the dark Textured PEI bed and black gantry shadows back up without amplifying grain.
3. **Custom 49-Point Filmic `agamma_calib_v11` LUT:** Below the `0.42` midtone pivot, a gentle shadow-toe exponent (`0.84`, lift `1.18`) keeps dark filaments and PEI texture crisp and readable. Above the pivot, a smooth exponential filmic shoulder (`sh_ceil = 0.915`, `k_roll = 2.45`) rolls specular highlights off smoothly instead of smashing them into a hard wall at `255`.
4. **Clip-Safe Hardware `cproc` (`contrast = 125`, `saturation = 114`):** Keeping `cproc.contrast <= 126` preserves the filmic shoulder so bright orange, yellow, and white filaments keep full 3D sculptural shading.

Here is the actual measured progression across the closed-loop hardware sweep on our live U1 at `100%` LED, alongside our tone-mapping curves, zero-PC compute latency, and live RK3562 CPU load:

![Closed-Loop Calibration, Tone-Mapping Curves, Compute Benchmarks & Live CPU Load](media/fig10_calibration_and_tone_charts.jpg)

| Calibration Step | Shutter / FPS | Analog Gain | Hotdog Highlight Clip (`>= 252`) | Full-Frame Clip (`>= 252`) | Dark PEI Shadow Median |
|---|---|---:|---:|---:|---:|
| **Baseline ADRC v1 (`c0`)** | `66.7 ms` (`15 fps`) | `274` (`4.3x`) | `51.84%` (blown out) | `3.19%` | `76.0` |
| **Round 1 ETTR + Filmic (`c3`)** | `66.7 ms` (`15 fps`) | `179` (`2.8x`) | `8.84%` | `0.51%` | `63.0` |
| **Round 2 Base-ISO Soft (`c5`)** | `41.7 ms` (`~24 fps`) | `77` (`1.20x`) | `1.03%` | `0.04%` | `49.0` |
| **Winner: Balanced HDR (`c12`)** | **`41.7 ms` (`~24 fps`)** | **`70` (`1.09x` base ISO!)** | **`1.99%` (`26x` less!)** | **`0.09%` (`35x` less!)** | **`59.0` (rich & clean)** |

The best part? It runs **100% inside the RK3562 ISP hardware at `0%` extra CPU and `0 MB` extra RAM**, so **Fluidd, Mainsail, WebRTC, and your phone** all get the upgraded `24 fps` zero-clipping HDR feed automatically. And because `tune_isp_hdr.py` preserves an untouched `.stock_bak` backup, switching between **`Balanced`**, **`Crisp`** (`30 fps`, deeper contrast), **`Low-Glare`** (for glossy white/neon prints), **`Neutral`**, and **`Stock`** takes one click inside the Studio UI.

### Intense Macro Zooms: Before vs After Across 4 Different Areas

Global metrics only tell half the story. Here is a 2.5x to 3x macro zoom across four completely different regions of the exact same live scene under `100%` chamber LED light, comparing Stock ISP (`10.6x` gain), our new calibrated `24 fps` Hardware ISP32 HDR (`1.09x` base ISO, `0%` extra CPU), and AstroScan 10-bit RAW HDR / 4x-V macro:

![Intense Macro Zoom Comparison Across 4 Zones Inside the Snapmaker U1](media/fig9_intense_macro_zooms.jpg)

- **Zone A (Bright Orange PLA Highlights):** Stock ISP clips the sunglasses and bun cheek into flat glowing yellow-white. The calibrated `24 fps` hardware ISP immediately restores full 3D shading across the sunglasses, grin, and mustard squiggle, while AstroScan 4x-V resolves individual `0.20 mm` layers and microscopic cobweb wisps.
- **Zone B (Blue+Black 7-Leg Bridge Comb & Dark Textured PEI):** Dropping sensor gain `9.7x` (`679 -> 70`) cleans up grain across the dark Textured PEI plate and recovers the sculpted orange skateboard wheel that Stock ISP blew to white. AstroScan 15-stop RAW HDR reveals crisp translucent comb ribs with velvety shadow tone.
- **Zone C (Translucent Blue+Black Spider):** Aggressive stock ISP temporal denoise blurs delicate spider legs into muddy gray blobs. Calibrated ISP32 HDR sharpens every leg edge against clean PEI texture, and 10-bit RAW removes ISP smear completely.
- **Zone D (Steel Z-Leadscrew & Matte Black Chassis):** Specular steel threads next to a matte black frame are a brutal dynamic-range test. Both calibrated ISP32 HDR and AstroScan 15-stop RAW preserve gleaming thread reflections and deep black anodized chassis texture at the same time.

### Upgrading AstroScan's Own Tone Mapping: Hue-Preserving ACES Filmic Color Science

Once the live 24 fps ISP feed looked punchy and deep, we noticed our original AstroScan v2.0 RAW captures looked slightly flat and milky in the black chassis shadows, with bright orange prints drifting slightly pale. The culprit was classic per-channel tone compression (`x / (1 + 0.18x)`) paired with an aggressive shadow lift (`0.6` to `1.0`).

In v2.1.0, we upgraded **all three engines identically** (`astroscan_core.c` for FTLC-WASM and ARM64 C, plus `astroscan_webgpu.mjs` WGSL shaders) to a **Hue-Preserving ACES Filmic** curve: subtle optical flare-floor subtraction (`0.002`), luminance-domain ACES shoulder + gentle `0.38x` shadow lift, soft per-channel knee without adding blue into warm highlights, a 22% smoothstep S-curve (punchy contrast with `0.0%` hard black crush), and mild `1.06x` Rec.709 vibrance:

![AstroScan v2.1 Color Science Upgrade: Stock vs Old v2.0 vs New ACES Filmic](media/fig11_astroscan_color_upgrade.jpg)

---

## Part 3: Live H.264 WebRTC Inside the Studio, Real RK3562 CPU Load, and 60 fps WebGL2 Color Grading

Having a clean `24 fps` hardware ISP feed solved everyday monitoring, while Studio 4x-V solved macro inspection. To bring everything together in one tab without switching between Fluidd and AstroScan, we wired the printer's hardware H.264 WebRTC pipeline straight into `http://<U1_IP>/astroscan/` alongside four interactive live tools:

![Zero-PC Studio UI with Live Color, Chamber LED, ISP Presets, and 8-Handle Crop Box](media/fig8_live_color_studio.jpg)

1. **Live Hardware H.264 WebRTC Video Right on the Studio Canvas (`POST /webrtc` + Auto `/live_mjpeg` Fallback):**
   A tiny 25-line signaling proxy in `u1_astroscan_daemon.py` connects directly to `/tmp/capture-mipi-webrtc.sock`. When you open `http://<U1_IP>/astroscan/`, the browser opens an `RTCPeerConnection` and feeds every decoded hardware H.264 frame (`18` to `24.5 fps` depending on LED brightness) straight into our WebGL2-graded canvas via `requestVideoFrameCallback`, automatically falling back to `/live_mjpeg` if WebRTC is unavailable. It also auto-pauses cleanly whenever you kick off a RAW or Studio scan, then resumes the moment the capture finishes.
2. **Real Measured Chip Load While Actively Streaming WebRTC Live HDR:**
   We measured the RK3562 live via `/proc/stat` and `/proc/<pid>/stat` while the browser was actively streaming hardware H.264 WebRTC ISP32 HDR video:

| Process / Metric on Live RK3562 | Measured CPU (`100%` = 1 core, `400%` = 4-core chip) | Share of 4-Core Chip | Memory (`VmRSS`) |
|---|---:|---:|---:|
| **Total Chip Busy (4x Cortex-A53)** | `55.2%` sum (`loadavg 0.66`, **`46.1 C`**) | **`13.8%` busy (`86.2%` idle)** | `388 / 962 MB` used |
| `capture-v4l2-raw-mpp` (Hardware H.264 MPP) | `6.0%` | `1.5%` | `11.8 MB` |
| `u1_astroscan_daemon.py` (`nice 19`, `ionice -c 3`) | `5.2%` | `1.3%` | `14.2 MB` |
| `stream-webrtc` (H.264 RTP/ICE) | `2.0%` | `0.5%` | `11.5 MB` |
| `rkaiq_3A_server` (Hardware ISP32 HDR) | `1.2%` | `0.3%` | `8.2 MB` |

   Because `ADRC`, `OverExpCtrl`, the 49-point filmic `agamma` LUT, `cproc`, and H.264 encoding all execute inside fixed-function Rockchip ISP32 and MPP hardware silicon, the entire **Live Hardware HDR + H.264 WebRTC + AstroScan** stack consumes just **`~3.6%` of the 4-core chip** in total, leaving **`86%+` CPU headroom** free for Klipper.
3. **Continuous Live 10-Bit RAW & 15-Stop Dual-Exposure HDR Video (`GET /stream/live_raw`):**
   A zero-disk streaming endpoint pipes `/dev/video0` directly through our 60-row `libba10_accum_aarch64.so` unpacker (`< 15 MB` U1 RSS, `0 B` `/dev/shm`, zero Z movement, safe mid-print) straight into the browser's WebGPU shaders:
   - **`Live 10-bit RAW`:** Continuous single-exposure `66.7 ms` base-ISO 10-bit linear RAW rendered in **`30 ms/frame`** on WebGPU (zero exposure-switch latency).
   - **`Live 15-Stop HDR`:** Continuous alternating `100 ms + 400 ms` bloom-safe MVUE HDR pairs rendered in **`39 ms/frame`** on WebGPU.
   - Stopping the stream or closing the browser tab automatically restores the `24 fps` WebRTC feed within ~2.4 seconds.
4. **Live Chamber LED Dimmer (`POST /led`), 60 fps WebGL2 Color Grading, and Native Trackpad UX:**
   - A live `0%` to `100%` **Chamber LED** slider (`Off / 35% / 60% / 100%` quick buttons) talks directly to Moonraker's `cavity_led` pin to cut specular glare physically before photons hit the lens.
   - A lightweight **60 fps WebGL2 post-grade shader** runs in `< 1.5 ms` right on top of the live WebRTC video, live RAW stream, or captured scans without re-capturing a single frame: **Exposure (EV)**, **Highlights Recovery**, **Shadows Lift**, **Filmic Contrast**, **Temp / Tint**, **Saturation**, 4 saved presets, and a **1-click `Pick Gray` WB Eyedropper** that neutralizes LED color cast from any gray/black gantry rail.
   - Smooth cursor-anchored macOS trackpad pinch-to-zoom (`Math.exp()` scaling), 2-finger 2D panning when zoomed in, an 8-handle draggable/resizable cyan ROI crop box, and an optional before/after split handle across both live streams and captured scans.

---

## Try It Yourself (Open Source, 1-Command Install)

Everything is MIT-licensed, offline unit-tested, and packaged as both a `paxx12` Extended Firmware overlay and a **`277 KB` Bespok3d `.b3` declarative plugin** (zero live `pip`, zero Python companion needed):

- **GitHub Repository & `v2.1.0` Release:** `https://github.com/TheSeanLavery/snapmaker-u1-astroscan`

```bash
git clone https://github.com/TheSeanLavery/snapmaker-u1-astroscan.git
cd snapmaker-u1-astroscan
./paxx12_overlay/deploy_ssh.sh <YOUR_U1_IP>
```

Then open **`http://<YOUR_U1_IP>/astroscan/`** in any browser on Mac, Windows, Linux, iOS, or Android. No companion app, no cloud, and no AI hallucination: just pure sensor physics squeezed out of the silicon already sitting inside your printer.
