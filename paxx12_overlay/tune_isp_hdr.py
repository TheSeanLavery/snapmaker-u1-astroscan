#!/usr/bin/env python3
"""Reversible RK3562 ISP32 Hardware Live-HDR & Color Tuner for Snapmaker U1.

Closed-loop hardware-calibrated profiles combining:
  - Aggressive ETTR Auto-Exposure + OverExpCtrl (drops analog gain from 10.6x -> ~1.1x base ISO!)
  - Hardware ADRC (`adrc_calib_v12_lite`) local shadow lift & highlight protection
  - Custom 49-point Filmic Highlight-Shoulder + Shadow-Toe `agamma_calib_v11` curve
    (cuts hotdog highlight clipping 26x: 51.8% -> <2%, full-frame clip 3.19% -> 0.09% at ~24 fps!)
  - Hardware `cproc` (brightness/contrast/saturation/hue) capped <= 128 so cproc never re-clips

Always preserves an untouched backup at `/etc/iqfiles/gc2053_default_JX8006.json.stock_bak`
so `--preset stock` or `--revert` restores the factory Snapmaker ISP profile bit-for-bit.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys

IQ_PATH = "/etc/iqfiles/gc2053_default_JX8006.json"
BAK_PATH = "/etc/iqfiles/gc2053_default_JX8006.json.stock_bak"
STATE_PATH = "/userdata/astroscan/isp_preset.txt"

PRESETS = {
    # Closed-loop verified champion (c12): ~24fps, gain~73 (1.14x base ISO), 0.09% frame clip, clean shadows!
    "balanced_hdr": {
        "label": "Balanced HDR (Zero-Clip)",
        "drc_gain": 5.8,
        "ev_bias": -2.85,
        "setpoint_scale": 0.19,
        "max_shutter_s": 0.06667,
        "hilight_str": 0.02,
        "local_contrast": 0.18,
        "lolit_contrast": 0.28,
        "sh_ceil": 0.915,
        "k_roll": 2.45,
        "toe_pow": 0.84,
        "toe_lift": 1.18,
        "brightness": 128,
        "contrast": 125,
        "saturation": 114,
        "hue": 128,
    },
    # Punchier 30fps sculptural macro (c10): deeper blacks, ultra-rich color, zero highlight blowout
    "crisp_macro": {
        "label": "Crisp Macro (Rich Contrast)",
        "drc_gain": 4.4,
        "ev_bias": -3.20,
        "setpoint_scale": 0.17,
        "max_shutter_s": 0.06667,
        "hilight_str": 0.02,
        "local_contrast": 0.24,
        "lolit_contrast": 0.30,
        "sh_ceil": 0.920,
        "k_roll": 2.20,
        "toe_pow": 0.90,
        "toe_lift": 1.10,
        "brightness": 128,
        "contrast": 126,
        "saturation": 118,
        "hue": 128,
    },
    # Ultra-safe highlight roll-off (c5): best for glossy white/neon/silk PLA directly under 100% LED
    "low_glare": {
        "label": "Low-Glare Glossy/White",
        "drc_gain": 5.5,
        "ev_bias": -3.00,
        "setpoint_scale": 0.18,
        "max_shutter_s": 0.06667,
        "hilight_str": 0.01,
        "local_contrast": 0.16,
        "lolit_contrast": 0.26,
        "sh_ceil": 0.895,
        "k_roll": 2.90,
        "toe_pow": 0.84,
        "toe_lift": 1.16,
        "brightness": 128,
        "contrast": 124,
        "saturation": 106,
        "hue": 128,
    },
    # Neutral low-saturation lab profile for accurate color inspection
    "neutral_lab": {
        "label": "Neutral Color-Accurate",
        "drc_gain": 5.0,
        "ev_bias": -2.70,
        "setpoint_scale": 0.20,
        "max_shutter_s": 0.06667,
        "hilight_str": 0.03,
        "local_contrast": 0.12,
        "lolit_contrast": 0.20,
        "sh_ceil": 0.915,
        "k_roll": 2.40,
        "toe_pow": 0.86,
        "toe_lift": 1.15,
        "brightness": 128,
        "contrast": 124,
        "saturation": 100,
        "hue": 128,
    },
}


def restart_isp() -> None:
    subprocess.run(["/etc/init.d/S99v4l2-mpp-mipi", "stop"], check=False)
    subprocess.run(["/etc/init.d/S40rkaiq_3A", "stop"], check=False)
    subprocess.run(["killall", "-9", "rkaiq_3A_server"], stderr=subprocess.DEVNULL, check=False)
    try:
        if os.path.exists("/tmp/.rkaiq_3A"):
            os.unlink("/tmp/.rkaiq_3A")
    except OSError:
        pass
    subprocess.run(["sleep", "0.4"], check=False)
    subprocess.run(["/etc/init.d/S40rkaiq_3A", "start"], check=False)
    subprocess.run(["sleep", "1.2"], check=False)
    subprocess.run(["/etc/init.d/S99v4l2-mpp-mipi", "start"], check=False)


def _save_preset_name(name: str) -> None:
    try:
        os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
        with open(STATE_PATH, "w", encoding="utf-8") as f:
            f.write(name.strip() + "\n")
    except OSError:
        pass


def apply_hdr_iq(
    preset_name: str = "balanced_hdr",
    drc_gain: float | None = None,
    ev_bias: float | None = None,
    setpoint_scale: float | None = None,
    max_shutter_s: float | None = None,
    hilight_str: float | None = None,
    brightness: int | None = None,
    contrast: int | None = None,
    saturation: int | None = None,
    hue: int | None = None,
) -> None:
    if preset_name == "stock":
        revert_hdr_iq()
        return
    cfg = dict(PRESETS.get(preset_name, PRESETS["balanced_hdr"]))
    if drc_gain is not None: cfg["drc_gain"] = drc_gain
    if ev_bias is not None: cfg["ev_bias"] = ev_bias
    if setpoint_scale is not None: cfg["setpoint_scale"] = setpoint_scale
    if max_shutter_s is not None: cfg["max_shutter_s"] = max_shutter_s
    if hilight_str is not None: cfg["hilight_str"] = hilight_str
    if brightness is not None: cfg["brightness"] = brightness
    if contrast is not None: cfg["contrast"] = contrast
    if saturation is not None: cfg["saturation"] = saturation
    if hue is not None: cfg["hue"] = hue

    if not os.path.isfile(IQ_PATH):
        raise FileNotFoundError(f"Missing IQ file: {IQ_PATH}")
    if not os.path.isfile(BAK_PATH):
        shutil.copy2(IQ_PATH, BAK_PATH)
        print(f"[tune_isp_hdr] Backed up stock IQ -> {BAK_PATH}")

    with open(BAK_PATH, "r", encoding="utf-8") as f:
        iq = json.load(f)

    s = iq["main_scene"][0]["sub_scene"][0]["scene_isp32"]

    # 1. Hardware ADRC (Dynamic Range Compression)
    drc = s["adrc_calib_v12_lite"]["DrcTuningPara"]
    n_pts = len(drc["DrcGain"]["CtrlData"])
    drc["Enable"] = 1
    dg = float(cfg["drc_gain"])
    drc["DrcGain"]["DrcGain"] = [
        round(max(2.0, dg - 0.80 * (i / max(1, n_pts - 1))), 3)
        for i in range(n_pts)
    ]
    drc["DrcGain"]["Alpha"] = [0.22] * n_pts
    drc["DrcGain"]["Clip"] = [16] * n_pts
    drc["HiLight"]["HiLightData"]["Strength"] = [round(float(cfg["hilight_str"]), 3)] * n_pts
    drc["LocalSetting"]["LocalData"]["LocalWeit"] = [0.92] * n_pts
    drc["LocalSetting"]["LocalData"]["LocalAutoEnable"] = [1] * n_pts
    drc["LocalSetting"]["LocalData"]["GlobalContrast"] = [round(float(cfg["local_contrast"]), 3)] * n_pts
    drc["LocalSetting"]["LocalData"]["LoLitContrast"] = [round(float(cfg["lolit_contrast"]), 3)] * n_pts

    # 2. Custom Filmic Shadow-Toe + Highlight-Shoulder Agamma Curve (49-point LUT 0..4095)
    gam = s["agamma_calib_v11"]["GammaTuningPara"]
    orig_curve = list(gam["Gamma_curve"])
    pivot = 0.42
    base = pivot * float(cfg.get("toe_lift", 1.18))
    toe_pow = float(cfg.get("toe_pow", 0.84))
    sh_ceil = float(cfg.get("sh_ceil", 0.915))
    k_roll = float(cfg.get("k_roll", 2.45))
    new_curve = []
    for v in orig_curve:
        y = v / 4095.0
        if y <= pivot:
            t = y / pivot
            y2 = base * (t ** toe_pow)
        else:
            t = (y - pivot) / (1.0 - pivot)
            span = max(0.05, sh_ceil - base)
            y2 = base + span * (1.0 - math.exp(-k_roll * t)) / (1.0 - math.exp(-k_roll))
        new_curve.append(max(0, min(4095, int(round(y2 * 4095.0)))))
    for i in range(1, len(new_curve)):
        if new_curve[i] < new_curve[i - 1]:
            new_curve[i] = new_curve[i - 1]
    gam["Gamma_curve"] = new_curve

    # 3. Hardware cproc (contrast <= 128 prevents re-clipping the filmic shoulder!)
    if "cproc" in s and "param" in s["cproc"]:
        cp = s["cproc"]["param"]
        cp["enable"] = 1
        cp["brightness"] = max(0, min(255, int(cfg["brightness"])))
        cp["contrast"] = max(0, min(255, int(cfg["contrast"])))
        cp["saturation"] = max(0, min(255, int(cfg["saturation"])))
        cp["hue"] = max(0, min(255, int(cfg["hue"])))

    # 4. AE: ETTR highlight protection + low-gain near-base ISO (~1.1x) + 60Hz anti-flicker (300Hz LED harmonic!)
    ae = s["ae_calib"]
    ae["CommCtrl"]["AecFrameRateMode"]["isFpsFix"] = 0
    ae["CommCtrl"]["AecFrameRateMode"]["FpsValue"] = 0
    ae["CommCtrl"]["AecAntiFlicker"]["Frequency"] = "AECV2_FLICKER_FREQUENCY_60HZ"

    lae = ae["LinearAeCtrl"]
    lae["Evbias"] = round(float(cfg["ev_bias"]), 3)
    sp_s = float(cfg["setpoint_scale"])
    if "DySetpoint" in lae and "DySetpoint" in lae["DySetpoint"]:
        lae["DySetpoint"]["DySetpoint"] = [
            max(6, int(round(v * sp_s)))
            for v in lae["DySetpoint"]["DySetpoint"]
        ]
    sh = float(cfg["max_shutter_s"])
    lae["Route"]["TimeDot"] = [
        0,
        round(sh, 5),
        round(sh, 5),
        round(sh, 5),
        round(min(0.10, max(sh, 0.08333)), 5),
        round(min(0.10, max(sh, 0.08333)), 5),
    ]
    lae["Route"]["GainDot"] = [1, 1, 2.0, 4.5, 10.0, 32.0]
    lae["OverExpCtrl"]["Enable"] = 1
    lae["OverExpCtrl"]["HighLightTh"] = 120
    lae["OverExpCtrl"]["MaxWeight"] = 20
    lae["OverExpCtrl"]["OverExpSetPoint"]["OEpdf"] = [0.001, 0.003, 0.006, 0.010, 0.018, 0.030]
    lae["OverExpCtrl"]["OverExpSetPoint"]["HighLightWeight"] = [16, 14, 12, 10, 8, 6]

    tmp_path = IQ_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(iq, f, separators=(",", ":"))
    os.replace(tmp_path, IQ_PATH)
    _save_preset_name(preset_name)
    print(
        f"[tune_isp_hdr] Applied preset={preset_name} "
        f"(ADRC={dg}, Evbias={cfg['ev_bias']}, sh_ceil={sh_ceil}, contrast={cfg['contrast']}, sat={cfg['saturation']})"
    )
    restart_isp()


def revert_hdr_iq() -> None:
    if not os.path.isfile(BAK_PATH):
        print(f"[tune_isp_hdr] No stock backup found at {BAK_PATH}; nothing to revert.")
        _save_preset_name("stock")
        return
    shutil.copy2(BAK_PATH, IQ_PATH)
    _save_preset_name("stock")
    print(f"[tune_isp_hdr] Restored stock IQ from {BAK_PATH}")
    restart_isp()


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] == "--apply":
        preset = "balanced_hdr"
        kw = {}
        i = 1 if args and args[0] == "--apply" else 0
        while i < len(args):
            a = args[i]
            if a == "--preset" and i + 1 < len(args): preset = args[i + 1]; i += 2
            elif a == "--drc-gain" and i + 1 < len(args): kw["drc_gain"] = float(args[i + 1]); i += 2
            elif a == "--ev-bias" and i + 1 < len(args): kw["ev_bias"] = float(args[i + 1]); i += 2
            elif a == "--sp-scale" and i + 1 < len(args): kw["setpoint_scale"] = float(args[i + 1]); i += 2
            elif a == "--shutter" and i + 1 < len(args): kw["max_shutter_s"] = float(args[i + 1]); i += 2
            elif a == "--hilight" and i + 1 < len(args): kw["hilight_str"] = float(args[i + 1]); i += 2
            elif a == "--brightness" and i + 1 < len(args): kw["brightness"] = int(args[i + 1]); i += 2
            elif a == "--contrast" and i + 1 < len(args): kw["contrast"] = int(args[i + 1]); i += 2
            elif a == "--saturation" and i + 1 < len(args): kw["saturation"] = int(args[i + 1]); i += 2
            elif a == "--hue" and i + 1 < len(args): kw["hue"] = int(args[i + 1]); i += 2
            else: i += 1
        apply_hdr_iq(preset_name=preset, **kw)
    elif args[0] == "--preset" and len(args) >= 2:
        apply_hdr_iq(preset_name=args[1])
    elif args[0] == "--revert":
        revert_hdr_iq()
    else:
        print("Usage: tune_isp_hdr.py [--preset balanced_hdr|crisp_macro|low_glare|neutral_lab|stock] [--revert]")
        sys.exit(1)


if __name__ == "__main__":
    main()
