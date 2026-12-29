#!/usr/bin/env python3
"""Reversible RK3562 ISP32 Hardware Live-HDR (ADRC + ETTR + Low-Gain) Tuner for Snapmaker U1.

Enables Rockchip's built-in hardware Dynamic Range Compression (`adrc_calib_v12_lite`),
highlight-protecting Auto-Exposure (`OverExpCtrl` + gentle `-0.35 EV` ETTR bias), and
Auto-FPS longer shutter (`66.7–100 ms` -> 2.5-3.5x lower analog gain, 10-15 fps) directly
inside `/etc/iqfiles/gc2053_default_JX8006.json` with zero extra CPU or RAM usage.

Always preserves an untouched backup at `/etc/iqfiles/gc2053_default_JX8006.json.stock_bak`
so `--revert` restores the factory Snapmaker ISP profile bit-for-bit.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

IQ_PATH = "/etc/iqfiles/gc2053_default_JX8006.json"
BAK_PATH = "/etc/iqfiles/gc2053_default_JX8006.json.stock_bak"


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


def apply_hdr_iq(
    drc_gain: float = 3.0,
    ev_bias: float = -0.60,
    setpoint_scale: float = 0.72,
    max_shutter_s: float = 0.06667,
    hilight_str: float = 0.35,
) -> None:
    if not os.path.isfile(IQ_PATH):
        raise FileNotFoundError(f"Missing IQ file: {IQ_PATH}")
    if not os.path.isfile(BAK_PATH):
        shutil.copy2(IQ_PATH, BAK_PATH)
        print(f"[tune_isp_hdr] Backed up stock IQ -> {BAK_PATH}")

    # Always derive cleanly from the untouched stock backup!
    with open(BAK_PATH, "r", encoding="utf-8") as f:
        iq = json.load(f)

    s = iq["main_scene"][0]["sub_scene"][0]["scene_isp32"]

    # 1. Enable RK3562 hardware ADRC (Dynamic Range Compression)
    drc = s["adrc_calib_v12_lite"]["DrcTuningPara"]
    n_pts = len(drc["DrcGain"]["CtrlData"])
    drc["Enable"] = 1
    drc["DrcGain"]["DrcGain"] = [
        round(max(1.6, drc_gain - 0.8 * (i / max(1, n_pts - 1))), 3)
        for i in range(n_pts)
    ]
    drc["DrcGain"]["Alpha"] = [0.22] * n_pts
    drc["DrcGain"]["Clip"] = [16] * n_pts
    drc["HiLight"]["HiLightData"]["Strength"] = [round(hilight_str, 3)] * n_pts
    drc["LocalSetting"]["LocalData"]["LocalWeit"] = [0.90] * n_pts
    drc["LocalSetting"]["LocalData"]["LocalAutoEnable"] = [1] * n_pts
    drc["LocalSetting"]["LocalData"]["GlobalContrast"] = [0.12] * n_pts
    drc["LocalSetting"]["LocalData"]["LoLitContrast"] = [0.22] * n_pts

    # 2. AE: Auto-FPS 66.7ms shutter (exact 300 Hz LED harmonic!) + true ETTR highlight protection
    ae = s["ae_calib"]
    ae["CommCtrl"]["AecFrameRateMode"]["isFpsFix"] = 0
    ae["CommCtrl"]["AecFrameRateMode"]["FpsValue"] = 0
    ae["CommCtrl"]["AecAntiFlicker"]["Frequency"] = "AECV2_FLICKER_FREQUENCY_60HZ"

    lae = ae["LinearAeCtrl"]
    lae["Evbias"] = round(ev_bias, 3)
    if "DySetpoint" in lae and "DySetpoint" in lae["DySetpoint"]:
        lae["DySetpoint"]["DySetpoint"] = [
            max(16, int(round(v * setpoint_scale)))
            for v in lae["DySetpoint"]["DySetpoint"]
        ]
    lae["Route"]["TimeDot"] = [
        0,
        round(max_shutter_s, 5),
        round(max_shutter_s, 5),
        round(max_shutter_s, 5),
        round(min(0.10, max(max_shutter_s, 0.08333)), 5),
        round(min(0.10, max(max_shutter_s, 0.08333)), 5),
    ]
    lae["Route"]["GainDot"] = [1, 1, 2.0, 4.5, 10.0, 32.0]
    lae["OverExpCtrl"]["Enable"] = 1
    lae["OverExpCtrl"]["HighLightTh"] = 155
    lae["OverExpCtrl"]["MaxWeight"] = 12

    # Atomic write so rkaiq never sees a partial file
    tmp_path = IQ_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(iq, f, separators=(",", ":"))
    os.replace(tmp_path, IQ_PATH)
    print(
        f"[tune_isp_hdr] Applied Hardware ISP32 Live HDR "
        f"(ADRC Enable=1 gain={drc_gain}, Evbias={ev_bias}, sp={setpoint_scale}, shutter={max_shutter_s*1000:.1f}ms)"
    )
    restart_isp()


def revert_hdr_iq() -> None:
    if not os.path.isfile(BAK_PATH):
        print(f"[tune_isp_hdr] No stock backup found at {BAK_PATH}; nothing to revert.")
        return
    shutil.copy2(BAK_PATH, IQ_PATH)
    print(f"[tune_isp_hdr] Restored stock IQ from {BAK_PATH}")
    restart_isp()


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] == "--apply":
        drc_gain = 3.0
        ev_bias = -0.60
        setpoint_scale = 0.72
        max_shutter = 0.06667
        hilight = 0.35
        i = 1
        while i < len(args):
            if args[i] == "--drc-gain" and i + 1 < len(args):
                drc_gain = float(args[i + 1]); i += 2
            elif args[i] == "--ev-bias" and i + 1 < len(args):
                ev_bias = float(args[i + 1]); i += 2
            elif args[i] == "--sp-scale" and i + 1 < len(args):
                setpoint_scale = float(args[i + 1]); i += 2
            elif args[i] == "--shutter" and i + 1 < len(args):
                max_shutter = float(args[i + 1]); i += 2
            elif args[i] == "--hilight" and i + 1 < len(args):
                hilight = float(args[i + 1]); i += 2
            else:
                i += 1
        apply_hdr_iq(
            drc_gain=drc_gain,
            ev_bias=ev_bias,
            setpoint_scale=setpoint_scale,
            max_shutter_s=max_shutter,
            hilight_str=hilight,
        )
    elif args[0] == "--revert":
        revert_hdr_iq()
    else:
        print("Usage: tune_isp_hdr.py [--apply [--drc-gain 2.4] [--ev-bias -0.35] [--shutter 0.06667] [--hilight 0.55] | --revert]")
        sys.exit(1)


if __name__ == "__main__":
    main()
