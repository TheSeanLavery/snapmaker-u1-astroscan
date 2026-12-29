"""Offline unit tests for snapmaker-u1-astroscan (runs in CI without printer hardware)."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent


class TestAstroScanStandalone(unittest.TestCase):
    def test_shell_scripts_syntax(self) -> None:
        scripts = [
            REPO / "paxx12_overlay" / "install.sh",
            REPO / "paxx12_overlay" / "uninstall.sh",
            REPO / "paxx12_overlay" / "deploy_ssh.sh",
            REPO / "paxx12_overlay" / "overlays" / "mods" / "astroscan" / "etc" / "init.d" / "S99astroscan",
        ]
        for s in scripts:
            r = subprocess.run(["sh", "-n", str(s)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"sh -n failed for {s}: {r.stderr}")

    def test_daemon_safety_flags_in_init_script(self) -> None:
        txt = (REPO / "paxx12_overlay" / "overlays" / "mods" / "astroscan" / "etc" / "init.d" / "S99astroscan").read_text()
        self.assertIn("cgroup_limit 24M", txt)
        self.assertIn("limits_enter astroscan", txt)
        self.assertIn("-N 19", txt)
        self.assertIn("ionice", txt)
        self.assertIn("-c 3", txt)

    def test_b3_builder_passes(self) -> None:
        r = subprocess.run([sys.executable, str(REPO / "bespok3d_b3" / "build_b3.py")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        b3 = REPO / "bespok3d_b3" / "dist" / "astroscan-u1-1.0.0.b3"
        self.assertTrue(b3.is_file())
        self.assertLess(b3.stat().st_size, 500 * 1024)

    def test_engine_uncalibrated_fallback_and_quick_decode(self) -> None:
        from astroscan import engine as ae

        with tempfile.TemporaryDirectory() as td:
            cal = ae.CalibrationStore(printer_ip="127.0.0.1", cal_dir=pathlib.Path(td) / "cal", auto_fetch_iq=False)
            st = cal.get_status()
            self.assertTrue(st["uncalibrated"])
            self.assertFalse(st["has_master_dark"])

            # Synthetic 4-frame uint16 GRBG Bayer sum
            rng = np.random.default_rng(42)
            raw_sum = (64.25 * 4 + rng.integers(80, 320, size=(1080, 1920))).astype(np.uint16)
            out_dir = pathlib.Path(td) / "out"
            res = ae.process_live_quick(raw_sum, n_frames=4, cal_store=cal, roi=[200, 360, 400, 560], out_dir=out_dir)
            self.assertTrue((out_dir / "champion_rgb.png").is_file())
            self.assertTrue(res["metrics"]["uncalibrated"])

    def test_standalone_server_ui_and_config_switch(self) -> None:
        from astroscan.server import serve

        with tempfile.TemporaryDirectory() as td:
            srv = serve(host="127.0.0.1", port=0, u1_ip="127.0.0.1", u1_port=1, data_dir=pathlib.Path(td))
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
                    html = r.read().decode("utf-8")
                    self.assertEqual(r.status, 200)
                    self.assertIn("Snapmaker U1 AstroScan", html)
                    self.assertIn("form-u1-ip", html)
                    self.assertNotIn("PrintSim Studio", html)

                # Switch printer IP via POST /api/astroscan/config
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/astroscan/config",
                    data=json.dumps({"u1_ip": "10.0.0.42", "u1_port": 8290}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    cfg = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(cfg["ok"])
                    self.assertEqual(cfg["u1_ip"], "10.0.0.42")

                # Verify printing lock returns 409 immediately
                req2 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/astroscan/run",
                    data=json.dumps({"mode": "studio_astro", "simulate_printing": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    urllib.request.urlopen(req2, timeout=5)
                    self.fail("Expected HTTP 409 when simulate_printing=True")
                except urllib.error.HTTPError as e:
                    self.assertEqual(e.code, 409)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
