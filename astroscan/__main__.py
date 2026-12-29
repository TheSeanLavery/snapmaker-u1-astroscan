#!/usr/bin/env python3
"""CLI entrypoint for `u1-astroscan` / `python -m astroscan`."""

from __future__ import annotations

import argparse
import pathlib
import webbrowser

from . import __version__
from .server import serve


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="u1-astroscan",
        description="Snapmaker U1 AstroScan 4x-V RAW Super-Resolution Companion Studio",
    )
    ap.add_argument("--ip", default=None, help="Snapmaker U1 IP or hostname (saved in ~/.astroscan/config.json)")
    ap.add_argument("--u1-port", type=int, default=8290, help="U1 AstroScan daemon port (default: 8290)")
    ap.add_argument("--host", default="127.0.0.1", help="Local bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8280, help="Local companion web UI port (default: 8280)")
    ap.add_argument("--data-dir", default=None, help="Calibration & scan storage dir (default: ~/.astroscan)")
    ap.add_argument("--open", action="store_true", help="Open the companion UI in your default browser")
    ap.add_argument("--version", action="version", version=f"snapmaker-u1-astroscan {__version__}")
    args = ap.parse_args()

    srv = serve(
        host=args.host,
        port=args.port,
        u1_ip=args.ip,
        u1_port=args.u1_port,
        data_dir=pathlib.Path(args.data_dir) if args.data_dir else None,
    )
    url = f"http://localhost:{args.port}/"
    print(f"Snapmaker U1 AstroScan Studio v{__version__}")
    print(f"  Companion UI : {url}")
    print(f"  Target U1    : http://{srv.app_state.u1_ip}:{srv.app_state.u1_port}")
    print(f"  Data Dir     : {srv.app_state.data_dir}")
    if args.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down AstroScan Studio.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
