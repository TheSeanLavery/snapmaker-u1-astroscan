#!/usr/bin/env python3
"""Declarative `.b3` archive builder & validator for U1 AstroScan (`astroscan-u1`).

Packages `u1_astroscan_daemon.py` + `libba10_accum_aarch64.so` + declarative
manifest, templates, service descriptor, and docs into a standard ZIP-inspectable
`.b3` bundle (< 500 KB, zero live `pip`, SHA-256 integrity manifest).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
PLUGIN_DIR = HERE / "astroscan-u1"
DAEMON_DIR = HERE.parent / "u1_daemon"
WEB_DIR = HERE.parent / "astroscan" / "web"
OUT_DIR = HERE / "dist"

MAX_B3_BYTES = 500 * 1024  # 500 KB budget (compressed daemon + FTLC ARM64 + FTLC WASM + WebGPU UI!)
FORBIDDEN_PATTERNS = ("pip install", "pip3 install", "apt-get", "git clone", "curl | sh")
WEB_FILES = (
    "astroscan.html",
    "astroscan_stream.mjs",
    "astroscan_webgpu.mjs",
    "astroscan_wasm.mjs",
    "astroscan_core.wasm",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_and_validate() -> pathlib.Path:
    manifest_path = PLUGIN_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Basic declarative schema checks
    for req_key in ("name", "title", "version", "description", "publisher", "settings", "destinations", "services"):
        if req_key not in manifest:
            raise ValueError(f"manifest.json missing required field: {req_key}")
    if manifest.get("python_dependencies"):
        raise ValueError("astroscan-u1 must have zero live python_dependencies!")

    daemon_py = DAEMON_DIR / "u1_astroscan_daemon.py"
    accel_so = DAEMON_DIR / "libba10_accum_aarch64.so"
    if not daemon_py.is_file():
        raise FileNotFoundError(f"Missing {daemon_py}")

    # Collect archive members (arcname -> bytes)
    members: dict[str, bytes] = {}
    for p in sorted(PLUGIN_DIR.rglob("*")):
        if p.is_file():
            rel = p.relative_to(PLUGIN_DIR).as_posix()
            members[rel] = p.read_bytes()

    # Stage shared daemon payload + FTLC ARM64 CLI + ISP HDR tuner + Zero-PC WebGPU/WASM UI into files/
    members["files/u1_astroscan_daemon.py"] = daemon_py.read_bytes()
    if accel_so.is_file():
        members["files/libba10_accum_aarch64.so"] = accel_so.read_bytes()
    cli_bin = DAEMON_DIR / "astroscan_u1_arm64"
    if cli_bin.is_file():
        members["files/astroscan_u1_arm64"] = cli_bin.read_bytes()
    isp_tuner = HERE.parent / "paxx12_overlay" / "tune_isp_hdr.py"
    if isp_tuner.is_file():
        members["files/astroscan_tune_isp_hdr.py"] = isp_tuner.read_bytes()
    for wf in WEB_FILES:
        wp = WEB_DIR / wf
        if not wp.is_file():
            raise FileNotFoundError(f"Missing web asset: {wp}")
        members[f"files/web/{wf}"] = wp.read_bytes()

    # Validate every destination source exists in archive
    for dest in manifest["destinations"]:
        src = dest["source"]
        if src not in members:
            raise FileNotFoundError(f"Destination source missing from bundle: {src}")

    # Validate every service descriptor is valid JSON
    for svc in manifest["services"]:
        desc_path = svc["descriptor"]
        if desc_path not in members:
            raise FileNotFoundError(f"Service descriptor missing: {desc_path}")
        json.loads(members[desc_path].decode("utf-8"))

    # Validate zero live pip / arbitrary shell commands in all text files
    for rel, raw in members.items():
        if rel.endswith((".so", ".wasm")) or rel.endswith("astroscan_u1_arm64"):
            continue
        txt = raw.decode("utf-8", errors="ignore").lower()
        for bad in FORBIDDEN_PATTERNS:
            if bad in txt:
                raise ValueError(f"Forbidden live-install pattern {bad!r} found in {rel}")

    # Compute deterministic SHA-256 checksums for all payload files
    checksums = {rel: sha256_bytes(raw) for rel, raw in sorted(members.items())}
    members["checksums.json"] = (json.dumps({"algorithm": "sha256", "files": checksums}, indent=2) + "\n").encode("utf-8")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{manifest['name']}-{manifest['version']}.b3"

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in sorted(members.keys()):
            zi = zipfile.ZipInfo(rel, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            if rel.endswith(".py") or rel.endswith("astroscan_u1_arm64"):
                zi.external_attr = 0o755 << 16
            else:
                zi.external_attr = 0o644 << 16
            zf.writestr(zi, members[rel])

    size_bytes = out_path.stat().st_size
    if size_bytes >= MAX_B3_BYTES:
        raise ValueError(f"Archive too large: {size_bytes} B >= {MAX_B3_BYTES} B limit")

    # Verify archive integrity via ZipFile.testzip()
    with zipfile.ZipFile(out_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupt zip member: {bad_member}")
        names = zf.namelist()

    print(f"[build_b3] Built {out_path} ({size_bytes / 1024.0:.1f} KB, {len(names)} files) — VALID")
    for n in names:
        print(f"  - {n}")
    return out_path


if __name__ == "__main__":
    try:
        build_and_validate()
    except Exception as exc:
        print(f"[build_b3] FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
