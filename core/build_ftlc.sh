#!/usr/bin/env bash
# build_ftlc.sh — Build unified pure-C23 AstroScan physics engine with FTLC 0.5.5
# Targets:
#   1. WebAssembly (wasm32-wasi) -> astroscan/web/astroscan_core.wasm
#   2. Local macOS native sanity binary -> core/astroscan_macos_test (if ftlc installed)
#   3. Snapmaker U1 ARM64 Linux (a64-linux) -> u1_daemon/astroscan_u1_arm64
#      + paxx12_overlay/overlays/mods/astroscan/usr/local/bin/astroscan_u1_arm64
#
# Usage:
#   ./core/build_ftlc.sh [--skip-arm64] [--skip-macos] [--skip-wasm]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC_C="${SCRIPT_DIR}/astroscan_core.c"

FTLC_WASM="${FTLC_WASM:-/tmp/ftlc-wasm32-wasi.wasm}"
FTLC_ARM64="${FTLC_ARM64:-/tmp/ftlc-a64-linux}"
FTLC_MACOS="${FTLC_MACOS:-/Users/seanlavery/.local/bin/ftlc}"
U1_HOST="${U1_HOST:-root@192.168.0.230}"

OUT_WASM="${REPO_ROOT}/astroscan/web/astroscan_core.wasm"
OUT_MACOS="${SCRIPT_DIR}/astroscan_macos_test"
OUT_ARM64="${REPO_ROOT}/u1_daemon/astroscan_u1_arm64"
OVERLAY_ARM64="${REPO_ROOT}/paxx12_overlay/overlays/mods/astroscan/usr/local/bin/astroscan_u1_arm64"

DO_WASM=1
DO_MACOS=1
DO_ARM64=1

for arg in "$@"; do
  case "$arg" in
    --skip-wasm)  DO_WASM=0 ;;
    --skip-macos) DO_MACOS=0 ;;
    --skip-arm64) DO_ARM64=0 ;;
    *) echo "Unknown arg: $arg" >&2; exit 2 ;;
  esac
done

# 1. Build WebAssembly (wasm32-wasi) with FTLC 0.5.5 via Node v22 node:wasi
if [ "$DO_WASM" -eq 1 ]; then
  echo "==> [1/3] Compiling ${SRC_C} -> ${OUT_WASM} via FTLC 0.5.5 (wasm32-wasi)..."
  if [ ! -f "$FTLC_WASM" ]; then
    echo "ERROR: FTLC wasm32-wasi compiler not found at ${FTLC_WASM}" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$OUT_WASM")"
  REPO_ROOT="$REPO_ROOT" FTLC_WASM="$FTLC_WASM" node -e '
    import("node:wasi").then(async ({ WASI }) => {
      const fs = await import("node:fs");
      const wasi = new WASI({
        version: "preview1",
        args: [
          "ftlc", "-std=gnu23", "-O3", "-Wall",
          "-o", "/repo/astroscan/web/astroscan_core.wasm",
          "/repo/core/astroscan_core.c"
        ],
        preopens: { "/repo": process.env.REPO_ROOT, "/tmp": "/tmp" },
      });
      const mod = await WebAssembly.compile(fs.readFileSync(process.env.FTLC_WASM));
      const inst = await WebAssembly.instantiate(mod, wasi.getImportObject());
      wasi.start(inst);
    });
  '
  REPO_ROOT="$REPO_ROOT" FTLC_WASM="$FTLC_WASM" node -e '
    import("node:fs").then(async (fs) => {
      const bytes = fs.readFileSync(process.env.REPO_ROOT + "/astroscan/web/astroscan_core.wasm");
      const mod = await WebAssembly.compile(bytes);
      const exps = WebAssembly.Module.exports(mod).map(e => `${e.name}:${e.kind}`);
      console.log("    WASM size:", bytes.length, "bytes");
      console.log("    WASM exports:", exps.join(", "));
      for (const req of [
        "astro_alloc", "astro_free",
        "astro_process_live_quick", "astro_process_live_hdr",
        "astro_process_studio_4x", "astro_calibrate_dark", "memory"
      ]) {
        if (!exps.some(e => e.startsWith(req + ":"))) {
          throw new Error("Missing required WASM export: " + req);
        }
      }
    });
  '
fi

# 2. Build local macOS sanity binary
if [ "$DO_MACOS" -eq 1 ]; then
  if [ -x "$FTLC_MACOS" ]; then
    echo "==> [2/3] Compiling local macOS sanity binary -> ${OUT_MACOS}..."
    "$FTLC_MACOS" -std=gnu23 -O3 -Wall -o "$OUT_MACOS" "$SRC_C" -lm
    ls -lh "$OUT_MACOS"
  else
    echo "==> [2/3] Skipping macOS binary (${FTLC_MACOS} not found)"
  fi
fi

# 3. Build Snapmaker U1 ARM64 Linux binary via FTLC 0.5.5 a64-linux on U1 (/userdata)
if [ "$DO_ARM64" -eq 1 ]; then
  echo "==> [3/3] Compiling ${SRC_C} -> ${OUT_ARM64} via FTLC 0.5.5 (a64-linux on ${U1_HOST})..."
  if [ ! -f "$FTLC_ARM64" ]; then
    echo "ERROR: FTLC a64-linux compiler not found at ${FTLC_ARM64}" >&2
    exit 1
  fi
  REMOTE_TMP="/userdata/.ftlc_build_$$"
  cleanup_remote() {
    ssh -o ConnectTimeout=5 "$U1_HOST" "rm -rf '${REMOTE_TMP}'" >/dev/null 2>&1 || true
  }
  trap cleanup_remote EXIT

  ssh -o ConnectTimeout=10 "$U1_HOST" "mkdir -p '${REMOTE_TMP}'"
  scp -q "$FTLC_ARM64" "${U1_HOST}:${REMOTE_TMP}/ftlc"
  scp -q "$SRC_C" "${U1_HOST}:${REMOTE_TMP}/astroscan_core.c"

  ssh "$U1_HOST" "chmod +x '${REMOTE_TMP}/ftlc' && \
    nice -n 19 '${REMOTE_TMP}/ftlc' -std=gnu23 -O3 -Wall -o '${REMOTE_TMP}/astroscan_u1_arm64' '${REMOTE_TMP}/astroscan_core.c' -lm && \
    ls -lh '${REMOTE_TMP}/astroscan_u1_arm64'"

  mkdir -p "$(dirname "$OUT_ARM64")" "$(dirname "$OVERLAY_ARM64")"
  scp -q "${U1_HOST}:${REMOTE_TMP}/astroscan_u1_arm64" "$OUT_ARM64"
  chmod 755 "$OUT_ARM64"
  cp "$OUT_ARM64" "$OVERLAY_ARM64"
  chmod 755 "$OVERLAY_ARM64"

  cleanup_remote
  trap - EXIT
  ls -lh "$OUT_ARM64" "$OVERLAY_ARM64"
fi

echo "==> FTLC 0.5.5 build complete!"
