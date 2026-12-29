#!/bin/sh
# Install U1 AstroScan paxx12 Extended Firmware mod onto a live Snapmaker U1
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MOD_ROOT="$SCRIPT_DIR/overlays/mods/astroscan"
DAEMON_SRC="$SCRIPT_DIR/../u1_daemon/u1_astroscan_daemon.py"
ACCEL_SRC="$SCRIPT_DIR/../u1_daemon/libba10_accum_aarch64.so"

# Support running either from repo checkout or standalone extracted overlay
if [ ! -f "$DAEMON_SRC" ] && [ -f "$MOD_ROOT/usr/local/bin/u1_astroscan_daemon.py" ]; then
    DAEMON_SRC="$MOD_ROOT/usr/local/bin/u1_astroscan_daemon.py"
fi
if [ ! -f "$ACCEL_SRC" ] && [ -f "$MOD_ROOT/usr/local/lib/libba10_accum_aarch64.so" ]; then
    ACCEL_SRC="$MOD_ROOT/usr/local/lib/libba10_accum_aarch64.so"
fi

if [ ! -f "$DAEMON_SRC" ]; then
    echo "ERROR: u1_astroscan_daemon.py not found!" >&2
    exit 1
fi

echo "[astroscan] Installing daemon binary & optional aarch64 C accelerator..."
mkdir -p /usr/local/bin /usr/local/lib /userdata/.astroscan_tmp /userdata/astroscan/latest
cp "$DAEMON_SRC" /usr/local/bin/u1_astroscan_daemon.py
chmod 0755 /usr/local/bin/u1_astroscan_daemon.py
/usr/bin/python3 -S -OO -m py_compile /usr/local/bin/u1_astroscan_daemon.py >/dev/null 2>&1 || true

if [ -f "$ACCEL_SRC" ]; then
    cp "$ACCEL_SRC" /usr/local/lib/libba10_accum_aarch64.so
    chmod 0644 /usr/local/lib/libba10_accum_aarch64.so
fi

echo "[astroscan] Installing SysV init script /etc/init.d/S99astroscan..."
cp "$MOD_ROOT/etc/init.d/S99astroscan" /etc/init.d/S99astroscan
chmod 0755 /etc/init.d/S99astroscan

if [ -d /etc/nginx/fluidd.d ]; then
    echo "[astroscan] Installing Nginx proxy snippet /etc/nginx/fluidd.d/astroscan.conf..."
    cp "$MOD_ROOT/etc/nginx/fluidd.d/astroscan.conf" /etc/nginx/fluidd.d/astroscan.conf
    chmod 0644 /etc/nginx/fluidd.d/astroscan.conf
    if command -v nginx >/dev/null 2>&1 && nginx -t >/dev/null 2>&1; then
        /etc/init.d/S50nginx reload >/dev/null 2>&1 || nginx -s reload >/dev/null 2>&1 || true
    fi
fi

if [ -d /home/lava/printer_data/config/extended/klipper ]; then
    echo "[astroscan] Installing Klipper macros..."
    cp "$MOD_ROOT/home/lava/printer_data/config/extended/klipper/astroscan.cfg" \
       /home/lava/printer_data/config/extended/klipper/astroscan.cfg
    chown lava:lava /home/lava/printer_data/config/extended/klipper/astroscan.cfg 2>/dev/null || true
fi

EXT_CFG="/home/lava/printer_data/config/extended/extended2.cfg"
if [ -f "$EXT_CFG" ] && ! grep -q '^\[astroscan\]' "$EXT_CFG"; then
    echo "[astroscan] Appending default [astroscan] section to extended2.cfg..."
    printf "\n" >> "$EXT_CFG"
    cat "$MOD_ROOT/extended2.astroscan.snippet.cfg" >> "$EXT_CFG"
fi

echo "[astroscan] Starting service..."
/etc/init.d/S99astroscan restart
echo "[astroscan] Install complete. Health endpoint: http://127.0.0.1:8290/health"
