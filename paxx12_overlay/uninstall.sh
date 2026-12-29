#!/bin/sh
# Cleanly uninstall U1 AstroScan paxx12 Extended Firmware mod
set -eu

echo "[astroscan] Stopping service..."
if [ -x /etc/init.d/S99astroscan ]; then
    /etc/init.d/S99astroscan stop || true
    rm -f /etc/init.d/S99astroscan
fi

echo "[astroscan] Removing installed files..."
rm -f /usr/local/bin/u1_astroscan_daemon.py
rm -f /usr/local/bin/astroscan_u1_arm64
rm -f /usr/local/lib/libba10_accum_aarch64.so
rm -rf /usr/local/share/astroscan
rm -f /etc/nginx/fluidd.d/astroscan.conf
rm -f /home/lava/printer_data/config/extended/klipper/astroscan.cfg
rm -rf /userdata/.astroscan_tmp

if command -v nginx >/dev/null 2>&1 && nginx -t >/dev/null 2>&1; then
    /etc/init.d/S50nginx reload >/dev/null 2>&1 || nginx -s reload >/dev/null 2>&1 || true
fi

echo "[astroscan] Uninstall complete (user config in extended2.cfg preserved)."
