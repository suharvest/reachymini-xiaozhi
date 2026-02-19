#!/usr/bin/env bash
# One-click startup script for Reachy Mini <-> Xiaozhi bridge.
# Detects available hardware and launches with appropriate config.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CONFIG="${SCRIPT_DIR}/bridge_config.yaml"

echo "=== Reachy Mini Xiaozhi Bridge ==="
echo ""

# --- Hardware detection ---
echo "Detecting hardware..."

# Check XVF3800 mic array (DOA tracking)
if lsusb 2>/dev/null | grep -qi "2886:001a"; then
    echo "  [OK] XVF3800 mic array detected"
    HAS_DOA=true
else
    echo "  [--] XVF3800 mic array not found"
    HAS_DOA=false
fi

# Check Hailo NPU
if command -v hailortcli &>/dev/null && hailortcli fw-control identify &>/dev/null; then
    echo "  [OK] Hailo NPU detected"
    HAS_HAILO=true
else
    echo "  [--] Hailo NPU not found"
    HAS_HAILO=false
fi

# Check camera
if [ -e /dev/video0 ]; then
    echo "  [OK] Camera detected (/dev/video0)"
    HAS_CAMERA=true
else
    echo "  [--] Camera not found"
    HAS_CAMERA=false
fi

echo ""

# --- Generate config if missing ---
if [ ! -f "$CONFIG" ]; then
    echo "No config file found. Generating default: $CONFIG"
    cp "${SCRIPT_DIR}/bridge_config.example.yaml" "$CONFIG"
    echo "Please edit $CONFIG and re-run this script."
    exit 0
fi

# --- Launch ---
echo "Starting bridge..."
echo "  Config: $CONFIG"
echo "  DOA: $HAS_DOA | Hailo: $HAS_HAILO | Camera: $HAS_CAMERA"
echo ""

exec python -m reachy_mini_bridge.main -c "$CONFIG" "$@"
