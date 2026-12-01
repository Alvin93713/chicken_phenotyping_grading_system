#!/usr/bin/env bash
# Run the grading system as a systemd service on the Jetson Orin: it starts when the Orin boots and
# restarts by itself after a crash. Run once from the app folder:
#   sudo bash scripts/install_orin_service.sh          # port 8501
#   sudo bash scripts/install_orin_service.sh 8502     # another port
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "Please run with sudo: sudo bash scripts/install_orin_service.sh" >&2
    exit 1
fi

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_USER="${SUDO_USER:-$(id -un)}"
PORT="${1:-8501}"
PYTHON="$APP_DIR/.venv/bin/python"
UNIT=/etc/systemd/system/chicken-grading.service

if [ ! -x "$PYTHON" ]; then
    echo "Missing $PYTHON - create the virtual environment first (see README)." >&2
    exit 1
fi
if ! sudo -u "$RUN_USER" "$PYTHON" -c "import streamlit, openpyxl" 2>/dev/null; then
    echo "streamlit/openpyxl not installed in $APP_DIR/.venv - run: pip install -r requirements-jetson.txt" >&2
    exit 1
fi

sed -e "s|@APP_DIR@|$APP_DIR|g" -e "s|@USER@|$RUN_USER|g" -e "s|@PORT@|$PORT|g" \
    "$APP_DIR/deploy/orin/chicken-grading.service" > "$UNIT"
systemctl daemon-reload
systemctl enable chicken-grading.service
systemctl restart chicken-grading.service
sleep 3
systemctl --no-pager --lines=5 status chicken-grading.service || true
echo
echo "Installed. The system now starts on boot: http://localhost:$PORT"
echo "  status:   systemctl status chicken-grading"
echo "  logs:     journalctl -u chicken-grading -f"
echo "  restart:  sudo systemctl restart chicken-grading   (after git pull / pip install)"
echo "  stop:     sudo systemctl stop chicken-grading"
echo "  remove:   sudo systemctl disable --now chicken-grading && sudo rm $UNIT"
