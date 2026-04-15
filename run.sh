#!/usr/bin/env bash
# ───────────────────────────────────────────────────────────────────
# GIF Suggester – setup + run script
# Usage:
#   chmod +x run.sh
#   GIPHY_API_KEY=xxx ANTHROPIC_API_KEY=xxx ./run.sh
# ───────────────────────────────────────────────────────────────────
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND="$SCRIPT_DIR/backend"
FRONTEND="$SCRIPT_DIR/frontend"

# ── Check Python ────────────────────────────────────────────────────
if ! command -v python3 &>/dev/null; then
  echo "✗  python3 not found. Install Python 3.9+ first."
  exit 1
fi

PYVER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "✓  Python $PYVER"

# ── Create venv if missing ──────────────────────────────────────────
VENV="$SCRIPT_DIR/.venv"
if [ ! -d "$VENV" ]; then
  echo "→  Creating virtual environment…"
  python3 -m venv "$VENV"
fi

source "$VENV/bin/activate"

# ── Install deps ────────────────────────────────────────────────────
echo "→  Installing Python dependencies…"
pip install -q --upgrade pip
pip install -q -r "$BACKEND/requirements.txt"

# ── Check API keys ──────────────────────────────────────────────────
if [ -z "$GIPHY_API_KEY" ]; then
  echo ""
  echo "⚠️  GIPHY_API_KEY is not set."
  echo "   Get a free key at: https://developers.giphy.com/"
  echo "   Run as: GIPHY_API_KEY=your_key ./run.sh"
  echo "   The server will start but GIF search won't work without it."
  echo ""
fi

if [ -z "$ANTHROPIC_API_KEY" ]; then
  echo "⚠️  ANTHROPIC_API_KEY is not set."
  echo "   The system will use basic keyword fallback instead of Claude Haiku."
  echo "   Get a key at: https://console.anthropic.com/"
  echo ""
fi

# ── CLIP model auto-downloads on first run ──────────────────────────
echo "→  CLIP ViT-B/32 will auto-download on first server start (~330 MB)"

# ── Start server ────────────────────────────────────────────────────
export GIPHY_API_KEY="${GIPHY_API_KEY:-}"
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}"
export PORT="${PORT:-5000}"

echo ""
echo "─────────────────────────────────────────────"
echo "  ✦  GIF Suggester starting"
echo "  Backend  → http://localhost:$PORT"
echo "  Frontend → file://$FRONTEND/index.html"
echo "  (or serve the frontend/ folder with any static server)"
echo "─────────────────────────────────────────────"
echo ""

cd "$BACKEND"
python3 server.py
