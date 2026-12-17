#!/usr/bin/env bash
# Spiky-MoE One-Line Researcher Onboarding
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/<YOUR_HANDLE>/spiky-moe/main/onboard.sh | bash
#   # Or non-interactive:
#   bash onboard.sh --specialty "ophthalmology, pharmacology" --mode maxstem-288 --devices "64,64,48" --yes
set -euo pipefail

REPO_URL="${SPIKY_MOE_REPO:-https://github.com/spiky-moe/spiky-moe.git}"
INSTALL_DIR="${SPIKY_MOE_DIR:-$HOME/.spiky-moe}"

echo "=== Spiky-MoE: One-Line Researcher Onboarding ==="

if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 is required (3.10+). Install via https://www.python.org or Homebrew." >&2
  exit 1
fi

if [ -f "./pyproject.toml" ] && [ -d "./spiky_moe" ]; then
  WORKDIR="$(pwd)"
else
  if [ -d "$INSTALL_DIR/.git" ]; then
    echo "Updating existing installation at $INSTALL_DIR..."
    git -C "$INSTALL_DIR" pull --ff-only >/dev/null 2>&1 || true
  else
    echo "Cloning Spiky-MoE into $INSTALL_DIR..."
    git clone --depth 1 "$REPO_URL" "$INSTALL_DIR"
  fi
  WORKDIR="$INSTALL_DIR"
fi

VENV="$WORKDIR/.venv"
if [ ! -d "$VENV" ]; then
  echo "Creating isolated Python environment..."
  python3 -m venv "$VENV"
fi

"$VENV/bin/pip" install --quiet --upgrade pip
"$VENV/bin/pip" install --quiet -e "$WORKDIR"

# Reattach stdin to /dev/tty when piped through `curl ... | bash` so interactive prompts work!
if [ ! -t 0 ] && [ -r /dev/tty ]; then
  exec "$VENV/bin/spiky-moe" onboard "$@" </dev/tty
else
  exec "$VENV/bin/spiky-moe" onboard "$@"
fi
