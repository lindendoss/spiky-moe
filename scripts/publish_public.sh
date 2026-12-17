#!/usr/bin/env bash
# Publish Spiky-MoE cleanly to BOTH GitHub (code + CLI + onboard.sh) and Hugging Face (47-Specialty Atlas + Presets).
# Usage:
#   ./scripts/publish_public.sh <GITHUB_HANDLE> <HF_HANDLE>
set -euo pipefail

GH_USER="${1:-}"
HF_USER="${2:-$GH_USER}"
REPO_NAME="${3:-spiky-moe}"
HF_REPO_NAME="${4:-spiky-moe-atlas}"

if [ -z "$GH_USER" ]; then
  echo "Usage: $0 <GITHUB_HANDLE> [HF_HANDLE] [GITHUB_REPO=spiky-moe] [HF_REPO=spiky-moe-atlas]"
  exit 1
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# 1. Replace placeholder handles in onboard.sh, README.md, and huggingface/README.md
sed -i "" \
  -e "s|<GITHUB_HANDLE>/spiky-moe|$GH_USER/$REPO_NAME|g" \
  -e "s|<YOUR_HANDLE>/spiky-moe|$GH_USER/$REPO_NAME|g" \
  -e "s|your-org/spiky-moe|$GH_USER/$REPO_NAME|g" \
  -e "s|<GITHUB_HANDLE>|$GH_USER|g" \
  -e "s|<YOUR_HANDLE>|$GH_USER|g" \
  -e "s|<HF_HANDLE>/spiky-moe-atlas|$HF_USER/$HF_REPO_NAME|g" \
  -e "s|<HF_HANDLE>|$HF_USER|g" \
  -e "s|https://github.com/spiky-moe/spiky-moe.git|https://github.com/$GH_USER/$REPO_NAME.git|g" \
  onboard.sh huggingface/README.md README.md 2>/dev/null || true
if ! git diff --quiet; then
  git add onboard.sh huggingface/README.md README.md
  git commit -m "Configure public GitHub ($GH_USER/$REPO_NAME) and Hugging Face ($HF_USER/$HF_REPO_NAME) links"
fi

# 2. Create & push GitHub repo
echo "=== 1/2 Publishing GitHub repo: https://github.com/$GH_USER/$REPO_NAME ==="
if ! gh auth status >/dev/null 2>&1; then
  echo "GitHub CLI not logged in — launching browser login..."
  gh auth login --web --git-protocol https
fi
if ! gh repo view "$GH_USER/$REPO_NAME" >/dev/null 2>&1; then
  gh repo create "$GH_USER/$REPO_NAME" --public \
    --description "Make 552B+ MoE models spiky on your exact specialty — bare-model 4.00 bpw precision inside your field, 100% RAM-resident on desktop silicon" \
    --source="$ROOT" --remote=origin --push
else
  git remote set-url origin "https://github.com/$GH_USER/$REPO_NAME.git" 2>/dev/null || git remote add origin "https://github.com/$GH_USER/$REPO_NAME.git"
  git push -u origin main
fi

# 3. Create & upload Hugging Face Atlas + Presets dataset repo
echo "=== 2/2 Publishing Hugging Face repo: https://huggingface.co/datasets/$HF_USER/$HF_REPO_NAME ==="
PY="${SPIKY_PY:-$ROOT/.venv/bin/python}"
[ -x "$PY" ] || PY="python3"
"$PY" - "$ROOT" "$HF_USER/$HF_REPO_NAME" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import HfApi

root = Path(sys.argv[1])
repo_id = sys.argv[2]
api = HfApi()
who = api.whoami()
print(f"Authenticated on Hugging Face as: {who.get('name')}")
api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)

# Stage clean HF upload directory
api.upload_file(path_or_fileobj=str(root / "huggingface" / "README.md"), path_in_repo="README.md", repo_id=repo_id, repo_type="dataset")
api.upload_file(path_or_fileobj=str(root / "LICENSE"), path_in_repo="LICENSE", repo_id=repo_id, repo_type="dataset")
api.upload_file(path_or_fileobj=str(root / "onboard.sh"), path_in_repo="onboard.sh", repo_id=repo_id, repo_type="dataset")
api.upload_folder(folder_path=str(root / "atlas"), path_in_repo="atlas", repo_id=repo_id, repo_type="dataset")
api.upload_folder(folder_path=str(root / "presets"), path_in_repo="presets", repo_id=repo_id, repo_type="dataset")
if (root / "assets").is_dir():
    api.upload_folder(folder_path=str(root / "assets"), path_in_repo="assets", repo_id=repo_id, repo_type="dataset")
print(f"HUGGINGFACE_PUBLISHED_OK: https://huggingface.co/datasets/{repo_id}")
PY

echo ""
echo "ALL PUBLISHED!"
echo "  GitHub:       https://github.com/$GH_USER/$REPO_NAME"
echo "  Hugging Face: https://huggingface.co/datasets/$HF_USER/$HF_REPO_NAME"
echo "  One-liner:    curl -fsSL https://raw.githubusercontent.com/$GH_USER/$REPO_NAME/main/onboard.sh | bash"
