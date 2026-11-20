#!/usr/bin/env bash
# Publish NeuroForge to GitHub from YOUR machine (needs the GitHub CLI: https://cli.github.com).
# Usage:  gh auth login   (once)   then   ./publish.sh [repo-name] [--private]
# Note: GitHub Pages on a private repo needs a paid GitHub plan; keep the repo public for a free demo link.
set -euo pipefail
NAME="${1:-neuroforge}"
VIS="${2:---public}"
git rev-parse --git-dir >/dev/null 2>&1 || { git init -b main && git add -A && git commit -m "NeuroForge v2"; }
gh repo create "$NAME" "$VIS" --source=. --remote=origin --push \
  --description "Visual neural-architecture compiler and training studio: typed IR, meta-device shape inference, verified exports"
gh repo edit --add-topic pytorch --add-topic compiler --add-topic onnx --add-topic mlops --add-topic fastapi 2>/dev/null || true
REPO="$(gh repo view --json nameWithOwner -q .nameWithOwner)"
# turn on GitHub Pages (served by .github/workflows/pages.yml); harmless if it is already on
gh api -X POST "repos/$REPO/pages" -f build_type=workflow >/dev/null 2>&1 || gh api -X PUT "repos/$REPO/pages" -f build_type=workflow >/dev/null 2>&1 || true
gh workflow run pages.yml >/dev/null 2>&1 || true
OWNER="${REPO%%/*}"; NAME_ONLY="${REPO#*/}"
echo "Published:    https://github.com/$REPO   (CI starts automatically)"
echo "Browser demo: https://$(echo "$OWNER" | tr '[:upper:]' '[:lower:]').github.io/$NAME_ONLY/   (live in ~1-2 minutes)"
echo "Full app:     https://render.com/deploy?repo=https://github.com/$REPO"
