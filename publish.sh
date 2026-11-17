#!/usr/bin/env bash
# Publish NeuroForge to GitHub from YOUR machine (needs the GitHub CLI: https://cli.github.com).
# Usage:  gh auth login   (once)   then   ./publish.sh [repo-name] [--private]
set -euo pipefail
NAME="${1:-neuroforge}"
VIS="${2:---public}"
git rev-parse --git-dir >/dev/null 2>&1 || { git init -b main && git add -A && git commit -m "NeuroForge v2"; }
gh repo create "$NAME" "$VIS" --source=. --remote=origin --push \
  --description "Visual neural-architecture compiler and training studio: typed IR, meta-device shape inference, verified exports"
gh repo edit --add-topic pytorch --add-topic compiler --add-topic onnx --add-topic mlops --add-topic fastapi 2>/dev/null || true
echo "Published: $(gh repo view --json url -q .url)  (CI starts automatically)"
