#!/bin/sh
# Download the Google Fonts collection (~1,900 openly licensed families, ~1.5 GB).
# Usage: scripts/fetch_google_fonts.sh [dest]     (default: fonts/google)
set -e
dest=${1:-fonts/google}
if [ -d "$dest/.git" ]; then
    git -C "$dest" pull --depth 1
else
    git clone --depth 1 --filter=blob:none --sparse https://github.com/google/fonts "$dest"
    git -C "$dest" sparse-checkout set ofl apache ufl
fi
