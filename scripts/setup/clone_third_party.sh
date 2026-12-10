#!/usr/bin/env bash
# Clone every third-party repo into $LUMM_THIRD_PARTY at the commits our results were produced with,
# then apply our modifications (patches/<repo>/modifications.patch; the patches/<repo>/files overlay
# is pushed by sync.sh). Idempotent: existing clones are left alone.
set -euo pipefail
: "${LUMM_THIRD_PARTY:?source env.example.sh first}"
PATCHES="$LUMM_CODE/patches"
mkdir -p "$LUMM_THIRD_PARTY"; cd "$LUMM_THIRD_PARTY"

clone() {  # clone <dir> <url> <commit>
  local dir="$1" url="$2" commit="$3"
  if [[ -d "$dir/.git" ]]; then echo "== $dir exists @ $(git -C "$dir" rev-parse --short HEAD)"; return; fi
  # sync.sh may already have overlaid our files into the dir; move them aside and restore after cloning
  local stash=""
  if [[ -d "$dir" ]]; then stash="$(mktemp -d)"; cp -a "$dir/." "$stash/"; rm -rf "$dir"; fi
  echo "== clone $url @ $commit"
  git clone -q "$url" "$dir"
  git -C "$dir" checkout -q "$commit"
  if [[ -f "$PATCHES/$dir/modifications.patch" ]]; then
    git -C "$dir" apply --whitespace=nowarn "$PATCHES/$dir/modifications.patch" && echo "   patched"
  fi
  [[ -n "$stash" ]] && cp -a "$stash/." "$dir/" && rm -rf "$stash"
  echo "   ok $(git -C "$dir" rev-parse --short HEAD) dirty=$(git -C "$dir" status --porcelain | wc -l)"
}

clone Show-o       https://github.com/showlab/Show-o              "$(cat "$PATCHES/Show-o/BASE_COMMIT.txt")"
clone vila-u       https://github.com/mit-han-lab/vila-u          "$(cat "$PATCHES/vila-u/BASE_COMMIT.txt")"
clone SenseNova-U1 https://github.com/OpenSenseNova/SenseNova-U1  94bf26c
clone PixelUMM     https://github.com/nv-tlabs/PixelUMM           e19e91a
clone ThinkMorph   https://github.com/ThinkMorph/ThinkMorph       "$(cat "$PATCHES/ThinkMorph/BASE_COMMIT.txt")"  # Stage 2 training ablations
clone Bagel        https://github.com/ByteDance-Seed/Bagel        a2fa77d
clone ThinkMorph   https://github.com/ThinkMorph/ThinkMorph       c1a48ad
echo "== done"; du -sh "$LUMM_THIRD_PARTY"/*
