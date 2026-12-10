#!/usr/bin/env bash
# Download the base weights this project needs into $LUMM_MODELS (server-side, idempotent; hf resumes).
# Uses `hf` from huggingface_hub via uvx (no pip on the box). HF_HOME is set by env.example.sh.
set -uo pipefail
: "${LUMM_MODELS:?source env.example.sh first}"
export HF_HUB_ENABLE_HF_TRANSFER=1   # uvx env below ships hf_transfer
HF="uvx --from huggingface_hub[hf_transfer] hf"
STATUS="${LUMM_RUN_DIR:-.}/status.json"
mark() { python3 -c "import json,sys,time;p=sys.argv[1];d={}
try: d=json.load(open(p))
except Exception: pass
d.setdefault('models',{})[sys.argv[2]]=sys.argv[3];d['updated']=time.strftime('%FT%T');json.dump(d,open(p,'w'),indent=1)" "$STATUS" "$1" "$2"; }

dl() {  # dl <repo> <local_name> [file...]
  local repo="$1" name="$2"; shift 2
  local dest="$LUMM_MODELS/$name"
  echo "== $(date +%T) $repo -> $dest $*"
  mark "$name" downloading
  if $HF download "$repo" "$@" --local-dir "$dest" >"$dest.hf.log" 2>&1; then
    rm -f "$dest.hf.log"; mark "$name" "ok $(du -sh "$dest" | cut -f1)"; echo "   ok $(du -sh "$dest" | cut -f1)"
  else
    mark "$name" failed; echo "   FAILED (see $dest.hf.log)"; tail -n 5 "$dest.hf.log"
  fi
}
mkdir -p "$LUMM_MODELS"
# Order = priority (what the in-flight evals need first); every entry is idempotent.
dl Wan-AI/Wan2.1-T2V-1.3B          wan2.1_vae        Wan2.1_VAE.pth
dl showlab/show-o2-1.5B            show-o2-1.5B
dl mit-han-lab/vila-u-7b-256       vila-u-7b-256
dl sensenova/SenseNova-U1-8B-MoT-SFT          SenseNova-U1-8B-MoT-SFT
dl sensenova/SenseNova-U1-8B-MoT              SenseNova-U1-8B-MoT
dl sensenova/SenseNova-U1.5-8B-MoT            SenseNova-U1.5-8B-MoT
dl sensenova/SenseNova-U1-8B-MoT-Interleaved  SenseNova-U1-8B-MoT-Interleaved
dl ThinkMorph/ThinkMorph-7B        ThinkMorph-7B
dl ByteDance-Seed/BAGEL-7B-MoT     BAGEL-7B-MoT
dl sensenova/SenseNova-U1-A3B-MoT             SenseNova-U1-A3B-MoT
dl nvidia/PixelUMM                 PixelUMM
echo "== $(date +%T) all done"; du -sh "$LUMM_MODELS"/*
