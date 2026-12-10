#!/usr/bin/env bash
# Fetch the 11 VLMEvalKit-style eval TSVs into $LMUData (= $LUMM_DATA/LMUData), verifying md5s.
# URLs/md5s are the ones VLMEvalKit_Thinkmorph/vlmeval/dataset/image_{mcq,vqa}.py uses.
set -uo pipefail
: "${LMUData:?source env.example.sh first}"
mkdir -p "$LMUData"; cd "$LMUData"
HF=https://huggingface.co/datasets/luckychao/vlmevalkit_tsv/resolve/main
OC=https://opencompass.openxlab.space/utils/VLMEval
TABLE="
MMVP                          $OC/MMVP.tsv                               8cb732b141a0cba5b42159df2839e557
VStarBench                    https://huggingface.co/datasets/xjtupanda/VStar_Bench/resolve/main/VStarBench.tsv b18854d7075574be06b631cd5f7d2d6a
BLINK                         $OC/BLINK.tsv                              d5e8af148b10ac69f535ff7b23f3f989
CV-Bench-2D                   $OC/CV-Bench-2D.tsv                        a7cff4cc2857cc237ee2b89e62bccb2d
CV-Bench-3D                   $OC/CV-Bench-3D.tsv                        bb94c0d568d652d15b60e001ac40a170
VisPuzzle                     $HF/VisPuzzle.tsv                          349834f8c1497ba625c9ab7d8004c09d
BLINK_Jigsaw                  $HF/BLINK_Jigsaw.tsv                       174fc5d2ed0d67f9e0b33cb8a8be6727
SAT_circular                  $HF/SAT_circular.tsv                       3853dc9e3d3c5af96e6d7ed7d058859e
ChartQA_h_bar                 $HF/ChartQA_h_bar.tsv                      f2b80671e108a2a4606f125f4caa7180
ChartQA_v_bar                 $HF/ChartQA_v_bar.tsv                      eb380cf0104e9b013522dafbe71ba935
VSP_maze_task_main_original   $HF/VSP_maze_task_main_original.tsv        d52eb0fa0b92c7110bc29d12e0fe688c
"
fail=0
while read -r name url md5; do
  [[ -z "$name" ]] && continue
  f="$name.tsv"
  if [[ -f "$f" && "$(md5sum "$f" | cut -d' ' -f1)" == "$md5" ]]; then echo "ok (cached) $f"; continue; fi
  echo "== $(date +%T) $f"
  # opencompass.openxlab.space serves an expired TLS cert (2026-11); accept it there, the md5 pin below guards integrity
  insecure=(); [[ "$url" == *openxlab.space* ]] && insecure=(-k)
  curl -sSL "${insecure[@]}" --retry 3 -o "$f.part" "$url" && mv "$f.part" "$f"
  got=$(md5sum "$f" 2>/dev/null | cut -d' ' -f1)
  if [[ "$got" == "$md5" ]]; then echo "ok $f $(du -h "$f" | cut -f1)"; else echo "MD5 MISMATCH $f got=$got want=$md5"; fail=1; fi
done <<< "$TABLE"
ls -la "$LMUData"
echo "== $(date +%T) done fail=$fail"; exit $fail
