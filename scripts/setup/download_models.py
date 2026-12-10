"""Download model weights into $LUMM_MODELS/<name> from the HF Hub (resumable; local_dir keeps the
.cache/huggingface/download/*.metadata with each file's LFS etag = sha256, used to verify against
another server's copy).
  python scripts/server/download_models.py sensenova/SenseNova-U1-8B-MoT-SFT ByteDance-Seed/BAGEL-7B-MoT ...
"""
import os
import sys
import time

from huggingface_hub import snapshot_download

root = os.environ.get("LUMM_MODELS", "/workspace/latent-umm/models")
for repo in sys.argv[1:]:
    t = time.time()
    path = snapshot_download(repo, local_dir=os.path.join(root, repo.split("/")[1]), max_workers=16)
    print(f"{repo} -> {path} in {time.time() - t:.0f}s", flush=True)
