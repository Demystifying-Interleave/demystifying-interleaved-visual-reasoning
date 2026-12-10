"""Download the extra evaluation benchmarks (where does interleaved reasoning help?) into
$LUMM_ROOT/data/bench_raw/<name>/ (HF repo layout kept as is). Resumable; only file sizes are checked.

Large files (>= 8 MB) go through tools/hf_cdn_get.sh (huggingface.co signs, then the CDN by real IP); if no fast
CDN IP exists for that host, hf-mirror.com. Small files come from hf-mirror.com in parallel (it serves small
files fast but large ones at ~150 KB/s).
    python scripts/data/download_benchmarks.py [names...]        # default: all
Env: DL_ONLY=big|small (split between this box: big files via the CDN, and a 4090 internet node: the many small
files via hf-mirror, which is throttled from the CPU box), DL_BIG / DL_SMALL (parallel downloads, 4 / 12),\nDL_SRC=hf (small files straight from huggingface.co instead of hf-mirror). The file list is cached in _manifest.json.
"""
import fnmatch
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.environ.get("LUMM_ROOT", "./lumm_root")
OUT = f"{ROOT}/data/bench_raw"
CDN_GET = ""
BIG = 8 << 20

# name: (repo, include globs or None = all, exclude globs)
BENCH = {
    # needs visual simulation / undescribable references
    "visworld": ("thuml/VisWorld-Eval", None, []),
    "babyvision": ("UnipatAI/BabyVision", None, []),
    "vlmtunnel": ("princeton-vl/vlmtunnel", None, []),
    "brickvision": ("elorian-ai/BrickVision", None, []),
    "mira": ("YiyangAiLab/MIRA", None, []),
    "stare": ("kuvvi/STARE", None, ["*_vsim/*"]),  # the official release (STARE-bench/STARE loads kuvvi/STARE)
    # counting
    "countqa": ("Jayant-Sravan/CountQA", None, []),
    "pixmocount": ("kcz358/pixmo-count", ["data/test-*", "README.md"], []),
    "fsc147": ("isentropic/FSC147", None, ["gt_density_map*"]),
    "mihbench": ("MM-Hallu/MIHBench", None, []),
    # describable references (spatial reasoning / perception)
    "spatialmqa": ("liuziyan/SpatialMQA", None, []),
    "multihopspatial": ("etri-vilab/MultihopSpatial", None, ["data/images/*"]),  # images are inside multihopspatial.tsv
    "easi": ("lmms-lab-si/EASI-Leaderboard-Data",
             ["EmbSpatialBench.tsv", "ERQA.tsv", "OmniSpatialBench.tsv", "SpatialVizBench.tsv", "StareBench.tsv",
              "MindCubeBench_tiny_raw_qa.tsv", "README.md"], []),
    "omnispatial": ("qizekun/OmniSpatial", ["OmniSpatial-test.zip", "README.md"], []),
    "vsr": ("ignoreandfly/vsr_zeroshot_tsv", ["vsr_zeroshot_dataset_yn_strict.tsv"], []),
    "mmerw_lite": ("yifanzhang114/MME-RealWorld-Lite", None, []),
    "treebench": ("HaochenWang/TreeBench", None, []),
    # diversity additions (2026-12-01): abstract visual logic, geometry/math, 4K visual search, multi-view
    "visulogic": ("VisuLogic/VisuLogic", ["data.tsv", "data.jsonl", "README.md"], []),
    "mathverse": ("AI4Math/MathVerse", ["testmini.parquet", "README.md"], []),
    "hrbench": ("DreamMr/HR-Bench", ["hr_bench_4k.parquet", "README.md"], []),
    "mindcube": ("MLL-Lab/MindCube", ["data.zip", "README.md"], []),
}

_op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(k, None)


def tree(repo):
    u, out = f"https://hf-mirror.com/api/datasets/{repo}/tree/main?recursive=true", []
    while u:
        r = _op.open(u, timeout=120)
        out += json.load(r)
        link = r.headers.get("Link", "")
        u = link.split(";")[0].strip("<> ") if 'rel="next"' in link else None
    return [(f["path"], f.get("lfs", {}).get("size", f.get("size", 0))) for f in out if f["type"] == "file"]


def size(p):
    return os.path.getsize(p) if os.path.exists(p) else -1


def mirror_get(repo, path, dest, want):
    host = "huggingface.co" if os.environ.get("DL_SRC") == "hf" else "hf-mirror.com"  # hf: from an internet node
    url = f"https://{host}/datasets/{repo}/resolve/main/{path}"
    for a in range(8):
        r = subprocess.run(["curl", "-sL", "--noproxy", "*", "-C", "-", "--retry", "3", "-m", "7200", "-o", dest,
                            "-w", "%{http_code}", url], capture_output=True, text=True)
        if size(dest) == want:
            return True
        if r.stdout.strip() in ("416",) and size(dest) > want:
            os.remove(dest)
        time.sleep(3 * (a + 1))  # 429s from the mirror
    return False


def get(repo, path, dest, want):
    if size(dest) == want:
        return "have"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if want >= BIG:
        env = dict(os.environ)
        r = subprocess.run(["bash", CDN_GET, f"https://huggingface.co/datasets/{repo}/resolve/main/{path}", dest,
                            str(want)], capture_output=True, text=True, env=env, timeout=4 * 3600)
        if size(dest) == want:
            return "cdn"
        if os.path.exists(dest) and size(dest) > want:
            os.remove(dest)
    return "mirror" if mirror_get(repo, path, dest, want) else "FAIL"


def main():
    names = sys.argv[1:] or list(BENCH)
    jobs = []
    for n in names:
        repo, inc, exc = BENCH[n]
        man = f"{OUT}/{n}/_manifest.json"
        try:
            fs = json.load(open(man))["files"] if os.path.exists(man) else tree(repo)  # listing once (mirror 429s)
        except Exception as e:
            print(f"[{n}] listing failed: {e}", flush=True)
            continue
        fs = [(p, s) for p, s in fs if (inc is None or any(fnmatch.fnmatch(p, g) for g in inc))
              and not any(fnmatch.fnmatch(p, g) for g in exc) and p != ".gitattributes"]
        os.makedirs(f"{OUT}/{n}", exist_ok=True)
        json.dump({"repo": repo, "files": fs}, open(f"{OUT}/{n}/_manifest.json", "w"))
        print(f"[{n}] {repo}: {len(fs)} files, {sum(s for _, s in fs) / 1e9:.2f} GB", flush=True)
        jobs += [(n, repo, p, s) for p, s in fs]
    only = os.environ.get("DL_ONLY", "")  # "big" / "small": split the work between two machines
    big = [j for j in jobs if j[3] >= BIG] if only != "small" else []
    small = [j for j in jobs if j[3] < BIG] if only != "big" else []
    stats = {}

    def run(j):
        n, repo, p, s = j
        r = get(repo, p, f"{OUT}/{n}/{p}", s)
        stats.setdefault(n, []).append(r)
        if r == "FAIL" or s >= BIG:
            print(f"[{n}] {r} {p} ({s / 1e6:.0f} MB)", flush=True)
        return r

    with ThreadPoolExecutor(int(os.environ.get("DL_BIG", 4))) as exb, ThreadPoolExecutor(int(os.environ.get("DL_SMALL", 12))) as exs:
        fb = [exb.submit(run, j) for j in big]
        fsm = [exs.submit(run, j) for j in small]
        for k, f in enumerate(fsm):
            f.result()
            if (k + 1) % 500 == 0:
                print(f"small files {k + 1}/{len(fsm)}", flush=True)
        for f in fb:
            f.result()
    for n in names:
        rs = stats.get(n, [])
        print(f"DONE [{n}] {len(rs)} files, fail {rs.count('FAIL')}", flush=True)


if __name__ == "__main__":
    main()
