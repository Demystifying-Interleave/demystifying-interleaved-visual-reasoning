"""30-subset accuracies: core 11 from the panorama Stage-1 tables (canonical) or from our own result dirs
(core_inspire), 19 ext subsets from results/<dir>/ext_scores.json (scripts/score_ext_bench.py)."""
import json, re, os, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOC = f"{REPO}/docs/results_panorama_2026-12-02.md"
RES = os.environ.get("LUMM_RESULTS", f"{REPO}/results")
DECK = os.environ.get("DECK_DIR", f"{REPO}/docs/deck_2026-12-07/project")
SCORES = f"{REPO}/docs/scores/scores30.json"
CORE = ["MMVP", "VStarBench", "VisPuzzle", "ChartQA_h_bar", "ChartQA_v_bar", "CV-Bench-2D", "CV-Bench-3D",
        "BLINK", "BLINK_Jigsaw", "SAT_circular", "VSP_maze"]
CAT = {
 "模拟": ["VSP_maze", "BLINK_Jigsaw", "VisPuzzle", "STARE_2d_va", "STARE_3d_va", "STARE_tangram_puzzle"],
 "空间": ["CV-Bench-2D", "CV-Bench-3D", "SAT_circular", "EmbSpatial", "MultihopSpatial", "OmniSpatial", "SpatialMQA"],
 "感知": ["MMVP", "VStarBench", "BLINK", "MMERealWorld_Lite", "HallusionBench"],
 "计数": ["PixmoCount", "CountQA", "MIHBench_count", "FSC147"],
 "追踪": ["VLMTunnel_circuit", "VLMTunnel_scavenger", "BabyVision"],
 "图表与数学": ["ChartQA_h_bar", "ChartQA_v_bar", "MathVerse_VI", "MathVerse_TD", "VisuLogic"],
}
ALL = [b for v in CAT.values() for b in v]
EXT = [b for b in ALL if b not in CORE]
assert len(ALL) == 30 and len(EXT) == 19

def load_scores(section="inspire"):
    """{row: {subset: acc}} from docs/scores/scores30.json (scores30.py), without the bookkeeping keys."""
    return {k: {b: v for b, v in r.items() if not b.startswith("_")} for k, r in json.load(open(SCORES))[section].items()}

def panorama_core():
    out = {}
    for line in open(DOC):
        m = re.match(r"\|\s*([^|]+?)\s*\|\s*(direct|standard|latent|native)\s*\|((?:\s*[\d.†—]+\s*\|){12})\s*$", line)
        if not m:
            continue
        vals = [v.strip().rstrip("†") for v in m.group(3).split("|")[:12]]
        key = (m.group(1), m.group(2))
        if key in out:
            continue  # first table = the canonical one (maze original prompt)
        out[key] = {b: (float(v) if v not in ("—", "") else None) for b, v in zip(CORE, vals[:11])}
    return out

def ext(prefix):
    f = f"{RES}/{prefix}/ext_scores.json"
    d = json.load(open(f))
    return {b: 100 * sum(d[b].values()) / len(d[b]) for b in EXT}

def combine(core, ex):
    a = dict(core); a.update(ex); return a

def cats(a, b=None):
    res = {}
    for c, bs in CAT.items():
        v = [a[x] - (b[x] if b else 0) for x in bs if a.get(x) is not None and (b is None or b.get(x) is not None)]
        res[c] = (sum(v) / len(v), len(v)) if v else (None, 0)
    v = [a[x] - (b[x] if b else 0) for x in ALL if a.get(x) is not None and (b is None or b.get(x) is not None)]
    res["全部"] = (sum(v) / len(v), len(v))
    return res

if __name__ == "__main__":
    P = panorama_core()
    for k in P: print(k, round(sum(v for v in P[k].values() if v is not None)/11, 1))

def core_inspire(spec):
    """Core-11 accuracy from our own result dirs (scripts/score_tm_compare.py rules; maze lenient = headline)."""
    sys.path.insert(0, REPO + "/scripts")
    # LUMM_ROOT holds data/LMUData (Inspire: the latent-umm-root next to this repo)
    os.environ.setdefault("LUMM_ROOT", os.path.join(os.path.dirname(REPO), "latent-umm-root"))
    from score_tm_compare import correct
    from aggregate_sn import load_records, tsv, is_maze, maze_ok, extract_boxed, extract_moves_lenient
    recs = {}
    for d in spec.split(","):
        for b, by in load_records(f"{RES}/{d}").items():
            recs.setdefault(b, {}).update(by)
    out = {}
    for b, by in recs.items():
        df = tsv(b)
        if is_maze(b):
            ok = [maze_ok(df.iloc[i], extract_boxed(r.get("output_tail"))) or
                  maze_ok(df.iloc[i], extract_moves_lenient(r.get("output_tail"))) for i, r in by.items()]
        else:
            ok = [correct(b, r, df.iloc[i]) for i, r in by.items()]
        key = {"VSP_maze_task_main_original": "VSP_maze"}.get(b, b)
        out[key] = (100 * sum(ok) / len(ok), len(ok))
    return out
