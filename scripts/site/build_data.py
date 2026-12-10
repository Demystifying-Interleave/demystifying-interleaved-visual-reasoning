"""Refresh the project website's data.js (window.SITE_DATA).

    python3 scripts/site/build_data.py <site_dir>

Keeps the blocks of the existing data.js that were generated from docs/scores/scores30.json on 2026-12-07
(stage1, stage2, oracle, readcheck, stage3; their numbers have not changed since) and rebuilds / adds:
  sft        Show-o2 and VILA-U (core 11 from the panorama doc + every error-free extended subset)
  drawCount  thinking images per item (docs/scores/draw_counts.json)
  runs       repeat trainings of the T1 recipe (docs/results_2026-12-07.md section 5.6)
  leakage    VisPuzzle / maze overlap with the ThinkMorph training data (section 5.7)
"""
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{REPO}/scripts/report")
import permodel as P  # noqa: E402

SITE = sys.argv[1]
path = os.path.join(SITE, "data.js")
src = open(path).read()
D = json.loads(src[src.index("{"):src.rstrip().rstrip(";").rindex("}") + 1])


def ext_done(d):
    """Extended subsets of results/<d> where every item has a successful row (rows that failed and were retried
    successfully count as done), scored from ext_scores.json."""
    import glob
    import re
    f = f"{P.RES}/{d}/ext_scores.json"
    if not os.path.exists(f):
        return {}
    ok, bad = {}, {}
    for fn in glob.glob(f"{P.RES}/{d}/*_worker*.jsonl"):
        b = re.sub(r"_worker\d+\.jsonl$", "", os.path.basename(fn))
        for line in open(fn):
            m = re.search(r'"idx": *"?(\d+)', line)
            if m:
                (bad if '"error": "' in line else ok).setdefault(b, set()).add(m.group(1))
    sc = json.load(open(f))
    return {b: 100 * sum(v.values()) / len(v) for b, v in sc.items()
            if b in P.EXT and v and not (bad.get(b, set()) - ok.get(b, set())) and len(v) >= len(ok.get(b, ()))}


def rnd(d):
    return {k: round(v, 2) for k, v in d.items() if v is not None}


# SenseNova "native" (official float-pixel path, no uint8 round-trip) is not shown (user 2026-12-08)
for m in D["stage1"].values():
    m["rows"] = [r for r in m["rows"] if not r["label"].startswith("native")]
    if "caption" in m:
        m["caption"] = re.sub(r" [^.;]*native[^.;]*[.;]?|[^.;]*runs the unquantized official SenseNova pipeline;", "", m["caption"]).strip()

# Bagel direct on the training-format maze finished 2026-12-08 (0 / 600): fill the cell that was left empty
bagel_maze = json.load(open(f"{P.RES}/eval30_maze_trainfmt/bagel_direct/maze_trainfmt_score.json"))["lenient_pct"]
for r in D["stage3"]["standard"]["rows"]:
    if r["label"].startswith("BAGEL-7B direct"):
        r["vals"]["VSP_maze"] = round(bagel_maze - D["stage3"]["standard"]["rows"][0]["vals"]["VSP_maze"], 2)

# T2 text answers with its own text-only reasoning (the run labelled "direct": it still writes its chain of
# thought). Compare it with T1 in T1's own mode (standard), like every other variant (user 2026-12-08).
S30 = json.load(open(f"{REPO}/docs/scores/scores30.json"))["inspire"]
for r in D["stage3"]["standard"]["rows"]:
    if r["label"].startswith("T2 text"):
        r["label"] = "T2 text − T1"
        r["vals"] = {b: round(S30["text_d"][b] - S30["HO_s"][b], 2) for b in S30["HO_s"]
                     if not b.startswith("_") and b in S30["text_d"]}

# ---------------------------------------------------------------- Show-o2 / VILA-U
vbase = {"CV-Bench-2D": 45.7, "CV-Bench-3D": 54.3, "ChartQA_h_bar": 0.0, "ChartQA_v_bar": 0.0, "MMVP": 52.3,
         "VStarBench": 36.1, "VisPuzzle": 35.0, "BLINK": 38.2, "BLINK_Jigsaw": 50.7, "SAT_circular": 51.3}
sft = {}
for key, name, model, e in [("showo2", "Show-o2-1.5B (our interleaved SFT)", "Show-o2", "ext_showo2sft4"),
                            ("vilau", "VILA-U-7B (our interleaved SFT)", "VILA-U", "ext_vilausft4")]:
    C = P.sft_core(model)
    s, l, d = (P.combine(C[m], ext_done(f"{e}_{m}")) for m in ("standard", "latent", "direct"))
    rows = [dict(label="standard (%)", kind="abs", vals=rnd(s)),
            dict(label="latent − standard", kind="delta", vals=rnd(P.delta(l, s))),
            dict(label="direct − standard", kind="delta", vals=rnd(P.delta(d, s)))]
    if model == "VILA-U":
        rows.append(dict(label="base (no SFT) − standard", kind="delta", vals=rnd(P.delta(vbase, s))))
    if len(d) > len(s):  # extended subsets finished in direct only so far: show direct accuracy too
        rows.append(dict(label="direct (%)", kind="abs", vals=rnd(d)))
    n_ext = {m: len(ext_done(f"{e}_{m}")) for m in ("standard", "latent", "direct")}
    sft[key] = dict(name=name, rows=rows, n_ext=n_ext,
                    caption="First row: standard accuracy. Other rows: difference from standard. Empty cells are "
                            "still being evaluated.")
sft["showo2"]["facts"] = [
    ["Drawing helps on the maze", "direct 3.7 → standard 43.3; CV-Bench 2D +8.7, ChartQA +4 to +8"],
    ["Its drawings carry little information",
     "V* with the thinking image swapped: own drawing 35.1, target box 33.0, random box 35.6, random crop 34.0, "
     "true crop 41.4 (p = 0.024)"],
    ["latent ≈ standard", "11 core subsets within ±4 points (maze 43.3 vs 43.3)"],
]
sft["vilau"]["facts"] = [
    ["Drawing does not help", "direct is 1.9 points above standard on average; latent = standard"],
    ["SFT does not help either", "11 core subsets: base 33.1, our SFT 31.2"],
    ["It can read a real image", "V* with the true crop as a second input image: +22.5 points; its own drawings "
                                 "overlap the target with IoU 0.002"],
]
D["sft"] = sft

# ---------------------------------------------------------------- thinking images per item
dc = json.load(open(f"{REPO}/docs/scores/draw_counts.json"))
D["drawCount"] = {
    "models": [m for m in dc if not m.startswith("_")],
    "mean": {m: {b: v["mean"] for b, v in dc[m].items()} for m in dc if not m.startswith("_")},
    "pct0": {m: {b: v["pct0"] for b, v in dc[m].items()} for m in dc if not m.startswith("_")},
    "summary": [
        # model, items, mean, 0 images, 1 image, >=2 images   (docs/results + 2026-12-08 count)
        ["ThinkMorph-7B", 26985, 0.92, 8.6, 91.2, 0.2],
        ["SenseNova U1-SFT", 26985, 1.10, 12.9, 77.1, 9.9],
        ["SenseNova U1", 15573, 0.97, 16.0, 76.7, 7.4],
        ["SenseNova U1-Interleaved", 14124, 1.07, 11.1, 78.9, 9.9],
        ["SenseNova U1.5", 12737, 1.02, 16.6, 74.4, 9.0],
    ],
}

# ---------------------------------------------------------------- repeat trainings
D["runs"] = {
    "rows": [
        ["T1 (reported)", "16 × 32K", 8000, "1×", 69.8, 74.1],
        ["Repeat run A (all data)", "16 × 32K", 8000, "1×", 55.3, 73.9],
        ["Repeat run B, step 8000", "8 × 32K", 8000, "0.5×", 59.5, None],
        ["Repeat run B, step 16000", "8 × 32K", 16000, "1×", 79.8, 74.4],
    ],
}

# ---------------------------------------------------------------- leakage check
D["leakage"] = {
    "vispuzzle": [["ThinkMorph-7B · standard", 78.0, 91.7, 77.6], ["T1 · standard", 80.0, 91.7, 79.6],
                  ["T1 · direct", 84.2, 91.7, 84.0], ["Answer-only · direct", 98.8, 100.0, 98.7],
                  ["No-image retrain · standard", 84.2, 83.3, 84.3]],
    "maze": [["ThinkMorph-7B", 73.3, 95.2, 70.8], ["T1", 69.8, 88.9, 67.6], ["Answer-only", 72.0, 38.1, 76.0],
             ["No-image retrain", 49.8, 81.0, 46.2]],
}

with open(path, "w") as f:
    f.write("// Generated by latent-umm scripts/site/build_data.py from docs/scores/\nwindow.SITE_DATA = ")
    json.dump(D, f, ensure_ascii=False)
    f.write(";\n")
print("sft ext subsets:", {k: v["n_ext"] for k, v in sft.items()})
