"""Build the example gallery of the project website: input images, the models' own thinking images,
ground-truth images and the Stage-2 replacement images, plus the answers. Model-free (CPU only).

    python3 scripts/site/build_examples.py <site_dir>
writes <site_dir>/assets/ex/*.jpg and <site_dir>/examples.js (window.EXAMPLES).

Sources (all on Inspire):
  ThinkMorph thinking images  results/stage2_hub/thinkmorph/<bench>/trace/<idx>.png (+ replay 'gen' answers),
                              maze: results/demystify_oracle/thinkmorph/VSP_maze_trainfmt (gen / gt / gt_wrong replays)
  SenseNova U1-SFT            results/demystify/sn_u1sft/<bench>/trace + replay (all 17 swap conditions),
                              maze: results/eval30_maze_trainfmt/sn_u1sft_standard/samples
                              counting: results/ext_sensenovau18bmotsft_{standard,direct}
  Show-o2 v4 SFT              hf_result/.../sft_showo2/sft_v4/eval_full/trainfmt_prompt/v2_showo2sft4_standard/samples
  Replacement images          scripts/demystify/intervene_common.build_pixel_image (same code as the replays)
  Ground-truth images         scripts/demystify/gt_images.gt_image
"""
import base64
import glob
import io
import json
import os
import re
import sys

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{REPO}/scripts")
sys.path.insert(0, f"{REPO}/scripts/demystify")
os.environ.setdefault("LUMM_ROOT", os.path.join(os.path.dirname(REPO), "latent-umm-root"))
from aggregate_sn import tsv, maze_ok, extract_boxed, extract_moves_lenient  # noqa: E402
import intervene_common as IC  # noqa: E402
import gt_images as G  # noqa: E402

R = f"{REPO}/results"
HF = os.path.join(os.environ["LUMM_ROOT"], "hf_result/stage1_latent_vs_pixel_feedback")
SO2 = f"{HF}/sft_showo2/sft_v4/eval_full/trainfmt_prompt/v2_showo2sft4_standard"
HUB = f"{R}/stage2_hub/thinkmorph"
SNX = f"{R}/demystify/sn_u1sft"
TMMAZE = f"{R}/demystify_oracle/thinkmorph/VSP_maze_trainfmt"

SITE = sys.argv[1] if len(sys.argv) > 1 else "site_out"
OUT = os.path.join(SITE, "assets", "ex")
os.makedirs(OUT, exist_ok=True)


def jl(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        for l in open(f):
            try:
                r = json.loads(l)
            except Exception:
                continue
            out.setdefault(int(r["idx"]), []).append(r)
    return out


def replay(d, cond="gen"):
    return {i: next((r for r in rs if r.get("cond") == cond), None) for i, rs in jl(f"{d}/replay_worker*.jsonl").items()}


def row_images(row):
    v = row["image"]
    vs = eval(v) if isinstance(v, str) and v.startswith("[") else [v]
    return [Image.open(io.BytesIO(base64.b64decode(x))).convert("RGB") for x in vs]


def save(img, name, side=448, q=82):
    img = img.convert("RGB")
    w, h = img.size
    s = side / max(w, h)
    if s < 1:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    img.save(os.path.join(OUT, name + ".jpg"), quality=q, optimize=True)
    return f"assets/ex/{name}.jpg"


def maze_right(row, text):
    return bool(maze_ok(row, extract_boxed(text or "")) or maze_ok(row, extract_moves_lenient(text or "")))


def boxed(text):
    m = re.findall(r"\\boxed\{([^}]*)\}", text or "")
    return m[-1] if m else None


def answer_tail(text):
    m = re.search(r"<answer>(.*?)</answer>", text or "", re.S)
    return (m.group(1) if m else (text or "")[-40:]).strip()


def chart_ok(pred, gold):
    try:
        p, g = float(str(pred).replace(",", "").strip("%")), float(str(gold).replace(",", "").strip("%"))
        return abs(p - g) <= 0.05 * abs(g) if g else p == g
    except ValueError:
        return str(pred).strip().lower() == str(gold).strip().lower()


def short(q, n=420):
    q = re.sub(r"\s+", " ", str(q)).strip()
    return q if len(q) <= n else q[:n].rsplit(" ", 1)[0] + " …"


def think_text(t, n=260):
    t = re.sub(r"</?think>|<image\d*>|<\|[^>]+\|>", " ", t or "")
    return short(t, n)


EX = []

# ---------------------------------------------------------------- Maze (3x3, all models drew)
d = tsv("VSP_maze_trainfmt")
tmg, tmgt, tmw = replay(TMMAZE), replay(TMMAZE, "gt"), replay(TMMAZE, "gt_wrong")
sn_maze = {i: rs[-1] for i, rs in jl(f"{R}/eval30_maze_trainfmt/sn_u1sft_standard/*_worker*.jsonl").items()}
so_maze = {i: rs[-1] for i, rs in jl(f"{SO2}/VSP_maze_trainfmt_worker*.jsonl").items()}
tm_trace_json = lambda i: json.load(open(f"{TMMAZE}/trace/{i:05d}.json"))


def maze_example(i, tag):
    row = d.iloc[i]
    test = row_images(row)[-1]
    gt = G.gt_image("gt", "VSP_maze_trainfmt", row, i, maze_img=test)
    path = IC.maze_oracle_path(row, seed=i)
    models = [dict(model="ThinkMorph-7B", img=save(Image.open(f"{TMMAZE}/trace/{i:05d}.png"), f"{tag}_tm"),
                   pre=think_text(tm_trace_json(i).get("text1")), ans=boxed(tmg[i]["cont"]),
                   ok=maze_right(row, tmg[i]["cont"]))]
    snp = f"{R}/eval30_maze_trainfmt/sn_u1sft_standard/samples/VSP_maze_trainfmt/{i:05d}_think0.png"
    if os.path.exists(snp):
        t = sn_maze.get(i, {}).get("output_tail", "")
        models.append(dict(model="SenseNova U1-SFT", img=save(Image.open(snp), f"{tag}_sn"), ans=boxed(t),
                           ok=maze_right(row, t)))
    sop = f"{SO2}/samples/VSP_maze_trainfmt_{i}_think.png"
    if os.path.exists(sop):
        r = so_maze.get(i, {})
        t = r.get("output_tail", "") or ""
        models.append(dict(model="Show-o2-1.5B (our SFT)", img=save(Image.open(sop), f"{tag}_so2"),
                           ans=boxed(t) or r.get("pred"), ok=maze_right(row, t) or maze_right(row, "\\boxed{%s}" % r.get("pred", ""))))
    return dict(task="Maze", bench="VSP maze (training-format prompt)", idx=i, size=int(row["maze_size"]),
                question=short(row["question"], 300) + f" [{row['maze_size']}×{row['maze_size']} grid]",
                gold=",".join(path) if path else None, input=save(test, f"{tag}_in"),
                gt=dict(img=save(gt, f"{tag}_gt"), label="Ground-truth path"), models=models)


EX.append(maze_example(0, "maze3"))

# ---------------------------------------------------------------- V*, ChartQA, Jigsaw, VisPuzzle
so_rows = lambda b: {i: rs[-1] for i, rs in jl(f"{SO2}/{b}_worker*.jsonl").items()}


def mc_example(bench, i, tag, task, gt_kinds=()):
    df = tsv(bench)
    row = df.iloc[i]
    imgs = row_images(row)
    tm = replay(f"{HUB}/{bench}").get(i)
    tj = json.load(open(f"{HUB}/{bench}/trace/{i:05d}.json"))
    gold = str(row.get("answer", tj.get("gold")))
    opts = {L: row[L] for L in "ABCDEF" if L in df.columns and isinstance(row.get(L), str) and row[L] != "nan"}
    is_chart = bench.startswith("ChartQA")
    okf = (lambda p: chart_ok(p, gold)) if is_chart else (lambda p: str(p).strip().upper()[:1] == gold.strip().upper()[:1])
    models = [dict(model="ThinkMorph-7B", img=save(Image.open(f"{HUB}/{bench}/trace/{i:05d}.png"), f"{tag}_tm"),
                   pre=think_text(tj.get("text1")), ans=tm["pred"] if tm else None, ok=okf(tm["pred"]) if tm else None)]
    snp = f"{SNX}/{bench}/trace/{i:05d}.png"
    if os.path.exists(snp):
        sr = replay(f"{SNX}/{bench}").get(i)
        sj = json.load(open(f"{SNX}/{bench}/trace/{i:05d}.json"))
        models.append(dict(model="SenseNova U1-SFT", img=save(Image.open(snp), f"{tag}_sn"), pre=think_text(sj.get("text1")),
                           ans=sr["pred"] if sr else None, ok=bool(sr.get("relax")) if sr else None))
    sop = f"{SO2}/samples/{bench}_{i}_think.png"
    if os.path.exists(sop):
        r = so_rows(bench).get(i, {})
        models.append(dict(model="Show-o2-1.5B (our SFT)", img=save(Image.open(sop), f"{tag}_so2"), ans=r.get("pred"),
                           ok=(r.get("ok") in (True, "True")) if r.get("ok") not in (None, "None") else okf(r.get("pred"))))
    ex = dict(task=task, bench=bench, idx=i, question=short(row["question"]), options=opts, gold=gold,
              input=save(imgs[0], f"{tag}_in"), models=models)
    if len(imgs) > 1:
        ex["inputs_more"] = [save(im, f"{tag}_in{k}") for k, im in enumerate(imgs[1:], 1)]
    for k in gt_kinds:
        g = G.gt_image(k, bench, row, i)
        if g is not None:
            ex.setdefault("gts", []).append(dict(img=save(g, f"{tag}_{k}"), label={"gt": "Ground-truth drawing",
                                                                                  "gt_crop": "Ground-truth crop"}[k]))
    return ex


def first_common(bench, need_sn=True, need_so2=True, want_tm_ok=True, limit=48):
    tm = replay(f"{HUB}/{bench}")
    sn = replay(f"{SNX}/{bench}") if need_sn else {}
    for i in range(limit):
        if not os.path.exists(f"{HUB}/{bench}/trace/{i:05d}.png"):
            continue
        if need_sn and not os.path.exists(f"{SNX}/{bench}/trace/{i:05d}.png"):
            continue
        if need_so2 and not os.path.exists(f"{SO2}/samples/{bench}_{i}_think.png"):
            continue
        if want_tm_ok and tm.get(i) and str(tm[i].get("pred")) != str(tm[i].get("gold")):
            continue
        return i
    return None


PICK = {}
for bench, task, sn_, so2_, gts in [("VStarBench", "Visual search (V*)", True, True, ("gt", "gt_crop")),
                                    ("ChartQA_h_bar", "Chart reading (ChartQA)", True, True, ()),
                                    ("BLINK_Jigsaw", "Jigsaw (BLINK)", True, False, ("gt",)),
                                    ("VisPuzzle", "Jigsaw (VisPuzzle)", False, True, ())]:
    i = first_common(bench, sn_, so2_, limit=150)
    if i is None:
        i = first_common(bench, sn_, so2_, want_tm_ok=False, limit=150)
    PICK[bench] = i
    print(bench, "->", i, file=sys.stderr)
    EX.append(mc_example(bench, i, bench.lower().replace("-", "").replace("_", ""), task, gts))

# ---------------------------------------------------------------- Counting: SenseNova draws and gets it wrong
def _recs(bench, mode):
    return {int(r["idx"]): r for f in glob.glob(f"{R}/ext_sensenovau18bmotsft_{mode}/{bench}_worker*.jsonl")
            for r in map(json.loads, open(f))}


def counting_example(bench="PixmoCount"):
    st = json.load(open(f"{R}/ext_sensenovau18bmotsft_standard/ext_scores.json")).get(bench, {})
    dr = json.load(open(f"{R}/ext_sensenovau18bmotsft_direct/ext_scores.json")).get(bench, {})
    sdir = f"{R}/ext_sensenovau18bmotsft_standard/samples/{bench}"
    for k in sorted(st, key=int):
        i = int(k)
        if st[k] is False and dr.get(k) is True and os.path.exists(f"{sdir}/{i:05d}_think0.png") \
                and str(_recs(bench, "standard").get(i, {}).get("pred") or "").strip():
            txt = open(f"{sdir}/{i:05d}_text.txt").read() if os.path.exists(f"{sdir}/{i:05d}_text.txt") else ""
            recs = {int(r["idx"]): r for f in glob.glob(f"{R}/ext_sensenovau18bmotsft_standard/{bench}_worker*.jsonl")
                    for r in map(json.loads, open(f))}
            drec = {int(r["idx"]): r for f in glob.glob(f"{R}/ext_sensenovau18bmotsft_direct/{bench}_worker*.jsonl")
                    for r in map(json.loads, open(f))}
            thinks = sorted(glob.glob(f"{sdir}/{i:05d}_think*.png"))
            qrow = tsv(bench).iloc[i]
            return dict(task="Counting (SenseNova draws, answer gets worse)", bench=bench, idx=i,
                        question=short(str(qrow["question"]).replace("<IMG>", " ")), gold=str(qrow.get("answer", recs.get(i, {}).get("gold"))),
                        input=save(Image.open(f"{sdir}/{i:05d}_input0.png"), f"count_in"),
                        models=[dict(model="SenseNova U1-SFT · standard", imgs=[save(Image.open(p), f"count_sn{k}") for k, p in enumerate(thinks[:3])],
                                     ans=recs.get(i, {}).get("pred"), ok=False),
                                dict(model="SenseNova U1-SFT · direct (no drawing)", img=None, ans=drec.get(i, {}).get("pred"), ok=True)])
    return None


ce = counting_example()
if ce:
    EX.append(ce)

# ---------------------------------------------------------------- Swap galleries
LABEL = {"gen": "Own drawing", "black": "Black", "gray": "Gray", "noise": "Pure noise", "noise_s0.1": "+ noise σ=0.1",
         "noise_s0.25": "+ noise σ=0.25", "noise_s0.5": "+ noise σ=0.5", "input": "Input image copy",
         "other": "Another item's drawing", "mean": "Benchmark-mean drawing", "mix_a0.25": "25% own + 75% mean",
         "mix_a0.5": "50% own + 50% mean", "gt": "Ground truth", "gt_wrong": "Wrong ground truth",
         "gt_crop": "True crop", "gt_randcrop": "Random crop"}


def swap_set(tdir, ids, i, conds, last_input, row=None, bench=None):
    gen = Image.open(f"{tdir}/{i:05d}.png").convert("RGB")
    other_of = IC.derangement(ids)
    msum = IC.mean_sum(__import__("pathlib").Path(tdir), ids)
    out = []
    for c in conds:
        if c in ("gt", "gt_wrong", "gt_crop", "gt_randcrop"):
            img = G.gt_image(c, bench, row, i, maze_img=last_input if bench.startswith("VSP") else None)
        else:
            img = IC.build_pixel_image(c, i, gen, __import__("pathlib").Path(tdir), ids, msum, other_of, last_input, seed=i, row=row)
        out.append((c, img))
    return out


SW = {}
# (a) ThinkMorph, 6x6 maze: own drawing, ground truth, wrong ground truth + generic replacements
i = 302
row = d.iloc[i]
test = row_images(row)[-1]
ids = sorted(int(os.path.basename(p)[:5]) for p in glob.glob(f"{TMMAZE}/trace/*.png"))
conds = ["gen", "gt", "gt_wrong", "black", "noise_s0.1", "noise_s0.25", "noise_s0.5", "other", "mean", "mix_a0.5"]
ans = {"gen": tmg.get(i), "gt": tmgt.get(i), "gt_wrong": tmw.get(i)}
SW["maze"] = dict(model="ThinkMorph-7B", bench="Maze, 6×6", idx=i, input=save(test, "swmaze_in"),
                  pre=think_text(tm_trace_json(i).get("text1"), 420),
                  question=short(row["question"], 200), gold=",".join(IC.maze_oracle_path(row, seed=i) or []),
                  conds=[dict(cond=c, label=LABEL[c], img=save(im, f"swmaze_{c}", side=320),
                              ans=boxed(ans[c]["cont"]) if ans.get(c) else None,
                              ok=maze_right(row, ans[c]["cont"]) if ans.get(c) else None,
                              drawn=(ans[c].get("drawn_path") if ans.get(c) else None))
                         for c, im in swap_set(f"{TMMAZE}/trace", ids, i, conds, test, row, "VSP_maze_trainfmt")])

# (b) SenseNova U1-SFT, V*: all replacements, with the answer under each (from its replay)
b = "VStarBench"
vi = PICK[b]
vrow = tsv(b).iloc[vi]
vin = row_images(vrow)[0]
vids = sorted(int(os.path.basename(p)[:5]) for p in glob.glob(f"{SNX}/{b}/trace/*.png"))
snrep = {c: replay(f"{SNX}/{b}", c).get(vi) for c in ["gen", "black", "gray", "noise", "noise_s0.1", "noise_s0.25",
                                                      "noise_s0.5", "input", "other", "mean", "mix_a0.25", "mix_a0.5"]}
vconds = ["gen", "black", "gray", "noise", "noise_s0.1", "noise_s0.25", "noise_s0.5", "input", "other", "mean", "mix_a0.25", "mix_a0.5"]
SW["vstar"] = dict(model="SenseNova U1-SFT", bench="V*", idx=vi, input=save(vin, "swv_in"), question=short(vrow["question"], 200),
                   pre=think_text(json.load(open(f"{SNX}/{b}/trace/{vi:05d}.json")).get("text1"), 420),
                   options={L: vrow[L] for L in "ABCD" if isinstance(vrow.get(L), str) and vrow[L] != "nan"},
                   gold=str(vrow["answer"]),
                   conds=[dict(cond=c, label=LABEL[c], img=save(im, f"swv_{c}", side=320),
                               ans=snrep[c]["pred"] if snrep.get(c) else None,
                               ok=bool(snrep[c].get("relax")) if snrep.get(c) else None)
                          for c, im in swap_set(f"{SNX}/{b}/trace", vids, vi, vconds, vin)])
# extra: GT box / crops for V* (as used in the oracle experiments)
SW["vstar"]["oracle"] = [dict(cond=k, label=LABEL[k], img=save(G.gt_image(k, b, vrow, vi), f"swv_{k}", side=320))
                         for k in ("gt", "gt_wrong", "gt_crop", "gt_randcrop") if G.gt_image(k, b, vrow, vi) is not None]

LKO = {"gen": None, "all": {}, "vit": {}, "vae": {}}
cur = ""
for line in open(f"{R}/stage2_lko/thinkmorph/analysis.txt"):
    m = re.match(r"\s+(gen|lko(vit|vae)?(\d+)-(\d+))\s+acc\s+([\d.]+)%", line)
    if m and LKO["gen"] is None and m.group(1) == "gen":
        LKO["gen"] = float(m.group(5))
    elif m and m.group(3) is not None and "maze" in cur:
        LKO[m.group(2) or "all"][int(m.group(3))] = float(m.group(5))
    if line.startswith("== "):
        cur = line
        if "maze" in line:
            LKO["gen"] = None
SW["lko"] = LKO

with open(os.path.join(SITE, "examples.js"), "w") as f:
    f.write("// Generated by latent-umm scripts/site/build_examples.py\nwindow.EXAMPLES = ")
    json.dump(dict(examples=EX, swaps=SW), f, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    f.write(";\n")
print("examples", len(EX), "images", len(os.listdir(OUT)), file=sys.stderr)
