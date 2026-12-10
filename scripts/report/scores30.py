"""Rebuild every 30-subset accuracy table of the 2026-12 deck from results/ and write them as data + text.

    python3 scripts/report/scores30.py      -> docs/scores/scores30.json, docs/scores/scores30_tables.md

Sections of scores30.json (each row = {subset: accuracy %}, plus "_n" = items scored per subset):
  inspire    our own pipeline (scripts/eval_thinkmorph_fast.py, temp 0.3). Keys:
             TM_s / TM_d / textcot        ThinkMorph-7B official weights, standard / direct / text-only CoT
             HO_s / HO_d                  **the reported T1** (interleaved retrain; user 2026-12-07: every variant is
                                          compared with it and the data split is not mentioned; trained on 23,390 of
                                          the 24,990 items, 400 per family left out)
             T1_s / T1_d                  another interleaved_full run of the same recipe (all 24,990 items); shown
                                          only as a repeat run (maze variance), not as a reference
             noimg / clean                reasoning image removed (raw text / LLM-rewritten text)
             RO / BLK / MEAN / ans        read-only image, black image, family-mean image, answer only
             text_d                       official full_text_only_thought recipe (direct only)
             *_s = standard, *_d = direct. Maze cell = VSP_maze_trainfmt (training-format prompt).
  rerun      second interleaved_full run (same recipe as T1): step 8000 maze only, step 16000 (partial)
  stage1     panorama Stage-1 core 11 (docs/results_panorama_2026-12-02.md, maze = original prompt, the
             canonical numbers) + the 19 extended subsets where they are complete
  ext_only   models with extended-subset results only (VILA-U / Show-o2 SFT v4); "_errors" = rows that failed
  stage2     Stage-2 image interventions on the 11 core subsets (maze original prompt), per model:
             {bench: {"n": [drawn, traced], "gen": acc, cond: [acc − gen, significance]}}. ThinkMorph from the
             panorama doc §6.1 (sig: 1 = p<0.05, 2 = Bonferroni), SenseNova from results/demystify_sn/*.json
             (sig: 1 = p<0.05 uncorrected)
Run with system python3 (needs pandas); results/ must be the Inspire results dir (or set LUMM_RESULTS).
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e30 import ALL, CAT, CORE, EXT, REPO, RES, SCORES, cats, core_inspire, panorama_core  # noqa: E402

ABL = {"TM": ("tm7b", "ext_thinkmorph7b"),
       "T1": ("tm_interleavedfullascend8000", "ext_tminterleavedfullascendv88000"),
       "HO": ("tm_interleavedhoascend8000", "ext_tminterleavedhoascendv88000"),
       "noimg": ("tm_noimg8000", "ext_tmnoimg8000"),
       "clean": ("tm_noimgclean8000", "ext_tmnoimgclean8000"),
       "RO": ("tm_readonlyascend8000", "ext_tmreadonlyascendv88000"),
       "BLK": ("tm_blackimgascend8000", "ext_tmblackimgascendv88000"),
       "MEAN": ("tm_meanimgascend8000", "ext_tmmeanimgascendv88000"),
       "ans": ("tm_answerascend8000", "ext_tmanswerascendv88000"),
       "text": ("tm_textascend8000", "ext_tmtextascendv88000")}
MAZE_DIR = {"TM": "tm_maze_trainfmt"}       # ThinkMorph direct maze-trainfmt lives in the older dir
LABEL = {"TM": "ThinkMorph-7B", "T1": "T1 interleaved_full", "HO": "T1' interleaved held-out", "noimg": "noimg",
         "clean": "noimgclean", "RO": "readonly", "BLK": "blackimg", "MEAN": "meanimg", "ans": "answer",
         "text": "text", "textcot": "ThinkMorph-7B text CoT"}
PAN_EXT = {"ThinkMorph-7B": "ext_thinkmorph7b", "U1-8B-MoT-SFT": "ext_sensenovau18bmotsft",
           "U1-8B-MoT": "ext_sensenovau18bmot", "U1-Interleaved": "ext_sensenovau18bmotinterleaved",
           "U1.5-8B-MoT": "ext_sensenovau158bmot", "Bagel-7B": "ext_bagel7bmot"}


def exists(d):
    return os.path.isdir(f"{RES}/{d}")


def ext_full(d):
    """Extended subsets of results/<d> that are scored; returns ({bench: acc}, {bench: n})."""
    f = f"{RES}/{d}/ext_scores.json"
    if not os.path.exists(f):
        return {}, {}
    s = json.load(open(f))
    return ({b: 100 * sum(v.values()) / len(v) for b, v in s.items() if b in EXT and v},
            {b: len(v) for b, v in s.items() if b in EXT and v})


def ours(stem, ext, mode, maze_stem=None):
    """Core 11 (first-image run + multi-image rerun of BLINK / Jigsaw / SAT) + trainfmt maze + 19 extended."""
    dirs = [x for x in (f"{stem}_{mode}", f"{stem}_mi_{mode}") if exists(x)]
    acc, n = {}, {}
    if dirs:
        for b, (a, k) in core_inspire(",".join(dirs)).items():
            if b != "VSP_maze":
                acc[b], n[b] = a, k
    mz = f"{maze_stem}_{mode}" if maze_stem else f"{stem}_maze_trainfmt_{mode}"
    if exists(mz):
        a, k = core_inspire(mz)["VSP_maze_trainfmt"]
        acc["VSP_maze"], n["VSP_maze"] = a, k
    ea, en = ext_full(f"{ext}_{mode}")
    acc.update(ea); n.update(en)
    return dict(acc, _n=n)


def build():
    out = {"inspire": {}, "rerun": {}, "stage1": {}, "ext_only": {}}
    I = out["inspire"]
    for k, (stem, ext) in ABL.items():
        for mode, suf in (("standard", "_s"), ("direct", "_d")):
            r = ours(stem, ext, mode, MAZE_DIR.get(k) if mode == "direct" else None)
            if len(r) > 1 and not (k == "text" and mode == "standard"):  # text standard repeats itself, not used
                I[k + suf] = r
    I["textcot"] = ours("tm7b", "ext_thinkmorph7b", "textcot")
    R = out["rerun"]
    if exists("tm_interleavedfullh2008000_mazeonly_standard"):  # the maze-only run wrote its trainfmt rows here
        a, k = core_inspire("tm_interleavedfullh2008000_mazeonly_standard")["VSP_maze_trainfmt"]
        R["rerun8000_s"] = {"VSP_maze": a, "_n": {"VSP_maze": k}}
    for mode, suf in (("standard", "_s"), ("direct", "_d")):
        r = ours("tm_interleavedfullh20016000", "-", mode)
        if len(r) > 1:
            R["rerun16000" + suf] = r
    P = panorama_core()
    for (m, mode), core in P.items():
        row = {b: v for b, v in core.items() if v is not None}
        n = {}
        if m in PAN_EXT:
            ea, en = ext_full(f"{PAN_EXT[m]}_{mode}")
            row.update(ea); n.update(en)
        out["stage1"][f"{m}|{mode}"] = dict(row, _n=n)
    for d in sorted(glob.glob(f"{RES}/ext_*sft4_*")):
        name = os.path.basename(d)
        ea, en = ext_full(name)
        errs = sum(1 for f in glob.glob(f"{d}/*worker*.jsonl") for line in open(f) if '"error"' in line)
        out["ext_only"][name] = dict(ea, _n=en, _errors=errs)
    import heat2  # Stage 2 tables (the same loaders the slides use)
    out["stage2"] = {"ThinkMorph-7B": heat2.tm_stage2()}
    for name, f in (("U1-8B-MoT", "sn_u1base"), ("U1-8B-MoT-SFT", "sn_u1sft"), ("U1-Interleaved", "sn_u1il"),
                    ("U1.5-8B-MoT", "sn_u15_doc")):
        out["stage2"][name] = heat2.sn_stage2(f)
    return out


def stage2_md(name, d):
    import heat2
    h = [f"### Stage 2 换图干预：{name}（相对 gen 的差，分；* p<0.05，** Bonferroni 显著）", "",
         "| 子集 | 画图题 / 总题 | gen | " + " | ".join(k for k, _ in heat2.COND) + " |",
         "|---|---:|---:|" + "---:|" * len(heat2.COND)]
    for b in heat2.B11:
        r = d[b]
        cells = [f"{r[k][0]:+.1f}" + "*" * r[k][1] for k, _ in heat2.COND]
        h.append(f"| {b} | {r['n'][0]}/{r['n'][1]} | {r['gen']:.1f} | " + " | ".join(cells) + " |")
    return "\n".join(h) + "\n"


def fmt(v):
    return "" if v is None else f"{v:.1f}"


def table(rows, title, note=""):
    """Transposed markdown table: one line per subset (grouped by category) + category / overall means."""
    names = list(rows)
    h = [f"### {title}", ""]
    if note:
        h += [note, ""]
    h.append("| 类别 | 子集 | " + " | ".join(names) + " |")
    h.append("|---|---|" + "---:|" * len(names))
    for c, bs in CAT.items():
        for b in bs:
            h.append(f"| {c} | {b} | " + " | ".join(fmt(rows[x].get(b)) for x in names) + " |")
    for c in list(CAT) + ["全部"]:
        vals = []
        for x in names:
            r = {b: v for b, v in rows[x].items() if not b.startswith("_")}
            m, k = cats(r)[c]
            full = (len(CAT[c]) if c in CAT else 30)
            vals.append(fmt(m) + ("" if k == full else f" ({k}/{full})"))
        h.append(f"| 平均 | {c} | " + " | ".join(vals) + " |")
    return "\n".join(h) + "\n"


def diff_table(pairs, title, note=""):
    """Per-category mean of (variant − reference) over the subsets both have."""
    h = [f"### {title}", ""]
    if note:
        h += [note, ""]
    cols = list(CAT) + ["全部"]
    h.append("| 比较 | " + " | ".join(cols) + " |")
    h.append("|---|" + "---:|" * len(cols))
    for lab, a, b in pairs:
        a = {k: v for k, v in a.items() if not k.startswith("_")}
        b = {k: v for k, v in b.items() if not k.startswith("_")}
        c = cats(a, b)
        h.append(f"| {lab} | " + " | ".join(f"{c[x][0]:+.1f}" if c[x][0] is not None else "" for x in cols) + " |")
    return "\n".join(h) + "\n"


def markdown(o):
    I, R, S = o["inspire"], o["rerun"], o["stage1"]
    md = ["# 30 个子集的全部分数（由 scripts/report/scores30.py 从 results/ 生成，不要手改）", "",
          "准确率为百分比。迷宫：inspire / rerun 两节用训练格式问法（VSP_maze_trainfmt），stage1 一节沿用总览表的原版问法。",
          "category 平均只在该类子集齐全时不带括号；括号里是已有子集数。", ""]
    md.append(table({LABEL["TM"] + " standard": I["TM_s"], LABEL["TM"] + " direct": I["TM_d"],
                     LABEL["textcot"]: I["textcot"]}, "ThinkMorph-7B 官方权重（我们的管线）"))
    V = [("T1", "HO"), ("noimg", "noimg"), ("noimgclean", "clean"), ("readonly", "RO"), ("blackimg", "BLK"),
         ("meanimg", "MEAN"), ("answer", "ans")]
    md.append(table({f"{lab} standard": I[k + "_s"] for lab, k in V}, "训练消融，standard",
                    "T1 = 我们复现的交错训练模型，所有变体都和它比。"))
    md.append(table({f"{lab} direct": I[k + "_d"] for lab, k in V + [("text", "text")]}, "训练消融，direct"))
    md.append(diff_table([(f"{lab} − T1", I[k + "_s"], I["HO_s"]) for lab, k in V[1:]] +
                         [("T1 − 官方", I["HO_s"], I["TM_s"])], "训练消融和 T1 的差，standard，按类平均"))
    md.append(diff_table([(f"{lab}: standard − direct", I[f"{k}_s"], I[f"{k}_d"])
                          for lab, k in [("官方 ThinkMorph", "TM")] + V],
                         "画图推理（standard）相对直接作答（direct）的涨幅，按类平均"))
    md.append(diff_table([("text direct − T1 direct", I["text_d"], I["HO_d"]),
                          ("textcot − ThinkMorph standard", I["textcot"], I["TM_s"]),
                          ("ThinkMorph direct − standard", I["TM_d"], I["TM_s"])], "其它对照，按类平均"))
    rr = {"T1": I["HO_s"], "同配方另一次训练（全量数据）": I["T1_s"]}
    rr.update({k: v for k, v in R.items()})
    md.append(table(rr, "同配方的重复训练，standard",
                    "T1 为报告用的那次；另一次训练用全部 24,990 条数据；rerun 为再训一次（8000 步只测了迷宫，16000 步还在评测，缺的格子为空）。"))
    md.append(table({k.replace("|", " "): v for k, v in S.items()}, "Stage 1 总览（core 11 为总览表数字，迷宫原版问法）",
                    "新加的 19 个子集只填已经评完、打完分的。"))
    md.append("### 只有新加 19 个子集的模型\n\n| 目录 | 已打分子集 | 出错行 |\n|---|---:|---:|")
    for k, v in o["ext_only"].items():
        md.append(f"| {k} | {len([b for b in v if not b.startswith('_')])} | {v['_errors']} |")
    md.append("")
    md.append(table({k: v for k, v in o["ext_only"].items() if len(v) > 2}, "VILA-U / Show-o2 SFT v4，新加 19 个子集",
                    "出错行不为 0 的目录还要重跑，数字是临时的。"))
    md.append("条件说明：skip 不放图；knockout 屏蔽对图的注意力；black / gray 黑图 / 灰图；noise 纯噪声；"
              "noise_s* 自己的图加噪；steps* 少画几步；input 原图副本；other 别题的图；mean 均值图；mix_a* 均值图混合；"
              "latent 不解码直接喂回。\n")
    for name, d in o["stage2"].items():
        md.append(stage2_md(name, d))
    return "\n".join(md)


if __name__ == "__main__":
    o = build()
    os.makedirs(os.path.dirname(SCORES), exist_ok=True)
    json.dump(o, open(SCORES, "w"), ensure_ascii=False, indent=1, sort_keys=True)
    open(f"{REPO}/docs/scores/scores30_tables.md", "w").write(markdown(o))
    print("wrote", SCORES, "and docs/scores/scores30_tables.md")
