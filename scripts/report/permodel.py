"""Deck layout of 2026-12-07 (after the first talk): one Stage-1 page per model with every inference mode in one
heat map, the true-image oracle merged into the readability page, and one training page that also carries the
ThinkMorph-vs-Bagel gain and the core-11 numbers.

    cd scripts/report && python3 permodel.py      # writes the slides below into $DECK_DIR/slides

Slides written: tm-modes, sn-u1sft-modes, sn-u1-modes, sn-u1il-modes, sn-u15-modes, sn-readcheck (oracle + readability),
training-results. Run scores30.py first (training-results and the ThinkMorph textcot row read docs/scores/scores30.json).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e30 import CAT, EXT, RES, combine, ext, load_scores, panorama_core  # noqa: E402
from heat import SL, color, key, mc, sgn, divs  # noqa: E402
from heat2 import heat30, page  # noqa: E402

DAGGER = {b: n + " †" for b, n in [("EmbSpatial", "EmbSpatial"), ("MultihopSpatial", "MultihopSpatial"),
                                   ("OmniSpatial", "OmniSpatial"), ("SpatialMQA", "SpatialMQA"),
                                   ("MMERealWorld_Lite", "MME-RealWorld"), ("ChartQA_h_bar", "ChartQA 横"),
                                   ("ChartQA_v_bar", "ChartQA 竖")]}


def has_ext(d):
    return os.path.exists(f"{RES}/{d}/ext_scores.json")


def full(model, mode, e):
    """Panorama core 11 (+ the 19 extended subsets when that result dir is scored)."""
    core = dict(panorama_core()[(model, mode)])
    return combine(core, ext(e)) if e and has_ext(e) else core


def delta(a, b):
    return {k: a[k] - b[k] for k in a if a.get(k) is not None and b.get(k) is not None}


def sig(da, db):
    """Extended subsets where the paired McNemar test gives p<0.01 (both dirs scored)."""
    if not (has_ext(da) and has_ext(db)):
        return set()
    return {b for b in EXT if mc(da, db, b)}


def write_tm():
    s = full("ThinkMorph-7B", "standard", "ext_thinkmorph7b_standard")
    l = full("ThinkMorph-7B", "latent", "ext_thinkmorph7b_latent")
    d = full("ThinkMorph-7B", "direct", "ext_thinkmorph7b_direct")
    # maze: training-format prompt (ThinkMorph is trained on it): standard 73.3, latent 21.8, direct 2.3
    s["VSP_maze"], l["VSP_maze"], d["VSP_maze"] = 73.3, 21.8, 2.3
    I = load_scores()
    tc = delta(I["textcot"], I["TM_s"])  # paired within our own pipeline
    rows = [("standard（准确率）", s, "abs"),
            ("latent − standard", delta(l, s), "delta", {"bold": sig("ext_thinkmorph7b_standard", "ext_thinkmorph7b_latent")}),
            ("direct − standard", delta(d, s), "delta", {"bold": sig("ext_thinkmorph7b_standard", "ext_thinkmorph7b_direct")}),
            ("textcot − standard", tc, "delta", {"bold": sig("ext_thinkmorph7b_standard", "ext_thinkmorph7b_textcot")})]
    body = (heat30(rows, 25, lw=270, names=DAGGER) + "\n" + key(25, "比 standard 低", "比 standard 高") + """
<div class="row3">
<div class="card"><h3>latent</h3><p class="t">29 格在 ±5 以内；迷宫 −52，补回 ViT 后只差 −0.7。</p></div>
<div class="card"><h3>direct</h3><p class="t">差得多的是视觉模拟和标 † 的子集（direct 11–59% 解析不出答案）。</p></div>
<div class="card"><h3>textcot（不画图，只写文字推理）</h3><p class="t">ChartQA 掉 36–41（部分想画图被截断）；迷宫 2.3。</p></div>
</div>""")
    open(f"{SL}/tm-modes.html", "w").write(page(
        "tm-modes", "Stage 1 · ThinkMorph-7B（Q1 喂回形式、Q2 画不画图）",
        "ThinkMorph-7B：四种推理方式，30 个子集",
        divs(body),
        "第一行为 standard 准确率，其余为相对它的差（分）；粗体：p&lt;0.01（新加 19 个子集，配对 McNemar）；"
        "迷宫为训练格式问法；textcot 与我们管线自己的 standard 配对相减",
        "ThinkMorph 的四种推理方式放在一张表里，第一行是官方做法 standard 的准确率，下面三行都是相对它的差。"
        "latent 一行几乎全是浅色，只有迷宫掉 52 分：latent 只喂 VAE 那一路，把 ViT 补回去就和 standard 一样。"
        "direct 一行是不画图也不写推理，差得多的是迷宫、STARE 这类视觉模拟，以及标 † 的几个子集，"
        "它们的 direct 有大量回答解析不出来，涨幅里有很大一部分是格式问题；计数题画了图反而更差。"
        "textcot 一行是禁止画图、只写文字推理：ChartQA 两格掉了 36 到 41 分，其中一部分题它想画图被截断；"
        "迷宫只有 2.3，它在迷宫上基本不写推理、直接给路径。"))


SN = [("sn-u1sft-modes", "U1-SFT", "U1-8B-MoT-SFT", "ext_sensenovau18bmotsft"),
      ("sn-u1-modes", "U1", "U1-8B-MoT", "ext_sensenovau18bmot"),
      ("sn-u1il-modes", "U1-Interleaved", "U1-Interleaved", "ext_sensenovau18bmotinterleaved"),
      ("sn-u15-modes", "U1.5", "U1.5-8B-MoT", "ext_sensenovau158bmot")]


def write_sn():
    P = panorama_core()
    for sid, lab, m, e in SN:
        s = full(m, "standard", f"{e}_standard")
        rows = [("standard（准确率）", s, "abs")]
        l = full(m, "latent", f"{e}_latent")
        rows.append(("latent − standard", delta(l, s), "delta", {"bold": sig(f"{e}_standard", f"{e}_latent")}))
        if (m, "direct") in P:
            d = full(m, "direct", f"{e}_direct")
            rows.append(("direct − standard", delta(d, s), "delta", {"bold": sig(f"{e}_standard", f"{e}_direct")}))
        else:  # U1: understanding weights identical to U1-SFT, so its direct run is U1-SFT's
            d = full("U1-8B-MoT-SFT", "direct", "ext_sensenovau18bmotsft_direct")
            rows.append(("direct（同 U1-SFT）− standard", delta(d, s), "delta"))
        # the U1-SFT "native" row (official float-pixel path) is not shown (user 2026-12-08)
        n = len([b for b in s if s.get(b) is not None])
        cards = ""
        if lab == "U1-SFT":
            cards = """
<div class="row3">
<div class="card"><h3>latent</h3><p class="t">30 个子集都在 ±5 以内。</p></div>
<div class="card"><h3>direct</h3><p class="t">画图后多数下降，只有 MathVerse、MME-RealWorld 显著上涨。</p></div>
<div class="card orange"><h3>画图有害：计数和幻觉</h3><p class="t">PixmoCount −26、CountQA −13、HallusionBench −6；画图率 ≥85%。</p></div>
</div>"""
        foot = ("第一行为 standard 准确率，其余为相对它的差（分，取整）；粗体：p&lt;0.01（新加的 19 个子集，配对 McNemar）；"
                "迷宫为原版问法；点为还在评测的子集")
        if lab == "U1":
            foot += "；U1 与 U1-SFT 理解部分权重相同，direct 不画图，所以直接用 U1-SFT 的 direct"
        aside = (f"SenseNova {lab} 的几种推理方式放在一张表里。第一行是 standard 的准确率，下面是相对它的差。"
                 + ("latent 一行 30 格都在 ±5 以内。direct 一行反过来看就是画图的效果：大多数子集画了图反而更差，"
                    "只有数学和 MME-RealWorld 显著上涨；最明显的是计数和幻觉，PixmoCount 掉了 26 分，"
                    "这些题画图率都在 85% 以上，看样例，它会按自己画的图重新想象场景。" if lab == "U1-SFT" else
                    f"目前只有原来 11 个子集，新加的 19 个子集还在评测（已有 {n} 个子集）。"))
        open(f"{SL}/{sid}.html", "w").write(page(
            sid, f"Stage 1 · SenseNova {lab}（Q1 喂回形式、Q2 画不画图）", f"SenseNova {lab}：各推理方式，30 个子集",
            divs(heat30(rows, 25, lw=440) + "\n" + key(25, "比 standard 低", "比 standard 高") + cards),
            foot, aside))


def write_truth():
    """True-image oracle (replace the thinking image) + readability check (true image as an extra input)."""
    C = ["gen", "正确的图", "错误的图", "只画路径", "随机裁剪", "带框整图", "黑图", "原图", "别题的图", "不放图", "latent"]
    R = [("ThinkMorph · 迷宫原版（291）", [41.2, 40.5, -35.0, None, None, None, -22.7, -20.3, -37.5, -24.7, -22.7]),
         ("ThinkMorph · 迷宫训练格式（298）", [72.8, 19.5, -69.1, -8.1, None, None, -51.3, -47.3, -69.5, -52.7, -53.7]),
         ("ThinkMorph · V*（191）", [67.0, 7.9, 0.0, None, -1.6, -5.2, None, None, None, None, None]),
         ("ThinkMorph · Jigsaw（35）", [62.9, -2.9, -2.9, None, None, None, None, None, None, None, None]),
         ("U1 · 迷宫（163）", [33.1, 4.9, -1.8] + [None] * 8),
         ("U1-SFT · 迷宫（163）", [29.4, 8.6, 1.8] + [None] * 8),
         ("U1-Interleaved · 迷宫（127）", [27.6, 19.7, -13.4] + [None] * 8),
         ("U1.5 · 迷宫（208）", [30.3, 4.8, -5.3] + [None] * 8)]
    SIG = {(0, 1), (0, 2), (0, 6), (0, 7), (0, 8), (0, 9), (0, 10), (1, 1), (1, 2), (1, 3), (1, 6), (1, 7), (1, 8),
           (1, 9), (1, 10), (2, 1), (2, 5), (5, 1), (6, 1), (6, 2), (7, 1), (7, 2)}
    cols = "400px 70px " + " ".join("minmax(0,1fr)" for _ in C[1:])
    h = [f'<div class="hm t" style="grid-template-columns:{cols}">', "<div></div>"]
    for i, c in enumerate(C):
        h.append(f'<p class="cl{" gap" if i == 6 else ""}">{c}</p>')
    for ri, (lab, vals) in enumerate(R):
        sep = " sep" if ri == 4 else ""
        h.append(f'<p class="rl{sep}">{lab}</p>')
        for i, v in enumerate(vals):
            g = " gap" if i == 6 else ""
            if v is None:
                h.append(f'<p class="c na{sep}{g}">·</p>')
            elif i == 0:
                h.append(f'<p class="c ref{sep}{g}">{v:.0f}</p>')
            else:
                h.append(f'<p class="c{sep}{g}" style="{color(v, 40)}">{sgn(v)}{"*" if (ri, i) in SIG else ""}</p>')
    h.append("</div>")
    body = (divs("\n".join(h)) + """
<h3>把真图当第二张输入图（不画图，direct，相对“不给图”）</h3>
<table class="tb">
<tr class="th"><th style="width:19%;text-align:left">模型</th><th>V* 正确裁剪</th><th>Jigsaw 正确图</th><th>Jigsaw 错误图</th><th>迷宫：不给图</th><th>迷宫 正确图</th><th>迷宫 错误图</th><th>照抄图中路径</th></tr>
<tr><td>ThinkMorph-7B</td><td>+22.0**</td><td>+17.3**</td><td>−18.7**</td><td>3.0</td><td><b>+66.5**</b></td><td>−1.2</td><td><b>69%</b></td></tr>
<tr><td>U1 / U1-SFT</td><td>+17.3**</td><td>+4.7</td><td>−18.7**</td><td>21.3</td><td>+27.5**</td><td>−10.9**</td><td>48%</td></tr>
<tr><td>U1-Interleaved</td><td>+17.8**</td><td>−2.0</td><td>−25.3**</td><td>19.5</td><td>+17.5**</td><td>−7.0**</td><td>36%</td></tr>
<tr><td>U1.5</td><td>+18.3**</td><td>+5.3*</td><td>−8.0**</td><td>27.7</td><td>+20.5**</td><td>−13.8**</td><td>48%</td></tr>
</table>""")
    open(f"{SL}/sn-readcheck.html", "w").write(page(
        "sn-readcheck", "Q2 · 真图：换进思考图的位置，或当作第二张输入图", "给模型真图：放在思考图的位置，和当作输入图",
        body,
        "上表：思考图换成真图，相对 gen 的差，* p&lt;0.05，V* 正确的图 = 真实裁剪；"
        "下表：direct，迷宫训练格式，** p&lt;0.01；U1 与 U1-SFT 理解权重相同，只列一行",
        "这一页把两种给真图的方式放在一起。一句话：SenseNova 读得懂真图，但读迷宫解图的能力只有 ThinkMorph 的三分之一左右。上面是把模型自己画的思考图换成真图：ThinkMorph 在迷宫上给正确的图大涨、"
        "给错误的图大跌，298 道题里有 170 道照着错误路径作答；V* 的真实裁剪涨 7.9；Jigsaw 画图题只有 35 道，真图错图都差 2.9。"
        "SenseNova 四个模型只做了迷宫，U1-Interleaved 跟着图走得最明显，其余三个给正确的图只多对 5 到 9 分。"
        "下面是不让它画，直接把真图当第二张输入图：V* 的正确裁剪各模型都涨 17 到 22 分，随机裁剪在 ±2.1 以内，"
        "说明读的是图里的内容。差距在迷宫：给正确的解图，ThinkMorph 涨 66 分，七成回答直接照抄图里的路径；"
        "SenseNova 只涨 17 到 28 分，照抄的比例也低。U1 和 U1-SFT 理解部分完全一样，不画图时 1541 题的输出一字不差，所以只列一行。"))


# T1 = the held-out-data run (results key "HO"). User 2026-12-07: report it as the one T1 for every comparison and do
# not mention the data split; may later switch to the second interleaved_full run.
T1 = "HO"


def write_training():
    I = load_scores()
    P = panorama_core()
    bagel = combine(dict(P[("Bagel-7B", "direct")]), ext("ext_bagel7bmot_direct"))
    # maze: Bagel direct on the training-format prompt (lenient = the headline rule), 0 / 600 on 2026-12-08
    bagel["VSP_maze"] = json.load(open(f"{RES}/eval30_maze_trainfmt/bagel_direct/maze_trainfmt_score.json"))["lenient_pct"]
    ref = I["TM_s"]
    d = lambda k, r: delta(I[k], I[r])
    t, td = T1 + "_s", T1 + "_d"
    rows = [("官方 ThinkMorph（准确率）", ref, "abs"),
            ("Bagel-7B direct − 官方", delta(bagel, ref), "delta"),
            ("T1 复现 − 官方", d(t, "TM_s"), "delta", {"sep": True}),
            ("删图 noimg − T1", d("noimg_s", t), "delta", {"sep": True}),
            ("删图并改写 − T1", d("clean_s", t), "delta"),
            ("只读图 − T1", d("RO_s", t), "delta"),
            ("黑图 − T1", d("BLK_s", t), "delta"),
            ("均值图 − T1", d("MEAN_s", t), "delta"),
            ("只学答案 − T1", d("ans_s", t), "delta"),
            ("纯文字 text − T1", d("text_d", t), "delta", {"sep": True})]
    body = heat30(rows, 25, lw=380, tight=True) + "\n" + key(25, "比参照低", "比参照高")
    open(f"{SL}/training-results.html", "w").write(page(
        "training-results", "Q3 · 训练教会了什么（30 个子集）", "训练前后和训练消融：30 个子集逐格和参照比",
        divs(body),
        "各模型按自己的推理方式（纯文字 text 只写文字推理，不画图）；迷宫训练格式；第一行为准确率，其余为相对参照的差；Bagel 原来 11 个子集取自总览表，迷宫为训练格式问法下的 direct（0 / 600）；"
        "同配方训练之间迷宫能差 20 分以上，迷宫格只能当参考",
        "这一页把训练相关的结果放在一张表里。第二行是训练前的 Bagel：它比 ThinkMorph 低的地方大半在模拟类，"
        "VisPuzzle 低 40 分、Jigsaw 低 19 分，另外是 MIHBench 计数和 EmbSpatial；迷宫用训练格式问法时 Bagel 一题都做不对（0 / 600），比官方低 73 分。"
        "PixmoCount、VisuLogic 和 V* 训练后反而下降。第三行是我们自己复现的 T1，30 个子集平均和官方只差 0.2 分；"
        "同一个配方看过同样多数据的三次训练，迷宫是 55、70、80，不同次训练之间能差 20 分以上，所以迷宫格只能当参考。"
        "下面的消融都和 T1 比：删图、删图并改写、只读图、黑图，30 个子集平均少 2.6 到 2.9 分，均值图少 1.1 分，"
        "深色都集中在模拟类，迷宫、Jigsaw、STARE 3D；只读图的迷宫少 51 分。只学答案平均少 7.9 分，"
        "空间、计数、图表与数学都是深橙色，只有 VisPuzzle 高 18 分、迷宫高 2 分；查过不是测试题泄漏，测试题只有 12 / 400 道的照片在训练集里。"
        "最后一行是官方的纯文字推理配方：它只学过写文字推理，按它自己的方式作答，和 T1 比平均少 2.8 分，和删图差不多；差得最多的是迷宫（−23）和 ChartQA（−11 到 −17）。"))



# ---------------------------------------------------------------- our own SFT (Q4): one page per model
SFT_COLS = ["MMVP", "VStarBench", "VisPuzzle", "ChartQA_h_bar", "ChartQA_v_bar", "CV-Bench-2D", "CV-Bench-3D", "BLINK",
            "BLINK_Jigsaw", "SAT_circular", "VSP_maze"]


def sft_core(model):
    """Panorama §4 table (v4 final, default prompt, maze = training-format prompt) -> {mode: {bench: acc}}."""
    from e30 import DOC
    txt = open(DOC).read()
    sec = txt[txt.index("## 4. E2"):txt.index("## 5. E3")]
    out = {}
    for line in sec.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 15 and c[0] == model and c[1] == "final":
            out[c[2]] = dict(zip(SFT_COLS, map(float, c[4:])))
    return out


def ext_clean(d):
    """Extended subsets of results/<d> with no failed rows (rows still being retried are left out)."""
    import glob, json as _j
    if not has_ext(d):
        return {}
    bad = set()
    for f in glob.glob(f"{RES}/{d}/*worker*.jsonl"):
        b = os.path.basename(f).rsplit("_worker", 1)[0]
        if any('"error"' in l for l in open(f)):
            bad.add(b)
    return {b: v for b, v in ext(d).items() if b not in bad} if not bad else \
        {b: 100 * sum(v.values()) / len(v) for b, v in _j.load(open(f"{RES}/{d}/ext_scores.json")).items()
         if b in EXT and v and b not in bad}


def write_sft():
    # VILA-U base (no SFT), same protocol, default prompt; its maze is the original prompt, so left out
    vbase = {"CV-Bench-2D": 45.7, "CV-Bench-3D": 54.3, "ChartQA_h_bar": 0.0, "ChartQA_v_bar": 0.0, "MMVP": 52.3,
             "VStarBench": 36.1, "VisPuzzle": 35.0, "BLINK": 38.2, "BLINK_Jigsaw": 50.7, "SAT_circular": 51.3}
    for sid, lab, model, e in [("showo2-modes", "Show-o2-1.5B", "Show-o2", "ext_showo2sft4"),
                               ("vilau-modes", "VILA-U-7B", "VILA-U", "ext_vilausft4")]:
        C = sft_core(model)
        s, l, d = (combine(C[m], ext_clean(f"{e}_{m}")) for m in ("standard", "latent", "direct"))
        rows = [("standard（准确率）", s, "abs"), ("latent − standard", delta(l, s), "delta"),
                ("direct − standard", delta(d, s), "delta")]
        if model == "VILA-U":
            rows.append(("SFT 前的基座 − standard", delta(vbase, s), "delta", {"sep": True}))
        grid = heat30(rows, 25, lw=380)
        if model == "Show-o2":
            cards = """
<div class="row3">
<div class="card"><h3>SFT 前后（基座只测了 4 个子集，direct）</h3><p class="t">VisPuzzle 36.8 → 75.8，SAT 47.3 → 50.3；MMVP 64.7 → 51.7，V* 44.0 → 34.6。</p></div>
<div class="card"><h3>V*：把思考图换掉（191 题）</h3><p class="t">自己画的图 35.1，原图画目标框 33.0，随机框 35.6，真实裁剪 41.4，随机裁剪 34.0；只有真实裁剪有用（p=0.024）。</p></div>
<div class="card"><h3>迷宫 +40 还没拆开</h3><p class="t">direct 只有 3.7；还没做只写文字推理和换图的对照，不知道涨幅来自画的图还是写的推理。</p></div>
</div>"""
            aside = ("Show-o2 是我们用 ThinkMorph 的数据做交错 SFT 的 1.5B 模型，第四版配方。standard 比 direct 平均高 6 分，"
                     "最大的是迷宫：direct 3.7，standard 43.3；另外 CV-Bench 2D、ChartQA、Jigsaw 涨 4 到 9 分。latent 和 standard 几乎一样。"
                     "和 SFT 前的基座比，VisPuzzle 涨了 39 分，和 ThinkMorph 一样很可能是训练数据重合；MMVP 和 V* 反而掉了 9 到 13 分。"
                     "V* 上把它画的思考图换掉，自己画的图和随机框差不多，只有真实裁剪有用，说明它画的图本身不带信息。"
                     "迷宫上的 40 分是来自画的图还是写的推理，还没做对照。")
            foot = ("第一行为 standard 准确率，其余为相对它的差（分，取整）；第四版配方；迷宫为训练格式问法；"
                    "原来 11 个子集取自总览表，新加 19 个子集还在评测（点）")
        else:
            cards = """
<div class="row3">
<div class="card"><h3>SFT 没有带来提升</h3><p class="t">11 个子集：基座 33.1，第二版 33.0，第四版 31.2；不画图的 direct 比 standard 平均高 1.9。</p></div>
<div class="card blue"><h3>读得懂，但不在思考图的位置</h3><p class="t">真实裁剪当第二张输入图：V* 36.6 → 59.2（+22.5）；放在思考图位置只有 35.6，和随机差不多。</p></div>
<div class="card"><h3>画出来的图对不上</h3><p class="t">生成图里的框和目标框 IoU 只有 0.002；VILA-U 256² 的编解码会让小框位置偏掉。</p></div>
</div>"""
            aside = ("VILA-U 是 7B，同样用 ThinkMorph 的数据做了四版交错 SFT。latent 和 standard 一样；不画图的 direct 反而比 standard 平均高 1.9 分，Jigsaw、STARE 3D 高 7 分，也就是画图对它有害。整体只有 31 到 33 分，迷宫 1 到 3 分。"
                     "最后一行是 SFT 前的基座：在原来 10 个子集上它反而比第四版平均高 2.1 分，SFT 没有带来提升。"
                     "它并没有失去读图能力：同一张真实裁剪图当第二张输入图给它，V* 涨 22.5 分；放在思考图的位置就读不进去。"
                     "它自己画的图也画不对，框和目标的 IoU 只有 0.002。新加的 19 个子集里，standard 有 13 个子集在重跑出错的题，先没放。")
            foot = ("第一行为 standard 准确率，其余为相对它的差（分，取整）；第四版配方；迷宫为训练格式问法（基座的迷宫是原版问法，未列）；"
                    "原来 11 个子集取自总览表；新加 19 个子集只列没有出错行的（其余在重跑，点）")
        open(f"{SL}/{sid}.html", "w").write(page(
            sid, f"Q4 · 我们自己的 SFT：{lab}", f"{lab}（我们 SFT）：各推理方式，30 个子集",
            divs(grid + "\n" + key(25, "比 standard 低", "比 standard 高") + cards), foot, aside))

if __name__ == "__main__":
    write_tm(); write_sn(); write_truth(); write_training(); write_sft(); print("written")
