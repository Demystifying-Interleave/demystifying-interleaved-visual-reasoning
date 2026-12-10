"""Heat-map slides that show every subset / condition instead of picked ones."""
import json, os, pickle, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e30 import CAT, CORE, EXT, RES, DOC, load_scores, panorama_core, combine, ext
from heat import color, sgn, key, divs, SL

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = {"VSP_maze": "迷宫", "BLINK_Jigsaw": "Jigsaw", "VisPuzzle": "VisPuzzle", "STARE_2d_va": "STARE 2D",
        "STARE_3d_va": "STARE 3D", "STARE_tangram_puzzle": "STARE 七巧板", "CV-Bench-2D": "CV-Bench 2D",
        "CV-Bench-3D": "CV-Bench 3D", "SAT_circular": "SAT", "EmbSpatial": "EmbSpatial",
        "MultihopSpatial": "MultihopSpatial", "OmniSpatial": "OmniSpatial", "SpatialMQA": "SpatialMQA",
        "MMVP": "MMVP", "VStarBench": "V*", "BLINK": "BLINK", "MMERealWorld_Lite": "MME-RealWorld",
        "HallusionBench": "HallusionBench", "PixmoCount": "PixmoCount", "CountQA": "CountQA",
        "MIHBench_count": "MIHBench 计数", "FSC147": "FSC147", "VLMTunnel_circuit": "VLMTunnel 电路",
        "VLMTunnel_scavenger": "VLMTunnel 寻物", "BabyVision": "BabyVision", "ChartQA_h_bar": "ChartQA 横",
        "ChartQA_v_bar": "ChartQA 竖", "MathVerse_VI": "MathVerse 图中", "MathVerse_TD": "MathVerse 文字",
        "VisuLogic": "VisuLogic"}


def heat30(rows, scale, avg=True, lw=210, names=None, tight=False):
    """rows: (label, {bench: value|None}, kind[, opts]) with kind 'abs' (neutral, shows the accuracy) or 'delta';
    opts: {"bold": set of benches (significant), "sep": True = extra space above this row}.
    names: optional {bench: column label} overrides (e.g. a † mark)."""
    order = list(CAT.items())
    NM = dict(NAME, **(names or {}))
    cols = f"{lw}px " + " ".join("minmax(0,1fr)" for _ in range(30)) + (" 66px" if avg else "")
    h = [f'<div class="hm s{" t" if tight else ""}" style="grid-template-columns:{cols}">', "<div></div>"]
    for gi, (c, bs) in enumerate(order):
        h.append(f'<p class="cat{" gap" if gi else ""}" style="grid-column:span {len(bs)}">{c}</p>')
    if avg:
        h.append('<p class="cat gap">平均</p>')
    h.append("<div></div>")
    for gi, (c, bs) in enumerate(order):
        for j, b in enumerate(bs):
            h.append(f'<p class="cl v{" gap" if gi and j == 0 else ""}">{NM[b]}</p>')
    if avg:
        h.append('<p class="cl v gap">子集平均</p>')
    for row in rows:
        label, vals, kind = row[:3]
        opts = row[3] if len(row) > 3 else {}
        bold, sp = opts.get("bold", set()), " sep" if opts.get("sep") else ""
        h.append(f'<p class="rl{sp}">{label}</p>')
        got = []
        for gi, (c, bs) in enumerate(order):
            for j, b in enumerate(bs):
                g = (" gap" if gi and j == 0 else "") + sp + (" b" if b in bold else "")
                v = vals.get(b)
                if v is None:
                    h.append(f'<p class="c na{g}">·</p>')
                    continue
                got.append(v)
                if kind == "abs":
                    h.append(f'<p class="c ref{g}">{v:.0f}</p>')
                else:
                    h.append(f'<p class="c{g}" style="{color(v, scale)}">{sgn(v, 0)}</p>')
        if avg:
            if len(got) < 30:
                h.append(f'<p class="c na gap{sp}">{len(got)}</p>')
            else:
                m = sum(got) / len(got)
                if kind == "abs":
                    h.append(f'<p class="c ref b gap{sp}">{m:.1f}</p>')
                else:
                    h.append(f'<p class="c b gap{sp}" style="{color(m, scale)}">{sgn(m)}</p>')
    h.append("</div>")
    return divs("\n".join(h))


# ---------------------------------------------------------------- Stage 2 (11 benches x conditions)
COND = [("skip", "不放图"), ("knockout", "屏蔽注意力"), ("black", "黑图"), ("gray", "灰图"), ("noise", "纯噪声"),
        ("noise_s0.1", "加噪 0.1"), ("noise_s0.25", "加噪 0.25"), ("noise_s0.5", "加噪 0.5"), ("steps2", "2 步"),
        ("steps5", "5 步"), ("steps10", "10 步"), ("input", "原图"), ("other", "别题的图"), ("mean", "均值图"),
        ("mix_a0.25", "混合 0.25"), ("mix_a0.5", "混合 0.5"), ("latent", "latent")]
GROUPS = [("拿掉内容", 5), ("降低质量", 6), ("换成别的内容", 5), ("形式", 1)]
B11 = ["MMVP", "VStarBench", "VisPuzzle", "ChartQA_h_bar", "ChartQA_v_bar", "CV-Bench-2D", "CV-Bench-3D", "BLINK",
       "BLINK_Jigsaw", "SAT_circular", "VSP_maze_task_main_original"]
B11N = dict(zip(B11, ["MMVP", "V*", "VisPuzzle", "ChartQA 横", "ChartQA 竖", "CV-Bench 2D", "CV-Bench 3D", "BLINK",
                      "Jigsaw", "SAT", "迷宫"]))


def tm_stage2():
    """Panorama §6.1 table -> {bench: {'n': (drawn, total), 'gen': x, cond: (delta, stars)}}."""
    txt = open(DOC).read()
    sec = txt[txt.index("### 6.1 ThinkMorph-7B"):txt.index("### 6.2")]
    hdr = ["latent", "skip", "knockout", "black", "gray", "noise", "noise_s0.1", "noise_s0.25", "noise_s0.5",
           "steps2", "steps5", "steps10", "input", "other", "mean", "mix_a0.25", "mix_a0.5"]
    mp = {"Maze": "VSP_maze_task_main_original", "BLINK": "BLINK", "Jigsaw": "BLINK_Jigsaw", "CVB 2D": "CV-Bench-2D",
          "CVB 3D": "CV-Bench-3D", "ChartQA h": "ChartQA_h_bar", "ChartQA v": "ChartQA_v_bar", "MMVP": "MMVP",
          "SAT": "SAT_circular", "V\\*": "VStarBench", "VisPuzzle": "VisPuzzle"}
    out = {}
    for line in sec.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 20 or cells[0] not in mp:
            continue
        d, t = cells[1].split("/")
        row = {"n": (int(d), int(t)), "gen": float(cells[2])}
        for k, c in zip(hdr, cells[3:]):
            stars = c.count("\\*")
            row[k] = (float(c.replace("\\*", "")), stars)
        out[mp[cells[0]]] = row
    assert len(out) == 11, out.keys()
    return out


def sn_stage2(fname):
    d = json.load(open(f"{RES}/demystify_sn/{fname}.json"))
    out = {}
    for r in d:
        row = out.setdefault(r["bench"], {})
        if r["cond"] == "gen":
            row["gen"] = r["acc"]; row["n"] = (r["with_image"], r["traced"])
        else:
            row[r["cond"]] = (r["acc"], 1 if (r["p"] is not None and r["p"] < 0.05) else 0)
    for b, row in out.items():  # json holds accuracies: turn into deltas vs gen
        for k, v in list(row.items()):
            if k not in ("gen", "n"):
                row[k] = (round(v[0] - row["gen"], 1), v[1])
    return out


def heat11(data, star_mode, extra=None):
    """Rows = 11 benches, columns = gen + 17 conditions (+ optional extra column)."""
    ncol = 1 + len(COND) + (1 if extra else 0)
    cols = "200px 62px " + " ".join("minmax(0,1fr)" for _ in COND) + (" 92px" if extra else "")
    h = [f'<div class="hm t" style="grid-template-columns:{cols}">', "<div></div>", '<div></div>']
    for gi, (g, n) in enumerate(GROUPS):
        h.append(f'<p class="cat{" gap" if gi else ""}" style="grid-column:span {n}">{g}</p>')
    if extra:
        h.append(f'<p class="cat gap">{extra[0]}</p>')
    h.append("<div></div>")
    h.append('<p class="cl">gen</p>')
    starts = {0, 5, 11, 16}
    for i, (_, lab) in enumerate(COND):
        h.append(f'<p class="cl{" gap" if i in starts and i else ""}">{lab}</p>')
    if extra:
        h.append(f'<p class="cl gap">{extra[1]}</p>')
    for b in B11:
        row = data[b]
        h.append(f'<p class="rl">{B11N[b]}（{row["n"][0]}）</p>')
        h.append(f'<p class="c ref">{row["gen"]:.0f}</p>')
        for i, (k, _) in enumerate(COND):
            v, st = row[k]
            g = " gap" if i in starts and i else ""
            if star_mode == "tm":
                txt = sgn(v) + ("*" if st == 1 else ""); bold = " b" if st >= 2 else ""
            else:
                txt = sgn(v) + ("*" if st else ""); bold = ""
            h.append(f'<p class="c{bold}{g}" style="{color(v, 25)}">{txt}</p>')
        if extra:
            v = extra[2][b]
            h.append(f'<p class="c gap" style="{color(v, 25)}">{sgn(v)}</p>')
    h.append("</div>")
    return divs("\n".join(h))


def page(sid, eyebrow, title, body, footer, aside):
    return (f'<section id="{sid}" data-transition="fade">\n<p class="eyebrow">{eyebrow}</p>\n<h2>{title}</h2>\n{body}\n'
            f'<div class="footer"><p class="src">{footer}</p><div class="pg"></div></div>\n<aside>{aside}</aside>\n</section>\n')


def write_stage2():
    tm = tm_stage2()
    body = heat11(tm, "tm") + "\n" + key(25, "比自己画的图低", "比自己画的图高")
    open(f"{SL}/stage2-tm.html", "w").write(page(
        "stage2-tm", "Q2 · 换图干预：ThinkMorph-7B", "ThinkMorph：17 种换图条件 × 11 个子集",
        body, "相对 gen（自己画的图）的准确率差（分）；括号内为画图题数；粗体：Bonferroni 校正后显著，* p&lt;0.05；迷宫为原版问法",
        "这一页是 ThinkMorph 的全部换图结果：每一行是一个子集，每一列是一种替代条件，格子是相对模型自己画的图的变化，蓝色是变好，橙色是变差。迷宫一行在拿掉内容、降低质量（2 步、5 步）、换成原图、别题的图、均值图、latent 下都明显变差；其余子集大部分格子在几分以内，只有“别题的图”一列在 CV-Bench、ChartQA、SAT 上掉 7 到 11 分。"))
    sn = [("sn-u1", "U1-8B-MoT", "sn_u1base", None),
          ("sn-u1sft", "U1-SFT", "sn_u1sft", None),
          ("sn-u1il", "U1-Interleaved", "sn_u1il", None),
          ("sn-u15", "U1.5", "sn_u15_doc", None)]
    base = sn_stage2("sn_u1base")
    for sid, name, f, _ in sn:
        d = sn_stage2(f)
        extra = None
        if sid == "sn-u1sft":
            extra = ("换画师", "相对 U1", {b: round(d[b]["gen"] - base[b]["gen"], 1) for b in B11})
        body = heat11(d, "sn", extra) + "\n" + key(25, "比自己画的图低", "比自己画的图高")
        foot = "相对 gen 的准确率差（分）；括号内为画图题数；* p&lt;0.05（配对 McNemar，未校正）；迷宫为原版问法"
        if extra:
            foot += "；最右列：U1-SFT 与 U1 的 gen 之差（理解部分相同，只换画师）"
        open(f"{SL}/{sid}.html", "w").write(page(
            sid, f"Q2 · 换图干预：SenseNova {name}", f"SenseNova {name}：17 种换图条件 × 11 个子集", body, foot,
            f"SenseNova {name} 的全部换图结果，格式和 ThinkMorph 那一页一样。" +
            ("最右一列是同一个读者换了画师：U1-SFT 和 U1 理解部分完全相同，画图前的文字一字不差，只有画出来的图不同，11 个子集的差都不显著。" if extra else "")))


# ---------------------------------------------------------------- oracle (subsets where a true image exists)
def write_oracle():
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
    h = [f'<div class="hm" style="grid-template-columns:{cols}">', "<div></div>"]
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
    body = divs("\n".join(h)) + """
<p class="callout">ThinkMorph 迷宫：给错误路径图时 170 / 298 题照着那条路径作答；换成别题的图时 98 / 288 题答出那张图里的路径（随机约 1 题）。</p>"""
    open(f"{SL}/maze-oracle.html", "w").write(page(
        "maze-oracle", "Q2 · 真图 oracle", "把思考图换成真图：能画出真图的子集全部列出",
        body, "相对 gen 的准确率差（分），* p&lt;0.05；只有迷宫、V*、Jigsaw 能画出真图；V* 正确的图 = 真实裁剪，错误的图 = 错误框；点 = 没做",
        "真图 oracle 只能在能按答案画出正确图的子集上做，我们做了迷宫、V* 和 Jigsaw，这里全部列出。ThinkMorph 在迷宫上给正确的图大涨、给错误的图大跌，298 道题里有 170 道照着错误路径作答；V* 的真实裁剪涨 7.9；Jigsaw 画图题只有 35 道，真图错图都差 2.9。SenseNova 四个模型只做了迷宫，U1-Interleaved 跟着图走得最明显，其余三个给正确的图只多对 5 到 9 分。"))


# ---------------------------------------------------------------- 30-subset heat maps (latent, ablations, controls)
def write_30():
    P = panorama_core()
    def full(m, mode, e):
        return combine(P[(m, mode)], ext(e)) if e else dict(P[(m, mode)])
    rows = []
    for lab, m, es, el in [("ThinkMorph", "ThinkMorph-7B", "ext_thinkmorph7b_standard", "ext_thinkmorph7b_latent"),
                           ("U1-SFT", "U1-8B-MoT-SFT", "ext_sensenovau18bmotsft_standard", "ext_sensenovau18bmotsft_latent"),
                           ("U1", "U1-8B-MoT", None, None), ("U1-Interleaved", "U1-Interleaved", None, None),
                           ("U1.5", "U1.5-8B-MoT", None, None)]:
        s, l = full(m, "standard", es), full(m, "latent", el)
        # maze: training-format prompt only for models trained on ThinkMorph data; others keep the original prompt
        if lab == "ThinkMorph":
            s["VSP_maze"], l["VSP_maze"] = 73.3, 21.8
        rows.append((lab, {b: l[b] - s[b] for b in s if s.get(b) is not None and l.get(b) is not None}, "delta"))
    body = heat30(rows, 25, lw=190) + "\n" + key(25, "latent 更差", "latent 更好")
    open(f"{SL}/q1-latent.html", "w").write(page(
        "q1-latent", "Q1 · 喂回形式", "解码成像素还是直接喂 latent：latent − standard",
        body, "每格为 latent − standard（分，取整）；点为还在评测的子集，平均列只在 30 个子集齐全时给出（否则显示已有子集数）；迷宫：ThinkMorph 用训练格式问法，SenseNova 用原版问法；ThinkMorph 的 latent 只喂 VAE 那一路，把 ViT 补回去后迷宫只差 −0.7",
        "第一个问题：画好的图解码成像素再读回来（standard），还是不解码直接喂 latent。每格是 latent 减 standard。ThinkMorph 30 个子集平均差 2 分，几乎全来自迷宫的 −52：latent 只喂 VAE 那一路，补上 ViT 就回到和 standard 一样；其余 29 格都在 ±5 以内。U1-SFT 30 格都在 ±5 以内。SenseNova 另外三个模型目前只有原来 11 个子集，深色的几格是 U1.5 的 Jigsaw 和 ChartQA。"))

    A = load_scores()
    ref = A["TM_s"]
    def d(k, keys=None):
        return {b: A[k][b] - ref[b] for b in ref if b in A[k]}
    tr = [("ThinkMorph（准确率）", ref, "abs"), ("删图 noimg", d("noimg_s"), "delta"),
          ("删图并改写 noimgclean", d("clean_s"), "delta"), ("纯文字配方 text", d("text_d"), "delta"),
          ("只学答案 answer", d("ans_s"), "delta")]
    body = heat30(tr, 25, lw=290) + "\n" + key(25, "比 ThinkMorph 低", "比 ThinkMorph 高")
    open(f"{SL}/training-results.html", "w").write(page(
        "training-results", "Q3 · 训练消融结果（30 个子集）", "不带推理图重训：30 个子集逐格和 ThinkMorph 比",
        body, "第一行为 ThinkMorph standard 的准确率，其余为相对它的差（分，取整）；standard 模式，text 只有 direct（standard 会重复输出）；text、answer 用留出版训练数据；迷宫为训练格式问法",
        "这一页是几个不带推理图重训的变体在全部 30 个子集上和 ThinkMorph 逐格比。删图的 noimg 和 noimgclean 平均少 2.5 分，深橙色的格子集中在模拟类的几列和 Jigsaw；纯文字配方 text 平均也少 2.5；只学答案的 answer 平均少 7.6，橙色分布在空间、计数、图表与数学几类，但迷宫和 VisPuzzle 两格不低。"))

    tc = A["textcot"]
    cr = [("ThinkMorph standard（准确率）", ref, "abs"),
          ("不画图、不写推理", d("TM_d"), "delta"),
          ("只写文字推理 textcot", {b: tc[b] - ref[b] for b in tc}, "delta"),
          ("不带图重训 noimg", d("noimg_s"), "delta")]
    body = heat30(cr, 25, lw=400) + "\n" + key(25, "比 standard 低", "比 standard 高")
    open(f"{SL}/ext-controls.html", "w").write(page(
        "ext-controls", "Q2 · 拆开画图的涨幅（ThinkMorph-7B）", "写推理还是画图：三种对照，30 个子集逐格和 standard 比",
        body, "第一行为 ThinkMorph standard 的准确率，其余为相对它的差（分，取整）；迷宫为训练格式问法；textcot 的 ChartQA 有 13–23% 没有给出答案（其中一部分是想画图被截断）",
        "三种对照都和 ThinkMorph 的 standard 逐格比。第二行是同一个模型不画图也不写推理，图表类掉得多主要是 ChartQA 的格式问题。第三行是同一个模型被禁止画图、只写文字推理：ChartQA 两格掉了 36–41 分，其中一部分题它想画图被截断、没给出答案；迷宫只有 2.3，和不画图一样，它在迷宫上基本不写推理、直接给路径；MultihopSpatial、MME-RealWorld、SpatialMQA、HallusionBench 这几格也比较橙。第四行是完全不带图重训的模型，大部分格子是浅色，深色集中在迷宫、STARE 2D / 3D 和 Jigsaw。"))


if __name__ == "__main__":
    write_stage2(); write_oracle(); write_30(); print("written")
