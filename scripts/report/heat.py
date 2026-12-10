"""Generate the three heat-map slides (q2-draw, ablation-core, training-results)."""
import json, math, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e30 import CAT, EXT, RES, DECK, panorama_core, combine, ext

SL = f"{DECK}/slides"
BLUE, ORANGE = (44, 92, 166), (191, 90, 30)


def color(d, scale):
    """Diverging fill: blue = higher, orange = lower; strength by |d| / scale."""
    if d is None:
        return ""
    a = 0.10 + 0.80 * min(abs(d) / scale, 1.0)
    r, g, b = BLUE if d >= 0 else ORANGE
    fg = "#FFFFFF" if a > 0.55 else "var(--ink)"
    return f"background:rgba({r},{g},{b},{a:.2f});color:{fg}"


def sgn(v, nd=1):
    s = f"{v:+.{nd}f}".replace("-", "−")
    return "0" if s in ("+0", "−0") else s


def divs(x):
    return x.replace("<p ", "<div ").replace("<p>", "<div>").replace("</p>", "</div>")


def key(scale, lo, hi):
    return divs(f'<div class="hmkey"><div class="sw" style="{color(-scale, scale)}"></div><p>{lo}</p>'
            f'<div class="sw" style="{color(-scale / 3, scale)}"></div><div class="sw" style="background:var(--paper2)"></div>'
            f'<div class="sw" style="{color(scale / 3, scale)}"></div><div class="sw" style="{color(scale, scale)}"></div><p>{hi}</p></div>')


# ---------------- slide 6: standard − direct, 30 subsets x 2 models ----------------
def mc(pa, pb, b):
    A = json.load(open(f"{RES}/{pa}/ext_scores.json"))[b]
    B = json.load(open(f"{RES}/{pb}/ext_scores.json"))[b]
    common = set(A) & set(B)
    x = sum(1 for i in common if A[i] and not B[i]); y = sum(1 for i in common if B[i] and not A[i])
    n, k = x + y, min(x, y)
    return n > 0 and min(1, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) < 0.01


def slide6():
    P = panorama_core()
    M = {"ThinkMorph": (combine(P[("ThinkMorph-7B", "standard")], ext("ext_thinkmorph7b_standard")),
                        combine(P[("ThinkMorph-7B", "direct")], ext("ext_thinkmorph7b_direct")),
                        ("ext_thinkmorph7b_standard", "ext_thinkmorph7b_direct")),
         "U1-SFT": (combine(P[("U1-8B-MoT-SFT", "standard")], ext("ext_sensenovau18bmotsft_standard")),
                    combine(P[("U1-8B-MoT-SFT", "direct")], ext("ext_sensenovau18bmotsft_direct")),
                    ("ext_sensenovau18bmotsft_standard", "ext_sensenovau18bmotsft_direct"))}
    # maze: training-format prompt for ThinkMorph (trained on that prompt); SenseNova keeps the original prompt
    M["ThinkMorph"][0]["VSP_maze"], M["ThinkMorph"][1]["VSP_maze"] = 73.3, 2.3
    NAME = {"VSP_maze": "迷宫", "BLINK_Jigsaw": "Jigsaw", "VisPuzzle": "VisPuzzle", "STARE_2d_va": "STARE 2D",
            "STARE_3d_va": "STARE 3D", "STARE_tangram_puzzle": "STARE 七巧板", "CV-Bench-2D": "CV-Bench 2D",
            "CV-Bench-3D": "CV-Bench 3D", "SAT_circular": "SAT", "EmbSpatial": "EmbSpatial †",
            "MultihopSpatial": "MultihopSpatial †", "OmniSpatial": "OmniSpatial †", "SpatialMQA": "SpatialMQA †",
            "MMVP": "MMVP", "VStarBench": "V*", "BLINK": "BLINK", "MMERealWorld_Lite": "MME-RealWorld †",
            "HallusionBench": "HallusionBench", "PixmoCount": "PixmoCount", "CountQA": "CountQA",
            "MIHBench_count": "MIHBench 计数", "FSC147": "FSC147", "VLMTunnel_circuit": "VLMTunnel 电路",
            "VLMTunnel_scavenger": "VLMTunnel 寻物", "BabyVision": "BabyVision", "ChartQA_h_bar": "ChartQA 横 †",
            "ChartQA_v_bar": "ChartQA 竖 †", "MathVerse_VI": "MathVerse 图中", "MathVerse_TD": "MathVerse 文字",
            "VisuLogic": "VisuLogic"}
    order = [(c, bs) for c, bs in CAT.items()]
    cols = "150px " + " ".join("minmax(0,1fr)" for _ in range(30)) + " 66px"
    h = [f'<div class="hm s" style="grid-template-columns:{cols}">', '<div></div>']
    for gi, (c, bs) in enumerate(order):
        h.append(f'<p class="cat{" gap" if gi else ""}" style="grid-column:span {len(bs)}">{c}</p>')
    h.append('<div></div>')
    for gi, (c, bs) in enumerate(order):
        for j, b in enumerate(bs):
            h.append(f'<p class="cl v{" gap" if gi and j == 0 else ""}">{NAME[b]}</p>')
    h.insert(h.index('<div></div>', 2), '<p class="cat gap">平均</p>')
    h.append('<p class="cl v gap">30 个子集</p>')
    means = {}
    for m, (S, D, (ps, pd)) in M.items():
        h.append(f'<p class="rl">{m}</p>')
        ds = []
        for gi, (c, bs) in enumerate(order):
            for j, b in enumerate(bs):
                if S.get(b) is None or D.get(b) is None:
                    h.append(f'<p class="c na{" gap" if gi and j == 0 else ""}">·</p>'); continue
                d = S[b] - D[b]; ds.append(d)
                bold = b in EXT and mc(ps, pd, b)
                cls = "c" + (" b" if bold else "") + (" gap" if gi and j == 0 else "")
                h.append(f'<p class="{cls}" style="{color(d, 25)}">{sgn(d, 0)}</p>')
        means[m] = sum(ds) / len(ds)
        h.append(f'<p class="c b gap" style="{color(means[m], 25)}">{sgn(means[m])}</p>')
    h.append("</div>")
    return divs("\n".join(h)), means


def write6():
    grid, means = slide6()
    html = f'''<section id="q2-draw" data-transition="fade">
<p class="eyebrow">Q2 · 推理时看不看图（30 个子集）</p>
<h2>画图对比不画图：ThinkMorph 大涨处多是格式问题，SenseNova 多数下降</h2>
{grid}
{key(25, "画图更差", "画图更好")}
<div class="row3">
<div class="card"><h3>ThinkMorph 涨得多的两类</h3><p class="t">迷宫、STARE 这类视觉模拟；以及标 † 的子集，它的 direct 有 11–59% 解析不出答案，ChartQA 不按格式作答。</p></div>
<div class="card"><h3>U1-SFT 多数下降</h3><p class="t">只有 MathVerse、MME-RealWorld 显著上涨，其余多数是橙色。</p></div>
<div class="card orange"><h3>画图有害：计数和幻觉</h3><p class="t">U1-SFT 的 PixmoCount −26.4、CountQA −13.0、MIHBench −10.5、HallusionBench −6.2；这些题画图率都在 85% 以上。</p></div>
</div>
<div class="footer"><p class="src">每格为 standard − direct（分，取整）；粗体：p&lt;0.01（新加的 19 个子集，配对 McNemar）；迷宫：ThinkMorph 用训练格式问法，U1-SFT 用原版问法</p><div class="pg"></div></div>
<aside>先看最直接的对照：同一个模型画图和不画图，30 个子集逐格比，蓝色是画图更好，橙色是画图更差。ThinkMorph 涨得多的地方有两类：一类是迷宫和 STARE 这种视觉模拟；另一类是 ChartQA、MultihopSpatial、MME-RealWorld、EmbSpatial，但这几项上它的 direct 有大量回答解析不出来，涨幅里有很大一部分是格式问题。其余子集基本在几分以内，计数题画了反而更差。SenseNova U1-SFT 一整行几乎都是橙色：只有数学和 MME-RealWorld 显著上涨。画图有害最明显的是计数和幻觉：U1-SFT 的 PixmoCount 掉了 26 分，HallusionBench 掉了 6 分，这些题它的画图率都在 85% 以上，所以确实是画了图以后变差；看样例，它会按自己画的图重新想象场景。下一页用两种对照把 ThinkMorph 的涨幅拆开。</aside>
</section>
'''
    open(f"{SL}/q2-draw.html", "w").write(html)


# ---------------- slide 15: ablation core-11 standard ----------------
def write15():
    cols_l = ["MMVP", "V*", "VisPuzzle", "ChartQA 横", "ChartQA 竖", "CV-Bench 2D", "CV-Bench 3D", "BLINK", "Jigsaw",
              "SAT", "10 项平均", "迷宫（训练格式）"]
    N = None  # pending
    rows = [
        ("官方权重", [77.0, 64.4, 78.0, 77.5, 82.2, 79.1, 82.2, 59.6, 70.7, 63.3, 73.4, 73.3], set(), False),
        ("T1 复现", [80.7, 61.8, 82.5, 79.5, 81.4, 79.1, 83.2, 59.2, 68.0, 63.3, 73.9, 55.3], set(), False),
        ("删图", [79.0, 60.2, 84.2, 76.8, 81.9, 77.7, 79.8, 54.2, 56.7, 61.7, 71.2, 49.8], set(), False),
        ("T1′ 留出版", [80.3, 63.9, 80.0, 76.6, 80.6, 79.1, 83.5, 58.9, 72.0, 66.3, 74.1, 69.8], set(), True),
        ("只读图", [81.0, 62.3, 84.8, 78.2, 81.7, 76.5, 82.6, 60.4, 64.7, 66.3, 73.8, 19.2], set(), False),
        ("黑图", [80.0, 62.3, 84.8, 78.6, 80.4, 77.9, 81.2, 54.2, 56.0, 58.7, 71.4, 52.2], set(), False),
        ("均值图", [76.7, 67.0, 82.5, 77.5, 85.6, 79.0, 82.1, 56.9, 59.3, 64.3, 73.1, 54.7], set(), False),
        ("只学答案", [84.3, 66.5, 98.5, 65.5, 73.0, 77.4, 76.1, 52.0, 55.3, 59.3, 70.8, 72.0], set(), False),
    ]
    ref = rows[0][1]
    cols = "190px " + " ".join("minmax(0,1fr)" for _ in cols_l)
    h = [f'<div class="hm" style="grid-template-columns:{cols}">', "<div></div>"]
    for i, c in enumerate(cols_l):
        h.append(f'<p class="cl{" gap" if i >= 10 and i == 10 else ""}">{c}</p>')
    for ri, (name, vals, partial, sep) in enumerate(rows):
        s = " sep" if sep else ""
        h.append(f'<p class="rl{s}">{name}</p>')
        for i, v in enumerate(vals):
            g = " gap" if i == 10 else ""
            if v is None:
                h.append(f'<p class="c na{s}{g}">评测中</p>')
            elif ri == 0:
                h.append(f'<p class="c ref{s}{g}">{v:.1f}</p>')
            else:
                star = "*" if i in partial else ""
                h.append(f'<p class="c{s}{g}" style="{color(v - ref[i], 15)}">{v:.1f}{star}</p>')
    h.append("</div>")
    html = f'''<section id="ablation-core" data-transition="fade">
<p class="eyebrow">Q3 · 训练消融（原来 11 个子集）</p>
<h2>同一配方重训的变体：原来 11 个子集上的 standard</h2>
{divs("".join(chr(10) + x for x in h))}
{key(15, "比官方权重低", "比官方权重高")}
<p class="callout">10 项平均 T1、T1′ 都对得上官方（73.9、74.1 对 73.4）；迷宫 T1 55.3、T1′ 69.8，再训一次全量 8000 步是 59.5：同一配方的迷宫在不同次训练之间能差 10 分以上。</p>
<div class="footer"><p class="src">数字为准确率，颜色为相对官方权重的差；* 只跑完部分题；上三行用全部训练数据，下五行用留出一部分题的数据，参照是 T1′</p><div class="pg"></div></div>
<aside>这一页是同一条管线训出来的 7 个变体和官方权重，在原来 11 个子集上的 standard 结果，格子颜色是相对官方权重的差。先看复现：我们自己训的 T1 和 T1′ 在 10 个非迷宫子集上和官方权重平均差不到 1 分；迷宫上 T1 是 55.3，T1′ 是 69.8，官方是 73.3；我们又把全量配方重训了一次，8000 步迷宫是 59.5。同一个配方不同次训练，迷宫能差 10 分以上，所以迷宫上几分的差别不能当真。下面五行用的是留出一部分题后的训练数据，它们的参照是同数据的 T1′。只读图、不学画的变体在单图子集上和 T1′ 一样，但迷宫只有 19 分：推理时它也会画一张图，然后照着这张画得不对的图作答。黑图、均值图和删图三个变体，BLINK 和 Jigsaw 都比各自读真图的参照低，单图子集基本没差别。迷宫上，黑图 52.2、均值图 54.7，比它们的参照 T1′ 低 15 到 18 分；删图 49.8，比它的参照 T1 低 5.5 分。只学答案的变体迷宫有 72 分，和 T1′ 差不多，VisPuzzle 到了 98.5。30 个子集上的 standard 评测还在跑，出齐后这一页会换成 30 个子集。</aside>
</section>
'''
    open(f"{SL}/ablation-core.html", "w").write(html)


if __name__ == "__main__":
    write6(); write15(); print("written")
