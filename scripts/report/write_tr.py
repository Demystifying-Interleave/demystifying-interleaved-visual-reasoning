"""Training-results slide: 30-subset standard, each variant against its same-data reference (T1 / T1')."""
import json, os, heat2
from heat2 import heat30, key, page
from e30 import load_scores
R = load_scores()
d = lambda k, ref: {b: R[k][b] - R[ref][b] for b in R[ref]}
rows = [("T1 复现（准确率）", R["T1_s"], "abs"),
        ("删图 noimg − T1", d("noimg_s", "T1_s"), "delta"),
        ("删图并改写 − T1", d("clean_s", "T1_s"), "delta"),
        ("T1′ 留出版（准确率）", R["HO_s"], "abs"),
        ("只读图 − T1′", d("RO_s", "HO_s"), "delta"),
        ("黑图 − T1′", d("BLK_s", "HO_s"), "delta"),
        ("均值图 − T1′", d("MEAN_s", "HO_s"), "delta"),
        ("只学答案 − T1′", d("ans_s", "HO_s"), "delta")]
body = heat30(rows, 25, lw=300) + "\n" + key(25, "比参照低", "比参照高")
open(os.path.join(heat2.SL, "training-results.html"), "w").write(page(
    "training-results", "Q3 · 训练消融结果（30 个子集）", "训练消融：30 个子集逐格和同数据的参照比",
    body, "standard 模式，迷宫为训练格式问法；准确率行之下是相对该参照的差（分，取整）；上三行用全部训练数据，下五行用留出一部分题的数据；纯文字配方 text 只有 direct，不在此页",
    "这一页是训练消融在全部 30 个子集上的 standard 结果。每个变体都和同一份训练数据、同一条管线训出来的参照比：删图的两个变体和 T1 比，留出版的四个变体和 T1′ 比。删图和删图并改写平均少 1.7 分，深色集中在模拟类的 Jigsaw、STARE 3D，以及 BLINK。只读图、黑图、均值图平均少 1 到 3 分，深色也在模拟类；只读图的迷宫少 51 分，黑图、均值图的迷宫少 15 到 18 分。只学答案平均少 7.9 分，空间、计数、图表与数学几类都是深橙色，只有 VisPuzzle 高 18 分、迷宫高 2 分。"))
print("written")
