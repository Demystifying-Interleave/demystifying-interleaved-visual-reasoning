"""Turn the heat-map block of each slide into a PNG (the Slides format caps a slide at 200 boxes and 24 grid
tracks and drops writing-mode), then swap the block for one <img>.
  python figs.py render <ids...>         -> figs/<id>.png + figs/sizes.json
  python figs.py swap <urls.json>         -> slide files use <img src=url>
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e30 import DECK  # noqa: E402
OUT = os.path.join(os.path.dirname(DECK), "figs")
ALT = {"q1-latent": "热力图：各模型 latent − standard，30 个子集",
       "q2-draw": "热力图：ThinkMorph 和 U1-SFT 的 standard − direct，30 个子集",
       "stage2-tm": "热力图：ThinkMorph 17 种换图条件 × 11 个子集",
       "maze-oracle": "热力图：真图 oracle，迷宫、V*、Jigsaw",
       "sn-u1": "热力图：SenseNova U1 17 种换图条件 × 11 个子集",
       "sn-u1sft": "热力图：SenseNova U1-SFT 17 种换图条件 × 11 个子集",
       "sn-u1il": "热力图：SenseNova U1-Interleaved 17 种换图条件 × 11 个子集",
       "sn-u15": "热力图：SenseNova U1.5 17 种换图条件 × 11 个子集",
       "ablation-core": "热力图：训练消融变体在原来 11 个子集上的 standard",
       "training-results": "热力图：训练前后和训练消融，30 个子集",
       "ext-controls": "热力图：三种对照，30 个子集",
       "tm-modes": "热力图：ThinkMorph-7B 四种推理方式，30 个子集",
       "sn-u1sft-modes": "热力图：SenseNova U1-SFT 各推理方式，30 个子集",
       "sn-u1-modes": "热力图：SenseNova U1 各推理方式，30 个子集",
       "sn-u1il-modes": "热力图：SenseNova U1-Interleaved 各推理方式，30 个子集",
       "sn-u15-modes": "热力图：SenseNova U1.5 各推理方式，30 个子集",
       "sn-readcheck": "热力图：真图换进思考图位置，相对自己画的图",
       "showo2-modes": "热力图：Show-o2 各推理方式，30 个子集",
       "vilau-modes": "热力图：VILA-U 各推理方式，30 个子集"}


def span(s):
    """[start, end) of the heat grid plus the colour key right after it."""
    i = s.index('<div class="hm')
    def close(j):
        depth, k = 0, j
        while True:
            o, c = s.find("<div", k), s.find("</div>", k)
            if o != -1 and o < c:
                depth += 1; k = o + 4
            else:
                depth -= 1; k = c + 6
                if depth == 0:
                    return k
    e = close(i)
    rest = s[e:]
    m = re.match(r"\s*<div class=\"hmkey\">", rest)
    if m:
        e = close(e + m.start() + rest[m.start():].index("<div"))
    return i, e


def render(ids):
    from playwright.sync_api import sync_playwright
    os.makedirs(OUT, exist_ok=True)
    css = open(f"{DECK}/deck.css").read() + open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "heat.css")).read()
    sizes = {}
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1920, "height": 1400}, device_scale_factor=2)
        for sid in ids:
            s = open(f"{DECK}/slides/{sid}.html").read()
            i, e = span(s)
            html = (f"<html><head><style>body{{margin:0}} {css} section{{width:1664px;height:auto;padding:16px 0;"
                    f"display:block}} .fig{{display:flex;flex-direction:column;gap:16px;padding:0}}</style></head>"
                    f"<body><section><div class=\"fig\">{s[i:e]}</div></section></body></html>")
            pg.set_content(html); pg.wait_for_timeout(300)
            el = pg.query_selector(".fig")
            bb = el.bounding_box()
            el.screenshot(path=f"{OUT}/{sid}.png")
            sizes[sid] = (round(bb["width"]), round(bb["height"]))
            print(sid, sizes[sid])
        b.close()
    old = json.load(open(f"{OUT}/sizes.json")) if os.path.exists(f"{OUT}/sizes.json") else {}
    old.update(sizes); json.dump(old, open(f"{OUT}/sizes.json", "w"))


def swap(urls):
    sizes = json.load(open(f"{OUT}/sizes.json"))
    for sid, url in urls.items():
        f = f"{DECK}/slides/{sid}.html"; s = open(f).read()
        i, e = span(s)
        w, h = sizes[sid]
        img = f'<img src="{url}" alt="{ALT[sid]}" style="width:{w}px;height:{h}px;object-fit:contain">'
        open(f, "w").write(s[:i] + img + s[e:])
        print("swapped", sid)


if __name__ == "__main__":
    if sys.argv[1] == "render":
        render(sys.argv[2:])
    else:
        swap(json.load(open(sys.argv[2])))
