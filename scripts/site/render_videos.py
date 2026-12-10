"""Render the three explanatory animations of the project website as MP4 (H.264) + poster JPG.

    python3 scripts/site/render_videos.py <site_dir> [names...]      # names: modes swap layers (default all)

Frames are drawn with PIL at 2x and downsampled; ffmpeg (FFMPEG env, default ../tools/ffmpeg next to the repo)
encodes them. Inputs: <site_dir>/examples.js (images and numbers written by build_examples.py) and
<site_dir>/data.js (Stage-2 swap deltas). Style: white ground, thin black lines, one orange accent.
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SITE = sys.argv[1]
NAMES = sys.argv[2:] or ["modes", "swap", "layers"]
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FFMPEG = os.environ.get("FFMPEG", os.path.join(os.path.dirname(REPO), "tools", "ffmpeg"))
OUT = os.path.join(SITE, "assets", "vid")
os.makedirs(OUT, exist_ok=True)


def load_js(name, var):
    s = open(os.path.join(SITE, name)).read()
    return json.loads(s[s.index("{"):s.rstrip().rstrip(";").rindex("}") + 1])


EX = load_js("examples.js", "EXAMPLES")
D = load_js("data.js", "SITE_DATA")

W, H, S, FPS = 1280, 720, 2, 30
INK, GREY, LIGHT, FAINT = (17, 17, 17), (150, 150, 150), (222, 222, 222), (244, 244, 244)
ORANGE, ORANGE_L = (232, 115, 12), (250, 224, 200)
FD = "/usr/share/fonts/truetype"
_fonts = {}


def font(kind, size):
    path = {"sans": f"{FD}/liberation/LiberationSans-Regular.ttf", "bold": f"{FD}/liberation/LiberationSans-Bold.ttf",
            "mono": f"{FD}/dejavu/DejaVuSansMono.ttf", "monob": f"{FD}/dejavu/DejaVuSansMono-Bold.ttf"}[kind]
    k = (path, size)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(path, size * S)
    return _fonts[k]


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def prog(t, a, b):
    return clamp((t - a) / (b - a)) if b > a else float(t >= a)


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def mix(c1, c2, a):
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * a)) for i in range(3))


def fade(c, a):  # colour c faded towards white
    return mix((255, 255, 255), c, clamp(a))


class Canvas:
    def __init__(self):
        self.im = Image.new("RGB", (W * S, H * S), (255, 255, 255))
        self.d = ImageDraw.Draw(self.im)

    def text(self, xy, s, kind="sans", size=16, fill=INK, anchor="la", alpha=1.0):
        if alpha <= 0:
            return
        self.d.text((xy[0] * S, xy[1] * S), s, font=font(kind, size), fill=fade(fill, alpha), anchor=anchor)

    def tw(self, s, kind="sans", size=16):
        return self.d.textlength(s, font=font(kind, size)) / S

    def wrap(self, s, kind, size, width):
        words, lines, cur = s.split(), [], ""
        for w in words:
            t = (cur + " " + w).strip()
            if self.tw(t, kind, size) > width and cur:
                lines.append(cur)
                cur = w
            else:
                cur = t
        if cur:
            lines.append(cur)
        return lines

    def rect(self, box, outline=INK, fill=None, width=1, alpha=1.0, r=0):
        if alpha <= 0:
            return
        b = [v * S for v in box]
        kw = dict(outline=fade(outline, alpha) if outline else None, fill=fade(fill, alpha) if fill else None,
                  width=max(1, int(width * S)))
        if r:
            self.d.rounded_rectangle(b, radius=r * S, **kw)
        else:
            self.d.rectangle(b, **kw)

    def line(self, pts, fill=INK, width=1, alpha=1.0):
        if alpha > 0:
            self.d.line([(x * S, y * S) for x, y in pts], fill=fade(fill, alpha), width=max(1, int(width * S)), joint="curve")

    def poly(self, pts, fill=None, outline=None, alpha=1.0, width=1):
        if alpha > 0:
            self.d.polygon([(x * S, y * S) for x, y in pts], fill=fade(fill, alpha) if fill else None,
                           outline=fade(outline, alpha) if outline else None, width=max(1, int(width * S)))

    def dot(self, xy, r, fill=INK, alpha=1.0, outline=None):
        if alpha > 0:
            x, y = xy
            self.d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], fill=fade(fill, alpha) if fill else None,
                           outline=fade(outline, alpha) if outline else None, width=max(1, int(1.5 * S)))

    def image(self, img, box, alpha=1.0):
        if alpha <= 0:
            return
        x0, y0, x1, y1 = [int(v * S) for v in box]
        im = img.convert("RGB").resize((x1 - x0, y1 - y0), Image.LANCZOS)
        if alpha < 1:
            bg = self.im.crop((x0, y0, x1, y1))
            im = Image.blend(bg, im, alpha)
        self.im.paste(im, (x0, y0))

    def arrow(self, a, b, fill=INK, width=1.5, alpha=1.0, head=9):
        self.line([a, b], fill, width, alpha)
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        p1 = (b[0] - head * math.cos(ang - 0.4), b[1] - head * math.sin(ang - 0.4))
        p2 = (b[0] - head * math.cos(ang + 0.4), b[1] - head * math.sin(ang + 0.4))
        self.poly([b, p1, p2], fill=fill, alpha=alpha)

    def label(self, xy, s, alpha=1.0, fill=GREY):
        self.text(xy, s.upper(), "mono", 11, fill, alpha=alpha)

    def frame(self):
        return self.im.resize((W, H), Image.LANCZOS)


def asset(path):
    return Image.open(os.path.join(SITE, path)).convert("RGB")


def encode(name, frames_fn, dur, poster_t):
    out = os.path.join(OUT, name + ".mp4")
    n = int(round(dur * FPS))
    p = subprocess.Popen([FFMPEG, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24",
                          "-preset", "slow", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for k in range(n):
        t = k / FPS
        fr = frames_fn(t)
        p.stdin.write(fr.tobytes())
        if abs(t - poster_t) < 0.5 / FPS:
            fr.save(os.path.join(OUT, name + "-poster.jpg"), quality=88)
    p.stdin.close()
    p.wait()
    print(name, n, "frames ->", out, os.path.getsize(out) // 1024, "KB", file=sys.stderr)


# ======================================================================= helpers shared by the maze videos
MAZE = ["FFHFFF", "FHFFHF", "FFFGFF", "FFHFSF", "FFFFFF", "FFHFFF"]  # VSP_maze_trainfmt item 302 (6x6)
START = (3, 4)
MOVES = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


def path_cells(moves):
    r, c = START
    cells = [(r, c)]
    for m in moves.replace(",", ""):
        dr, dc = MOVES[m]
        r, c = r + dr, c + dc
        cells.append((r, c))
    return cells


def draw_path(cv, box, moves, frac, color=ORANGE, width=4):
    x0, y0, x1, y1 = box
    n = len(MAZE)
    cw = (x1 - x0) / n
    pts = [(x0 + (c + 0.5) * cw, y0 + (r + 0.5) * cw) for r, c in path_cells(moves)]
    if len(pts) < 2 or frac <= 0:
        return
    seg = (len(pts) - 1) * clamp(frac)
    k = int(seg)
    drawn = pts[:k + 1]
    if k < len(pts) - 1:
        a, b = pts[k], pts[k + 1]
        f = seg - k
        drawn.append((a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f))
    cv.line(drawn, color, width)
    if len(drawn) >= 2:
        cv.arrow(drawn[-2], drawn[-1], color, width, head=12)


def denoise(img, step, total, seed=0):
    """Image at denoising step `step` of `total`: blend of the image and Gaussian noise (illustrative)."""
    a = np.asarray(img.convert("RGB").resize((256, 256)), np.float32) / 255
    rng = np.random.default_rng(seed + step)
    sig = (1 - step / total) ** 1.4
    noisy = (1 - sig) * a + sig * (0.5 + 0.35 * rng.standard_normal(a.shape))
    return Image.fromarray((np.clip(noisy, 0, 1) * 255).astype(np.uint8))


# ======================================================================= video 1: three ways to feed the drawing back
def video_modes():
    sw = EX["swaps"]["maze"]
    inp, gen = asset(sw["input"]), asset([c for c in sw["conds"] if c["cond"] == "gen"][0]["img"])
    pre = sw.get("pre") or ""
    s1 = D["stage1"]["tm"]["rows"]
    std = {r["label"]: r["vals"] for r in s1}
    maze = {"standard": std["standard (%)"]["VSP_maze"]}
    maze["latent"] = maze["standard"] + std["latent − standard"]["VSP_maze"]
    maze["direct"] = maze["standard"] + std["direct − standard"]["VSP_maze"]
    non_maze_lat = np.mean([v for b, v in std["latent − standard"].items() if b != "VSP_maze"])
    all_dir = np.mean(list(std["direct − standard"].values()))
    modes = [("standard", "decode to pixels, encode again", True, True),
             ("latent", "feed the generation latents back", False, True),
             ("direct", "no drawing", False, False)]
    DUR = 19.0

    def mode_at(t):
        if t < 11.2:
            return "standard", 1.0
        k = min(2, int((t - 11.2) / 1.9))
        return modes[k][0], ease(prog(t, 11.2 + 1.9 * k, 11.2 + 1.9 * k + 0.4))

    def f(t):
        cv = Canvas()
        cv.text((60, 38), "THINKMORPH-7B  ·  ONE MAZE, THREE WAYS TO USE THE DRAWING", "mono", 13, INK, alpha=ease(prog(t, 0, 0.6)))
        # input
        a_in = ease(prog(t, 0.2, 1.0))
        cv.label((60, 92), "input", a_in)
        cv.image(inp, (60, 110, 300, 350), a_in)
        cv.rect((60, 110, 300, 350), LIGHT, alpha=a_in)
        # reasoning text (typewriter)
        a_tx = ease(prog(t, 1.0, 1.6))
        cv.label((340, 92), "reasoning before drawing", a_tx)
        nchar = int(len(pre) * prog(t, 1.2, 4.6))
        for i, ln in enumerate(cv.wrap(pre[:nchar], "mono", 13, 330)[:13]):
            cv.text((340, 112 + i * 18), ln, "mono", 13, INK, alpha=a_tx)
        # thinking slot: denoising
        mname, mk = mode_at(t)
        no_draw = mname == "direct" and t >= 11.2
        a_slot = ease(prog(t, 4.6, 5.2))
        cv.label((710, 92), "thinking image (drawn)", a_slot * (0.35 if no_draw else 1))
        cv.rect((710, 110, 950, 350), LIGHT, alpha=a_slot)
        if t >= 4.8:
            step = int(25 * prog(t, 5.0, 8.0))
            img = denoise(gen, step, 25) if step < 25 else gen
            cv.image(img, (710, 110, 950, 350), a_slot * (0.12 if no_draw else 1))
            if t < 8.6:
                cv.text((710, 362), f"DENOISING STEP {max(step, 1):2d} / 25", "mono", 11, ORANGE, alpha=a_slot)
        # LLM block with two sockets
        a_llm = ease(prog(t, 8.0, 8.6))
        cv.rect((1040, 110, 1220, 350), INK, width=1.5, alpha=a_llm, r=6)
        cv.text((1130, 128), "LLM", "bold", 18, INK, "ma", a_llm)
        vit_on = mname == "standard" or t < 11.2
        vae_on = mname in ("standard", "latent") or t < 11.2
        for k, (lab, on, col) in enumerate([("ViT tokens", vit_on, ORANGE), ("VAE latents", vae_on, INK)]):
            y = 190 + k * 80
            cv.rect((1060, y, 1200, y + 48), col if on else LIGHT, fill=None, width=1.5, alpha=a_llm, r=4)
            cv.text((1130, y + 16), lab, "mono", 12, col if on else GREY, "ma", a_llm)
            if not on and t >= 11.2:
                cv.line([(1066, y + 6), (1194, y + 42)], GREY, 1.5, a_llm)
            # token squares flying from the slot to the socket
            if on and not no_draw:
                for j in range(6):
                    ph = (t * 0.55 + j / 6) % 1.0
                    if t < 8.4:
                        continue
                    x = 952 + (1056 - 952) * ph
                    yy = 230 + (y + 24 - 230) * ph
                    cv.rect((x - 5, yy - 5, x + 5, yy + 5), col, fill=col if k == 0 else (90, 90, 90), alpha=a_llm * 0.9)
        # mode cards
        for k, (name, desc, vit, vae) in enumerate(modes):
            x = 60 + k * 390
            a = 0.3 * ease(prog(t, 0.6, 1.2)) + 0.7 * ease(prog(t, 10.6 + k * 0.25, 11.2 + k * 0.25))
            active = (mname == name and t >= 11.2) or t >= 16.9
            col = ORANGE if (name == "standard") else INK
            cv.rect((x, 420, x + 360, 660), INK if active else LIGHT, width=1.5 if active else 1, alpha=a, r=6)
            cv.text((x + 20, 440), name, "bold", 22, INK, alpha=a)
            cv.text((x + 20, 472), desc, "sans", 15, GREY, alpha=a)
            feeds = ("ViT + VAE" if vit and vae else "VAE only" if vae else "nothing")
            cv.text((x + 20, 498), "drawing reaches the LLM as: " + feeds, "mono", 12, INK, alpha=a)
            cv.label((x + 20, 540), "maze accuracy, 600 mazes", a)
            v = maze[name]
            grow = ease(prog(t, 11.4 + 1.9 * k, 12.4 + 1.9 * k)) if t < 16.9 else 1
            cv.rect((x + 20, 560, x + 20 + 300, 584), LIGHT, fill=FAINT, alpha=a)
            cv.rect((x + 20, 560, x + 20 + 300 * v / 100 * grow, 584), None, fill=col if name == "standard" else (120, 120, 120), alpha=a)
            cv.text((x + 330, 562), f"{v * grow:.1f}%", "monob", 14, INK, "ra", a * (grow > 0.02))
            note = {"standard": "reference",
                    "latent": f"other 29 benchmarks: {non_maze_lat:+.1f} points",
                    "direct": f"30-benchmark mean: {all_dir:+.1f} points"}[name]
            cv.text((x + 20, 604), note, "sans", 15, INK if name != "standard" else GREY, alpha=a * (grow if t < 16.9 else 1))
        return cv.frame()

    encode("modes", f, DUR, 18.0)


# ======================================================================= video 2: swap the drawing
def video_swap():
    sw, sv = EX["swaps"]["maze"], EX["swaps"]["vstar"]
    inp = asset(sw["input"])
    cond = {c["cond"]: c for c in sw["conds"]}
    seq = [("gen", "its own drawing", "L,U", True, None), ("gt", "ground-truth path", "U,L", True, 19.5),
           ("gt_wrong", "a wrong path", "D,L,L,L,D,L", False, -69.1), ("black", "a black image", None, None, -51.3),
           ("other", "another maze's drawing", None, None, -69.5)]
    sn_row = [r for r in D["stage2"]["U1-8B-MoT-SFT"] if r["label"] == "V*"][0]
    vconds = [c for c in sv["conds"]]
    vin = asset(sv["input"])
    A_END, DUR = 12.0, 21.5
    dt = A_END / len(seq)

    def bars(cv, items, x0, y0, w, h, scale, title, alpha, hl=None):
        cv.label((x0, y0 - 22), title, alpha)
        mid = y0 + h * 0.18
        cv.line([(x0, mid), (x0 + w, mid)], LIGHT, 1, alpha)
        bw = w / max(1, len(items))
        for i, (lab, v, a) in enumerate(items):
            if a <= 0:
                continue
            cx = x0 + bw * (i + 0.5)
            if v is None:
                cv.text((cx, mid - 22), "ref.", "mono", 11, GREY, "ma", a * alpha)
            else:
                hh = (h * 0.78) * min(1, abs(v) / scale) * (1 if v < 0 else -1)
                col = ORANGE if (hl is not None and i == hl) or abs(v) >= 10 else (140, 140, 140)
                cv.rect((cx - bw * 0.28, min(mid, mid + hh), cx + bw * 0.28, max(mid, mid + hh) + 0.5), None, fill=col, alpha=a * alpha)
                cv.text((cx, mid + hh + (8 if v < 0 else -24)), f"{v:+.1f}", "monob", 12, INK, "ma", a * alpha)
            for k2, ln in enumerate(cv.wrap(lab, "sans", 13, bw - 6)[:3]):
                cv.text((cx, y0 + h + 8 + 16 * k2), ln, "sans", 13, GREY, "ma", a * alpha)

    def f(t):
        cv = Canvas()
        if t < A_END + 0.5:
            al = 1 - ease(prog(t, A_END, A_END + 0.5))
            k = min(len(seq) - 1, int(t / dt))
            key, lab, ans, ok, delta = seq[k]
            tk = t - k * dt
            cv.text((60, 38), "THINKMORPH-7B ON A 6×6 MAZE  ·  SAME TEXT BEFORE THE DRAWING, DIFFERENT IMAGE IN ITS PLACE", "mono", 13, INK, alpha=al)
            cv.label((60, 92), "input", al)
            cv.image(inp, (60, 110, 300, 350), al)
            cv.label((380, 92), "image in the drawing's place", al)
            cv.image(asset(cond[key]["img"]), (380, 110, 620, 350), al * ease(prog(tk, 0, 0.35)))
            cv.rect((380, 110, 620, 350), ORANGE if key != "gen" else INK, width=2, alpha=al)
            cv.text((380, 362), lab, "bold", 18, INK, alpha=al * ease(prog(tk, 0, 0.35)))
            cv.label((700, 92), "model's answer on this maze", al)
            cv.image(inp, (700, 110, 940, 350), al * 0.55)
            if ans:
                draw_path(cv, (700, 110, 940, 350), ans, ease(prog(tk, 0.4, 1.4)), ORANGE if not ok else INK, 4)
                cv.text((700, 362), ans + ("   ✓" if ok else "   ✗"), "monob", 18, INK if ok else ORANGE, alpha=al * ease(prog(tk, 1.2, 1.5)))
                if key == "gt_wrong":
                    cv.text((700, 392), "it walks the path it was shown", "sans", 15, ORANGE, alpha=al * ease(prog(tk, 1.4, 1.7)))
            else:
                cv.text((700, 362), "answer not recorded per item", "sans", 15, GREY, alpha=al)
            cv.text((1000, 128), "Over all 298 mazes", "sans", 15, GREY, alpha=al)
            cv.text((1000, 150), "it drew (72.8% with", "sans", 15, GREY, alpha=al)
            cv.text((1000, 172), "its own drawing):", "sans", 15, GREY, alpha=al)
            if delta is not None:
                cv.text((1000, 205), f"{delta:+.1f}", "bold", 44, ORANGE if delta < 0 else INK, alpha=al * ease(prog(tk, 0.3, 0.6)))
                cv.text((1000, 258), "points", "sans", 15, GREY, alpha=al * ease(prog(tk, 0.3, 0.6)))
            items = [(s[1], s[4], ease(prog(t, i * dt + 0.3, i * dt + 0.8))) for i, s in enumerate(seq)]
            bars(cv, items, 160, 480, 960, 150, 75, "change in maze accuracy (points)", al, hl=k)
        if t > A_END:
            al = ease(prog(t, A_END + 0.3, A_END + 0.9))
            n = len(vconds)
            per = (DUR - A_END - 2.6) / n
            k = min(n - 1, int(max(0, t - A_END - 0.6) / per))
            c = vconds[k]
            cv.text((60, 38), "SENSENOVA U1-SFT ON V*  ·  THE SAME REPLACEMENTS", "mono", 13, INK, alpha=al)
            cv.label((60, 92), "input", al)
            cv.image(vin, (60, 110, 300, 350), al)
            cv.label((380, 92), "image in the drawing's place", al)
            cv.image(asset(c["img"]), (380, 110, 620, 350), al)
            cv.rect((380, 110, 620, 350), ORANGE if c["cond"] != "gen" else INK, width=2, alpha=al)
            cv.text((380, 362), c["label"], "bold", 18, INK, alpha=al)
            cv.label((700, 92), "model's answer", al)
            cv.text((700, 112), (sv.get("question") or "")[:60], "sans", 15, GREY, alpha=al)
            cv.text((700, 150), c.get("ans") or "", "bold", 64, INK, alpha=al)
            if c.get("ok"):
                cv.text((700 + cv.tw(c.get("ans") or "", "bold", 64) + 18, 160), "✓", "monob", 48, INK, alpha=al)
            cv.text((700, 240), "the same answer under every replacement", "sans", 15, ORANGE, alpha=al * ease(prog(t, A_END + 3.0, A_END + 3.5)))
            items = []
            for i, cc in enumerate(vconds):
                v = None if cc["cond"] == "gen" else sn_row["conds"].get(cc["cond"], [0])[0]
                items.append((cc["label"], v, ease(prog(t, A_END + 0.6 + i * per, A_END + 0.9 + i * per))))
            bars(cv, items, 100, 480, 1080, 150, 75, "change in V* accuracy over 191 items (points)", al, hl=None)
        return cv.frame()

    encode("swap", f, DUR, 5.6)


# ======================================================================= video 3: where the drawing is read
def video_layers():
    L = EX["swaps"]["lko"]
    gen = L["gen"]
    wins = sorted(int(k) for k in L["all"])
    series = [("whole drawing", "all", ORANGE, False), ("its ViT tokens only", "vit", ORANGE, True),
              ("its VAE latents only", "vae", (120, 120, 120), False)]
    SWEEP0, PER = 1.2, 1.25
    DUR = SWEEP0 + PER * len(wins) + 4.5

    def f(t):
        cv = Canvas()
        cv.text((60, 38), "THINKMORPH-7B, 288 DRAWN MAZES  ·  HIDE THE DRAWING FROM 4 OF THE 28 LLM LAYERS AT A TIME", "mono", 13, INK, alpha=ease(prog(t, 0, 0.6)))
        k = int(clamp((t - SWEEP0) / PER, 0, len(wins) - 0.001)) if t >= SWEEP0 else -1
        done = t >= SWEEP0 + PER * len(wins)
        # layer stack (isometric planes)
        ax, ay, dx, dy, gap = 90, 640, 330, -110, 17.5
        for l in range(28):
            y = ay - l * gap
            inwin = k >= 0 and not done and wins[k] <= l < wins[k] + 4
            hot = done and 16 <= l < 20
            a = ease(prog(t, 0.1 + l * 0.02, 0.4 + l * 0.02))
            pts = [(ax, y), (ax + dx, y), (ax + dx + 90, y + dy * 0.35), (ax + 90, y + dy * 0.35)]
            cv.poly(pts, fill=ORANGE_L if (inwin or hot) else (250, 250, 250), outline=ORANGE if (inwin or hot) else (190, 190, 190), alpha=a)
            if l in (0, 27) or (inwin and l == wins[k]) or (hot and l == 16):
                cv.text((ax - 12, y - 6), str(l), "mono", 11, ORANGE if (inwin or hot) else GREY, "ra", a)
        cv.label((ax, ay + 18), "llm layers 0–27 (input at the bottom)", 1)
        # chart
        x0, y0, x1, y1 = 640, 130, 1210, 560
        lo, hi = 20, 40
        X = lambda i: x0 + (x1 - x0) * (i + 0.5) / len(wins)
        Y = lambda v: y1 - (y1 - y0) * (v - lo) / (hi - lo)
        cv.line([(x0, y1), (x1, y1)], INK, 1)
        for v in (20, 25, 30, 35, 40):
            cv.line([(x0, Y(v)), (x1, Y(v))], FAINT, 1)
            cv.text((x0 - 8, Y(v) - 7), f"{v}%", "mono", 11, GREY, "ra")
        for i, w in enumerate(wins):
            cv.text((X(i), y1 + 8), f"{w}–{w + 4}", "mono", 11, ORANGE if (k == i and not done) or (done and w == 16) else GREY, "ma")
        cv.label((x0, y1 + 30), "masked layers", 1)
        cv.label((x0, y0 - 40), "maze accuracy", 1)
        # baseline
        cv.line([(x0, Y(gen)), (x1, Y(gen))], INK, 1, 0.6)
        cv.text((x1, Y(gen) - 18), f"no mask {gen:.1f}%", "mono", 11, INK, "ra")
        shown = len(wins) if done else k + 1
        for name, key, col, dashed in series:
            vals = [L[key][str(w)] for w in wins]
            pts = [(X(i), Y(vals[i])) for i in range(max(0, shown))]
            if len(pts) >= 2:
                if dashed:
                    for a, b in zip(pts, pts[1:]):
                        for s in range(0, 10, 2):
                            p = (a[0] + (b[0] - a[0]) * s / 10, a[1] + (b[1] - a[1]) * s / 10)
                            q = (a[0] + (b[0] - a[0]) * (s + 1) / 10, a[1] + (b[1] - a[1]) * (s + 1) / 10)
                            cv.line([p, q], col, 2)
                else:
                    cv.line(pts, col, 2.5)
            for p in pts:
                cv.dot(p, 4.5, fill=(255, 255, 255), outline=col)
        ly, xx = y0 - 14, x0 + 110
        for i, (name, key, col, dashed) in enumerate(series):
            cv.line([(xx, ly + 8), (xx + 22, ly + 8)], col, 2.5)
            cv.text((xx + 28, ly), "hide " + name, "sans", 13, INK)
            xx += 28 + cv.tw("hide " + name, "sans", 13) + 18
        if done:
            a = ease(prog(t, SWEEP0 + PER * len(wins), SWEEP0 + PER * len(wins) + 0.6))
            i16 = wins.index(16)
            cv.text((X(i16), Y(L["all"]["16"]) + 14), f"{L['all']['16']:.1f}%", "monob", 14, ORANGE, "ma", a)
            cv.text((x0, 612), "The maze drawing is read in layers 16–20, through its ViT tokens.", "bold", 19, INK, alpha=a)
            cv.text((x0, 640), "Hiding only its VAE latents moves accuracy by at most 2 points at any depth.", "sans", 17, GREY, alpha=a)
        return cv.frame()

    encode("layers", f, DUR, DUR - 0.5)


for n in NAMES:
    {"modes": video_modes, "swap": video_swap, "layers": video_layers}[n]()
