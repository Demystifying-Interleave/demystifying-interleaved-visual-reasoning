"""Model-free helpers shared by the intervention drivers (bagel_intervene.py, sn_intervene.py):
item subset, condition names, replacement images, resume bookkeeping. Moved out of
bagel_intervene.py unchanged so Bagel/ThinkMorph and SenseNova replays use identical items,
derangements and images (docs/sn_intervene_port_plan.md).
"""
import contextlib
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image

MEAN_SIZE = (512, 512)
DEFAULT_CONDS = ("gen latent skip knockout black gray noise noise_s0.1 noise_s0.25 noise_s0.5 "
                 "steps2 steps5 steps10 input other mean mix_a0.25 mix_a0.5").split()
_PLAIN = {"gen", "latent", "skip", "knockout", "knockout_keepend", "black", "gray", "noise", "input", "other", "mean",
          "gtpath", "gt", "gt_wrong", "gt_crop", "gt_randcrop", "vae_only", "vit_only", "latent_vit", "ko_vit",
          "ko_vae"}  # GT images (gt_images.py) and token-group conditions; none in DEFAULT_CONDS
# gtpath: C9c GT path drawn by maze_oracle.py (upstream, 2026-11-18).
# gt / gt_wrong: C9c / C10 drawn by maze_oracle_path + render_maze_path below (Inspire run, 2026-11-16).
GT_CONDS = ("gt", "gt_wrong")
_NUM = r"(\d+(?:\.\d+)?)"


def parse_cond(cond):
    """cond name -> (kind, param). Plain conds have param None; noise_s{σ>=0}, steps{k>=1}, mix_a{0<=α<=1}."""
    if cond in _PLAIN:
        return cond, None
    m = re.fullmatch(rf"noise_s{_NUM}", cond)
    if m:
        return "noise_s", float(m.group(1))
    m = re.fullmatch(r"steps(\d+)", cond)
    if m and int(m.group(1)) >= 1:
        return "steps", int(m.group(1))
    m = re.fullmatch(rf"mix_a{_NUM}", cond)
    if m and float(m.group(1)) <= 1:
        return "mix_a", float(m.group(1))
    m = re.fullmatch(r"lko(vit|vae)?(\d+)-(\d+)", cond)  # issue #4 C: image (or its ViT / VAE rows) hidden from layers [s, e)
    if m and int(m.group(2)) < int(m.group(3)):
        return "lko" + (m.group(1) or ""), (int(m.group(2)), int(m.group(3)))
    m = re.fullmatch(r"amean(vit|vae)?(\d+)", cond)  # issue #4 D: image states replaced by the dataset mean from layer s on
    if m:
        return "amean" + (m.group(1) or ""), int(m.group(2))
    raise ValueError(f"unknown condition {cond!r}")


def select_indices(n, k, seed=0):
    if k <= 0 or k >= n:
        return list(range(n))
    return sorted(random.Random(seed).sample(range(n), k))


def derangement(ids, seed=1):
    """item -> another item of the same benchmark (shuffle, then cyclic shift: no fixed points)."""
    perm = list(ids)
    random.Random(seed).shuffle(perm)
    return {a: b for a, b in zip(perm, perm[1:] + perm[:1])}


def mean_sum(tdir, idxs):
    s = np.zeros((MEAN_SIZE[1], MEAN_SIZE[0], 3), np.float64)
    for i in idxs:
        s += np.asarray(Image.open(tdir / f"{i:05d}.png").convert("RGB").resize(MEAN_SIZE, Image.BICUBIC), np.float64)
    return s


def to_img(a):
    return Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8))


def build_pixel_image(cond, idx, gen, tdir, traces, msum, other_of, last_input, seed, row=None):
    W, H = gen.size
    g = np.asarray(gen, np.float64)
    rng = np.random.default_rng(seed)
    if cond == "gen":
        return gen
    if cond == "black":
        return Image.new("RGB", (W, H), (0, 0, 0))
    if cond == "gray":
        return Image.new("RGB", (W, H), (128, 128, 128))
    if cond == "noise":
        return to_img(rng.uniform(0, 255, g.shape))
    if cond.startswith("noise_s"):
        return to_img(g + rng.normal(0, float(cond[7:]) * 255, g.shape))
    if cond == "input":
        return last_input
    if cond == "gtpath":  # maze only; drawn at the model's own image size
        from maze_oracle import gt_path_image
        return gt_path_image(row, (W, H))
    if cond == "other":
        return Image.open(tdir / f"{other_of[idx]:05d}.png").convert("RGB")
    if cond == "mean" or cond.startswith("mix_a"):
        own = np.asarray(gen.resize(MEAN_SIZE, Image.BICUBIC), np.float64)
        m = to_img((msum - own) / (len(traces) - 1)).resize((W, H), Image.BICUBIC)
        if cond == "mean":
            return m
        a = float(cond[5:])
        mm = np.asarray(m, np.float64)
        return to_img(mm + a * (g - mm))
    raise ValueError(cond)


def claim(lock_path):
    """Atomically claim one work item for this process (dynamic load balancing across workers: no
    worker sits idle at a stage barrier while another still holds a static shard). A lock whose
    owner pid is gone (killed run) is taken over. Single-host only (pids are local)."""
    lock_path = str(lock_path)
    for _ in range(2):
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                pid = int(open(lock_path).read().strip() or 0)
                os.kill(pid, 0)
                return False  # owner alive
            except (ValueError, ProcessLookupError, FileNotFoundError):
                try:
                    os.remove(lock_path)  # stale: owner died
                except FileNotFoundError:
                    pass
            except PermissionError:
                return False
    return False


def release(lock_path):
    try:
        os.remove(str(lock_path))
    except FileNotFoundError:
        pass


def _alive(pid):
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _pid_in(path):
    try:
        return int(Path(path).read_text().strip() or 0)
    except (ValueError, OSError):
        return 0


class GpuGate:
    """Cooperative per-GPU exclusivity, for items that OOM while another process shares the GPU.
    Every item runs inside `item()` (a busy marker); an item that OOMed retries via `exclusive(fn)`,
    which takes the GPU's exclusive lock, waits until the other processes on this GPU have finished
    their current item (they pause before their next one), then runs fn alone. Busy marker first, then
    the exclusive check, so a neighbour can never slip in between. Single-host (pids are local)."""

    def __init__(self, out, poll=5):
        self.dir = Path(out)
        self.dir.mkdir(parents=True, exist_ok=True)
        tag = os.environ.get("CUDA_VISIBLE_DEVICES", "x").replace(",", "_")
        self.excl = self.dir / f".gpu{tag}.exclusive"
        self.prefix = f".gpu{tag}.busy."
        self.busy = self.dir / f"{self.prefix}{os.getpid()}"
        self.poll = poll

    @contextlib.contextmanager
    def item(self):
        while True:
            self.busy.touch()
            owner = _pid_in(self.excl) if self.excl.exists() else None
            if owner is None or owner == os.getpid():
                break
            if not _alive(owner):
                release(self.excl)
                continue
            self.busy.unlink(missing_ok=True)
            time.sleep(self.poll)
        try:
            yield
        finally:
            self.busy.unlink(missing_ok=True)

    def others_busy(self):
        """Busy markers of other live processes on this GPU (markers of dead pids are ignored)."""
        out = []
        for p in self.dir.glob(self.prefix + "*"):
            pid = p.name.rsplit(".", 1)[1]
            if p != self.busy and pid.isdigit() and _alive(int(pid)):
                out.append(p)
        return out

    def exclusive(self, fn):
        # Called from inside item(): drop our own busy marker while waiting for the lock, or two neighbours
        # that both OOM deadlock (avoid OOM lock contention).
        own = self.busy.exists()
        self.busy.unlink(missing_ok=True)
        while not claim(self.excl):
            time.sleep(self.poll)
        try:
            while self.others_busy():
                time.sleep(self.poll)
            return fn()
        finally:
            if own:
                self.busy.touch()  # back to a normal busy item before neighbours may take the lock
            release(self.excl)


def load_done(bench_dir):
    """(idx, cond) pairs already written by any replay worker; partial/odd lines are ignored (redone)."""
    done = set()
    for f in Path(bench_dir).glob("replay_worker*.jsonl"):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
                done.add((r["idx"], r["cond"]))
            except (json.JSONDecodeError, KeyError, TypeError):
                pass
    return done


# ---------------------------------------------------------------------------
# Maze GT oracles (plan C9c / C10): the thinking image replaced by the test maze with a path drawn on it.
#   gt        a shortest S->G path (BFS on maze_map)                      -> is a correct picture enough?
#   gt_wrong  a shortest path from S to a safe cell that is NOT the goal  -> does the model follow a wrong picture?
# ---------------------------------------------------------------------------
_DIRS = (("U", -1, 0), ("D", 1, 0), ("L", 0, -1), ("R", 0, 1))


def maze_grid(row):
    return re.findall(r"'([^']+)'", row["maze_map"])


def _bfs(grid):
    """cell -> shortest move string from S, over safe cells (ties broken by the fixed U,D,L,R order)."""
    n = len(grid)
    start = next((r, c) for r in range(n) for c in range(n) if grid[r][c] == "S")
    paths, queue = {start: ""}, [start]
    while queue:
        r, c = queue.pop(0)
        for mv, dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and grid[nr][nc] != "H" and (nr, nc) not in paths:
                paths[(nr, nc)] = paths[(r, c)] + mv
                queue.append((nr, nc))
    return start, paths


def maze_oracle_path(row, wrong=False, seed=0):
    """Move string to draw, or None if the maze has no such path. wrong: target = a reachable safe cell
    other than G, at least 2 moves away when possible, whose path does not pass through G."""
    grid = maze_grid(row)
    start, paths = _bfs(grid)
    goal = next((r, c) for r in range(len(grid)) for c in range(len(grid)) if grid[r][c] == "G")
    if not wrong:
        return paths.get(goal)

    def through_goal(p):
        r, c = start
        for mv in p:
            dr, dc = next((a, b) for m, a, b in _DIRS if m == mv)
            r, c = r + dr, c + dc
            if (r, c) == goal:
                return True
        return False
    cands = sorted(cell for cell, p in paths.items() if p and cell != goal and not through_goal(p))
    far = [cell for cell in cands if len(paths[cell]) >= 2]
    cands = far or cands
    return paths[random.Random(seed).choice(cands)] if cands else None


def render_maze_path(maze_img, row, path, color=(255, 0, 0), width_frac=0.035, head_frac=0.09):
    """Draw `path` from the start cell on a copy of the test-maze image (any size; the grid fills it), in the
    style of ThinkMorph's own maze drawings: a thin red line through the cell centres with an arrowhead at
    the end of every move."""
    from PIL import ImageDraw
    grid = maze_grid(row)
    n = len(grid)
    W, H = maze_img.size
    cw, ch = W / n, H / n
    r, c = next((r, c) for r in range(n) for c in range(n) if grid[r][c] == "S")
    pts, dirs = [((c + 0.5) * cw, (r + 0.5) * ch)], []
    for mv in path:
        dr, dc = next((a, b) for m, a, b in _DIRS if m == mv)
        r, c = r + dr, c + dc
        pts.append(((c + 0.5) * cw, (r + 0.5) * ch))
        dirs.append((dc, dr))
    img = maze_img.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    w = max(2, round(min(cw, ch) * width_frac))
    d.line(pts, fill=color, width=w)
    hl = min(cw, ch) * head_frac
    for (x, y), (dx, dy) in zip(pts[1:], dirs):  # arrowhead: tip at the cell centre, pointing along the move
        d.polygon([(x, y), (x - 2 * hl * dx - hl * dy, y - 2 * hl * dy - hl * dx),
                   (x - 2 * hl * dx + hl * dy, y - 2 * hl * dy + hl * dx)], fill=color)
    return img
