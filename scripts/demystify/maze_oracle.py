"""Maze GT oracle images (Stage 2, C9c "model text + GT image"; docs/demystify_interleave_plan.md §4).

The GT thinking image is the test maze board with the shortest safe path drawn the way ThinkMorph draws its
own maze images: a red line from the player's cell centre through the cell centres of the path, with an
arrowhead in the middle of every move. Model-free and CPU-only; consumed by intervene_common.build_pixel_image
(cond "gtpath").

VSP maze rows: `maze_map` like "['FFG', 'FSH', 'FFF']" (S start, G goal, H hole, F safe), `maze_size`, and
`image` = [legend, example maze, test maze] (base64); the test board is size x size cells of 64 px.
"""
import ast
import base64
import io
import re
from collections import deque

from PIL import Image, ImageDraw

MOVES = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
RED = (230, 20, 20)


def parse_maze(row):
    """-> (grid rows, size, start (r, c), goal (r, c)); same parsing as aggregate_sn.maze_ok."""
    grid = re.findall(r"'([^']+)'", row["maze_map"])
    size = int(row["maze_size"])
    start = goal = None
    for r, rw in enumerate(grid):
        for c, ch in enumerate(rw):
            if ch == "S":
                start = (r, c)
            elif ch == "G":
                goal = (r, c)
    if len(grid) != size or any(len(rw) != size for rw in grid) or start is None or goal is None:
        raise ValueError(f"bad maze map {row['maze_map']!r} (size {size})")
    return grid, size, start, goal


def shortest_path(grid, start, goal):
    """Shortest safe move list from start to goal (BFS, fixed U,D,L,R expansion order, so ties are
    deterministic), or None if the goal is unreachable."""
    n = len(grid)
    prev = {start: None}
    q = deque([start])
    while q:
        cur = q.popleft()
        if cur == goal:
            break
        for mv, (dr, dc) in MOVES.items():
            nr, nc = cur[0] + dr, cur[1] + dc
            if 0 <= nr < n and 0 <= nc < n and grid[nr][nc] != "H" and (nr, nc) not in prev:
                prev[(nr, nc)] = (cur, mv)
                q.append((nr, nc))
    if goal not in prev:
        return None
    moves, cur = [], goal
    while prev[cur] is not None:
        cur, mv = prev[cur]
        moves.append(mv)
    return moves[::-1]


def cells_of(start, moves):
    cells = [start]
    for mv in moves:
        dr, dc = MOVES[mv]
        cells.append((cells[-1][0] + dr, cells[-1][1] + dc))
    return cells


def board_image(row):
    """The test maze board (last input image) as RGB."""
    raw = row["image"]
    imgs = ast.literal_eval(raw) if isinstance(raw, str) and raw.lstrip().startswith("[") else [raw]
    return Image.open(io.BytesIO(base64.b64decode(imgs[-1]))).convert("RGB")


def render_path(board, size, start, moves, out_size=(512, 512)):
    """Draw `moves` from `start` on the board in ThinkMorph's style, at out_size (the board is upscaled
    first, so the line is drawn at the final resolution and stays sharp)."""
    W, H = out_size
    img = board.resize(out_size, Image.NEAREST)
    d = ImageDraw.Draw(img)
    cw, ch = W / size, H / size
    width = max(2, round(min(cw, ch) / 24))
    head = max(6, round(min(cw, ch) / 7))
    pts = [((c + 0.5) * cw, (r + 0.5) * ch) for r, c in cells_of(start, moves)]
    if len(pts) > 1:
        d.line(pts, fill=RED, width=width, joint="curve")
    for (x0, y0), (x1, y1), mv in zip(pts, pts[1:], moves):
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        dy, dx = MOVES[mv]  # arrow along the move direction, tip at the segment midpoint
        tip = (mx + dx * head / 2, my + dy * head / 2)
        back = (mx - dx * head / 2, my - dy * head / 2)
        side = (-dy * head / 2, dx * head / 2)
        d.polygon([tip, (back[0] + side[0], back[1] + side[1]), (back[0] - side[0], back[1] - side[1])], fill=RED)
    return img


def gt_path_image(row, out_size=(512, 512)):
    """GT thinking image for a maze row: shortest safe path drawn on the test board."""
    grid, size, start, goal = parse_maze(row)
    moves = shortest_path(grid, start, goal)
    if moves is None:
        raise ValueError(f"maze has no safe path: {row['maze_map']}")
    return render_path(board_image(row), size, start, moves, out_size)
