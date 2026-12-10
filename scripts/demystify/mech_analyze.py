"""Analyses of the issue #4 mechanism stages of bagel_intervene.py (inspire/stage2_mech.sh). CPU only.

  attn   (B) attn_worker*.jsonl: per bench and condition, the head-mean attention mass of the answer tokens (and of
             the first 32 post-image tokens) on each token group, averaged over layers, and per 4-layer window for
             the intermediate image's ViT / VAE groups; mass per 1k rows normalises for the groups' sizes. gen rows
             are also split by correctness (scored as analyze_intervene.py does).
  probe  (E) states/<idx>_<cond>.pt: per layer, a logistic probe on the token-mean state of the image's VAE / ViT rows
             predicting the gold answer (option letter / yes-no) or, on the maze, the first move of the shortest
             path; 5-fold stratified CV accuracy next to the majority-class rate and the model's own accuracy (gen
             rows of the attn stage); the best layer is also given with shuffled labels, the bar a best-of-29 must clear.
  (C / D replays: scripts/demystify/analyze_intervene.py <dir> --conds gen lko0-4 ... / amean0 ...)

    python scripts/demystify/mech_analyze.py attn  results/stage2_mech/thinkmorph [bench ...]
    python scripts/demystify/mech_analyze.py probe results/stage2_mech/thinkmorph [bench ...]
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import aggregate_sn as A  # noqa: E402
from analyze_intervene import answer_key, correct  # noqa: E402

GROUPS = ["input_img", "text_pre", "mid_vae", "mid_vit", "text_post"]
WIN = 4


def benches(root, args, pattern):
    return [b for b in (args or sorted(p.name for p in root.iterdir() if p.is_dir())) if list((root / b).glob(pattern))]


def gen_correct(bench, recs):
    df = A.tsv(bench)
    out = {}
    for r in recs:
        if r["cond"] == "gen":
            row = df.iloc[r["idx"]]
            out[r["idx"]] = bool(correct(bench, answer_key(bench, r, row), row, r.get("gold", "")))
    return out


def attn(root, args):
    for b in benches(root, args, "attn_worker*.jsonl"):
        recs = [json.loads(x) for f in sorted((root / b).glob("attn_worker*.jsonl")) for x in open(f)]
        ok = gen_correct(b, recs)
        by = defaultdict(list)
        for r in recs:
            by[r["cond"]].append(r)
        print(f"\n## {b}  (gen accuracy {100 * np.mean(list(ok.values())):.1f}% of {len(ok)})" if ok else f"\n## {b}")
        for sel in ("answer", "post32"):
            print(f"\n{sel} tokens: head-mean mass averaged over layers (%), per 1k rows in brackets\n")
            print("| cond | n | " + " | ".join(GROUPS) + " | rows ViT / VAE |")
            print("|---|--:|" + "--:|" * (len(GROUPS) + 1))
            rows_ = []
            for cond in ("gen", "latent", "black"):
                rs = [r for r in by.get(cond, []) if sel in r["mass"]]
                if not rs:
                    continue
                m = np.mean([np.mean(r["mass"][sel], axis=0) for r in rs], axis=0)  # (groups,)
                nrow = {g: np.mean([r["rows"].get(g, 0) for r in rs]) for g in GROUPS[:4]}
                cells = [f"{100 * m[i]:.1f}" + (f" [{100 * m[i] / nrow[g] * 1000:.2f}]" if g in nrow and nrow[g] else "")
                         for i, g in enumerate(GROUPS)]
                print(f"| {cond} | {len(rs)} | " + " | ".join(cells) + f" | {nrow['mid_vit']:.0f} / {nrow['mid_vae']:.0f} |")
                rows_.append((cond, rs))
            if sel != "answer":
                continue
            print("\nimage ViT / VAE mass per layer window (answer tokens, %)\n")
            nl = len(rows_[0][1][0]["mass"]["answer"]) if rows_ else 0
            wins = [(s, min(s + WIN, nl)) for s in range(0, nl, WIN)]
            print("| cond | group | " + " | ".join(f"{s}-{e - 1}" for s, e in wins) + " |")
            print("|---|---|" + "--:|" * len(wins))
            for cond, rs in rows_:
                M = np.mean([np.array(r["mass"]["answer"]) for r in rs], axis=0)  # (layers, groups)
                for gi in (3, 2):
                    if cond == "latent" and gi == 3:
                        continue
                    print(f"| {cond} | {GROUPS[gi]} | " + " | ".join(f"{100 * M[s:e, gi].mean():.1f}" for s, e in wins) + " |")
            g = [r for r in by.get("gen", []) if "answer" in r["mass"] and r["idx"] in ok]
            if g and 0 < sum(ok[r["idx"]] for r in g) < len(g):
                print("\ngen, answer tokens, by correctness (image ViT / VAE mass over layers, %)\n")
                for flag in (True, False):
                    rs = [r for r in g if ok[r["idx"]] == flag]
                    m = np.mean([np.mean(r["mass"]["answer"], axis=0) for r in rs], axis=0)
                    print(f"- {'correct' if flag else 'wrong'} (n={len(rs)}): ViT {100 * m[3]:.1f}, VAE {100 * m[2]:.1f}")


def labels(bench, ids, root):
    df = A.tsv(bench)
    out = {}
    for idx in ids:
        if A.is_maze(bench):
            from intervene_common import maze_oracle_path
            p = maze_oracle_path(df.iloc[idx])
            if p:
                out[idx] = p.replace(",", "")[0]
        else:
            tr = json.load(open(root / bench / "trace" / f"{idx:05d}.json"))
            if tr.get("gold"):
                out[idx] = str(tr["gold"]).strip().upper()
    return out


def probe(root, args):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    for b in benches(root, args, "states/*.pt"):
        sd = root / b / "states"
        recs = [json.loads(x) for f in sorted((root / b).glob("attn_worker*.jsonl")) for x in open(f)]
        ok = gen_correct(b, recs)
        print(f"\n## {b}")
        for cond in ("gen", "latent"):
            files = sorted(sd.glob(f"*_{cond}.pt"))
            ids = [int(f.name.split("_")[0]) for f in files]
            lab = labels(b, ids, root)
            keep = [(i, f) for i, f in zip(ids, files) if i in lab]
            y = np.array([lab[i] for i, _ in keep])
            cnt = Counter(y)
            if len(keep) < 30 or len(cnt) < 2:
                print(f"{cond}: {len(keep)} labelled items, {len(cnt)} classes: skipped")
                continue
            # rare classes (< 5 items) can't be stratified over 5 folds: drop them
            mask = np.array([cnt[v] >= 5 for v in y])
            y = y[mask]
            keep = [k for k, m in zip(keep, mask) if m]
            st = [torch.load(f) for _, f in keep]
            maj = 100 * Counter(y).most_common(1)[0][1] / len(y)
            own = [ok[i] for i, _ in keep if i in ok]
            print(f"\n{cond}: n={len(y)}, classes {dict(Counter(y))}, majority {maj:.1f}%"
                  + (f", model (gen replay) {100 * np.mean(own):.1f}%" if own else ""))
            for g in ("vit", "vae"):
                if g not in st[0]:
                    continue
                X = np.stack([s[g].float().numpy() for s in st])        # (n, layers + 1, hidden)
                cv = StratifiedKFold(5, shuffle=True, random_state=0)

                def by_layer(yy):
                    return [100 * cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)),
                                                  X[:, L], yy, cv=cv).mean() for L in range(X.shape[1])]
                accs = by_layer(y)
                null = max(by_layer(np.random.default_rng(0).permutation(y)))  # best-of-layers with shuffled labels
                best = int(np.argmax(accs))
                print(f"- {g}: best layer {best} {accs[best]:.1f}% (shuffled labels, best layer: {null:.1f}%); "
                      f"by layer " + " ".join(f"{a:.0f}" for a in accs))


def main():
    what, root, rest = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    {"attn": attn, "probe": probe}[what](root, rest)


if __name__ == "__main__":
    main()
