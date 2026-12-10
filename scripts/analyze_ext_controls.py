"""Control runs on the extended benchmarks, paired against one reference run (default: the first column).

Separates what ThinkMorph's interleaved training buys from what the output format buys: the same benches for
ThinkMorph-7B (direct / standard / text-only CoT) and the T6 ablations (ThinkMorph recipe trained without the
reasoning images: noimg keeps the image placeholders in the text, noimgclean removes them), each scored by
scripts/score_ext_bench.py. Per bench: accuracy per run and the paired difference to the reference over the items
both answered (exact McNemar: * p<.05, ** p<.01); then the macro average per task family over the benches every run
has fully answered (a still-running run only counts once its bench is complete).
    python3 scripts/analyze_ext_controls.py [--ref NAME] [--json out.json] NAME=results/<dir> ...
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_ext import FAMILY, mcnemar_p, star  # noqa: E402


def load(d, name="ext_scores.json"):
    f = os.path.join(d, name)
    if not os.path.exists(f):
        return {}
    return {b: {int(i): v for i, v in x.items()} for b, x in json.load(open(f)).items()}


def main():
    args = sys.argv[1:]
    opts = {}
    for k in ("--ref", "--json"):
        if k in args:
            i = args.index(k)
            opts[k] = args[i + 1]
            args = args[:i] + args[i + 2:]
    runs = dict(a.split("=", 1) for a in args)
    selected = set(os.environ.get("BENCHES", "").replace(",", " ").split())
    names = list(runs)
    ref = opts.get("--ref", names[0])
    S = {n: load(d) for n, d in runs.items()}
    IR = {n: load(d, "ext_imgrate.json") for n, d in runs.items()}
    full = {b: max(len(S[n].get(b, {})) for n in names) for fam in FAMILY.values() for b in fam}
    others = [n for n in names if n != ref]
    print(f"reference: {ref}\n")
    print("| family | benchmark | n | " + " | ".join(names) + " | " + " | ".join(f"{n}−{ref}" for n in others) + " |")
    print("|---|---|--:|" + "--:|" * (len(names) + len(others)))
    rep = {"ref": ref, "bench": {}, "family": {}}
    for fam, benches in FAMILY.items():
        for b in benches:
            if selected and b not in selected:
                continue
            if b not in S[ref]:
                continue
            row = {"acc": {}, "n": {}, "diff": {}, "img_rate": {}}
            for n in names:
                v = S[n].get(b)
                if v:
                    row["acc"][n] = 100 * sum(v.values()) / len(v)
                    row["n"][n] = len(v)
                ir = IR[n].get(b)
                if ir:
                    row["img_rate"][n] = 100 * sum(x > 0 for x in ir.values()) / len(ir)
            for n in others:
                v, r = S[n].get(b), S[ref][b]
                common = (v.keys() & r.keys()) if v else set()
                if common:
                    up = sum(v[i] and not r[i] for i in common)
                    dn = sum(r[i] and not v[i] for i in common)
                    row["diff"][n] = {"diff": 100 * (up - dn) / len(common), "p": mcnemar_p(up, dn), "n": len(common)}
            rep["bench"][b] = dict(row, family=fam)
            cells = [f"{row['acc'][n]:.1f}" + ("" if row["n"][n] == full[b] else f" ({row['n'][n]})")
                     if n in row["acc"] else "—" for n in names]
            cells += [f"{row['diff'][n]['diff']:+.1f}{star(row['diff'][n]['p'])}" if n in row["diff"] else "—"
                      for n in others]
            print(f"| {fam} | {b} | {full[b]} | " + " | ".join(cells) + " |")
    print("\nfamily macro average (benches every run answered in full):\n")
    print("| family | benches | " + " | ".join(names) + " | " + " | ".join(f"{n}−{ref}" for n in others) + " |")
    print("|---|--:|" + "--:|" * (len(names) + len(others)))
    for fam in FAMILY:
        rows = [(b, r) for b, r in rep["bench"].items() if r["family"] == fam
                and all(r["n"].get(n) == full[b] for n in names)]
        if not rows:
            continue
        fr = {n: sum(r["acc"][n] for _, r in rows) / len(rows) for n in names}
        fd = {n: sum(r["diff"][n]["diff"] for _, r in rows) / len(rows) for n in others}
        rep["family"][fam] = {"benches": [b for b, _ in rows], "acc": fr, "diff": fd}
        print(f"| {fam} | {len(rows)} | " + " | ".join(f"{fr[n]:.1f}" for n in names) + " | "
              + " | ".join(f"{fd[n]:+.1f}" for n in others) + " |")
    if "--json" in opts:
        json.dump(rep, open(opts["--json"], "w"), indent=1)


if __name__ == "__main__":
    main()
