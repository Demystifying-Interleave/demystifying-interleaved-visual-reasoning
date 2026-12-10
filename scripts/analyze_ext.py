"""Where does interleaved (image-in-the-loop) reasoning help? Paired comparison of modes on the extended benchmarks.

Reads <dir>/ext_scores.json (written by scripts/score_ext_bench.py) for each model x mode and prints, per model,
accuracy per benchmark for direct / standard / latent, the paired differences standard-direct, latent-direct and
latent-standard over the items both modes answered (McNemar exact test on the discordant pairs: * p<.05, ** p<.01),
and the macro average per task family; then, from <dir>/ext_answered.json, the share of outputs with no parseable final
answer per mode (a format failure, not a reasoning effect) for benchmarks where any mode reaches 5%.
    python3 scripts/analyze_ext.py [--json out.json] ThinkMorph=results/ext_thinkmorph7b SenseNova=results/ext_sensenovau18bmotsft
(each value is a prefix: <prefix>_direct, <prefix>_standard, <prefix>_latent)
img% = share of items with at least one thinking image (<dir>/ext_imgrate.json from scripts/ext_img_rate.py);
† = drew on < 50% of the items in standard: the mode differences there say little about the image (issue #8).
"""
import json
import math
import os
import sys

FAMILY = {  # task families: is the information the reasoning needs describable in text?
    "simulation": ["VisWorld_paperfolding", "VisWorld_cube", "VisWorld_ballgame", "VisWorld_maze", "VisWorld_sokoban",
                   "STARE_2d_va", "STARE_3d_va", "STARE_2d_text_instruct", "STARE_3d_text_instruct",
                   "STARE_folding_nets", "STARE_tangram_puzzle", "SpatialViz", "MIRA"],
    "tracing": ["VLMTunnel_circuit", "VLMTunnel_scavenger", "VLMTunnel_objreid", "BrickVision_crop_id",
                "BrickVision_duplicate", "BrickVision_unpaired", "BabyVision"],
    "counting": ["CountQA", "PixmoCount", "FSC147", "MIHBench_count", "BrickVision_counting"],
    "spatial_describable": ["ERQA", "EmbSpatial", "VSR", "MultihopSpatial", "OmniSpatial", "SpatialMQA",
                            "MindCube_tiny", "VisWorld_multihop", "VisWorld_mmsi", "STARE_perspective", "STARE_temporal"],
    "perception": ["MIHBench_existence_adversarial", "MIHBench_existence_popular", "MIHBench_existence_random",
                   "MMERealWorld_Lite", "HRBench4K", "TreeBench"],
    "logic_math": ["VisuLogic", "MathVerse_VI"],
    "control": ["HallusionBench", "MathVerse_TD"],  # issue #7: image can mislead (Hallusion VS) / text suffices (TD)
}
MODES = ("direct", "standard", "latent")
PAIRS = (("standard", "direct"), ("latent", "direct"), ("latent", "standard"))


def mcnemar_p(b, c):
    """Exact two-sided McNemar (binomial on the discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def star(p):
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def load(prefix, name="ext_scores.json"):
    out = {}
    for m in MODES:
        f = f"{prefix}_{m}/{name}"
        if os.path.exists(f):
            out[m] = {b: {int(i): v for i, v in d.items()} for b, d in json.load(open(f)).items()}
    return out


def main():
    args = sys.argv[1:]
    jpath = None
    if "--json" in args:
        k = args.index("--json")
        jpath = args[k + 1]
        args = args[:k] + args[k + 2:]
    selected = set(os.environ.get("BENCHES", "").replace(",", " ").split())
    report = {}
    for spec in args:
        name, prefix = spec.split("=", 1)
        S = load(prefix)
        IR = load(prefix, "ext_imgrate.json")  # issue #8: share of items with a thinking image (scripts/ext_img_rate.py)
        rep = report[name] = {"bench": {}, "family": {}}
        print(f"\n## {name}\n")
        print("| family | benchmark | n | " + " | ".join(MODES) + " | " + " | ".join(f"{a}-{b}" for a, b in PAIRS)
              + " | img% std | img% lat |")
        print("|---|---|--:|" + "--:|" * (len(MODES) + len(PAIRS) + 2))
        for fam, benches in FAMILY.items():
            for b in benches:
                if selected and b not in selected:
                    continue
                accs = {m: S[m][b] for m in MODES if m in S and b in S[m]}
                if not accs:
                    continue
                row = {"n": {m: len(v) for m, v in accs.items()},
                       "acc": {m: 100 * sum(v.values()) / len(v) for m, v in accs.items() if v}}
                for a, c in PAIRS:
                    if a in accs and c in accs:
                        common = accs[a].keys() & accs[c].keys()
                        if not common:
                            continue
                        b_ = sum(accs[a][i] and not accs[c][i] for i in common)
                        c_ = sum(accs[c][i] and not accs[a][i] for i in common)
                        row[f"{a}-{c}"] = {"diff": 100 * (b_ - c_) / len(common), "p": mcnemar_p(b_, c_),
                                           "n": len(common)}
                row["img_rate"] = {m: 100 * sum(x > 0 for x in IR[m][b].values()) / len(IR[m][b])
                                   for m in ("standard", "latent") if m in IR and IR[m].get(b)}
                rep["bench"][b] = dict(row, family=fam)
                n = max(row["n"].values())
                cells = [f"{row['acc'][m]:.1f}" if m in row["acc"] else "—" for m in MODES]
                cells += [f"{row[k]['diff']:+.1f}{star(row[k]['p'])}" if k in row else "—"
                          for k in (f"{a}-{c}" for a, c in PAIRS)]
                ir = row["img_rate"]
                cells += [f"{ir[m]:.0f}" if m in ir else "—" for m in ("standard", "latent")]
                flag = " †" if ir.get("standard", 100) < 50 else ""  # rarely draws: no evidence either way
                print(f"| {fam} | {b}{flag} | {n} | " + " | ".join(cells) + " |")
        print("\n| family | benches | " + " | ".join(MODES) + " | " + " | ".join(f"{a}-{b}" for a, b in PAIRS) + " |")
        print("|---|--:|" + "--:|" * (len(MODES) + len(PAIRS)))
        for fam in FAMILY:
            rows = [r for r in rep["bench"].values() if r["family"] == fam]
            if not rows:
                continue
            fr = {}
            for m in MODES:
                v = [r["acc"][m] for r in rows if m in r["acc"]]
                fr[m] = sum(v) / len(v) if len(v) == len(rows) else None
            for a, c in PAIRS:
                v = [r[f"{a}-{c}"]["diff"] for r in rows if f"{a}-{c}" in r]
                fr[f"{a}-{c}"] = sum(v) / len(v) if len(v) == len(rows) else None
            rep["family"][fam] = fr
            keys = list(MODES) + [f"{a}-{c}" for a, c in PAIRS]
            fmt = lambda k: "—" if fr[k] is None else (f"{fr[k]:+.1f}" if "-" in k else f"{fr[k]:.1f}")
            print(f"| {fam} | {len(rows)} | " + " | ".join(fmt(k) for k in keys) + " |")
        A = load(prefix, "ext_answered.json")  # format check: no parseable final answer (mc / int / yn benches)
        rows = []
        for fam, benches in FAMILY.items():
            for b in benches:
                if selected and b not in selected:
                    continue
                na = {m: 100 * (1 - sum(A[m][b].values()) / len(A[m][b])) for m in MODES if m in A and A[m].get(b)}
                if na and max(na.values()) >= 5:
                    rows.append((b, na))
                if b in rep["bench"] and na:
                    rep["bench"][b]["no_answer"] = na
        if rows:
            print("\nno parseable answer (%), benches where some mode >= 5%:\n")
            print("| benchmark | " + " | ".join(MODES) + " |\n|---|" + "--:|" * len(MODES))
            for b, na in rows:
                print(f"| {b} | " + " | ".join(f"{na[m]:.1f}" if m in na else "—" for m in MODES) + " |")
    if jpath:
        json.dump(report, open(jpath, "w"), indent=1)


if __name__ == "__main__":
    main()
