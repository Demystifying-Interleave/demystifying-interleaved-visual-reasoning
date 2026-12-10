"""Print candidate items for the website example gallery (items with drawings from several models)."""
import glob, json, os, re, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{REPO}/scripts")
os.environ.setdefault("LUMM_ROOT", os.path.join(os.path.dirname(REPO), "latent-umm-root"))
from aggregate_sn import tsv, maze_ok, extract_boxed, extract_moves_lenient
R = f"{REPO}/results"
HF = os.path.join(os.environ["LUMM_ROOT"], "hf_result/stage1_latent_vs_pixel_feedback")
SO2 = f"{HF}/sft_showo2/sft_v4/eval_full/trainfmt_prompt/v2_showo2sft4_standard"

def jl(pattern):
    out = {}
    for f in glob.glob(pattern):
        for l in open(f):
            try: r = json.loads(l)
            except Exception: continue
            out.setdefault(int(r["idx"]), []).append(r)
    return out

def replay(d, cond="gen"):
    return {i: next((r for r in rs if r.get("cond") == cond), None) for i, rs in jl(f"{d}/replay_worker*.jsonl").items()}

def maze_right(row, text):
    return bool(maze_ok(row, extract_boxed(text or "")) or maze_ok(row, extract_moves_lenient(text or "")))

if __name__ == "__main__":
    d = tsv("VSP_maze_trainfmt")
    tm = replay(f"{R}/demystify_oracle/thinkmorph/VSP_maze_trainfmt"); tmw = replay(f"{R}/demystify_oracle/thinkmorph/VSP_maze_trainfmt", "gt_wrong")
    sn = {i: rs[-1] for i, rs in jl(f"{R}/eval30_maze_trainfmt/sn_u1sft_standard/*_worker*.jsonl").items()}
    so = {i: rs[-1] for i, rs in jl(f"{SO2}/VSP_maze_trainfmt_worker*.jsonl").items()}
    print("maze 3x3 candidates (idx tm sn showo2):")
    for i in range(48):
        if i in tm and tm[i] and os.path.exists(f"{R}/eval30_maze_trainfmt/sn_u1sft_standard/samples/VSP_maze_trainfmt/{i:05d}_think0.png"):
            print(i, maze_right(d.iloc[i], tm[i]["cont"]), maze_right(d.iloc[i], sn.get(i, {}).get("output_tail")), maze_right(d.iloc[i], so.get(i, {}).get("output_tail")) or so.get(i, {}).get("pred"))
    print("maze 5-6 swap candidates: gen right, gt right, follows wrong")
    for i in sorted(tm):
        if 200 <= i < 400 and tm[i] and maze_right(d.iloc[i], tm[i]["cont"]) and tmw.get(i) and tmw[i].get("drawn_path"):
            ans = extract_boxed(tmw[i]["cont"]) or ""
            if ans.replace(",", "") == tmw[i]["drawn_path"]:
                print(i, d.iloc[i]["maze_size"], "wrong path", tmw[i]["drawn_path"])
