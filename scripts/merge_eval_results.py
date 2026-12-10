"""Merge per-worker JSONL results into per-dataset summaries.

Usage: python merge_eval_results.py <results_dir>
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def merge(results_dir: str):
    d = Path(results_dir)
    datasets = defaultdict(list)

    for f in sorted(d.glob("*_worker*.jsonl")):
        ds_name = f.name.rsplit("_worker", 1)[0]
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    datasets[ds_name].append(json.loads(line))

    print(f"\n{'='*60}")
    print(f"MERGED RESULTS from {d}")
    print(f"{'='*60}\n")

    for ds_name, results in sorted(datasets.items()):
        results.sort(key=lambda r: r.get("idx", 0))
        n_total = len(results)
        n_eval = sum(1 for r in results if r.get("ok") is not None)
        n_ok = sum(1 for r in results if r.get("ok") is True)
        n_err = sum(1 for r in results if "error" in r)
        acc = n_ok / n_eval * 100 if n_eval else 0
        avg_dt = sum(r.get("dt", 0) for r in results) / max(n_total, 1)

        print(f"  {ds_name:30s}  acc={acc:5.1f}%  ({n_ok}/{n_eval})  "
              f"errors={n_err}  avg_time={avg_dt:.1f}s/sample")

        merged_file = d / f"{ds_name}_merged.jsonl"
        with open(merged_file, "w") as fh:
            for r in results:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary_files = sorted(d.glob("*_summary.json"))
    if summary_files:
        total_time = 0
        for sf in summary_files:
            with open(sf) as fh:
                s = json.load(fh)
                total_time = max(total_time, s.get("total_time", 0))
        print(f"\n  Wall-clock time (longest worker): {total_time:.0f}s "
              f"({total_time/3600:.1f}h)")

    print()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <results_dir>")
        sys.exit(1)
    merge(sys.argv[1])
