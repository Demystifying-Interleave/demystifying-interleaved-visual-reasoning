"""Run a disjoint subset of a SenseNova eval ahead of its original worker."""
import argparse
import json
from pathlib import Path
import re
import sys
import time

class OriginalProgress:
    def __init__(self, output, order):
        self.output = output
        self.order = order
        self.positions = {bench: index for index, bench in enumerate(order)}
        self.frontier = -1
        self.last_check = float("-inf")

    def refresh(self, *, force=False):
        now = time.monotonic()
        if not force and now - self.last_check < 1:
            return self.frontier
        self.last_check = now
        try:
            with (self.output / "worker_0.log").open("rb") as log:
                log.seek(0, 2)
                log.seek(max(0, log.tell() - 32768))
                for bench in re.findall(rb"^\[([\w.-]+)(?: \d+/\d+ \(idx=|\] worker=0)", log.read(), re.M):
                    self.frontier = max(self.frontier, self.positions.get(bench.decode(), -1))
        except FileNotFoundError:
            pass
        for bi in range(len(self.order) - 1, self.frontier, -1):
            bench = self.order[bi]
            if any((self.output / f"{bench}_worker0{suffix}").exists() for suffix in (".jsonl", "_summary.json")):
                self.frontier = bi
                break
        return self.frontier

    def safe_to_start(self, bench):
        # Leave two benchmarks for worker 0 to reach before it opens our dataset.
        return self.positions[bench] > self.refresh() + 2


class GuardedDone:
    def __init__(self, done, bench, progress):
        self.done = done
        self.bench = bench
        self.progress = progress
        self.yielded = False

    def __contains__(self, idx):
        if idx in self.done or self.yielded:
            return True
        if not self.progress.safe_to_start(self.bench):
            print(f"{self.bench}: yielding remaining items to worker 0", flush=True)
            self.yielded = True
        return self.yielded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("assignment", type=Path)
    parser.add_argument("half", type=int, choices=(0, 1))
    parser.add_argument("--model-path", required=True)
    args = parser.parse_args()
    plan = json.loads(args.assignment.read_text())
    output = Path(plan["output_dir"])
    progress = OriginalProgress(output, plan["original_order"])
    benches = [bench for bench in plan["benches"] if progress.safe_to_start(bench)]
    if not benches:
        print("Worker 0 has reached the assigned tail", flush=True)
        return

    import eval_sensenova_fast as driver

    worker_id = 80 + args.half
    idx_file = args.assignment.with_name(f"idx_worker{worker_id}.json")
    slices = {bench: list(range(args.half, plan["counts"][bench], 2)) for bench in benches}
    idx_file.write_text(json.dumps(slices))

    original_done = driver.load_done_idxs
    original_append = driver.append_result

    def load_done_idxs(path):
        bench = Path(path).name.rsplit("_worker", 1)[0]
        return GuardedDone(original_done(path), bench, progress)

    def append_result(path, row):
        bench = Path(path).name.rsplit("_worker", 1)[0]
        # If worker 0 entered during a long decode, it already owns that item.
        if progress.positions[bench] > progress.refresh(force=True):
            original_append(path, row)

    driver.load_done_idxs = load_done_idxs
    driver.append_result = append_result
    sys.argv = [driver.__file__, "--model-path", args.model_path, "--mode", plan["mode"],
                "--img-cap-policy", "conclude", "--output-dir", str(output),
                "--num-workers", "1", "--worker-id", str(worker_id), "--idx-file", str(idx_file),
                "--datasets", *benches]
    if plan["mode"] != "direct":
        sys.argv += ["--max-images", "8"]
    driver.main()


if __name__ == "__main__":
    main()
