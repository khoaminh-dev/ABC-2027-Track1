"""Run the 26 ablation runs with K parallel processes on one machine.

  python abl_queue.py --data-root D --cache C --out O --slots 5 --shard 0/2

--shard i/n takes every n-th run of the priority list starting at i, so two
Colab sessions can split the work without a shared filesystem. Completed runs
(summary.json) are skipped; interrupted runs resume from last.pt.
--only arm_seed,... restricts to named runs (used by the pilot).
Logs: O/logs/<run_id>.log and O/queue_status.json.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abl_common as C


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--only", default="")
    p.add_argument("--epochs", type=int, default=C.FIT_CONFIG["epochs"])
    p.add_argument("--train-workers", type=int, default=2)
    p.add_argument("--val-workers", type=int, default=2)
    p.add_argument("--val-batch", type=int, default=32)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    i, n = map(int, a.shard.split("/"))
    runs = [r for k, r in enumerate(C.RUNS) if k % n == i]
    if a.only:
        wanted = set(a.only.split(","))
        runs = [r for r in C.RUNS if C.run_id(*r) in wanted]
    runs = [r for r in runs if not (a.out / C.run_id(*r) / "summary.json").is_file()]
    (a.out / "logs").mkdir(parents=True, exist_ok=True)
    pending, active, done, failed = list(runs), {}, [], []
    print(f"{len(pending)} runs to do, {a.slots} slots: {[C.run_id(*r) for r in pending]}", flush=True)
    started = time.time()
    while pending or active:
        while pending and len(active) < a.slots:
            arm, seed = pending.pop(0)
            rid = C.run_id(arm, seed)
            log = open(a.out / "logs" / f"{rid}.log", "a")
            cmd = [sys.executable, str(Path(__file__).with_name("abl_train.py")), "--arm", arm, "--seed", str(seed),
                   "--data-root", str(a.data_root), "--cache", str(a.cache), "--out", str(a.out),
                   "--epochs", str(a.epochs), "--train-workers", str(a.train_workers),
                   "--val-workers", str(a.val_workers), "--val-batch", str(a.val_batch), "--threads", str(a.threads)]
            active[rid] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log, time.time())
            print(f"[{time.time() - started:7.0f}s] start {rid}", flush=True)
        time.sleep(10)
        for rid, (proc, log, t0) in list(active.items()):
            if proc.poll() is None:
                continue
            log.close()
            (done if proc.returncode == 0 else failed).append(rid)
            print(f"[{time.time() - started:7.0f}s] {'done' if proc.returncode == 0 else 'FAILED'} {rid} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
            del active[rid]
        (a.out / "queue_status.json").write_text(json.dumps({
            "elapsed_s": time.time() - started, "active": list(active), "pending": [C.run_id(*r) for r in pending],
            "done": done, "failed": failed}, indent=1))
    print(f"Queue finished in {(time.time() - started) / 60:.1f} min | done {len(done)} | failed {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
