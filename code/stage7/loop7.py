"""Stage 7: stage 5's loop, unchanged, driven by GR00T N1.7 instead of pi0.5. The environment, lift trigger, monitor, thresholds and
stop all come from stage5/loop.py (imported, not copied). Only the policy and the 16 actions per decision differ.
python loop7.py OUT --jobs jobs.json --workers N        finished episodes are skipped, so a stopped run can be continued"""
import argparse, json, os, time
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import numpy as np
import loop
STEPS = 16


def worker(conn, det): loop.N_ACT = STEPS; loop.worker(conn, det)


def main():
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--jobs", required=True); p.add_argument("--workers", type=int, default=6)
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in json.load(open(a.jobs)) if not (out / f"{j['id']}.json").exists()]; jobs.sort(key=lambda j: j["scene"]); total = len(jobs)
    if not total: print("finished 0/0 nothing left"); return
    import torch, groot_model
    det = loop.detectors(); act = groot_model.make_act(*groot_model.load(), STEPS); eyes = loop.Eyes()
    print("models loaded", f"{torch.cuda.memory_allocated()/2**30:.1f} GiB", flush=True); ctx = mp.get_context("spawn"); conns = []
    for _ in range(min(a.workers, total)):
        x, y = ctx.Pipe(); ctx.Process(target=worker, args=(y, det), daemon=True).start(); y.close(); conns.append(x)
    t0 = time.time(); n = fails = 0; live = set(conns); queue = list(jobs)
    while live:
        for c in wait(list(live)):
            try: kind, v = c.recv()
            except EOFError: live.discard(c); print("WORKER DIED", flush=True); fails += 1; continue
            if kind == "next":
                j = queue.pop(0) if queue else None; c.send(j)
                if j is None: live.discard(c)
            elif kind == "act": c.send(act([v])[0])         # one at a time, so on/off pairs match
            elif kind == "see": c.send(eyes([v])[0])
            elif kind == "done":
                m, rec = v; n += 1; np.savez_compressed(out / f"{m['id']}.npz", **rec); tmp = out / f"{m['id']}.tmp"
                json.dump(m, open(tmp, "w"), default=lambda o: o.item()); os.replace(tmp, out / f"{m['id']}.json")
                if n % 20 == 0 or n == total: print(f"{n}/{total} {time.time()-t0:.0f}s", flush=True)
            else: fails += 1; print("FAIL", v[0]["id"], v[1], flush=True)
    print(f"finished {n}/{total} fails={fails} {time.time()-t0:.0f}s peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)


if __name__ == "__main__": main()
