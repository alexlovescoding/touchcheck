"""Stage 6 rollouts: the frozen stage-5 worker (arm "off" = nothing is stopped), plus pi0.5 features and the check's pictures.
python collect6.py OUT --jobs J --workers N [--pictures]
Vision answers are computed afterwards from the saved pictures (see6.py), so the worker gets a neutral placeholder here."""
import argparse, json, os, time, multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import numpy as np, loop as L

def main():
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--jobs", required=True); p.add_argument("--workers", type=int, default=10); p.add_argument("--pictures", action="store_true")
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in json.load(open(a.jobs)) if not (out / f"{j['id']}.json").exists()]; jobs.sort(key=lambda j: j["scene"]); total = len(jobs)
    if not total: print("finished 0/0 fails=0"); return
    det = L.detectors(); ctx = mp.get_context("spawn"); conns = []; zero = {x: 0.0 for x in det}
    for x in det: det[x] = dict(det[x], vth=1e9, combo=(det[x]["combo"][0], 1e9))      # vision alarm is applied offline
    for _ in range(min(a.workers, total)):
        x, y = ctx.Pipe(); ctx.Process(target=L.worker, args=(y, det), daemon=True).start(); y.close(); conns.append(x)
    import torch
    from PIL import Image
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    path = os.path.expanduser("~/touchcheck/models/pi05"); cfg = PreTrainedConfig.from_pretrained(path); cfg.pretrained_path = path; cfg.device = "cuda"
    cfg.compile_model = False; cfg.gradient_checkpointing = False; cfg.n_action_steps = L.N_ACT
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).to("cuda").eval(); pre, post = make_pre_post_processors(cfg, pretrained_path=path)
    grab = []; policy.model.action_out_proj.register_forward_pre_hook(lambda m, i: grab.append(i[0].detach()))      # (B, 50, 1024) once per denoising step
    print("policy loaded", flush=True)
    def act(reqs):
        obs = {k: np.stack([r[0][k] for r in reqs]) for k in reqs[0][0]}; b = {}
        for k, v in obs.items():
            x = torch.from_numpy(v); b[k] = x.permute(0, 3, 1, 2).contiguous().float() / 255 if v.dtype == np.uint8 else x.float()
        b["task"] = [r[1] for r in reqs]; grab.clear()
        noise = torch.stack([torch.randn(cfg.chunk_size, cfg.max_action_dim, generator=torch.Generator().manual_seed(r[2] * 1000 + r[3])) for r in reqs]).cuda()
        with torch.inference_mode(): u = post(policy.predict_action_chunk(pre(b), noise=noise)[:, :L.N_ACT]).float().cpu().numpy()
        assert len(grab) == 10 and grab[0].shape[1:] == (50, 1024), (len(grab), grab[0].shape)
        f = torch.stack([torch.stack([g[:, h] for h in (0, -1)], 1) for g in (grab[0], grab[-1])], 1)                  # (B, diffusion first/last, horizon first/last, 1024)
        return u, f.float().cpu().numpy().astype(np.float16)
    t0 = time.time(); n = fails = 0; live = set(conns); pend = []; queue = list(jobs); feat = {c: [] for c in conns}; pics = {c: [] for c in conns}
    while live:
        for c in wait(list(live - {x[0] for x in pend}) or list(live), timeout=0.02 if pend else None):
            try: kind, v = c.recv()
            except EOFError: live.discard(c); print("FAIL WORKER DIED", flush=True); fails += 1; continue
            if kind == "next":
                j = queue.pop(0) if queue else None; feat[c], pics[c] = [], []; c.send(j)
                if j is None: live.discard(c)
            elif kind == "act": pend.append((c, v))
            elif kind == "see": pics[c].append(v if a.pictures else None); c.send(zero)
            elif kind == "done":
                meta, rec = v; n += 1; assert len(pics[c]) == len(meta["checks"])
                if a.pictures:
                    for k, im in enumerate(pics[c]):
                        for q, z in enumerate(im): Image.fromarray(z).save(out / f"{meta['id']}_{k}_{q}.png", compress_level=1)
                np.savez_compressed(out / f"{meta['id']}.npz", feat=np.array(feat[c]), **rec); json.dump(meta, open(out / f"{meta['id']}.json", "w"), default=lambda o: o.item())
                if n % 20 == 0 or n == total: print(f"{n}/{total} {time.time()-t0:.0f}s", flush=True)
            else: fails += 1; print("FAIL", v[0]["id"], v[1], flush=True)
        if pend:
            batch, pend = pend, []; u, f = act([v for _, v in batch])
            for (c, _), x, y in zip(batch, u, f): feat[c].append(y); c.send(x)
    print(f"finished {n}/{total} fails={fails} {time.time()-t0:.0f}s peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)
if __name__ == "__main__": main()
