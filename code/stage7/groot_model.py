"""Loads nvidia/gr00t17-lerobot-libero_object-640 without the 6.9 GB base weights.
LeRobot first builds the network from the base model and then overwrites every weight with the fine-tuned file. Here the network
is built from the base model's config.json only, and the fine-tuned file is loaded strictly: any weight that is missing,
left over or of another shape stops the program. Nothing in LeRobot is edited."""
import json, os, types, torch
from safetensors import safe_open
HOME = os.path.expanduser("~/touchcheck/"); PATH = HOME + "models/groot17"; BASE = HOME + "models/groot17_base_config"


def load():
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.groot import groot_n1_7 as G, modeling_groot as M
    from lerobot.policies.factory import make_pre_post_processors
    cfg = PreTrainedConfig.from_pretrained(PATH); cfg.base_model_path = BASE; cfg.device = "cuda"; cfg.pretrained_path = PATH
    def build(cls, pretrained_model_name_or_path, **k):
        c = G.GR00TN17Config(**json.load(open(BASE + "/config.json")))
        for a in ("use_flash_attention", "num_inference_timesteps", "rtc_ramp_rate"):
            if a in k: setattr(c, a, k[a])
        with torch.device("cuda"): return cls(c, load_backbone_weights=False)
    # LeRobot uses one function of the small package dm-tree (apply a function to every tensor of a flat batch). It is not installed; same thing here
    G.tree = types.SimpleNamespace(map_structure=lambda f, x: type(x)({k: f(v) for k, v in x.items()}))
    import dit_parts; dit_parts.install()
    old = G.GR00TN17.__dict__["from_pretrained"]; G.GR00TN17.from_pretrained = classmethod(build)
    try: policy = M.GrootPolicy(cfg)
    finally: G.GR00TN17.from_pretrained = old
    own = policy.state_dict(); seen = set(); tied = {"_groot_model.backbone.model.model.language_model.embed_tokens.weight"}
    with safe_open(PATH + "/model.safetensors", "pt", device="cuda") as f, torch.no_grad():
        for n in f.keys():
            t = f.get_tensor(n); assert n in own and own[n].shape == t.shape, ("unexpected or wrong shape", n); own[n].copy_(t); seen.add(n)
    missing = set(own) - seen; ptr = {own[n].data_ptr() for n in seen}
    assert all(n in tied and own[n].data_ptr() in ptr for n in missing), ("missing", sorted(missing)[:5])
    policy = policy.to("cuda").eval(); pre, post = make_pre_post_processors(cfg, pretrained_path=PATH)
    for x in pre.steps:
        if getattr(x, "model_name", None) == "nvidia/Cosmos-Reason2-2B": x.model_name += "@9ce19a195e423419c349abfc86fd07178b230561"      # the exact copy that was downloaded; no network needed
    return cfg, policy, pre, post


def make_act(cfg, policy, pre, post, n_act):
    """same calling convention as stage5/loop.py act(): list of (observation, instruction, seed, decision index)"""
    H, A = policy._groot_model.config.action_horizon, policy._groot_model.config.max_action_dim
    import numpy as np
    def act(reqs):
        obs = {k: np.stack([r[0][k] for r in reqs]) for k in reqs[0][0]}; b = {}
        for k, v in obs.items():
            x = torch.from_numpy(v); b[k.replace("images.image2", "images.wrist_image")] = x.permute(0, 3, 1, 2).contiguous().float() / 255 if v.dtype == np.uint8 else x.float()
        b["task"] = [r[1] for r in reqs]
        noise = torch.stack([torch.randn(H, A, generator=torch.Generator().manual_seed(r[2] * 1000 + r[3])) for r in reqs]).cuda()
        with torch.inference_mode(): a = post(policy.predict_action_chunk(pre(b), noise=noise))
        assert a.shape[1] >= n_act, a.shape
        return a[:, :n_act].float().cpu().numpy()
    return act


if __name__ == "__main__":      # one decision on a blank picture: shapes, memory and repeatability only
    import numpy as np, time
    cfg, policy, pre, post = load(); print("loaded", f"{torch.cuda.memory_allocated()/2**30:.1f} GiB", policy._action_queue_steps, cfg.dtype, flush=True)
    act = make_act(cfg, policy, pre, post, 16); g = np.random.default_rng(0)
    o = {"observation.images.image": g.integers(0, 255, (360, 360, 3), dtype=np.uint8), "observation.images.image2": g.integers(0, 255, (360, 360, 3), dtype=np.uint8), "observation.state": np.zeros(8, np.float32)}
    r = [(o, "pick up the milk and place it in the basket", 1, 0)]; a = act(r); t = time.time(); b = act(r); print(a.shape, a[0, :2], "same", bool((a == b).all()), f"{time.time()-t:.2f}s", f"peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")
