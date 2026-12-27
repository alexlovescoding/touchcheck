"""The five small network parts that LeRobot's GR00T code takes from the package diffusers, which is not installed here.
Written from the documented behaviour, only for the options this checkpoint uses; any other option stops the program.
Weight names are the same as in diffusers, so the fine-tuned file is still loaded strictly (every weight, exact shape).
install() puts them into the already imported LeRobot module; no LeRobot file is changed."""
import functools, inspect, math, types, torch
from torch import nn
import torch.nn.functional as F


class Timesteps(nn.Module):
    def __init__(self, num_channels, flip_sin_to_cos, downscale_freq_shift):
        super().__init__(); assert flip_sin_to_cos; self.n, self.shift = num_channels, downscale_freq_shift
    def forward(self, t):
        h = self.n // 2; w = torch.exp(-math.log(10000) * torch.arange(h, dtype=torch.float32, device=t.device) / (h - self.shift))
        a = t[:, None].float() * w[None]; return torch.cat([torch.cos(a), torch.sin(a)], -1)


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels, time_embed_dim):
        super().__init__(); self.linear_1 = nn.Linear(in_channels, time_embed_dim); self.act = nn.SiLU(); self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim)
    def forward(self, x): return self.linear_2(self.act(self.linear_1(x)))


class Attention(nn.Module):
    def __init__(self, query_dim, heads, dim_head, dropout, bias, cross_attention_dim, upcast_attention, out_bias):
        super().__init__(); assert not upcast_attention; self.heads = heads; d = heads * dim_head; c = cross_attention_dim or query_dim
        self.to_q, self.to_k, self.to_v = nn.Linear(query_dim, d, bias=bias), nn.Linear(c, d, bias=bias), nn.Linear(c, d, bias=bias)
        self.to_out = nn.ModuleList([nn.Linear(d, query_dim, bias=out_bias), nn.Dropout(dropout)])
    def forward(self, x, encoder_hidden_states=None, attention_mask=None):
        c = x if encoder_hidden_states is None else encoder_hidden_states; B = x.shape[0]
        q, k, v = (f(z).view(B, -1, self.heads, f.out_features // self.heads).transpose(1, 2) for f, z in ((self.to_q, x), (self.to_k, c), (self.to_v, c)))
        if attention_mask is not None: assert attention_mask.dtype == torch.bool and attention_mask.shape == c.shape[:2]; attention_mask = attention_mask[:, None, None]      # True = may look at this token
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask).transpose(1, 2).reshape(B, -1, self.to_q.out_features)
        return self.to_out[1](self.to_out[0](y))


class GELU(nn.Module):
    def __init__(self, a, b, bias): super().__init__(); self.proj = nn.Linear(a, b, bias=bias)
    def forward(self, x): return F.gelu(self.proj(x), approximate="tanh")


class FeedForward(nn.Module):
    def __init__(self, dim, dropout, activation_fn, final_dropout, inner_dim, bias):
        super().__init__(); assert activation_fn == "gelu-approximate"; d = inner_dim or 4 * dim
        self.net = nn.ModuleList([GELU(dim, d, bias), nn.Dropout(dropout), nn.Linear(d, dim, bias=bias)] + [nn.Dropout(dropout)] * bool(final_dropout))
    def forward(self, x):
        for f in self.net: x = f(x)
        return x


def keep_config(init):
    """what register_to_config does: self.config holds every argument, defaults included, before the body runs"""
    s = inspect.signature(init)
    @functools.wraps(init)
    def f(self, *a, **k):
        b = s.bind(self, *a, **k); b.apply_defaults(); v = dict(b.arguments); v.pop("self"); object.__setattr__(self, "config", types.SimpleNamespace(**v)); init(self, *a, **k)
    return f


def install():
    from lerobot.policies.groot import groot_n1_7 as G
    from lerobot.policies.groot.action_head import cross_attention_dit as D
    if getattr(D, "_parts", False): return
    assert D.Attention is None, "diffusers is installed: use it instead of these parts"
    for c in (Timesteps, TimestepEmbedding, Attention, FeedForward): setattr(D, c.__name__, c)
    for c in (D.DiT, D.SelfAttentionTransformer): c.__init__ = keep_config(c.__init__)
    for m in (D, G):
        need = m.require_package; m.require_package = lambda name, *a, _n=need, **k: None if name in ("diffusers", "dm-tree") else _n(name, *a, **k)
    D._parts = True
