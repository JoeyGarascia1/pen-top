"""PenTop v4 network: length-aware convolutions, optional BiLSTM or attention tail, intermediate CTC.

Differences from model.py (v3):
  * Every layer knows the true line length: padding is held at zero and squeeze-and-excitation averages real
    frames only, so a line gives the same output however it is padded. norm="bn" keeps the few zero frames of a
    bucketed batch in the training statistics (cheap); norm="mbn" removes them too.
  * Parameter names of the convolution stack match v3, so v3 checkpoints load (warm_start).
  * tail="lstm" or "attn" adds whole-line context after the convolutions.
  * An extra CTC head half way up is used only in training.
"""
from dataclasses import asdict, dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import NUM_CLASSES

# (kernel, dilation, dropout), identical to the 12-block schedule in model.py
SCHEDULE = [(7, 1, .10), (9, 1, .10), (9, 2, .12), (9, 4, .12), (9, 8, .14), (9, 1, .14),
            (9, 2, .14), (9, 4, .14), (9, 8, .15), (9, 2, .15), (7, 1, .16), (5, 1, .16)]


@dataclass
class ConfigV4:
    in_features: int = 11
    num_classes: int = NUM_CLASSES
    hidden: int = 288
    blocks: int = 12
    norm: str = "bn"          # bn | mbn | in | ln (per-frame LayerNorm — padding-invariant & FT-safe!)
    masked: bool = True       # False reproduces v3: statistics include the zero padding
    tail: str = "none"        # none | lstm | attn
    tail_layers: int = 2
    tail_dim: int = 224       # LSTM units per direction; attention uses `hidden`
    heads: int = 4
    inter_ctc: int | tuple | list = 6  # block index (int) or list of taps (e.g. [4, 8]) for inter/SC-CTC
    sc_ctc: bool = False      # Self-Conditioned Intermediate CTC: projects softmax(inter) back into trunk
    rope: bool = False        # 1D Rotary Positional Embeddings in AttentionLayer (static opset-17 ONNX)
    swiglu: bool = False      # SwiGLU FFN in AttentionLayer
    interleave_attn: tuple | list = () # optional mid-trunk block indices (e.g. [6]) to insert AttentionLayer
    dropout_scale: float = 1.0


class ChannelLayerNorm(nn.Module):
    """Per-frame LayerNorm across channels (B, C, T). 100% length/padding invariant & safe for unfrozen FT."""

    def __init__(self, ch, eps=1e-5):
        super().__init__()
        self.ch = int(ch)
        self.weight = nn.Parameter(torch.ones(self.ch))
        self.bias = nn.Parameter(torch.zeros(self.ch))
        self.eps = eps

    def forward(self, x, mask=None):
        h = F.layer_norm(x.transpose(1, 2), (self.ch,), self.weight, self.bias, self.eps).transpose(1, 2)
        return h if mask is None else h * mask


def make_norm(ch, kind="bn"):
    return ChannelLayerNorm(ch) if kind == "ln" else Norm(ch, kind)


class Norm(nn.BatchNorm1d):
    """BatchNorm1d (same state dict) whose training statistics can skip padded frames."""

    def __init__(self, ch, kind="bn"):
        super().__init__(ch)
        self.kind = kind

    def forward(self, x, mask=None):
        if self.kind == "in":
            if mask is None:
                mean = x.mean(-1, keepdim=True)
                var = (x - mean).pow(2).mean(-1, keepdim=True)
            else:
                n = mask.sum(-1, keepdim=True).clamp(min=1.0)
                mean = (x * mask).sum(-1, keepdim=True) / n
                var = ((x - mean).pow(2) * mask).sum(-1, keepdim=True) / n
        elif self.kind == "bn" or not self.training or mask is None:
            return super().forward(x)
        else:
            return self.masked_batch_norm(x, mask)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight[None, :, None] + self.bias[None, :, None]


    def masked_batch_norm(self, x, mask):
        """Exact valid-frame statistics from the fast built-in kernel. Padded frames are zero, so the mean and
        variance over all frames plus the filled fraction give those over valid frames. (Written out with sums
        this was 2.3x slower per training step on MPS.) The correction itself carries no gradient."""
        rm, rv = torch.zeros_like(self.running_mean), torch.ones_like(self.running_var)
        z = F.batch_norm(x * mask, rm, rv, None, None, True, 1.0, self.eps)
        with torch.no_grad():
            N = x.shape[0] * x.shape[2]
            fill = mask.sum().clamp(min=1.0).float() / N
            vb = rv * (N - 1) / N
            mean = rm / fill
            var = ((vb + rm * rm) / fill - mean * mean).clamp(min=0.0)
            self.running_mean.lerp_(mean, self.momentum)
            self.running_var.lerp_(var, self.momentum)
            self.num_batches_tracked += 1
            r = torch.rsqrt(var + self.eps)
            scale, shift = torch.sqrt(vb + self.eps) * r, (rm - mean) * r
        return z * (scale * self.weight)[None, :, None] + (shift * self.weight + self.bias)[None, :, None]


class SqueezeExcite(nn.Module):
    def __init__(self, ch, reduction=8):
        super().__init__()
        mid = max(16, ch // reduction)
        self.fc1 = nn.Conv1d(ch, mid, 1)
        self.fc2 = nn.Conv1d(mid, ch, 1)

    def forward(self, x, mask=None):
        if mask is None:
            s = x.mean(-1, keepdim=True)
        else:
            s = (x * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp(min=1.0)
        return x * torch.sigmoid(self.fc2(F.gelu(self.fc1(s))))


def keep(x, mask):
    return x if mask is None else x * mask


class ConvBlock(nn.Module):
    def __init__(self, ch, k, dil, drop, norm):
        super().__init__()
        self.dw1 = nn.Conv1d(ch, ch, k, padding=(k // 2) * dil, dilation=dil, groups=ch, bias=False)
        self.pw1 = nn.Conv1d(ch, ch * 2, 1, bias=False)
        self.bn1 = make_norm(ch * 2, norm)
        self.dw2 = nn.Conv1d(ch, ch, 5, padding=2, groups=ch, bias=False)
        self.pw2 = nn.Conv1d(ch, ch, 1, bias=False)
        self.bn2 = make_norm(ch, norm)
        self.se = SqueezeExcite(ch)
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask=None):
        h = keep(F.glu(self.bn1(self.pw1(self.dw1(x)), mask), dim=1), mask)
        h = self.bn2(self.pw2(self.dw2(h)), mask)
        h = keep(self.drop(self.se(h, mask)), mask)
        return F.gelu(x + h)


class BiLSTMLayer(nn.Module):
    """Two one-way LSTMs. The backward one reads each line from its true end, not from the padding."""

    def __init__(self, dim_in, units, drop):
        super().__init__()
        self.fwd = nn.LSTM(dim_in, units, batch_first=True)
        self.bwd = nn.LSTM(dim_in, units, batch_first=True)
        self.proj = nn.Linear(units * 2, dim_in)
        self.norm = nn.LayerNorm(dim_in)
        self.drop = nn.Dropout(drop)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)    # starts as "do nothing": safe on warm starts

    def forward(self, x, mask=None):              # x: (B, T, C), mask: (B, T)
        h = self.norm(x)
        if mask is None:
            a, b = self.fwd(h)[0], torch.flip(self.bwd(torch.flip(h, [1]))[0], [1])
        else:
            T = x.shape[1]
            n = mask.sum(1, keepdim=True).long()
            t = torch.arange(T, device=x.device).unsqueeze(0)
            idx = torch.where(t < n, n - 1 - t, t).unsqueeze(-1)     # reverses the valid part only
            r = torch.gather(h, 1, idx.expand(-1, -1, h.shape[2]))
            b = self.bwd(r)[0]
            a, b = self.fwd(h)[0], torch.gather(b, 1, idx.expand(-1, -1, b.shape[2]))
        out = x + self.drop(self.proj(torch.cat([a, b], -1)))
        return out if mask is None else out * mask.unsqueeze(-1)


class AttentionLayer(nn.Module):
    """Pre-norm self-attention with optional 1D RoPE and SwiGLU FFN (ONNX opset-17 clean)."""

    def __init__(self, dim, heads, drop, rope=False, swiglu=False, max_len=1024):
        super().__init__()
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.rope_half = self.head_dim // 2
        self.rope = rope
        self.swiglu = swiglu
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, dim * 3), nn.Linear(dim, dim)
        ff_in = dim * 4 if swiglu else dim * 2
        self.ff1, self.ff2 = nn.Linear(dim, ff_in), nn.Linear(dim * 2, dim)
        self.drop = nn.Dropout(drop)
        for m in (self.out, self.ff2):                                      # starts as "do nothing"
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        if rope:
            inv = 1.0 / (10000.0 ** (torch.arange(0, self.rope_half, dtype=torch.float32) / max(1, self.rope_half)))
            pos = torch.arange(max_len, dtype=torch.float32)
            ang = torch.outer(pos, inv)
            self.register_buffer("rope_cos", ang.cos()[None, None, :, :], persistent=False)
            self.register_buffer("rope_sin", ang.sin()[None, None, :, :], persistent=False)

    def _apply_rope(self, x):
        T = x.shape[2]
        half = self.rope_half
        cos = self.rope_cos[:, :, :T, :].to(x.dtype)
        sin = self.rope_sin[:, :, :T, :].to(x.dtype)
        x1, x2 = x[..., :half], x[..., half:half * 2]
        rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        if half * 2 < self.head_dim:
            return torch.cat([rot, x[..., half * 2:]], dim=-1)
        return rot

    def forward(self, x, mask=None):
        B, T, C = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, T, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        if self.rope:
            q, k = self._apply_rope(q), self._apply_rope(k)
        w = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(self.head_dim))
        if mask is not None:
            w = w + (1.0 - mask[:, None, None, :]) * -1e4
        x = x + self.drop(self.out((self.drop(w.softmax(-1)) @ v).transpose(1, 2).reshape(B, T, C)))
        fh = self.ff1(self.n2(x))
        if self.swiglu:
            g, u = fh.chunk(2, dim=-1)
            fh = F.silu(g) * u
        else:
            fh = F.gelu(fh)
        x = x + self.drop(self.ff2(fh))
        return x if mask is None else x * mask.unsqueeze(-1)


class PenTopV4(nn.Module):
    def __init__(self, cfg: ConfigV4 | dict | None = None):
        super().__init__()
        cfg = ConfigV4(**cfg) if isinstance(cfg, dict) else (cfg or ConfigV4())
        self.cfg, h = cfg, cfg.hidden
        self.stem = nn.ModuleList([
            nn.Conv1d(cfg.in_features, 128, 5, padding=2, bias=False), make_norm(128, cfg.norm), nn.GELU(),
            nn.Conv1d(128, h, 5, stride=2, padding=2, bias=False), make_norm(h, cfg.norm), nn.GELU()])
        ds = cfg.dropout_scale
        self.blocks = nn.ModuleList([ConvBlock(h, k, d, p * ds, cfg.norm) for k, d, p in SCHEDULE[:cfg.blocks]])
        mk_attn = lambda: AttentionLayer(h, cfg.heads, .12 * ds, rope=cfg.rope, swiglu=cfg.swiglu)
        layer = {"none": None, "lstm": lambda: BiLSTMLayer(h, cfg.tail_dim, .15 * ds), "attn": mk_attn}[cfg.tail]
        self.tail = nn.ModuleList([layer() for _ in range(cfg.tail_layers)] if layer else [])
        il_taps = tuple(int(k) for k in (cfg.interleave_attn or ()))
        self.interleave_taps = set(il_taps)
        self.interleave_layers = nn.ModuleDict({str(k): mk_attn() for k in il_taps}) if il_taps else None
        self.head_proj = nn.ModuleList([nn.Conv1d(h, h, 1, bias=False), make_norm(h, cfg.norm), nn.GELU(), nn.Dropout(.18 * ds)])
        self.ctc_head = nn.Conv1d(h, cfg.num_classes, 1)
        self.pen_head = nn.Conv1d(h, 1, 1)

        # Intermediate CTC / Self-Conditioned CTC (SC-CTC): keep exact single `inter_head` attr for v4 compat!
        if isinstance(cfg.inter_ctc, (list, tuple)):
            self.inter_taps = tuple(int(k) for k in cfg.inter_ctc if int(k) > 0)
        elif cfg.inter_ctc:
            self.inter_taps = (int(cfg.inter_ctc),)
        else:
            self.inter_taps = ()
        if not cfg.sc_ctc and len(self.inter_taps) == 1:
            self.inter_head = nn.Conv1d(h, cfg.num_classes, 1)
            self.inter_heads = None
            self.sc_projs = None
        else:
            self.inter_head = None
            self.inter_heads = nn.ModuleDict({str(k): nn.Conv1d(h, cfg.num_classes, 1) for k in self.inter_taps}) if self.inter_taps else None
            if cfg.sc_ctc and self.inter_taps:
                projs = {}
                for k in self.inter_taps:
                    p = nn.Conv1d(cfg.num_classes, h, 1)
                    nn.init.zeros_(p.weight); nn.init.zeros_(p.bias)
                    projs[str(k)] = p
                self.sc_projs = nn.ModuleDict(projs)
            else:
                self.sc_projs = None

    def forward(self, x, lengths=None, return_inter=False):
        """x (B, T, F) -> log_probs (B, (T+1)//2, classes), pen logits (B, (T+1)//2)[, middle log_probs]."""
        m = m2 = None
        if lengths is not None and self.cfg.masked:
            m = (torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]).to(x.dtype)[:, None]
            m2 = m[:, :, ::2]
        return self.run(x, m, m2, return_inter)

    def run(self, x, m, m2, return_inter=False):
        s = self.stem
        h = keep(s[2](s[1](s[0](keep(x.transpose(1, 2), m)), m)), m)
        h = keep(s[5](s[4](s[3](h), m2)), m2)
        inters = []
        for i, b in enumerate(self.blocks, 1):
            h = b(h, m2)
            if i in self.inter_taps:
                if self.inter_head is not None:
                    if return_inter:
                        inters.append(F.log_softmax(self.inter_head(h).transpose(1, 2).float(), -1))
                elif self.inter_heads is not None:
                    lg = self.inter_heads[str(i)](h)
                    if return_inter:
                        inters.append(F.log_softmax(lg.transpose(1, 2).float(), -1))
                    if self.sc_projs is not None:
                        h = h + keep(self.sc_projs[str(i)](F.softmax(lg, dim=1)), m2)
            if self.interleave_layers is not None and i in self.interleave_taps:
                tm = None if m2 is None else m2[:, 0]
                h = self.interleave_layers[str(i)](h.transpose(1, 2), tm).transpose(1, 2)
        if len(self.tail):
            t, tm = h.transpose(1, 2), None if m2 is None else m2[:, 0]
            for layer in self.tail:
                t = layer(t, tm)
            h = t.transpose(1, 2)
        p = self.head_proj
        h = p[3](p[2](p[1](p[0](h), m2)))
        lp = F.log_softmax(self.ctc_head(h).transpose(1, 2).float(), -1)
        pen = self.pen_head(h).squeeze(1).float()
        if not return_inter:
            return lp, pen
        inter_out = None if not inters else (inters[0] if len(inters) == 1 else inters)
        return lp, pen, inter_out


class ExportV4(nn.Module):
    """Browser graph: same inputs and outputs as v3. It finds the line's end by itself, because padding
    is all zeros, so js/neural-worker.js works unchanged and any padSteps gives the same answer."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, features):
        used = (features.abs().amax(-1) > 0).to(features.dtype)
        tail_sum = torch.flip(torch.cumsum(torch.flip(used, [1]), 1), [1])
        m = (tail_sum > 0).to(features.dtype)[:, None] if self.net.cfg.masked else None
        lp, pen = self.net.run(features, m, None if m is None else m[:, :, ::2])
        return lp, torch.sigmoid(pen)


def warm_start(net: PenTopV4, state: dict) -> int:
    """Copy every tensor that matches by name and shape. Extra input channels start near zero."""
    own, n = net.state_dict(), 0
    for k, v in state.items():
        if k not in own:
            continue
        if own[k].shape == v.shape:
            own[k] = v.clone(); n += 1
        elif k == "stem.0.weight" and own[k].shape[1] > v.shape[1]:
            w = torch.randn_like(own[k]) * 0.015
            w[:, :v.shape[1]] = v
            own[k] = w; n += 1
    net.load_state_dict(own)
    return n


def save_dict(net, **extra):
    return {"model_state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "config": asdict(net.cfg), "in_features": net.cfg.in_features, "version": "v4", **extra}


if __name__ == "__main__":
    from model import PenTopCTCNet
    torch.manual_seed(0)
    for tail in ("none", "lstm", "attn"):
        net = PenTopV4(ConfigV4(tail=tail)).eval()
        x = torch.randn(2, 200, 11); x[1, 121:] = 0; L = torch.tensor([200, 121])
        with torch.no_grad():
            a = net(x, L)[0][1, :61]
            b = net(x[1:, :121])[0][0]
            c = ExportV4(net)(F.pad(x[1:, :121], (0, 0, 0, 167)))[0][0, :61]
        print(f"{tail:5s} params={sum(p.numel() for p in net.parameters())/1e6:.2f}M "
              f"padded-vs-alone max diff={float((a-b).abs().max()):.1e}, export mask={float((c-b).abs().max()):.1e}")
    old = PenTopCTCNet(in_features=11, hidden=288, num_blocks=12).eval()
    new = PenTopV4(ConfigV4(masked=False)).eval()
    print("warm start tensors", warm_start(new, old.state_dict()), "of", len(old.state_dict()))
    x = torch.randn(1, 288, 11)
    with torch.no_grad():
        print("same function as v3 when unmasked: max diff", float((old(x)[0] - new(x)[0]).abs().max()))
