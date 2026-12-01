"""Single-style, meter-conditioned epsilon prediction on padded POP909 melody windows."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from tools.melody_format import HOLD, METERS, PAD, REST, STEPS

VOCAB = REST + 1
METER_TO_ID = {meter: i for i, meter in enumerate(METERS)}


@dataclass(frozen=True)
class Config:
    diffusion_steps: int = 256
    width: int = 256
    heads: int = 8
    layers: int = 6
    feedforward: int = 1024
    dropout: float = 0.1


class MelodyTransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.input_proj = nn.Linear(VOCAB, d)
        self.position = nn.Embedding(STEPS, d)
        freq = torch.exp(torch.arange(0, d, 2) * (-math.log(10000) / d))
        angles = torch.arange(cfg.diffusion_steps + 1)[:, None] * freq
        self.register_buffer('time_table', torch.stack((angles.sin(), angles.cos()), -1).flatten(1), persistent=False)
        self.time_proj = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.meter = nn.Embedding(len(METER_TO_ID), d)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(
            d, cfg.heads, cfg.feedforward, cfg.dropout, activation='gelu', batch_first=True, norm_first=True,
        ) for _ in range(cfg.layers))
        self.output = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, VOCAB))

    def forward(self, x, t, valid, meter):
        condition = self.time_proj(self.time_table[t]) + self.meter(meter)
        h = self.input_proj(x) + self.position.weight + condition[:, None, :]
        padding = ~valid
        for block in self.blocks:
            h = block(h, src_key_padding_mask=padding)  # bidirectional: no causal mask
        return self.output(h) * valid[..., None]


def conditions(lengths, meters, device):
    valid = torch.arange(STEPS, device=device) < torch.tensor(lengths, device=device)[:, None]
    return valid, torch.tensor([METER_TO_ID[m] for m in meters], device=device)


def pack(rows, device):
    cond = conditions([r['valid_steps'] for r in rows], [r['meter'] for r in rows], device)
    valid = cond[0]
    ids = torch.tensor([r['tokens'] for r in rows], device=device).masked_fill(~valid, REST)
    clean = (2 * F.one_hot(ids, VOCAB).float() - 1) * valid[..., None]
    return clean, cond


class CosineDDPM:
    def __init__(self, device, steps):
        times = torch.linspace(0, 1, steps + 1, device=device)
        curve = torch.cos((times + 0.008) / 1.008 * torch.pi / 2).square()
        beta = (1 - curve[1:] / curve[:-1]).clamp(0.0001, 0.999)
        alpha = 1 - beta
        bars = alpha.cumprod(dim=0)
        abar = F.pad(bars, (1, 0), value=1.)  # t=0 is exactly the clean melody
        self.signal, self.noise = abar.sqrt(), (1 - abar).sqrt()
        prev = abar[:-1]
        self.x0_coef = beta * prev.sqrt() / (1 - bars)
        self.xt_coef = alpha.sqrt() * (1 - prev) / (1 - bars)
        self.posterior_std = (beta * (1 - prev) / (1 - bars)).sqrt()
        self.steps = steps

    def perturb(self, clean, t, valid, generator=None):
        eps = torch.randn(clean.shape, device=clean.device, generator=generator) * valid[..., None]
        return self.signal[t, None, None] * clean + self.noise[t, None, None] * eps, eps

    @torch.inference_mode()
    def reverse(self, model, x, start, cond, generator=None):
        if not 0 <= start <= self.steps:
            raise ValueError(f'noise step must be in [0, {self.steps}]')
        valid, _ = cond
        for t in range(start, 0, -1):
            step = torch.full((x.size(0),), t, device=x.device, dtype=torch.long)
            eps = model(x, step, *cond)
            x0 = ((x - self.noise[t] * eps) / self.signal[t]).clamp(-1, 1)
            if t == 1:
                x = x0
            else:
                i = t - 1
                z = torch.randn(x.shape, device=x.device, generator=generator)
                x = self.x0_coef[i] * x0 + self.xt_coef[i] * x + self.posterior_std[i] * z
            x = x * valid[..., None]
        return x


def noise_mse(model, x, t, cond, eps):
    valid = cond[0]
    errors = (model(x, t, *cond) - eps).square() * valid[..., None]
    return errors.sum() / (valid.sum() * VOCAB)


def decode_batch(scores, valid):
    """Legal argmax on [B,128,V]. A HOLD can only continue a sounding frame."""
    if not (torch.isfinite(scores).all(dim=-1) | ~valid).all():
        raise ValueError('non-finite sample')
    winner = scores.argmax(dim=-1)
    pitch_score, pitch = scores[..., :HOLD].max(dim=-1)
    fallback = torch.where(pitch_score >= scores[..., REST], pitch, REST)
    # A HOLD with a REST fallback preserves the previous sounding/silent state.
    # All other frames determine it: REST silences, while pitch or HOLD+pitch sounds.
    sets_state = (winner != HOLD) | (fallback != REST)
    position = torch.arange(1, scores.size(1) + 1, device=scores.device)
    last_set = torch.where(sets_state, position, 0).cummax(dim=1).values
    before = F.pad(last_set[:, :-1], (1, 0), value=0)
    sounding_before = F.pad(winner != REST, (1, 0), value=False).gather(1, before)
    tokens = torch.where((winner == HOLD) & ~sounding_before, fallback, winner)
    return tokens.masked_fill(~valid, PAD)


def decode(scores, length):
    valid = torch.arange(scores.size(0), device=scores.device) < length
    return decode_batch(scores[None], valid[None])[0].tolist()
