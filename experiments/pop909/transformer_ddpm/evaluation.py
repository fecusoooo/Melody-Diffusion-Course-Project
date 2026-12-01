"""Fixed-panel, song-macro reconstruction evaluation for the POP909 DDPM."""

from collections import defaultdict
import hashlib
import json
import math
from statistics import fmean

import torch

from tools.melody_format import HOLD
from .model import VOCAB, decode_batch, pack


def _seed(seed, split, purpose, *keys):
    """Separate stable streams; unlike hash(), this rank is process-independent."""
    key = json.dumps([seed, split, purpose, *keys], separators=(',', ':')).encode('ascii')
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') >> 1


def _panel(rows, groups, seed):
    by_group = defaultdict(list)
    split = None
    available = 0
    for row in rows:
        name = row['split']
        if name not in ('validation', 'test') or (split is not None and name != split):
            raise ValueError('evaluate requires one held-out split: validation or test, never train or a mixture')
        split = name
        by_group[row['group_id']].append(row)
        available += 1
    if not by_group:
        raise ValueError('cannot evaluate an empty split')

    chosen = by_group.keys()
    if groups:
        chosen = sorted(chosen, key=lambda gid: (_seed(seed, split, 'group', gid), gid))[:groups]
    selected = {}
    for gid in sorted(chosen):
        windows = by_group[gid]
        if groups:
            def rank(row):
                sid = row['sample_id']
                return _seed(seed, split, 'window', gid, sid), sid
            selected[gid] = [min(windows, key=rank)]
        else:
            selected[gid] = sorted(windows, key=lambda row: row['sample_id'])
    provenance = {
        'mode': 'one_window_per_group' if groups else 'all_windows',
        'requested_groups': groups,
        'available_group_count': len(by_group),
        'available_sample_count': available,
        'sample_ids_by_group': {gid: [r['sample_id'] for r in window] for gid, window in selected.items()},
    }
    return split, selected, provenance


def _counts(decoded, reference, valid, onsets):
    """Per-window sufficient statistics; an incorrect/missed true pitch never gets credit."""
    match = decoded == reference
    predicted = valid & (decoded < HOLD)
    return torch.stack(((valid & match).sum(1), predicted.sum(1),
                        (onsets & predicted).sum(1), (onsets & match).sum(1)), dim=1)


def _macro_ratio(numerator, denominator):
    defined = denominator > 0
    count = int(defined.sum())
    if not count:
        return None, 0
    return (numerator[defined].double() / denominator[defined]).mean().item(), count


def _macro_metrics(counts, tokens, onsets):
    correct, predicted, hits, pitches = counts.unbind(dim=1)
    f1, f1_groups = _macro_ratio(2 * hits, predicted + onsets)
    pitch, pitch_groups = _macro_ratio(pitches, onsets)
    return {
        'token_accuracy': (correct.double() / tokens).mean().item(),
        'onset_f1': f1,
        'onset_f1_defined_groups': f1_groups,
        'pitch_accuracy_at_true_onsets': pitch,
        'pitch_accuracy_defined_groups': pitch_groups,
    }


class _Level:
    """Only RNGs and small CPU totals survive from one batch to the next."""

    def __init__(self, step, seed, split, group_count, device):
        self.step = step
        self.forward_rng = torch.Generator(device=device).manual_seed(_seed(seed, split, 'forward', step))
        self.reverse_rng = torch.Generator(device=device).manual_seed(_seed(seed, split, 'reverse', step))
        self.squared_error = torch.zeros(group_count, dtype=torch.float64, device='cpu')
        self.noisy = torch.zeros((group_count, 4), dtype=torch.int64, device='cpu')
        self.reconstructed = torch.zeros_like(self.noisy)

    def add_batch(self, model, ddpm, clean, cond, reference, onsets, group_indices):
        valid = cond[0]
        t = torch.full((len(clean),), self.step, dtype=torch.long, device=clean.device)
        x, eps = ddpm.perturb(clean, t, valid, generator=self.forward_rng) if self.step else (clean, None)
        noisy_tokens = decode_batch(x, valid)
        noisy_counts = _counts(noisy_tokens, reference, valid, onsets)

        # The first prediction in the reverse chain is exactly the prediction at
        # the forward-perturbed x_t. Score it there rather than run the model twice.
        error = None

        def predict(state, times, *condition):
            nonlocal error
            prediction = model(state, times, *condition)
            if error is None:
                residual = (prediction - eps).square().masked_fill_(~valid[..., None], 0)
                error = residual.sum(dim=(1, 2))
            return prediction

        restored = ddpm.reverse(predict, x, self.step, cond, generator=self.reverse_rng)
        if self.step:
            reconstructed_counts = _counts(decode_batch(restored, valid), reference, valid, onsets)
            self.squared_error.index_add_(0, group_indices, error.to(device='cpu', dtype=torch.float64))
        else:
            # At t=0 no noise was added, so there is no identifiable epsilon target.
            reconstructed_counts = noisy_counts
        self.noisy.index_add_(0, group_indices, noisy_counts.cpu())
        self.reconstructed.index_add_(0, group_indices, reconstructed_counts.cpu())

    def report(self, tokens, onsets):
        noise_mse = (self.squared_error / (tokens * VOCAB)).mean().item() if self.step else None
        if noise_mse is not None and not math.isfinite(noise_mse):
            raise ValueError(f'non-finite noise MSE at t={self.step}')
        return {
            'forward_seed': self.forward_rng.initial_seed(),
            'reverse_seed': self.reverse_rng.initial_seed(),
            'noise_mse': noise_mse,
            'noisy': _macro_metrics(self.noisy, tokens, onsets),
            'reconstructed': _macro_metrics(self.reconstructed, tokens, onsets),
        }


@torch.inference_mode()
def evaluate(model, ddpm, rows, *, device, noise_steps, groups, seed, batch_size):
    """Score one validated held-out split, replayable at the same device/batch size.

    Positive groups takes one window per selected group (capped at available
    groups); zero takes every window. Pool positions within group, then average
    over groups for which the metric is defined. Weight noise levels equally.
    """
    if type(groups) is not int or groups < 0 or type(batch_size) is not int or batch_size < 1:
        raise ValueError('groups must be a nonnegative integer and batch_size a positive integer')
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    steps = (noise_steps,) if isinstance(noise_steps, int) else tuple(noise_steps)
    if not steps or any(type(t) is not int or not 0 <= t <= ddpm.steps for t in steps):
        raise ValueError(f'noise_steps must contain integers in [0, {ddpm.steps}]')
    if len(set(steps)) != len(steps):
        raise ValueError('noise_steps must be distinct')

    split, selected, provenance = _panel(rows, groups, seed)
    indices = {gid: i for i, gid in enumerate(selected)}
    panel = [r for windows in selected.values() for r in windows]
    tokens = torch.tensor([sum(r['valid_steps'] for r in windows) for windows in selected.values()],
                          dtype=torch.int64, device='cpu')
    onsets = torch.tensor([sum(token < HOLD for r in windows for token in r['tokens'][:r['valid_steps']])
                           for windows in selected.values()], dtype=torch.int64, device='cpu')
    if not onsets.any():
        raise ValueError('selection_score is undefined: no true onsets in the evaluation panel')
    levels = [_Level(t, seed, split, len(selected), device) for t in steps]

    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        for start in range(0, len(panel), batch_size):
            batch = panel[start:start + batch_size]
            group_indices = torch.tensor([indices[r['group_id']] for r in batch], dtype=torch.long, device='cpu')
            clean, cond = pack(batch, device)
            reference = clean.argmax(dim=-1)  # inverse one-hot; padded positions always excluded
            true_onsets = cond[0] & (reference < HOLD)
            for level in levels:
                level.add_batch(model, ddpm, clean, cond, reference, true_onsets, group_indices)
    finally:
        # Restore even when a bad trajectory raises, including deliberately frozen submodules.
        for module, training in modes:
            if module.training != training:
                module.train(training)

    by_step = {str(level.step): level.report(tokens, onsets) for level in levels}
    pitch = 'pitch_accuracy_at_true_onsets'
    return {
        'split': split,
        'seed': seed,
        'batch_size': batch_size,
        'panel': provenance,
        'sample_count': len(panel),
        'group_count': len(selected),
        'valid_token_count': int(tokens.sum()),
        'true_onset_count': int(onsets.sum()),
        'by_noise_step': by_step,
        'noisy_selection_score': fmean(m['noisy'][pitch] for m in by_step.values()),
        'selection_score': fmean(m['reconstructed'][pitch] for m in by_step.values()),
    }
