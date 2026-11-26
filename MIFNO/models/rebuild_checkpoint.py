#!/usr/bin/env python3
"""Rebuild a resumable checkpoint (latest-*.pt) from a best model and the per-epoch metrics, when the latest
checkpoint was lost (e.g. truncated by a full disk before saves were atomic).

    python rebuild_checkpoint.py LOGS NAME --epochs E [--ema] [--obj] [--check]

NAME is the run name without '-epochsE' (as in latest-NAME.pt). The best model holds the weights of the best
epoch k (EMA weights when --ema), so training restarts after epoch k with those weights as both live and EMA
weights, a fresh optimizer state, and the histories cut to k + 1 epochs; train.py fast-forwards the cosine
schedule to k + 1 (or keeps the last plateau learning rate). --obj: best epoch selected on the validation
objective (runs with auxiliary losses), else on the relative L1. --check compares the rule with an intact
latest checkpoint instead of writing one.
"""
import argparse
import json
import os

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('logs'); ap.add_argument('name')
ap.add_argument('--epochs', type=int, required=True)
ap.add_argument('--ema', action='store_true'); ap.add_argument('--obj', action='store_true')
ap.add_argument('--check', action='store_true')
a = ap.parse_args()

m = json.load(open(f'{a.logs}/loss/metrics-{a.name}.json'))
sel = np.array(m['val']['loss_objective' if a.obj else 'loss_relative'], dtype=float)
k = int(np.nanargmin(sel))
latest = f'{a.logs}/models/latest-{a.name}.pt'
if a.check:
    c = torch.load(latest, map_location='cpu', weights_only=False)
    print(f'{a.name}: rule -> epoch {k + 1}, best {sel[k]:.5f}; checkpoint best_loss {c["best_loss"]:.5f}, '
          f'last epoch {c["epoch"] + 1}, history length {len(sel)}')
    raise SystemExit
best = torch.load(f'{a.logs}/models/bestmodel-{a.name}-epochs{a.epochs}.pt', map_location='cpu', weights_only=False)
cut = lambda h: {key: (v[:k + 1] if isinstance(v, list) else v) for key, v in h.items()}
ckpt = dict(epoch=k, model=best, ema=best if a.ema else None, optimizer=None, scheduler=None,
            best_loss=float(sel[k]), train_history=cut(m['train']), val_history=cut(m['val']),
            rebuilt_from=f'bestmodel-{a.name}-epochs{a.epochs}.pt')
if os.path.exists(latest):
    os.replace(latest, latest + '.broken')
torch.save(ckpt, latest + '.tmp'); os.replace(latest + '.tmp', latest)
print(f'{a.name}: rebuilt at epoch {k + 1} of {len(sel)} recorded (best {sel[k]:.5f}) -> {latest}')
