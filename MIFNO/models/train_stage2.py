"""Step 4: train the stage-2 Green-basis residual (v3_stage2.Stage2Green) on point forces.

Stage 1 is frozen, so the honest reference is stage 1's OWN validation loss on the same loader -- it is a
constant and is measured once, before the first epoch, and printed next to every epoch's bundle loss. The
bundle starts at exactly stage 1 (zero-initialised stage-2 Q heads), so epoch 1 must come out at stage 1's
number and anything below it is the residual actually helping.

Loss, scaling, dataset and STF output layer are the v3final-nd recipe, unchanged: the point of the experiment
is the second stage, not a new objective.

usage: python train_stage2.py --s1_arch A.json --s1_ckpt C.pt --dir_train DIR --dir_val DIR [--tail 256] ...
"""
import argparse, json, math, os, time

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataloaders import GeologyTracesSourceDatasetND
from losses_nd import objective, rel_global
from nd_io import load_nd
from v3_ops import OutputLayer
from v3_stage2 import Stage2Green, build_stage2, FORCE_SLICE, MOMENT_SLICE

p = argparse.ArgumentParser()
p.add_argument('--s1_arch', required=True)
p.add_argument('--s1_ckpt', required=True)
p.add_argument('--dir_train', nargs='+', required=True)
p.add_argument('--dir_val', nargs='+', required=True)
p.add_argument('--tag', default='s4force')
p.add_argument('--basis', default='force', choices=['force', 'moment'])
p.add_argument('--tail', type=int, default=256, help='stage-2 third-axis tail (TAIL256); 0 = same as stage 1')
p.add_argument('--dv', type=int, default=0, help='stage-2 width; 0 = same as stage 1')
p.add_argument('--epochs', type=int, default=60)
p.add_argument('--bs', type=int, default=8)
p.add_argument('--lr', type=float, default=4e-4)
p.add_argument('--n_train', type=int, default=0)
p.add_argument('--n_val', type=int, default=0)
p.add_argument('--decim', type=int, default=2, help='stored dt 0.01 -> 0.02 (the training step), as v3final-nd')
p.add_argument('--T_stored', type=int, default=1000)
p.add_argument('--grad_ckpt', action='store_true')
p.add_argument('--workers', type=int, default=8)
p.add_argument('--out_dir', default='../logs')
p.add_argument('--max_minutes', type=float, default=0., help='stop cleanly before the slot ends (0 = never)')
p.add_argument('--resume', action='store_true', help='continue from the last resumable checkpoint of this tag')
a = p.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)

A = json.load(open(a.s1_arch))
sc = A['scaling']
c_ref, c_ref_F = float(sc['c_ref']), float(sc.get('c_ref_F') or 1.0)
STF, FMAX = A['architecture'].get('stf layer') or '', float(A['architecture'].get('fmax') or 5.0)
W_LOSS = dict(w_global=1., w_trace=0.5, w_dt=0.5, w_stft=0.25, w_band=1.0, w_agc=0.5)   # v3final-nd

# ------------------------------------------------------------------------------------------------ data
ds = lambda d, n, aug: GeologyTracesSourceDatasetND(d, T_out=a.T_stored, N=(n or None), c_ref=c_ref,
                                                    c_ref_F=c_ref_F, source_basis=True, augment=aug)
train_ds, val_ds = ds(a.dir_train, a.n_train, True), ds(a.dir_val, a.n_val, False)
dl = lambda d, sh: DataLoader(d, batch_size=a.bs, shuffle=sh, num_workers=a.workers, pin_memory=True,
                              drop_last=sh, persistent_workers=a.workers > 0)
train_dl, val_dl = dl(train_ds, True), dl(val_ds, False)
print(f'{len(train_ds)} training and {len(val_ds)} validation samples, batch {a.bs}', flush=True)

# ------------------------------------------------------------------------------------------------ model
s1, _ = load_nd(a.s1_ckpt, a.s1_arch, dev)
s2, ar2 = build_stage2(a.s1_arch, tail=(a.tail or None), dv=(a.dv or None))
s2.grad_ckpt = bool(a.grad_ckpt)
net = Stage2Green(s1, s2.to(dev), basis_slice=FORCE_SLICE if a.basis == 'force' else MOMENT_SLICE).to(dev)
out_layer = OutputLayer(fmax=FMAX)
n_tr = sum(q.numel() for q in net.trainable_parameters())
print(f'stage 2: tail {int(s2.list_D3[-1])}, dv {s2.width}, {n_tr / 1e6:.2f} M trainable; inject after layer '
      f'{net.inject_at} (D3 {net.n_inject}), skip at {net.skip_at} (D3 {net.n_skip}); basis slice '
      f'{(net.b0, net.b1)}; grad_ckpt {s2.grad_ckpt}', flush=True)

opt = torch.optim.AdamW(net.trainable_parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda e: (e + 1) / 2 if e < 1 else 0.5 * (1 + math.cos(math.pi * min(1., (e - 1) / max(1, a.epochs - 1)))))


def forward(batch, stage1_only=False):
    ''' -> (pred, target, dt_hat, scales); the STF convolution and the decimation follow train.py exactly '''
    x = batch[0].to(dev, non_blocking=True)
    u = tuple(batch[i].to(dev, non_blocking=True)[:, :, :, ::a.decim, :] for i in (1, 2, 3))
    s, cond = batch[4].to(dev), batch[6].to(dev)
    Ll, dth = batch[7].to(dev), batch[8].to(dev) * a.decim
    T_out = u[0].shape[3]
    out = (net.stage1(x, s, cond, Ll, dth, T_out=T_out) if stage1_only
           else net(x, s, cond, Ll, dth, T_out=T_out))
    if STF:
        dt_s = float(dth[0]) / FMAX
        out = tuple(out_layer(o[..., 0], STF, dt_s)[..., None] for o in out)
    return out, u, float(dth[0]), (batch[9].to(dev) if len(batch) > 9 else None)


@torch.no_grad()
def validate(stage1_only=False):
    net.eval()
    tot, n = 0., 0
    for batch in val_dl:
        out, u, _, _ = forward(batch, stage1_only)
        tot += sum(float(rel_global(o, t)) for o, t in zip(out, u)) * u[0].shape[0]
        n += u[0].shape[0]
    return tot / max(n, 1)


# ------------------------------------------------------------------------------------------------ run
t0 = time.time()
tag = f'{a.tag}-tail{int(s2.list_D3[-1])}-dv{s2.width}'
RES = f'{a.out_dir}/models/resume-stage2-{tag}.pt'
ep0, best = 0, float('inf')
hist = None
if a.resume and os.path.exists(RES):
    ck = torch.load(RES, map_location=dev)
    net.load_state_dict(ck['model'], strict=False)      # strict=False: stage1.* is not stored
    opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
    ep0, best, hist = ck['epoch'], ck['best'], ck['hist']
    print(f'resumed at epoch {ep0} (best val {best:.4f})', flush=True)
base = hist['stage1_val'] if hist else validate(stage1_only=True)
print(f'stage 1 alone on the validation set: rel_L1 {base:.4f}   (the bar the bundle has to beat)', flush=True)
if hist is None:
    hist = {'val': [], 'train': [], 'terms': [], 'skipped': [], 'grad': [], 'stage1_val': base}
os.makedirs(f'{a.out_dir}/loss', exist_ok=True); os.makedirs(f'{a.out_dir}/models', exist_ok=True)
json.dump({'architecture': ar2, 'scaling': sc, 'stage2': {'basis_slice': [net.b0, net.b1],
           'inject_at': net.inject_at, 'skip_at': net.skip_at, 'stage1_ckpt': os.path.abspath(a.s1_ckpt)}},
          open(f'{a.out_dir}/models/architecture-stage2-{tag}.json', 'w'), indent=1)

for ep in range(ep0, a.epochs):
    net.train()
    run, nb, skipped, gmin, gmax = 0., 0, 0, float('inf'), 0.
    acc = {}
    for batch in train_dl:
        out, u, dth, scales = forward(batch)
        loss, terms = objective(out, u, dt_hat=dth, scales=scales, **W_LOSS)
        if not torch.isfinite(loss):
            skipped += 1
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g = float(torch.nn.utils.clip_grad_norm_(net.trainable_parameters(), 1.0))
        if not math.isfinite(g):
            skipped += 1
            opt.zero_grad(set_to_none=True)
            continue
        gmin, gmax = min(gmin, g), max(gmax, g)
        opt.step()
        run += float(loss); nb += 1
        for k, v in terms.items():
            acc[k] = acc.get(k, 0.) + (float(v) if torch.is_tensor(v) else v)
    sched.step()
    val = validate()
    hist['val'].append(val); hist['train'].append(run / max(nb, 1)); hist['skipped'].append(skipped)
    hist['grad'].append([gmin if math.isfinite(gmin) else None, gmax])
    hist['terms'].append({k: v / max(nb, 1) for k, v in acc.items()})
    tt = hist['terms'][-1]
    print(f'[epoch {ep + 1}/{a.epochs}] lr {opt.param_groups[0]["lr"]:.3e}  train {hist["train"][-1]:.4f}  '
          f'val {val:.4f}  (stage 1 {base:.4f}, delta {val - base:+.4f})  skipped {skipped}  '
          f'grad [{gmin:.3f}, {gmax:.3f}]  global {tt.get("global", 0):.3f} trace {tt.get("trace", 0):.3f} '
          f'dt {tt.get("dt", 0):.3f} stft {tt.get("stft", 0):.3f} band {tt.get("band", 0):.3f} '
          f'agc {tt.get("agc", 0):.3f}  [{(time.time() - t0) / 60:.1f} min]', flush=True)
    if val < best:
        best = val
        torch.save({k: v for k, v in net.state_dict().items() if not k.startswith('stage1.')},
                   f'{a.out_dir}/models/bestmodel-stage2-{tag}.pt')
    json.dump(hist, open(f'{a.out_dir}/loss/metrics-stage2-{tag}.json', 'w'), indent=1)
    torch.save({'model': {k: v for k, v in net.state_dict().items() if not k.startswith('stage1.')},
                'opt': opt.state_dict(), 'sched': sched.state_dict(), 'epoch': ep + 1, 'best': best,
                'hist': hist}, RES)
    if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
        print(f'stopping cleanly at the {a.max_minutes:.0f} min budget', flush=True)
        break

print(f'best val {best:.4f} against stage 1 {base:.4f}  ({best - base:+.4f})', flush=True)
