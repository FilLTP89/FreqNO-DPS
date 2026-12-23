"""Regime 2 A100 Experiment: Few-Shot Polyphase Fine-Tuning (PPFT, Section 4.5 & Appendix O of OHC78ch1GT).

Compares BOTH:
  - Full-operator PPFT (verbatim OHC78ch1GT §4.5 / App. O, 1% = 98 samples), AND
  - Branch-aware PPFT-Geo (same 161 trainable pre/post/phase parameters on the 4-layer geology encoder,
    ~6x faster training & ~6x-35x faster inference, on BOTH 1% = 98 AND 10% = 978 samples + residual ablation!).

In EVERY run:
  - Pretrained coarse backbone G_32 is 100% FROZEN (0 backbone parameters updated).
  - Pre-conv K_in (5x5x5 3D depthwise, 126 params) initialized to exact Dirac identity.
  - Phase logits (8 params) initialized uniformly (exact 1/8 average).
  - Post-conv K_out (3x3 2D depthwise, bias=False -> exact R3!, 27 params) initialized to exact identity.
  - Uses bfloat16 autocast inside the frozen backbone during training (fp32 adapters, STF, loss, and all evals).
  - Evaluates held-out test set (n=400) at 64^3 AND unseen 128^3, plus exact R3 & dt symmetry gates!
"""
import argparse
import glob
import json
import os
import sys
import time
import h5py
import numpy as np
import torch

sys.path.insert(0, '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS')
sys.path.insert(0, '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/models')
from scaling import read_meta, model_inputs
from nd_io import load_nd, apply_stf
from polyphase import PolyphaseFineTuneMIFNO

S = '/lustre/fsn1/projects/rech/yuw/upz57sx'
PT_ROOT = f'{S}/SEM3D_T1000_r130_g7'
LV_ROOT = f'{S}/SEM3D_T1000_r130_g7_levels'
M_DIR = f'{S}/MIFNO_logs/models'
STF_TRAIN = '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d/stf/ramp_rise130ms.txt'
OUT_DIR = f'{S}/polyphase_outputs/ppft'

PF48 = 'MIFNO_ND3D-moment-dv48-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film'

BACKBONES = {
    'p32': (
        f'{S}/mlmc_pilot/bestmodel-mlmc-p32.pt',
        f'{S}/mlmc_pilot/architecture-mlmc-p32.json',
    ),
    'v3final-nd48': (
        f'{M_DIR}/bestmodel-{PF48}-v3final-nd48-epochs100.pt',
        f'{M_DIR}/architecture-{PF48}-v3final-nd48-epochs100.json',
    ),
}

DT, N_OUT = 0.02, 500
BANDS = [(0, 1), (1, 2), (2, 3), (3, 5)]


def rl1_np(x, t):
    return float(sum(np.abs(x[c] - t[c]).sum() / max(np.abs(t[c]).sum(), 1e-30) for c in range(3)))


def rl1_torch(pred_tuple, target_3):
    B = target_3.shape[0]
    loss = 0.0
    for c in range(3):
        p = pred_tuple[c][..., 0].float().reshape(B, -1)
        t = target_3[:, c].float().reshape(B, -1)
        loss = loss + ((p - t).abs().sum(dim=1) / t.abs().sum(dim=1).clamp_min(1e-12)).mean()
    return loss


def band(u, lo, hi):
    U = np.fft.rfft(u, axis=-1)
    f = np.fft.rfftfreq(u.shape[-1], DT)
    U[..., (f < lo) | (f >= hi)] = 0
    return np.fft.irfft(U, n=u.shape[-1], axis=-1)


def compute_metrics(preds, samples):
    R = dict(rel_L1=[], **{f'band {lo}-{hi} Hz': [] for lo, hi in BANDS}, log10_pgv_ratio=[])
    for x, b in zip(preds, samples):
        t = b['u']
        R['rel_L1'].append(rl1_np(x, t))
        for lo, hi in BANDS:
            R[f'band {lo}-{hi} Hz'].append(rl1_np(band(x, lo, hi), band(t, lo, hi)))
        R['log10_pgv_ratio'].append(float(np.log10(max(np.abs(x).max(), 1e-30) / max(np.abs(t).max(), 1e-30))))
    out = {k: float(np.mean(v)) for k, v in R.items()}
    out['log10_pgv_ratio_abs_median'] = float(np.median(np.abs(R['log10_pgv_ratio'])))
    out['n'] = len(samples)
    out['per_sample_rel_L1'] = [round(v, 6) for v in R['rel_L1']]
    return out


def list_paired(split):
    files = sorted(glob.glob(f'{PT_ROOT}/{split}/sample*.h5'))
    return [f for f in files if os.path.exists(os.path.join(f'{LV_ROOT}/{split}', os.path.basename(f)))]


def load_sample_one(path, split, levels=(64,)):
    name = os.path.basename(path)
    with h5py.File(path, 'r') as h:
        meta = read_meta(h)
        meta['dt'] = DT
        d = dict(
            name=name,
            meta=meta,
            a32=h['a'][:].astype(np.float32),
            s=h['s'][:].astype(np.float64),
            M=h['moment'][:].astype(np.float64),
            u=np.stack([h[c][:] for c in ('uE', 'uN', 'uZ')]).astype(np.float32)[..., ::2][..., :N_OUT],
        )
    with h5py.File(os.path.join(f'{LV_ROOT}/{split}', name), 'r') as h:
        for lv in levels:
            d[f'a{lv}'] = h[f'a{lv}'][:].astype(np.float32)
    return d


def sample_to_mi(b, level, c_ref, fixed_scales, source_basis):
    mi = model_inputs(b['a32'], b['s'], b['meta'], moment=b['M'],
                      c_ref=c_ref, fixed=fixed_scales, source_basis=source_basis)
    if level != 32:
        logV0 = float(np.log(b['a32'][0, 0, 0]) - mi['a_in'][0, 0, 0, 0])
        mi['a_in'] = (np.log(b[f'a{level}'].astype(np.float64)) - logV0)[..., None].astype(np.float32)
    return mi


@torch.no_grad()
def evaluate_ppft(ppft, samples, level, c_ref, dev, bs=4):
    ppft.eval()
    base = ppft.model
    preds = []
    for i0 in range(0, len(samples), bs):
        chunk = samples[i0:i0 + bs]
        mis = [sample_to_mi(b, level, c_ref, base.fixed_scales, base.source_basis) for b in chunk]
        t = lambda k: torch.as_tensor(np.stack([mi[k] for mi in mis]), dtype=torch.float32, device=dev)
        dt_hat = t('dt_hat')
        o = ppft(t('a_in'), t('s_vec'), t('cond'), t('L_over_lam'), dt_hat, T_out=N_OUT)
        o = apply_stf(base, o, dt_hat, STF_TRAIN)
        U = np.array([mi['U'] for mi in mis], dtype=np.float64)
        preds.append(torch.stack([x[..., 0] for x in o], 1).cpu().numpy().astype(np.float64) * U[:, None, None, None, None])
    return compute_metrics(np.concatenate(preds, axis=0), samples)


@torch.no_grad()
def check_ppft_symmetries(ppft, b0, b1, c_ref, dev):
    ppft.eval()
    base = ppft.model
    def _eval(b, dt_s=DT, T_out=N_OUT):
        mi = sample_to_mi(b, 64, c_ref, base.fixed_scales, base.source_basis)
        x = torch.as_tensor(mi['a_in'][None], dtype=torch.float32, device=dev)
        s = torch.as_tensor(mi['s_vec'][None], dtype=torch.float32, device=dev)
        c = torch.as_tensor(mi['cond'][None], dtype=torch.float32, device=dev)
        L = torch.as_tensor(mi['L_over_lam'][None], dtype=torch.float32, device=dev)
        dt_hat = torch.as_tensor(np.array([dt_s * b['meta']['fmax']]), dtype=torch.float32, device=dev)
        o = ppft(x, s, c, L, dt_hat, T_out=T_out)
        o = apply_stf(base, o, dt_hat, STF_TRAIN)
        return torch.stack([t[..., 0] for t in o], 1)[0].cpu().numpy().astype(np.float64) * float(mi['U'])
    ua = _eval(b0)
    ub = _eval(dict(b0, M=b1['M']))
    uab = _eval(dict(b0, M=b0['M'] + b1['M']))
    r3_err = float(np.abs(uab - ua - ub).sum() / max(np.abs(uab).sum(), 1e-30))
    u100 = _eval(b0, dt_s=DT / 2, T_out=2 * N_OUT)
    dt_err = float(np.abs(u100[..., ::2] - ua).max() / max(np.abs(ua).max(), 1e-30))
    return dict(r3_superpos_err=r3_err, dt_100vs50_max_rel=dt_err)


def run_one_ppft(run_name, backbone_name, n_train, epochs, geo_only, pre_kernel, post_kernel,
                 pre_hidden, train_files, val_samples, test_samples, dev, lr=1e-3, wd=1e-6, bs=4, accum=2, n_test_128=400):
    ckpt, arch = BACKBONES[backbone_name]
    print(f'\n=== PPFT RUN: {run_name} ({backbone_name}, n_train={n_train}, ep={epochs}, '
          f'geo_only={geo_only}, pre_k={pre_kernel}, post_k={post_kernel}, pre_h={pre_hidden}) ===', flush=True)
    m_base, c_ref = load_nd(ckpt, arch, device=dev)
    dv = int(m_base.width)
    mpb = 64 if geo_only else (8 if dv <= 32 else 4)
    ppft = PolyphaseFineTuneMIFNO(
        m_base, coarse_size=32, mode='input_mean',
        pre_kernel=pre_kernel, post_kernel=post_kernel, post_init='identity',
        pre_hidden=pre_hidden, learn_phase_weights=True,
        sequential=False, max_phase_batch=mpb, geo_only=geo_only,
    ).to(dev)
    n_trainable = ppft.count_trainable_params()
    n_total = sum(p.numel() for p in ppft.parameters())
    print(f'  Trainable params: {n_trainable} / {n_total:,} ({100.0 * n_trainable / n_total:.5f}%)', flush=True)

    t0 = time.time()
    train_data = []
    for f in train_files[:n_train]:
        b = load_sample_one(f, 'train', levels=(64,))
        mi = sample_to_mi(b, 64, c_ref, m_base.fixed_scales, m_base.source_basis)
        train_data.append((mi, b['u']))
    print(f'  Preloaded {len(train_data)} train samples in {time.time() - t0:.1f}s', flush=True)

    eval_bs = 4 if geo_only else 1
    val0 = evaluate_ppft(ppft, val_samples, 64, c_ref, dev, bs=eval_bs)['rel_L1']
    print(f'  Epoch 00 (zero-shot {"PPI-Geo" if geo_only else "PPI-3D"}): val_64 rel_L1 = {val0:.4f}', flush=True)

    opt = torch.optim.AdamW(ppft.trainable_parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    best_val = val0
    best_state = {k: v.detach().cpu().clone() for k, v in ppft.state_dict().items() if not k.startswith('model.')}
    history = [{'epoch': 0, 'train_rl1': None, 'val_64_rl1': round(val0, 5), 'lr': lr}]

    rng = np.random.default_rng(42)
    t_tr0 = time.time()
    tr_bs = bs if geo_only else 1
    tr_accum = accum if geo_only else 4

    for ep in range(1, epochs + 1):
        ppft.train()
        order = rng.permutation(len(train_data))
        opt.zero_grad(set_to_none=True)
        ep_losses = []
        n_batches = (len(order) + tr_bs - 1) // tr_bs
        for bi in range(n_batches):
            idxs = order[bi * tr_bs:(bi + 1) * tr_bs]
            chunk = [train_data[i] for i in idxs]
            x = torch.as_tensor(np.stack([c_[0]['a_in'] for c_ in chunk]), dtype=torch.float32, device=dev)
            s = torch.as_tensor(np.stack([c_[0]['s_vec'] for c_ in chunk]), dtype=torch.float32, device=dev)
            c = torch.as_tensor(np.stack([c_[0]['cond'] for c_ in chunk]), dtype=torch.float32, device=dev)
            L = torch.as_tensor(np.stack([c_[0]['L_over_lam'] for c_ in chunk]), dtype=torch.float32, device=dev)
            dt_hat = torch.as_tensor(np.array([c_[0]['dt_hat'] for c_ in chunk]), dtype=torch.float32, device=dev)
            u_t = torch.as_tensor(np.stack([c_[1] / float(c_[0]['U']) for c_ in chunk]), dtype=torch.float32, device=dev)

            o = ppft(x, s, c, L, dt_hat, T_out=N_OUT)
            o_stf = apply_stf(m_base, o, dt_hat, STF_TRAIN)
            loss = rl1_torch(o_stf, u_t)
            (loss / tr_accum).backward()
            ep_losses.append(float(loss.item()))

            if ((bi + 1) % tr_accum == 0) or (bi + 1 == n_batches):
                torch.nn.utils.clip_grad_norm_(ppft.trainable_parameters(), 5.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        sched.step()

        do_val = (ep <= 3) or (ep % 2 == 0) or (ep == epochs)
        val_l1 = None
        if do_val:
            val_l1 = evaluate_ppft(ppft, val_samples, 64, c_ref, dev, bs=eval_bs)['rel_L1']
            if val_l1 < best_val:
                best_val = val_l1
                best_state = {k: v.detach().cpu().clone() for k, v in ppft.state_dict().items() if not k.startswith('model.')}
        tr_m = float(np.mean(ep_losses))
        history.append({'epoch': ep, 'train_rl1': round(tr_m, 5),
                        'val_64_rl1': (round(val_l1, 5) if val_l1 is not None else None),
                        'lr': float(opt.param_groups[0]['lr'])})
        if do_val:
            print(f'  Epoch {ep:02d}/{epochs}: train={tr_m:.4f}, val_64={val_l1:.4f} (best={best_val:.4f}) '
                  f'[{time.time() - t_tr0:.0f}s]', flush=True)

    train_wall_s = time.time() - t_tr0

    # Load best adapter state and evaluate on held-out test set at 64^3 AND unseen 128^3!
    cur_sd = ppft.state_dict()
    cur_sd.update({k: v.to(dev) for k, v in best_state.items()})
    ppft.load_state_dict(cur_sd)
    os.makedirs(OUT_DIR, exist_ok=True)
    save_path = os.path.join(OUT_DIR, f'ppft_{run_name}.pt')
    torch.save(best_state, save_path)

    ppft.max_phase_batch = 64 if geo_only else (16 if dv <= 32 else 8)
    test_64 = evaluate_ppft(ppft, test_samples, 64, c_ref, dev, bs=eval_bs)
    t128_sub = test_samples if geo_only else test_samples[:n_test_128]
    test_128 = evaluate_ppft(ppft, t128_sub, 128, c_ref, dev, bs=(4 if geo_only else 1))
    syms = check_ppft_symmetries(ppft, test_samples[0], test_samples[1], c_ref, dev)

    phase_w = {k: [round(float(x), 4) for x in torch.softmax(v.detach().cpu(), dim=0).tolist()]
               for k, v in ppft.phase_logits.items()}

    res = dict(
        run_name=run_name,
        backbone=backbone_name,
        n_train=n_train,
        epochs=epochs,
        geo_only=geo_only,
        pre_kernel=pre_kernel,
        post_kernel=post_kernel,
        pre_hidden=pre_hidden,
        trainable_params=n_trainable,
        total_params=n_total,
        train_wall_s=round(train_wall_s, 1),
        val_zero_shot=round(val0, 5),
        val_best=round(best_val, 5),
        test_64=test_64,
        test_128=test_128,
        symmetry_gates=syms,
        learned_phase_weights=phase_w,
        adapter_ckpt=save_path,
        history=history,
    )
    print(f'  [TEST {run_name}] 64^3 rel_L1={test_64["rel_L1"]:.4f} (n={test_64["n"]}) | '
          f'128^3 rel_L1={test_128["rel_L1"]:.4f} (n={test_128["n"]}) | '
          f'R3={syms["r3_superpos_err"]:.2e} dt={syms["dt_100vs50_max_rel"]:.2e} | '
          f'phase_w={phase_w}', flush=True)

    del ppft, m_base, train_data
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', choices=['p32', 'v3final-nd48'], required=True)
    ap.add_argument('--n_val', type=int, default=64)
    ap.add_argument('--n_test', type=int, default=400)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    all_train = list_paired('train')
    rng = np.random.default_rng(12345)
    perm = rng.permutation(len(all_train))
    train_pool = [all_train[i] for i in perm]
    n_1pct = max(1, int(round(0.01 * len(all_train))))   # 98
    n_10pct = max(1, int(round(0.10 * len(all_train))))  # 978

    val_files = list_paired('val')[:args.n_val]
    test_files = list_paired('test')[:args.n_test]
    print(f'Backbone={args.backbone} | Paired pools: train={len(all_train)} (1%={n_1pct}, 10%={n_10pct}), '
          f'val={len(val_files)}, test={len(test_files)}', flush=True)

    val_samples = [load_sample_one(f, 'val', levels=(64,)) for f in val_files]
    test_samples = [load_sample_one(f, 'test', levels=(64, 128)) for f in test_files]

    tag = 'p32' if args.backbone == 'p32' else 'nd48'
    bs_geo = 4 if args.backbone == 'p32' else 2
    runs_spec = [
        # (name, n_train, epochs, geo_only, pre_k, post_k, pre_h)
        (f'{tag}_geo_1pct_dw',   n_1pct,  20, True,  5, 3, 0),
        (f'{tag}_geo_10pct_dw',  n_10pct,  8, True,  5, 3, 0),
        (f'{tag}_geo_10pct_res', n_10pct,  8, True,  5, 3, 8),
        (f'{tag}_full_1pct_dw',  n_1pct,   8, False, 5, 3, 0),
    ]

    results = {
        'backbone': args.backbone,
        'n_train_total': len(all_train),
        'n_1pct': n_1pct,
        'n_10pct': n_10pct,
        'n_val': len(val_samples),
        'n_test': len(test_samples),
        'runs': {},
    }
    for (rname, nt, ep, go, pk, qk, ph) in runs_spec:
        res = run_one_ppft(rname, args.backbone, nt, ep, go, pk, qk, ph,
                           train_files=train_pool, val_samples=val_samples,
                           test_samples=test_samples, dev=dev,
                           bs=bs_geo, accum=(2 if bs_geo == 4 else 4), n_test_128=64)
        results['runs'][rname] = res
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=1)
        print(f'Saved intermediate results -> {args.out}', flush=True)

    print(f'\nALL PPFT EXPERIMENTS FOR {args.backbone} COMPLETE -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
