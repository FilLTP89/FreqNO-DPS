"""Multi-level Monte Carlo training of MIFNO_ND over geology discretisations.

Rowbottom, Fresca, Lio, Schonlieb, Boulle, "Multi-level Monte Carlo training of neural operators",
CMAME 453 (2026) 118800, arXiv 2505.12940. The gradient of the finest-level loss is estimated by the telescoping sum

    grad E[l_L] = grad E[l_0] + sum_{l=1..L} grad E[l_l - l_{l-1}]

each term with its own independent mini-batch: many samples on the cheap coarse level, few coupled samples
(the same realisation, the same target) for each correction. Here a level is the SAME geology realisation given
to the network as an n^3 node array, n = 32, 64, 128 (export_levels.py; nested: a_n[::n/32] == a_32), and the
target is the same SEM3D wavefield at every level. The network is MIFNO_ND with @geo_levels (geology layers on
the input grid, modes up to n/2; trunk, heads, travel times unchanged), so one set of weights serves every level.

Arms (all from the same initialisation, the same wall-clock budget, the same objective as the base model):
    --levels 32            single level, coarse (control)
    --levels 64            single level, fine
    --levels 32 64 --batch 8 2   MLMC: 8 coarse samples + 2 coupled (64, 32) samples per GPU and step

Each term is back-propagated on its own (DDP no_sync on all but the last), so the memory is that of the largest
term, and the learning-rate schedule is a cosine over the wall-clock budget, so arms with different step costs
get the same GPU-hours. torchrun --nproc_per_node=G train_mlmc.py ...
"""
import argparse, contextlib, copy, glob, json, math, os, re, time
import numpy as np
import h5py
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

from scaling import read_meta, model_inputs
from losses_nd import objective
from v3_ops import OutputLayer

p = argparse.ArgumentParser()
p.add_argument('--arch', required=True, help='architecture json of the base model (the winner)')
p.add_argument('--init', default='', help='checkpoint to start from (geology Fourier weights zero-padded to --geo_modes)')
p.add_argument('--data', default='/lustre/fsn1/projects/rech/yuw/upz57sx/SEM3D_T1000_r130_g7')
p.add_argument('--levels_root', default='/lustre/fsn1/projects/rech/yuw/upz57sx/SEM3D_T1000_r130_g7_levels')
p.add_argument('--levels', type=int, nargs='+', default=[32], help='resolutions, coarse to fine')
p.add_argument('--batch', type=int, nargs='+', default=[8], help='per-GPU samples per step: level 0, then each correction')
p.add_argument('--geo_modes', type=int, default=32, help='Fourier modes per axis of the geology layers (cap n/2)')
p.add_argument('--budget_h', type=float, default=6.0, help='training wall-clock budget (h), validation excluded')
p.add_argument('--lr', type=float, default=2e-4)
p.add_argument('--warmup_frac', type=float, default=0.03)
p.add_argument('--lr_min_factor', type=float, default=0.01)
p.add_argument('--ema', type=float, default=0.999)
p.add_argument('--clip', type=float, default=10.0)
p.add_argument('--w', type=str, default='global=1,trace=0.5,dt=0.5,stft=0.25,band=1,agc=0.5',
               help='objective weights (B14: the bundle losses)')
p.add_argument('--decim', type=int, default=2, help='time decimation of the 100 Hz traces (B14: 2 -> 50 Hz)')
p.add_argument('--ntrain', type=int, default=0)
p.add_argument('--nval', type=int, default=480)
p.add_argument('--val_every_min', type=float, default=45.0)
p.add_argument('--workers', type=int, default=4, help='loader workers per stream and GPU')
p.add_argument('--tag', required=True)
p.add_argument('--out_dir', default='../logs/mlmc')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--max_steps', type=int, default=0, help='stop after this many steps (smoke tests)')
p.add_argument('--bench', action='store_true', help='measure step cost and loss variances per level, then exit')
p.add_argument('--train_split', default='train')
p.add_argument('--val_split', default='val')
p.add_argument('--n_var', type=int, default=64, help='bench: samples for the variances of each level and correction')
args = p.parse_args()
assert len(args.batch) == len(args.levels), 'one batch size per level'
W = {k: float(v) for k, v in (kv.split('=') for kv in args.w.split(','))}

local = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local)
dev = torch.device('cuda', local)
dist.init_process_group('nccl', device_id=dev)
rank, world = dist.get_rank(), dist.get_world_size()


def barrier():
    ''' all-reduce of a GPU scalar: dist.barrier() raised SIGILL on the A100 nodes (NCCL 2.27, torch 2.8) '''
    t = torch.zeros(1, device=dev); dist.all_reduce(t)
torch.manual_seed(args.seed + rank)
os.makedirs(args.out_dir, exist_ok=True)
log = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)


# ------------------------------------------------------------------ model
def build(arch, init, geo_modes):
    A = json.load(open(arch))
    ar = dict(A['architecture'])
    bi = int(ar['branching index'])
    for k in ('list M1', 'list M2', 'list M3'):
        ar[k] = [float(geo_modes) if i < bi else v for i, v in enumerate(ar[k])]
    ar['geo levels'] = True
    A2 = dict(A, architecture=ar)
    path = os.path.join(args.out_dir, f'architecture-mlmc-{args.tag}.json')
    if rank == 0:
        json.dump(A2, open(path, 'w'), indent=1)
    barrier()
    # build the multi-level model with random weights, then copy the base checkpoint in, padding the geology modes
    model, c_ref = load_nd_random(path)
    if init:
        st = torch.load(init, map_location='cpu')
        if isinstance(st, dict) and 'model' in st:
            st = st.get('ema') or st['model']
        st = {k.replace('module.', ''): v for k, v in st.items()}
        own = model.state_dict()
        for k, v in st.items():
            if own[k].shape != v.shape:          # geology Fourier weights: (in, out, modes, 2), zero-pad the modes
                assert re.match(r'spectral_layers\.\d+\.fourier_weight\.\d', k) and v.shape[2] < own[k].shape[2], k
                pad = torch.zeros_like(own[k]); pad[:, :, :v.shape[2]] = v; st[k] = pad
        model.load_state_dict(st, strict=True)
    return model, c_ref, A2, path


def load_nd_random(arch_path):
    ''' nd_io.load_nd without a checkpoint: same constructor, random init '''
    from mifno_nd_model import MIFNO_ND_3D
    A = json.load(open(arch_path)); ar, sc = A['architecture'], A['scaling']
    iv = lambda k: [int(v) for v in ar[k]]
    m = MIFNO_ND_3D(iv('list D1'), iv('list D2'), iv('list D3'), iv('list M1'), iv('list M2'), iv('list M3'),
                    int(ar['dv']), output_dim=1, source_dim=int(ar['source dim']),
                    branching_index=int(ar['branching index']), n_layers=int(ar['nlayers']),
                    n_time_freqs=int(ar['n time freqs']), n_coord_freqs=int(ar['n coord freqs']),
                    use_film=bool(ar['film']), cond_duration=bool(ar.get('cond duration') or False),
                    time_features=ar.get('time features') is not False, time_norm=ar.get('time norm') or 'ref',
                    amp_head=bool(ar.get('amp head') or False), hfs_patch=int(ar.get('hfs patch') or 0),
                    time_modes_physical=bool(ar.get('time modes physical') or False),
                    t_hat_ref=float(sc.get('t_hat_ref') or 32.0), geo_yx=bool(ar.get('geo yx') or False),
                    arrival_feats=bool(ar.get('arrival features') or False), fft_fix=bool(ar.get('fft fix') or False),
                    moveout_spread=bool(ar.get('moveout spread') or False), source_phys=bool(ar.get('source phys') or False),
                    grid_fix=bool(ar.get('grid fix') or False), spectral_head=bool(ar.get('spectral head') or False),
                    f_cut=float(ar.get('f cut') or 1.2), green_heads=int(ar.get('green heads') or 0),
                    geo_levels=bool(ar.get('geo levels') or False))
    m.stf_layer = ar.get('stf layer') or ''
    m.fmax_hz = float(ar.get('fmax') or 5.0)
    m.fixed_scales = bool(ar.get('fixed scales') or False)
    m.source_basis = bool(ar.get('source basis') or False)
    return m, float(sc['c_ref'])


# ------------------------------------------------------------------ data
class LevelSet(Dataset):
    ''' sample i at the requested resolutions: scales from the archived 32^3 array (identical at every level),
    a_in = log(a_n / V0) for each n, targets decimated as in training (TimeCrop with k = decim) '''
    def __init__(self, split, levels, c_ref, fixed, source_basis, n=0):
        L = os.path.join(args.levels_root, split)
        self.files = sorted(f for f in glob.glob(os.path.join(args.data, split, 'sample*.h5'))
                            if os.path.exists(os.path.join(L, os.path.basename(f))) or levels == [32])
        self.files = sorted(self.files, key=lambda q: int(re.search(r'sample(\d+)', q).group(1)))
        if n:
            self.files = self.files[:n]
        self.L, self.levels, self.c_ref, self.fixed, self.sb = L, levels, c_ref, fixed, source_basis

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        with h5py.File(f, 'r') as h:
            meta = read_meta(h)
            a = h['a'][:].astype(np.float32); s = h['s'][:].astype(np.float64); M = h['moment'][:].astype(np.float64)
            u = [h[c][:, :, ::args.decim].astype(np.float32) for c in ('uE', 'uN', 'uZ')]
        meta['dt'] = meta['dt'] * args.decim
        mi = model_inputs(a, s, meta, moment=M, c_ref=self.c_ref, fixed=self.fixed, source_basis=self.sb)
        logV0 = float(np.log(a[0, 0, 0]) - mi['a_in'][0, 0, 0, 0])
        out = {}
        for n in self.levels:
            if n == 32:
                out[f'a{n}'] = mi['a_in']
            else:
                with h5py.File(os.path.join(self.L, os.path.basename(f)), 'r') as h:
                    out[f'a{n}'] = (np.log(h[f'a{n}'][:]) - logV0)[..., None].astype(np.float32)
        U = mi['U']
        uh = [(x / U)[..., None] for x in u]
        out.update(uE=uh[0], uN=uh[1], uZ=uh[2], s=mi['s_vec'], U=np.float32(U), cond=mi['cond'],
                   L=mi['L_over_lam'], dt=np.float32(mi['dt_hat']),
                   sc=np.array([np.abs(x).mean() for x in uh], dtype=np.float32))
        return out


# ------------------------------------------------------------------ setup
model, c_ref, A, arch_path = build(args.arch, args.init, args.geo_modes)
model.to(dev).train()
model.grad_ckpt = True
net = DDP(model, device_ids=[local])
OL = OutputLayer(fmax=model.fmax_hz)
stf = model.stf_layer

levels_all = sorted(set(args.levels))
train = LevelSet(args.train_split, levels_all, c_ref, model.fixed_scales, model.source_basis, args.ntrain)
val = LevelSet(args.val_split, levels_all, c_ref, model.fixed_scales, model.source_basis, args.nval)
log(f'train {len(train)} val {len(val)} levels {args.levels} batch {args.batch} world {world}')


def loader(ds, bs, seed):
    smp = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=seed, drop_last=True)
    return smp, DataLoader(ds, batch_size=bs, sampler=smp, num_workers=args.workers, pin_memory=True,
                           drop_last=True, persistent_workers=True, prefetch_factor=2)


streams = [loader(train, b, args.seed + 1000 * l) for l, b in enumerate(args.batch)]


def cycle(smp, dl):
    ep = 0
    while True:
        smp.set_epoch(ep)
        for b in dl:
            yield b
        ep += 1


its = [cycle(*s) for s in streams]


def forward(m, b, n):
    g = lambda k: b[k].to(dev, non_blocking=True)
    dt = g('dt')
    out = m(g(f'a{n}'), g('s'), g('cond'), g('L'), dt, T_out=b['uE'].shape[3])
    if stf:
        out = tuple(OL(o[..., 0], stf, float(dt[0]) / model.fmax_hz)[..., None] for o in out)
    return out


def obj(out, b):
    t = tuple(b[k].to(dev, non_blocking=True) for k in ('uE', 'uN', 'uZ'))
    tot, terms = objective(out, t, W.get('trace', 0), W.get('dt', 0), W.get('stft', 0), 0.1,
                           scales=b['sc'].to(dev), w_global=W.get('global', 1.), dt_hat=float(b['dt'][0]),
                           w_band=W.get('band', 0), band_df=0.1, w_agc=W.get('agc', 0), agc_win=25, agc_floor=0.1)
    return tot, terms


# terms of one MLMC step: (stream, level index of the fine side, sign) -- level 0 alone, then (fine, -coarse) pairs
TERMS = [(0, 0, +1)]
for l in range(1, len(args.levels)):
    TERMS += [(l, l, +1), (l, l - 1, -1)]


# ------------------------------------------------------------------ bench (step costs C_l, variances V_l)
if args.bench:
    res = {}
    bs = args.batch[0]
    b8 = next(its[0])
    for n in levels_all:
        for sub in (bs, bs // 2, bs // 4, 1):          # largest per-GPU batch that fits at this level
            b = {k: v[:sub] for k, v in b8.items()}
            try:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
                ts = []
                for k in range(4):
                    t0 = time.time()
                    out = forward(net, b, n); tot, _ = obj(out, b)
                    tot.backward(); net.zero_grad(set_to_none=True); torch.cuda.synchronize()
                    ts.append(time.time() - t0)
                res[f'C_{n}'] = float(np.median(ts[1:])) / sub
                res[f'bs_{n}'] = sub
                res[f'mem_{n}_GiB'] = torch.cuda.max_memory_allocated() / 2 ** 30
                break
            except torch.OutOfMemoryError:
                net.zero_grad(set_to_none=True); out = tot = None
                log(f'level {n}: OOM at batch {sub}')
    # per-sample losses for the variance of each level and each correction (no grad), on validation samples
    vl = DataLoader(train, batch_size=1, num_workers=args.workers)
    per = {n: [] for n in levels_all}
    model.eval()
    with torch.no_grad():
        for i, b in enumerate(vl):
            if i >= args.n_var:
                break
            for n in levels_all:
                per[n].append(float(obj(forward(model, b, n), b)[0]))
    for n in levels_all:
        res[f'mean_l_{n}'] = float(np.mean(per[n])); res[f'V_{n}'] = float(np.var(per[n]))
    for a_, b_ in zip(levels_all[:-1], levels_all[1:]):
        d = np.array(per[b_]) - np.array(per[a_])
        res[f'mean_d_{b_}_{a_}'] = float(d.mean()); res[f'V_d_{b_}_{a_}'] = float(d.var())
    log('BENCH', json.dumps(res, indent=1))
    if rank == 0:
        json.dump(res, open(os.path.join(args.out_dir, f'bench-{args.tag}.json'), 'w'), indent=1)
    dist.destroy_process_group()
    raise SystemExit(0)


# ------------------------------------------------------------------ training
params = [q for q in model.parameters() if q.requires_grad]
opt = torch.optim.Adam(params, lr=args.lr)
ema = copy.deepcopy(model).eval() if rank == 0 else None
if ema is not None:
    for q in ema.parameters():
        q.requires_grad_(False)
budget = args.budget_h * 3600.
hist = dict(step=[], t=[], lr=[], train=[], val={str(n): [] for n in levels_all}, val_band={str(n): [] for n in levels_all})
best, step, t_train = float('inf'), 0, 0.
ck = os.path.join(args.out_dir, f'latest-mlmc-{args.tag}.pt')
if os.path.exists(ck):           # resume (same budget: the schedule continues from the trained time)
    S = torch.load(ck, map_location='cpu')
    model.load_state_dict(S['model']); opt.load_state_dict(S['opt'])
    if ema is not None:
        ema.load_state_dict(S['ema'])
    step, t_train, best, hist = S['step'], S['t_train'], S['best'], S['hist']
    log(f'resumed at step {step}, {t_train / 3600:.2f} h trained')


def lr_at(frac):
    if frac < args.warmup_frac:
        return args.lr * (frac / args.warmup_frac + 1e-3)
    q = (frac - args.warmup_frac) / (1 - args.warmup_frac)
    return args.lr * (args.lr_min_factor + (1 - args.lr_min_factor) * 0.5 * (1 + math.cos(math.pi * min(q, 1.))))


def validate():
    ''' EMA model, every level of the arm: objective and its global (relative L1) term '''
    out = {}
    vl = DataLoader(val, batch_size=4, num_workers=args.workers)
    with torch.no_grad():
        for n in levels_all:
            tot = glob_ = cnt = 0.
            for b in vl:
                o = forward(ema, b, n); t_, terms = obj(o, b)
                k = b['uE'].shape[0]; tot += float(t_) * k; glob_ += float(terms['global']) * k; cnt += k
            out[n] = (tot / cnt, glob_ / cnt)
    return out


t_last_val, wall0 = t_train, time.time()
while t_train < budget and (not args.max_steps or step < args.max_steps):
    torch.cuda.synchronize(); t0 = time.time()
    frac = t_train / budget
    for g in opt.param_groups:
        g['lr'] = lr_at(frac)
    batches = [next(it) for it in its]
    run_loss = 0.
    for j, (si, li, sign) in enumerate(TERMS):
        b = batches[si]
        last = j == len(TERMS) - 1
        with (contextlib.nullcontext() if last else net.no_sync()):
            tot, _ = obj(forward(net, b, args.levels[li]), b)
            (sign * tot).backward()
        run_loss += sign * float(tot.detach())
    gn = torch.nn.utils.clip_grad_norm_(params, args.clip)
    if torch.isfinite(gn):
        opt.step()
        if ema is not None:
            with torch.no_grad():
                for qe, qm in zip(ema.parameters(), model.parameters()):
                    qe.mul_(args.ema).add_(qm.detach(), alpha=1 - args.ema)
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt_step = torch.tensor(time.time() - t0, device=dev)
    dist.all_reduce(dt_step, op=dist.ReduceOp.MAX)     # every rank advances the same clock
    t_train += float(dt_step); step += 1
    if rank == 0 and step % 50 == 0:
        hist['step'].append(step); hist['t'].append(t_train); hist['lr'].append(opt.param_groups[0]['lr'])
        hist['train'].append(run_loss)
        log(f'step {step} t {t_train / 3600:.2f}/{args.budget_h} h lr {opt.param_groups[0]["lr"]:.2e} '
            f'loss {run_loss:.4f} gnorm {float(gn):.2f} step {float(dt_step):.2f}s')
    done = t_train >= budget or (args.max_steps and step >= args.max_steps)
    if (t_train - t_last_val) / 60 >= args.val_every_min or done:
        t_last_val = t_train
        if rank == 0:
            v = validate()
            for n, (o_, g_) in v.items():
                hist['val'][str(n)].append((step, t_train, o_)); hist['val_band'][str(n)].append((step, t_train, g_))
            sel = v[args.levels[-1]][0]
            log(f'VAL step {step} t {t_train / 3600:.2f} h ' + ' '.join(f'n{n}: obj {o_:.4f} relL1 {g_:.4f}' for n, (o_, g_) in v.items()))
            if sel < best:
                best = sel
                torch.save(ema.state_dict(), os.path.join(args.out_dir, f'bestmodel-mlmc-{args.tag}.pt'))
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), ema=ema.state_dict(), step=step,
                            t_train=t_train, best=best, hist=hist), ck + '.tmp')
            os.replace(ck + '.tmp', ck)
            json.dump(dict(args=vars(args), hist=hist, best=best, wall_h=(time.time() - wall0) / 3600),
                      open(os.path.join(args.out_dir, f'metrics-mlmc-{args.tag}.json'), 'w'), indent=1)
        barrier()
log(f'done: {step} steps, {t_train / 3600:.2f} h, best val obj (finest level) {best:.4f}')
dist.destroy_process_group()
