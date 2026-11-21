"""Export MIFNO_ND training curves for the report dashboard (ch. 14.6).

Sources, per run:
  - metrics-<name>.json written by train.py each epoch (losses, lr, gradient-norm stats), or
  - a Slurm log (older runs): epoch lines and "max grad norm" lines are parsed.

usage: python export_dashboard.py --run "label=path" [--run ...] --out dashboard.json
"""
import argparse, json, re, datetime

p = argparse.ArgumentParser()
p.add_argument('--run', action='append', required=True, help='label=path to metrics json or slurm .out')
p.add_argument('--out', default='dashboard.json')
args = p.parse_args()

EPOCH = re.compile(r'Epoch (\d+)/\d+: [\d.]+s - Training loss = (\S+) - Validation loss = (\S+)'
                   r'.*?Validation loss \(physical units\) = (\S+)')
GNORM = re.compile(r'\[epoch (\d+)\] max grad norm before clipping = (\S+), skipped steps = (\d+)')
LR = re.compile(r'\[epoch (\d+)\] lr = (\S+)')


def num(s):
    v = float(s.rstrip(','))
    return v if v == v and abs(v) != float('inf') else None   # NaN/inf -> null


def from_log(path):
    txt = open(path, errors='replace').read()
    ep = {int(m[0]): m for m in EPOCH.findall(txt)}
    gn = {int(m[0]): m for m in GNORM.findall(txt)}
    lr = {int(m[0]): m for m in LR.findall(txt)}
    E = sorted(ep)
    return dict(epochs=E,
                train_loss=[num(ep[e][1]) for e in E], val_loss=[num(ep[e][2]) for e in E],
                val_phys=[num(ep[e][3]) for e in E],
                gmax=[num(gn[e][1]) if e in gn else None for e in E],
                skipped=[int(gn[e][2]) if e in gn else None for e in E],
                lr=[num(lr[e][1]) if e in lr else None for e in E],
                gmean=[None] * len(E), gp99=[None] * len(E))


def from_json(path):
    d = json.load(open(path))
    tr, va = d['train'], d['val']
    n = len(tr['loss_relative'])
    get = lambda h, k: [num(str(v)) if v is not None else None for v in h.get(k, [None] * n)][:n]
    return dict(epochs=list(range(1, n + 1)), train_loss=get(tr, 'loss_relative'), val_loss=get(va, 'loss_relative'),
                val_phys=get(va, 'loss_relative_physical'), gmean=get(tr, 'grad_norm_mean'),
                gp99=get(tr, 'grad_norm_p99'), gmax=get(tr, 'grad_norm_max_finite'),
                skipped=tr.get('skipped_steps', [None] * n)[:n], lr=get(tr, 'lr'), grad_clip=d.get('grad_clip'))


runs = []
for spec in args.run:
    label, path = spec.split('=', 1)
    r = from_json(path) if path.endswith('.json') else from_log(path)
    r['label'] = label
    runs.append(r)
out = dict(updated=datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), runs=runs)
json.dump(out, open(args.out, 'w'), separators=(',', ':'))
print(f'{args.out}: ' + ', '.join(f"{r['label']} ({len(r['epochs'])} epochs)" for r in runs))
