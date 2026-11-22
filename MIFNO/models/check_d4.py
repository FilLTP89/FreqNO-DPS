"""Find the array conventions of the D4 augmentation with a trained model.

For each symmetry generator and each candidate convention (geology axis order, moment frame), the
validation samples are transformed and fed to the model. The correct convention gives the same error
as the untransformed samples; a wrong one breaks the geology/source/receiver geometry and the error jumps.

usage: python check_d4.py <ckpt> <arch.json> <dir_val> [--n 128]
"""
import argparse, json
import torch
from torch.utils.data import DataLoader
from dataloaders import GeologyTracesSourceDatasetND
from losses_nd import rel_global
from nd_io import load_nd, run

p = argparse.ArgumentParser()
p.add_argument('ckpt'); p.add_argument('arch'); p.add_argument('dir_val')
p.add_argument('--n', type=int, default=128)
p.add_argument('--out', default='')
args = p.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
model, c_ref = load_nd(args.ckpt, args.arch, dev)


def score(g, conv):
    ds = GeologyTracesSourceDatasetND([args.dir_val], N=args.n, c_ref=c_ref, fixed_d4=g, d4_conv=conv)
    tot, n = 0., 0
    for batch in DataLoader(ds, batch_size=16, num_workers=8):
        out, u, _ = run(model, batch, dev)
        tot += sum(rel_global(o, t).item() for o, t in zip(out, u)) * len(batch[0]); n += len(batch[0])
    return tot / n


res = {'identity': score(None, None)}
print(f"identity: {res['identity']:.3f}", flush=True)
convs = [dict(geo_order=go, moment_E=me) for go in ('xy', 'yx') for me in ('x', 'y')]
for name, g in (('mirror E', (True, False, False)), ('mirror N', (False, True, False)), ('swap E-N', (False, False, True)),
                ('all three', (True, True, True))):
    for conv in convs:
        k = f"{name} | geology {conv['geo_order']} | moment E={conv['moment_E']}"
        res[k] = score(g, conv)
        print(f'{k}: {res[k]:.3f}', flush=True)
if args.out:
    json.dump(res, open(args.out, 'w'), indent=1)
