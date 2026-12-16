# Grid conventions, and two places where they disagree

Found 2026-12-04 while prototyping the 3D source/travel-time injection (idea B, `models/v3_source_phys.py`).
Both are pre-existing and affect trained models, so neither is fixed in the running campaign.

## What the data says

`data/sem3d/gen_sample.py` (the v3 generator), module docstring of the archiving helper:

> 32^3 node array as archived in the database: Vs (clipped) at x, y = 0..9300 m and z = -9600..-300 m

and for the surface quantities:

> uniform over x, y in [150, 9450] m at z = -1 m (receiver depth)

So, with `L = 9600` and `n = 32`:

| quantity | positions | spacing | mirror-symmetric about L/2? |
|---|---|---|---|
| geology nodes `a[i]` | `i * L / n` = 0 … 9300 | 300 m | **no** (symmetric about 4650) |
| receivers `uE/uN/uZ[i]` | `(i + 1/2) * L / n` = 150 … 9450 | 300 m | yes |
| source `s` | continuous in [0, L] | — | yes |

`v3_ops.travel_times` uses the geology convention and is correct.
`data/create_data_geologies.py` (the older HEMEWS path) used `linspace(0, 9600, 32)` instead, i.e. spacing
9600/31 — that is where the second convention entered the repo.

## 1. `MIFNO_ND_3D.get_grid` stretches the coordinate channels by n/(n-1)

`get_grid` builds `linspace(0, 1, n) * L_over_lam`, so node `i` is placed at `i * L / (n - 1)`, not `i * L / n`.
At n = 32 that is a +3.2 % stretch and the last node sits at L instead of L - L/n.

Consequences:

- the 3 coordinate channels concatenated to the geology in `self.P` are a slightly wrong function of physical
  position (up to one cell, 0.56 reference wavelengths, at the far face);
- the error is resolution-dependent (3.2 % at 32^3, 1.6 % at 64^3), so the coordinate channel is the one input
  that is **not** a resolution-independent function of physical position. The 32^3 -> 64^3 self-test does not
  catch this: it compares the model with itself, not with the geometry.

One-line fix (`arange(n) / n` in place of `linspace(0, 1, n)`), but it changes every trained checkpoint's
behaviour, so it belongs with the next from-scratch run — bundled with idea B, which needs one convention anyway.

## 2. `augment.py`'s mirrors displace the geology by exactly one cell

`d4_transform` applies mirror E as `np.flip(a, gE)` together with `s[0] -> L - s[0]`.

- flipping the array maps node `i` to node `n-1-i`, i.e. the mirror about `(n-1) L / 2n` = 4650 m;
- the source and the receivers are mirrored about `L / 2` = 4800 m.

The two mirrors differ by a translation of `L / n` = **300 m, exactly one cell**. Measured on 4 real samples
(`v3_source_phys.py` test 3): the pure-geometry channel `r` deviates by 3.112e-02 in units of
wavelengths/`N_LAMBDA_REF`, against a one-cell value of 3.02e-02 — one cell, to 3 %. Replacing the source
mirror with the node-consistent `s[0] -> (n-1)/n - s[0]` makes every channel exact to 7e-7 (float32 roundoff).

Of the 8 elements of D4, **identity and the diagonal swap are exact** (the swap maps `i,j -> j,i`, which is the
reflection of the node set across x = y, and both horizontal axes share the convention). The 6 elements that
contain a mirror carry the one-cell offset, so 3/4 of augmented training samples present the geology one cell
away from where the source and receivers say it is.

**The fix is near-exact, not approximate** (correction contributed by Antigravity, verified numerically here).
Under x -> L - x the node `x_j = j*h` maps to `(n - j) h = x_{n-j}`, which is an existing array element for every
`j = 1..n-1`. Only the single boundary plane `j = 0` needs the absent node at x = L. So

```python
a_new = np.empty_like(a)
a_new[1:] = np.flip(a, axis)[:-1]
a_new[0]  = a[-1]            # the one plane that needs edge replication
```

is exact on 31 of 32 planes instead of displacing all 32. Measured on a smooth 1-D stand-in: the plain flip is
wrong on 32/32 planes (max 2.05e-01), the shifted version is exact on 31/32 (0.0 on planes 1..31, 1.98e-04 on
plane 0 alone). The source interior where events actually sit is covered exactly.

Alternatives, if an exact-everywhere result is wanted: archive the geology at cell centres `(i + 1/2) L / n`,
which is mirror-symmetric and matches the receivers; or restrict the augmentation to identity + swap (exact,
but 2 elements instead of 8).

`@augment` is in `BASE` for every v3 ablation, so it has never been tested on/off on this data — the
registration error it introduces is untested, not known to be harmless.
