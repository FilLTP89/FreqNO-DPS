# Out-of-distribution test set: MIFNO_ND vs MIFNO (draft)

## What the training data cover (HEMEWS-3D, measured on the train split)

| Quantity | HEMEWS-3D | MIFNO_ND input |
|---|---|---|
| Domain | 9.6 × 9.6 × 9.6 km, geology 32³ (300 m cells) | `L/λ0 = L·fmax/V0` = **15–21** (p5–p95); `Lz/Lx` = **1** |
| Shear velocity | 1500–4500 m/s, harmonic mean V0 = 2280–3150 m/s | `log(Vs/V0)`; contrast `Vmax/Vmin` ≤ **3** |
| Band, sampling | Butterworth low-pass 5 Hz (order 4); raw 100 Hz × 8 s, formatted 50 Hz × 6.4 s | `dt·fmax` = **0.1**; window = **32 periods** |
| Source | x, y ∈ [1.2, 8.4] km, depth 0.7–9.0 km, random strike/dip/rake, **M0 = 1** | unit mechanism, `Vsrc/V0` |
| Target case (report ch. 14) | L ≈ 40 m, Vs ≈ 200 m/s, 7–40 Hz | `L/λ0` ≈ 8 at 40 Hz (1.4 at 7 Hz) |

## What a test must vary to be informative

Elastodynamics is linear and invariant under similarity: sizes × α, velocities × β and times × α/β give an exact
solution, and a lower band is obtained from a higher one by low-pass filtering. So **any problem whose dimensionless
groups lie inside the HEMEWS range can be answered by the original MIFNO plus an exact wrapper** (rescale the
inputs into HEMEWS units, predict, filter, rescale time and amplitude). MIFNO_ND has that wrapper built in. Tests
that stay inside the range therefore cannot separate the two designs:

- M0, sign of M, units (a 96 m domain with Vs 15–45 m/s and fmax 500 Hz): **identical by construction** for
  MIFNO_ND. The original MIFNO only fails because its preprocessing does not divide by M0 or by the scales. A
  two-line change would fix that.
- Fewer wavelengths per domain (`L/λ0` < 15, the direction of the target case): exactly reachable from HEMEWS
  by low-pass filtering plus similarity, so a wrapper around the original MIFNO is just as good.

**MIFNO_ND has to prove itself where the dimensionless groups leave the HEMEWS range.** There it must extrapolate,
while the original MIFNO cannot even be asked. Vary one group at a time on otherwise HEMEWS-like samples, so a
failure can be attributed.

## Proposed families (in priority order)

Cost is per sample, relative to one HEMEWS simulation. A spectral-element run costs about
(L·fmax/Vmin)³ × (T·fmax·Vmax/Vmin).

| # | Family | Change from HEMEWS | Moves | Samples | Cost / sample |
|---|---|---|---|---|---|
| 0 | **Raw HEMEWS test traces** (download, no simulation) | 8 s at 100 Hz instead of 6.4 s at 50 Hz | window 40 periods (vs 32), `dt·fmax` 0.05 (vs 0.1) | 1000 (≈10 GB) | 0 |
| 1 | **Higher band** | HEMEWS test geologies and sources (samples 29000–29199) re-simulated with fmax **7.5 Hz** (optionally 6.25 and 10 Hz); output 100 Hz, **10 s** | `L/λ0` × 1.5 → 23–31; window 75 periods | 200 | ×5 (6.25 Hz ×2.4, 10 Hz ×16), ×1.25 for 10 s |
| 2 | **Velocity contrast** | Stiffer basement: Vmax up to 9000 m/s, Vmin 1500 (same mesh) | `Vmax/Vmin` 3 → 6 | 100 | ×2 |
| 2b | Soft sediments (more realistic) | Vmin 750 m/s in the top 1–2 km | `Vmax/Vmin` → 6, more wavelengths near the surface | 100 | ×16 (uniform mesh), less with local refinement |
| 3 | **Aspect ratio** | 9.6 × 9.6 × 4.8 km, same velocities and band | `Lz/Lx` = 0.5 | 100 | ×0.5 |
| 4 | Source placement (optional) | Depth < 0.5 km, or epicentre within 1 km of an edge | position outside the training range | 100 | ×1 |

Notes
- **Family 1 is the most useful single campaign.** With a source time function whose spectrum matches the HEMEWS
  one below 5 Hz, low-pass filtering the new traces at 5 Hz must reproduce the existing HEMEWS test samples, which
  is an end-to-end check of the pipeline. The same runs then give a higher
  `L/λ0`, a longer window and a finer time step together. That makes it the test of the time-indexing study as
  well.
- Keep the HEMEWS geology generator, receiver grid (32 × 32 at the surface), source parametrisation and output
  format (`sample<i>.h5` with `a, s, moment, angle, uE, uN, uZ`), plus HDF5 attributes `Lx, Ly, Lz, dt, fmax`
  (read by `scaling.read_meta`).
- About 100 samples per family is enough: the per-sample relative error has a standard deviation of about 0.3, so
  the standard error of the mean is about 0.03.
- The model grid is fixed at 32 × 32 × 32 inputs and 32 × 32 receivers. A family-3 geology must be given on 32
  cells in z (150 m cells).

## Evaluation

`eval_step2.py` (tests `indist`, `time`) and `plot_compare.py` on each family, for MIFNO, MIFNO_ND and the
same-recipe pairs at both widths. Report per family:
- relative L1;
- peak and energy bias against distance;
- error per frequency band.

The deciding quantity is the degradation from the HEMEWS test set to each family, for each model.
