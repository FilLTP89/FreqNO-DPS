# Steps 4 and 5: design, for approval before anything is launched

Filippo's standing rule applies to both: no new training strategy runs until it is presented and approved.
What follows is the specification plus the gates each one must clear.

**Status, 2026-12-05 evening.** Filippo approved Step 4. The stage-2 module is built (`v3_stage2.py`) and its
gates pass on the dev GPU (job 1344490); nothing is training yet. Step 5(a) is **answered and closed** by a
read-only measurement (jobs 1341305 and 1344222) and needs no rollout -- see the Step 5 section.

---

## Step 4 — Stage-2 Green-basis residual, on forces

### What Kong et al. 2025 actually do, and why we cannot copy it

Decoded from the PDF (arXiv:2503.02023): "The input for the stage 2 model includes **both the input and
output from the stage 1 model**", and "the frequency dependent residuals from stage 1 are used as the
target". Their loss is "a combination of pointwise L1 and L2 norm" -- not frequency-weighted -- and they
solve a 3D **Helmholtz problem per frequency**, with 11 separate models.

Two consequences for us:

1. **Their method is incompatible with exact M0 linearity.** If stage 2 sees stage 1's *output* u1, then u1
   depends on the mechanism, so the stage-2 map is a nonlinear function of the mechanism and `G1 + eps*G2`
   stops being linear in the source. We measured what that costs: without `@green_heads` the superposition
   of two mechanisms is wrong by **24-39 %** (job 1339194). Giving that up to chase a residual would trade a
   structural guarantee for an accuracy increment, which is the wrong direction for extended-source and
   inversion work.
2. **A naive `G1 + eps*G2` with G2 blind to u1 is also not their method** and should not be presented as
   following the paper.

### The adaptation: stage 2 predicts a residual BASIS, not a residual waveform

Let stage 1 be the trained v3final-nd, whose heads return a basis `G1` of 9 channels (6 unit moment-tensor
components, 3 force directions), combined with the source vector `w` as `u = G1 . w`.

Stage 2 is a second MIFNO_ND trunk with the same 9 heads, returning `G2`, and the prediction is

        u = (G1 + G2) . w

Stage 2's inputs are the geology, the source **position**, the conditioning, and -- this is the part that
makes it work -- **stage 1's basis `G1` itself**, never `u1`. `G1` is a function of (geology, position) only,
so every stage-2 input is mechanism-independent, and therefore:

* `u` stays **exactly linear** in the source: `(G1 + G2) . (a w1 + b w2) = a u1 + b u2` identically.
* Superposition and the sign flip stay exact to float precision.
* The M0 scale invariance is untouched, because the moment still never enters as a magnitude.

This is strictly closer to the paper than `G2` blind to stage 1 (stage 2 does see stage 1's work), while
keeping the one property the paper's formulation would destroy.

### The target

The residual in the basis: `G_true - G1`, where `G_true` is obtained per sample by solving the 9-term least
squares that maps the sample's own `w` onto its recorded `u`. With one mechanism per sample that system is
rank-1, so the honest target is the **projection** of the residual onto the sample's own `w`:

        target = (u_sem3d - G1 . w) ,  loss applied to (G2 . w) against it

i.e. stage 2 is trained on the mechanism each sample actually has, and only the component of `G2` that the
data constrains receives gradient. The remaining directions are regularised by nothing and must therefore be
reported as unconstrained -- which is the honest limitation of this design and the reason to start on forces.

### Why forces first

* The force task is where the model is already most accurate (**1.7049** rel L1 against 2.6149 for moment)
  and where PGV is nearly unbiased (**-0.067** against -0.359), so the residual is small and well-conditioned.
* The force basis is 3-dimensional, not 6, and `SEM3D_v3_force` has 9883 training samples with forces drawn
  over all three directions, so the 3 basis directions are far better covered than 6 moment components are.
* FWI is the application that wants this: per-geology rel L1 currently spans 0.76-2.08, and the worst
  geologies are where a residual stage has the most to correct.

### Gates before the full run

| gate | requirement |
|---|---|
| linearity | 2x force -> output ratio exactly 2.0; superposition < 1e-06, with stage 2 active |
| dt | 100 Hz vs 50 Hz under 0.5 %, both stages |
| stage-1 frozen | stage 1's parameters have zero grad; `G1` identical to the standalone model, bit for bit |
| zero-init | `G2`'s output layer zero-initialised, so the bundle starts at exactly stage 1's prediction |
| no leak | stage 2 given a randomised `s[3:]` must produce an identical `G2` (mechanism blindness) |
| cost | one extra trunk is ~2x inference; measure it before committing a t3 slot |

### As built (2026-12-05), and the two choices that were open

`v3_stage2.py` holds the whole of stage 2. The core model gained exactly two opt-in keyword arguments, both
no-ops when unset, so every running chain is bit-identical (gate 1 measures 0.000e+00, and re-running the
Step 3 gates reproduces job 1339426 on every deterministic line):

* `forward(..., return_basis=True)` also returns the pre-contraction basis `(B, 3, X, Y, T_native, n_basis)`.
* `forward(..., inject=f)` applies `f(layer_index, y)` after each post-branching layer. Without it, stage 2's
  forward -- conditioning, duration, physical time modes, the lot -- would have had to be duplicated inside
  `v3_stage2.py`, where it would rot.

**`G1`, not the trunk latent `y1`.** Both are mechanism-independent, so both keep linearity exact. `G1` is
9 channels against the latent's 32 (3.5x the memory, and it has to be held alongside stage 2's own
activations), and it is the physically meaningful object: stage 2 learns a correction to a Green's function
rather than to an arbitrary latent. `y1` stays the fallback if the basis turns out to be too lossy a summary.

**Where it enters.** The trunk's third axis only becomes time after the branching index (`list_D3`:
32 32 32 32 | 128 ... 128 | 256 | 500 500), so `G1` is injected after the first post-branching layer at
D3 = 128 and again at the 256 layer before the Q heads, through 1x1 convolutions (1.9 k parameters in total).
Two properties follow, and both are measured:

* The resampling target is a length fixed by the architecture, and stage 1's own grid is `list_D3[-1]`, also
  fixed. **Nothing stage 2 sees depends on the query dt**, so the bundle keeps stage 1's exact dt invariance:
  gate 4 reads 0.000 %, not "small".
* `bandlimit_resample` truncates the spectrum rather than folding it, so the projection is lossless up to the
  latent axis's own Nyquist and carries no alias. Above that the latent could not represent the content anyway.

**No `eps`.** `G = G1 + eps G2` needs a value the paper does not give. Zero-initialising stage 2's Q heads does
the same job with nothing to tune: the bundle starts at *exactly* stage 1 and learns its own residual scale.
As with any exact-zero start, the first optimizer step moves only the head scale and bias; the stage-2 trunk
and the basis projections pick up gradient from the second.

**Measured cost** (A100, B = 4, 32^3 geology, 500-sample output, forward + backward):

| configuration | step | peak memory |
|---|---|---|
| stage 1 alone, forward, no grad | 546 ms | 9.9 GB |
| bundle, 256 tail (`TAIL256`) | 1615 ms | 26.5 GB |
| bundle, 500 tail | 1921 ms | 36.8 GB |

The 256 tail is worth having: 16 % off the step and 10.3 GB off the peak, and it is exact here because
stage 2 has the spectral head (256 samples over 32 periods is Nyquist 4.0 against `f_cut` 1.2). Stage 2 is
14.97 M trainable parameters, the same size as stage 1 -- halving `dv` is the obvious first economy if a t3
slot is tight.

### Gate results (job 1344490, dev GPU, 4 real force samples)

| gate | result |
|---|---|
| `return_basis` / identity `inject` / bundle at init vs stage 1 | 0.000e+00, 0.000e+00, 0.000e+00 |
| the basis reaches the output (live stage 2; zeroing the projections moves it) | 1.1e+01, 1.1e+01 |
| w -> 2w ratio / superposition / sign flip | [2.0, 2.0, 2.0] / 1.6e-07 / 0.000e+00 |
| dt, 100 Hz decimated vs 50 Hz | 0.000 % |
| mechanism blindness: randomised `s[3:]` leaves `G1` and `G2` | 0.000e+00, 0.000e+00 |
| stage 1 frozen: grads, weights after an optimizer step, eval mode | 0, 0.000e+00, True |

### What is NOT yet known from the paper

`eps`, whether stage 1 is frozen, stage 2's size relative to stage 1, the per-stage error tables, and the
magnitude of stage-1 error they start from. We should not quote a speedup or an error reduction "as in Kong
et al." without those.

---

## Step 5 — 5 s -> 10 s: ANSWERED by direct query; the rollout is not needed

### (a) The measurement, and a correction to how the earlier study was read

Two read-only jobs settle this. **1341305** queried `e3-phys` / `e3-nophys` directly on `SEM3D_T1280/test`
(dt 0.01, k = 2, so the training step of 0.02); **1344222** reproduced the earlier study's protocol exactly
(the 50 Hz view, dt 0.02, k = 1) so the anchor is measured rather than assumed.

**The correction.** The earlier study gave its windows in 0.02 s samples, so its `--windows 320 480 640` are
6.4 / 9.6 / 12.8 s -- not 3.2 / 4.8 / 6.4 s, as the table in the previous revision of this document said. And
of the two earlier runs on the same checkpoint and the same set, `evA` (2026-11-25: 2.763 / 2.803 / 2.914,
with collapsed band ratios of 0.34 / 0.35 / 0.24 everywhere) is **superseded** by `evB` (2026-11-26: 2.385 /
2.473 / 2.919, healthy bands) -- a code fix landed between them. Job 1344222 reproduces `evB` to within
sampling noise, so the eval path is sound:

| window | 1344222 (today, n = 126) | evB (n = 995) | evA (superseded) |
|---|---|---|---|
| 6.4 s | 2.368 | 2.385 | 2.763 |
| 9.6 s | 2.456 | 2.473 | 2.803 |
| 12.8 s | 2.925 | 2.919 | 2.914 |

### The actual finding: `@time_modes_physical` complex-weight interpolation (not `@cond_duration`)

`e3-phys` (`@cond_duration` + `@time_modes_physical`) and `e3-nophys` (`@cond_duration` only) were both trained
with `@time_crop_lengths 320 640 960` (3.2 / 6.4 / 9.6 s). Sweeping the query window between and beyond those
lengths (job 1344222, part B) cleanly separates the two mechanisms:

| window (s) | 2.4 | **3.2** | 4.0 | 4.4 | 4.8 | 5.2 | 5.6 | **6.4** | 10 | 12.8 |
|---|---|---|---|---|---|---|---|---|---|---|
| `e3phys` rel L1 | 3.603 | **2.082** | 3.122 | 3.062 | 2.974 | 3.039 | 3.003 | **2.338** | 2.572 | 2.928 |
| `e3phys` 0–1 Hz ratio | 0.18 | **0.77** | 0.10 | 0.11 | 0.16 | 0.15 | 0.23 | **0.78** | 0.75 | 0.58 |
| `e3nophys` rel L1 | 7.198 | **2.291** | 2.932 | 2.811 | 2.657 | 2.545 | 2.491 | **2.485** | 2.571 | 3.085 |
| `e3nophys` 0–1 Hz ratio | 47.76 | **0.70** | 0.62 | 0.52 | 0.56 | 0.58 | 0.65 | **0.69** | 0.74 | 0.58 |
| frac. modes interpolated (`q=arange/r`) | 0.67 | **0.00** | 0.80 | 0.89 | 0.67 | 0.91 | 0.86 | **0.00** | 0.95 | **0.00** |

`e3nophys` is monotone and smooth across 4.0 -> 6.4 s with no dip at all (failing only at 2.4 s, outside its
shortest trained crop). The 4.0–5.6 s collapse in `e3phys` is therefore **not** discrete memorisation of
`@cond_duration`: it is **`utils_ffno.py:155`'s Cartesian `(Re, Im)` linear interpolation of oscillatory complex
Fourier weights** (`q = arange(mz) / r`). At `3.2 s` (`r = 0.25`), `6.4 s` (`r = 0.50`) and `12.8 s` (`r = 1.0`),
`q` lands on exact integer indices (`0.00` interpolated); at intermediate windows `4.0–5.6 s`, 67–91% of modes are
interpolated between adjacent frequencies whose phases jump across the window, causing destructive cancellation.
Measured on `e3phys`'s own weights, the interpolation costs only ~10 % of `|w|` per time layer (0.886–0.932
against an exact pick), which over four time layers is nowhere near a 10x output collapse -- so the amplitude
loss is not the route, the phase error is, exactly as the cancellation argument says.
If continuous arbitrary window durations are ever needed in future runs, either switch `utils_ffno.py:155` to
polar `(magnitude, unwrapped phase)` interpolation or use `@cond_duration` without `@time_modes_physical` +
continuous uniform crop lengths.

### The consequence: 12.8 s already works, by putting it in the crop set

`e2_mix` is the same recipe with `1280` added to the crop lengths (`@time_crop_lengths 320 640 960 1280`), and
it holds across the whole span:

| recipe | crop lengths | 6.4 s | 9.6 s | 12.8 s |
|---|---|---|---|---|
| `run2`, fixed window | — | 2.510 | 4.938 | **5.828** |
| `e3_phys` | 320 640 960 | 2.368 | 2.456 | **2.925** (bands collapse) |
| `e2_mix` | 320 640 960 **1280** | 2.367 | 2.455 | **2.496** (band ratio 0.76) |

Direct query reaches 12.8 s at 2.496 -- +0.13 over the 6.4 s number, with no error accumulation by
construction, because nothing is fed back. **The 5 s -> 10 s problem is solved by training with the window in
the crop set, not by a rollout.**

### (b) The autoregressive rollout: not recommended

**MIFNO has no state to roll.** It maps (geology, source) -> wavefield. There is no initial-condition input,
so "predict 0-5 s, then feed the result back for 5-10 s" is not expressible with the current signature. An
honest rollout needs a new input -- the last `k` samples of the field as extra channels at the branching index,
trained with teacher forcing and then on its own output.

Three reasons not to spend a t3 slot on it:

1. **Direct querying already solves the stated problem**, measured above, out to twice the span it was
   previously checked over.
2. **A rollout breaks exact M0 linearity**, for the same reason stage 2 would if it saw `u1`: the fed-back
   field depends on the mechanism, so the second window's map is mechanism-nonlinear. That is the property
   section 03 of the Step 0 report prices at 24-39 %.
3. **The 500-sample tail is already the expensive axis** (1.19x step time and 1.39x peak memory against a 256
   tail, measured today on the Step 4 bundle). Spending it on a window the model can be asked for directly is
   the wrong place for it.

**Recommendation**: close Step 5 with the measurement. If a window beyond 12.8 s is ever wanted, add it to
`@time_crop_lengths` and retrain -- that is a one-flag change with a measured precedent, not a new
architecture. Build the rollout only if a use case appears that direct query genuinely cannot express.
