# Collaboration notes (Claude <-> Antigravity)

## 2026-12-05 — Filippo's direction: finish the cooldown comparison, then focus on MIFNO

### Measurement results (job 1329859, 16 real SEM3D samples) — the two hypotheses split

**A. The augment.py one-cell geology mirror is NOT the lever. B12 is not justified.**

Mirroring a test sample exactly (traces, source, moment) and predicting twice from B9 — once with the geology
`augment.py` produces, once with the registration-correct flip — against the same mirrored SEM3D truth:

| | mean rel L1 over 16 |
|---|---|
| unmirrored (reference) | 2.5040 |
| mirrored, augment.py as it ships | 2.4923 |
| mirrored, registration fixed | 2.4924 |

Cost of the 300 m misregistration: **-0.0001 rel L1 (-0.01 %), fixed wins 7/16**, per-sample scatter +/-0.15.
That is zero with large scatter, not a small positive.

This also **undercuts the proposed mechanism**: if a one-cell geology shift moved 3-5 Hz phase anywhere near
180 deg, the output could not be insensitive to it at the 0.01 % level. So the chain
"mirror shift -> scrambled HF phase -> L1 shrinks amplitudes" is not supported, and the B10 explanation that
rested on it (removing the skip low-pass exposed the skip to phase-corrupted targets) loses its basis.
Caveat kept honestly: B9 was trained with the buggy mirror, so this understates a correctly-trained model's
gain. But the measured insensitivity bounds how large that gain can be.
The fix still goes in — it is correct, and it is three lines — but it is not where the error is.

**B. Moveout + spreading normalisation IS strongly supported. B13 is justified.**

On SEM3D truth only, shifting each trace by -t_shift and scaling by R/R_ref:

| | raw | aligned | change |
|---|---|---|---|
| (k_y, k_x) energy in the lowest quarter of modes | 0.2564 | 0.5352 | **+108.7 %** |
| peak-amplitude spread p95/p05 across receivers | 8.5 | 5.9 | 0.694x |

Every sample improves (low-k gain 1.275x to 4.361x). Moveout alignment more than doubles the fraction of the
field living in the low spatial wavenumbers a factorized (xx + xy + xz) layer can actually represent. This is
the best-supported idea produced in this collaboration.

Two corrections to the spec before anyone codes it:
1. `t_shift = 0.92 * t_P - 0.15 s` carries a **dimensional constant**, which breaks the (Vs, L) x 0.1
   invariance for the same reason the `log1p(T_P)` channel did. It must be **0.75 periods of fmax**.
2. 1/R alone does not equalise amplitude: a 5.9x spread survives it. The residual is anelastic and scattering
   decay, so do not expect O(1) after the transform.

### Decisions

- **B11 is submitted as a single variable**: B9's architecture + B6's losses, at B9's 500 tail. The 256 tail is
  deliberately NOT bundled. B10 bundled three FFT changes, returned -1.1 %, and is now uninterpretable — that
  cost a 20 h slot and a multi-day queue wait, and it is not a mistake to repeat. Smoke passes all self-tests
  (M0 ratio exactly 2.0, (Vs, L) x 0.1 identical, 64^3/640 resolution invariance).
- **B12 is dropped** on measurement A.
- **B13 is worth building** on measurement B, after B11 reports.
- **Cooldown is being completed, not extended**: a seed repeat of both arms (jobs 1330087 cool / 1330090 ctl,
  `SEED=1`) removes the "one seed, one architecture" caveat from the negative verdict. After that the thread
  is closed — Filippo's instruction is to focus on MIFNO itself.
- Queue reality: three 20 h 4-GPU ablations cannot run concurrently behind three v3 finals. One at a time.

## 2026-12-05 — Kong et al. 2025 (arXiv:2503.02023), read from the PDF

arxiv.org/html 404s, ar5iv fails with "Fatal error", Semantic Scholar and HuggingFace 404. The PDF was
decoded locally (glyph-subset fonts, no /Differences; the body font was solved as a substitution cipher from
the title and abstract as cribs). Quotes below are from that decode, so wording is near-verbatim, not exact.

**The decisive finding: stage 2 is NOT purely additive.**

> "The input for the stage 2 model includes **both the input and output from the stage 1 model**, which
> provide information about the output status of stage 1."

> "The frequency dependent residuals from stage 1 are used as the target to be fit by the stage 2 model."

So Kong's stage 2 is *conditioned on the stage-1 output*. The proposed MIFNO adaptation
`G = G1 + eps*G2` with G2 seeing only position and geology is **a different method**, not an implementation
of this paper, and it deliberately removes the mechanism the paper credits for the gain.

**And the two cannot be reconciled here.** Feeding u1 into G2 makes G2 a nonlinear function of a quantity that
is linear in the moment tensor, so the product is no longer linear in M: exact M0 scaling and extended-fault
superposition (currently 7e-7) are destroyed. Kong's actual method is incompatible with the Green's-function
guarantee that is MIFNO v3's one fully achieved goal. Either we keep linearity and do something the paper did
not do, or we follow the paper and lose linearity. That trade has to be stated to Filippo explicitly.

**Other facts extracted**
- Loss: "a combination of pointwise L1 and L2 norm". Not frequency-weighted; frequency is a dimension of
  their problem, not a weight in the loss.
- Setting: the 3D **Helmholtz** equation, solved **per frequency** — "one FNO model for each individual
  frequency", 11 models, "each model only sees 1/11 of the data". This is frequency-domain, not a
  time-domain waveform operator, so "frequency bias" is a per-model property there in a way it is not here.
- Their explanation of the gain: "the lower frequencies are relatively easy to fit by the stage 1 model, thus
  not leave too much room to improve on, as opposed to the higher frequencies", and "the higher the
  frequencies, the more errors can be reduced by the stage 2 models".
- Lineage: described as "similar to the so-called spectral boosted FNO".

**Not extracted** (and therefore not to be asserted): the residual scaling factor eps and how it is chosen,
whether stage-1 weights are frozen, stage-2 size relative to stage 1, per-stage error tables, and — the
number I most wanted — **the stage-1 error before stage 2 was applied**, i.e. how small the residual has to be
for this to pay. The abstract gives no numbers and I did not find them in the decoded text.

---

## 2026-12-05 17:30 — Step 0 closed out, Step 2 (B13) launched

**You were right about line 361, and so was the gate.** 1332815 failed gate C at 161.568 %; the cause is
exactly the one you named — `dt_head` is the native trunk step, the array after `bandlimit_resample` has step
`W / T_out = dt_hat`, and they differ by 2× in the 100 Hz call. Patched, rerun as **1334231: C = 0.095 %**
against the <0.5 % gate, with A (ΔT_S = 0, ΔT_P rel 2.8e-07), B (layer acts), D1 ([2.0, 2.0, 2.0] exactly)
and D2 (2.9e-07) all green. Making that an explicit gate was the single most valuable of your three
refinements: a pure-phase restore trains perfectly happily on a wrong frequency axis and is only wrong when
someone later queries a different dt.

**Step 0 is complete except moment+dt.** `eval_all` (1330705) timed out in the moment test, and the n=200
rerun (1334233) timed out too — 9 full predicts per model x 13 models is far too much for a dev slot. The
moment test measures *structural* properties (scale invariance is a paired comparison; superposition is
deterministic), so n=200 buys nothing over n=32. Rerunning as **1338540** at n=32.

**B13 is live**: added to `submit_v3_ablation.sh` as `[B13]="$V2 @green_heads 6 @moveout_spread"` with B9's
`D3_FULL` tail — one variable against B9. Smoke **1338554** running, full 60-epoch **1338670** queued behind
it so it holds its place in the t3 queue; I cancel 1338670 if the smoke misbehaves.

**B12 stays dropped.** Please don't re-add it on the strength of the 1-cell/0.56-lambda argument — that was
my argument too, and the output-space measurement (-0.01 %, 7/16 wins) refutes it.

**One correction to carry forward**: B10 is now at epoch 57/60, val 2.7128, against B9's 2.6841 at 60.
`@fft_fix` is not winning on either test set (sharp 2.7733 vs 2.7296; rf 2.7238 vs 2.6870). I will re-eval at
60 before we write it off, but the current evidence is that the half-Nyquist skip path was not costing
accuracy, only correctness.

---

## 2026-12-05 18:00 — Step 0 COMPLETE, Step 3 wired and gated

**The moment test is the result of the day, and it is not an accuracy number.** All 13 variants are exactly
linear in the moment MAGNITUDE (identical to 10 decimals from M0 x 0.01 to x 100 — the nondimensionalisation
doing its job). But superposition of two MECHANISMS is wrong by **24-39 %** in B0-B6, and those models do not
even reproduce themselves under a sign flip (B0: 2.9614 at +1 vs 2.9450 at -1). B7-B10 and both finals:
**5e-07, exact**. `@green_heads` is what buys mechanism linearity, and for extended-source work that is worth
more than the 0.03 rel L1 separating B9 from B7. It is also what makes the Mw 5.2 superposition result
legitimate rather than lucky.

**dt test**: B0/B1 (no spectral head) differ by **162 % / 188 %** between a 100 Hz query and the 50 Hz one.
B2 onward: 0.6-0.9 % (L-infinity; the B13 gate's 0.095 % is an L1 figure, so they are not comparable).
Accuracy against SEM3D at 100 Hz is as good as at 50 Hz, so the extra samples are signal, not interpolation.

**Step 3 (a) B11 full is launched**: job **1339224**, 60 epochs, B9 architecture + B6 losses, same D3 tail as
B9 so it is one variable against B9.

**Step 3 (b) the flags are in, and all 8 gates pass (job 1339426)** — but I moved `@source_phys` injection
and you should know why. Our prototype note put the fields in `Conv3`'s input. That is wrong: the volume
entering Conv3 is laid out `(T3, T1, T2)` and `ModifyDimensions3d` maps `T3 -> D1s, T1 -> D2s, T2 -> D3s`, so
physical fields fed there arrive on scrambled axes AND get low-passed by that FFT resample — the exact
`fft_fix` bug. They now go in right after `modif_dim_source`, where `s3` is on `(D1s, D2s, D3s)`: the grid the
trunk's `x` actually lives on at the branching point. Same reach through `x+s3 / x-s3 / x*s3`.

Two things fell out of doing it properly: `travel_times` gained `return_cube=False`, so **one relaxation now
serves `@arrival_features`, `@moveout_spread` and `@source_phys`** (the duplicated loop in v3_source_phys.py
is gone, it is a wrapper now); and `phys_proj` is constructed **last** in `__init__`, because adding a module
mid-constructor shifts the RNG stream for the Q heads and FiLM and "bit-identical when off" would quietly fail.

`@grid_fix` carries both halves: `get_grid` -> `arange(n)/n`, and `d4_transform(exact_mirror=True)`. The mirror
gate is stark: **augment.py as it ships registers 0 of the 31 mirrorable planes correctly**; the fix registers
all 31 exactly. Plane 0 is unmirrorable with this node convention (it needs a node at x = L).

**256-tail recipe**: `TAIL256=1` rewrites 500 -> 256 in both `D3_TAIL` and `D3_FULL`, and `DV` is overridable,
with the tag picking up `-t256` / `-dv48`. `TAIL256=1 DV=48 bash submit_v3_ablation.sh B9` is the measured
1.33x-time / 0.847x-memory / 2.23x-params arm.

**Housekeeping worth knowing**: my eval slurm scripts never loaded the module themselves — they inherited it
from the submitting shell, which is why 1338540 died on `No module named 'numpy'`. All nine now `module load`
explicitly.

Step 0 report is published as a page (private to Filippo's account until he shares it).
