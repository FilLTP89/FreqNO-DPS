# External models in the comparison pool

Status of outside architectures considered as baselines for MIFNO v3. The runnable pool is the
`--model` list of `MIFNO/models/plot_compare.py` / `eval_v3.py`, which takes *our* trained
checkpoints; an entry only enters it once a checkpoint trained on our pipeline exists.

| model | what it is | code / weights | in runnable pool? |
|---|---|---|---|
| Daedalus (ETHZ) | frozen functional autoencoder + transformer processor, general operator learning | **none published** (site has no code link; arXiv only) | no — related work only |
| GAOT | Geometry-Aware Operator Transformer | `github.com/camlab-ethz/GAOT` (NeurIPS 2025, no license file) | candidate |
| RIGNO-12 | Region Interaction Graph Neural Operator | `github.com/camlab-ethz/rigno` (MIT) | candidate |

## Daedalus — checked 2026-12-04

Mousavi, Lingsch, Mishra & De Lorenzis, *Self-Supervised Learning of Universal Latent Spaces for
Operator Learning*, arXiv:2611.05735 (v1, 3 Nov 2026), site https://daedalus.ethz.ch.

**Not a seismological model.** It is a general operator-learning framework: a functional
autoencoder (mean-aggregating encoder + conditional neural-field decoder, embeddings on a
hypersphere) pre-trained *only on synthetic radial sines on the unit disk*, then frozen and reused
for every downstream operator, with a transformer processor over k-means partition embeddings
(2-D rotary position embeddings; lead time injected by FiLM). Benchmarks: 28 problems, 17
time-dependent — incompressible/compressible flow, acoustic waves (AWA), Helmholtz, Poisson,
static elasticity, steady flow past airfoils/bluff bodies. All 2-D (128² / 512² grids or point
clouds). Metric: median relative L1 per channel. Beats GAOT on 23/28 and RIGNO-12 on all 24 it
was trained on; GAOT's mean per-problem error is 23% above it, RIGNO-12's 265%.

Why it cannot join the runnable pool now:

1. **No code and no weights.** The homepage's only external link is the arXiv abstract; no GitHub,
   Zenodo, HuggingFace or license for code. A baseline would have to be reimplemented from the
   paper, including pre-training the backbone.
2. **Shape mismatch.** The backbone encodes *one scalar channel at a time* on a 2-D point cloud.
   Our operator maps a 32³ geology plus source parameters to 32×32 receivers × 3 components ×
   500–1000 time samples. The paper's own 3-D claim is a projection, not a measurement.
3. **Time handling is autoregressive rollout** (blocks of 8 indices, 15 snapshots kept), whereas
   MIFNO predicts the full band-limited trace in one shot. A 10 s record at 100 Hz is ~125 rollout
   blocks; our time studies already show that anything but full-window prediction costs accuracy
   (variable windows ~20%, native off-window runs fail outright).

Two ideas from it that *are* cheap to test in our code, independent of the architecture:

- **Cooldown schedule.** Train the processor in latent (cached-embedding) space under a latent
  loss, then spend the final fifth of the epochs decoding under the physical loss. Reported: 31%
  below the latent loss on steady problems, no harm on evolution problems, +16% training time;
  the pure physical loss was *worse* on evolution problems (+22%, and +71% on AWA-Layer). Our
  analogue is spectral-target training followed by a time-domain fine-tune — close to the existing
  BSP fine-tune, and consistent with BSP-from-scratch being bad (2.03) while BSP fine-tuning
  helped (val 1.566 < 1.574).
- **Target/input embedding cache.** They remove the frozen encoder/decoder from every step and
  note the saving "would matter most for three-dimensional problems". Our geology encoder is cheap
  next to the spectral layers, so the expected gain on 2400 s/epoch is small — low priority.

**Recommendation:** keep Daedalus as related work; if an external baseline is wanted in the
runnable pool, use GAOT and RIGNO, which are public, are the baselines Daedalus itself is measured
against, and already handle point clouds with varying geometry.
