The main script is `train.py`. It trains the models based on the chosen configuration. Scripts `launch_ffno.sh` and `launch_mifno.sh` shows how to define the variables to train the models.

Before training, you should create folders `logs/loss` and `logs/models` at the directory root to store the loss functions and the trained models.

Multi-GPU training is implemented with horovod. It can be changed depending on your computing centre. Same for the `launch_ffno.sh` and `launch_mifno.sh`, adapt the syntax to your computing environment.

## MIFNO_ND: dimensionless MIFNO (FWI report, ch. 14)

`mifno_nd_model.py`, `scaling.py`, `GeologyTracesSourceDatasetND` (in `dataloaders.py`), `@model_type MIFNO_ND` in `train.py`.

- **Inputs** renormalised per sample: `log(Vs/V0)` (V0 = harmonic mean of Vs); source = position / L + unit moment tensor `M/|M|`.
- **P-net coordinates** built on the fly in reference wavelengths `x/λ0` (λ0 = V0/fmax), divided by the HEMEWS value (~18.1), so larger domains (in wavelengths) map beyond 1. Domain size, dt, fmax and ρ come from optional HDF5 attributes `Lx, Ly, Lz, dt, fmax, rho` (HEMEWS defaults otherwise).
- **Time index at the Q heads**: t̂ = n·dt·fmax, encoded with `@n_time_freqs` sin/cos features up to fmax, computed from the output length.
- **FiLM Q heads** conditioned on the dimensionless vector (Vmax/Vmin, L/λ0, Lz/Lx, dt·fmax, Vs_src/V0) and the source.
- **Output** û = u / U with U = c_ref·M0·fmax / (ρ·Vs_src^1.5·V0^1.5·R), linear in M0. On HEMEWS-3D the log-amplitude spread is 0.83 raw, 0.41 with the former `1e-8 Vs² R`, and 0.37 with U. `c_ref` comes from `compute_scale_stats.py`.

Slurm (Jean Zay, H100, project odr): `slurm/submit.sh [smoke]` stages the data to `$SCRATCH/HEMEWS3D`, then trains; it resubmits itself until done.
