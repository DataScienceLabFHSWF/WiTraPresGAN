# AGENTS.md — WiTraPresGAN

Paper 2 codebase: TimeGAN-based synthetic data generation for
press-hardening (and Tennessee Eastman) time series.

## Branching

* `main` is frozen at tag `v1.0-thesis-submission`.
* All v2 work lands on `v2-publication`.

## Known issues (priority order)

1. **P0 — Hardcoded `cuda:1`.** `main_TE.py` does
   `args.device = torch.device("cuda:1")` regardless of what the user
   passed. Fixed in v2 by honouring `args.device` and falling back
   correctly when CUDA is unavailable.

2. **P0 — Two near-identical entry points.** `main.py` (FEM) and
   `main_TE.py` (TEP) duplicate most of the train/eval loop. v2
   consolidates into `src/witrapres_gan/cli.py` with a `--task`
   switch.

3. **P0 — 20 nearly-identical shell scripts.** `run_TE_10.sh` …
   `run_TE_90.sh` and `run_FEM_10.sh` … `run_FEM_90.sh` only differ in
   `--data_fraction`. Replace with one parameterised script + a config
   sweep.

4. **P1 — Stale dependencies.** `requirements.txt` pins PyTorch 1.7.
   v2 targets PyTorch 2.2+. Re-pin everything via `pip-compile`.

5. **P1 — Metrics.** v1 reports feature-prediction MAE and one-step
   prediction. Add MMD (with RBF kernel sweep) and Context-FID
   (Jeha et al. 2022) as the primary distributional metrics.

6. **P2 — Baselines.** Add Diffusion-TS (Yuan & Qiao 2024) and CSDI
   (Tashiro et al. 2021) as comparison generators.

## Conventions for v2 code

* `src/witrapres_gan/` is the library; `main*.py` become thin wrappers
  marked `DeprecationWarning`.
* Configs in `configs/*.yaml` parsed via `pydantic`.
* One shell script `scripts/run_sweep.sh` iterates over data fractions
  and seeds.
* `--device` is parsed by `torch.device(args.device)` directly; CUDA
  index is the caller's choice via `CUDA_VISIBLE_DEVICES`.

## Reuse

* Generated samples remain under `output/<exp>/` and are consumed by
  `PressHardeningKnowledgeGraph` for synthetic-incident replay during
  evaluation.

## Compute

* Full sweep budget: 560 GPU-h. See workspace `AGENTS.md` §7. Reuse
  v1 checkpoints from `output/` where the model architecture has not
  changed.

## Do not

* Do not delete `main.py` / `main_TE.py`; replace their bodies with
  shim imports so existing scripts keep working.
* Do not bump the PyTorch pin without rerunning the FEM sanity check.
