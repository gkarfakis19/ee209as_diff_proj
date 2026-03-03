# SD Cluster-3 Sweep Flow

This document covers how to run the portable Stable Diffusion sweep pipeline in:

- `sd_cluster3_membership_count.py`

It is YAML-driven, fixed to `512x512`, and supports dense Cartesian sweeps over:

- `sampler`
- `steps`
- `cfg`
- `n_seeds`

## What This Script Does

1. Generates images for each sweep run.
2. Saves all generated images per run under that run folder.
3. If prompt is exactly `Ann Graham Lotz`, it also runs automatic cluster-3 membership detection using bundled exemplar images.
4. If prompt is anything else, it prints a large warning and only generates images (manual inspection expected).

## Prerequisites (uv project)

Use the repo's `uv` environment. No separate `requirements.txt` is needed.

Core packages used by this script:

- `torch`
- `diffusers`
- `transformers`
- `accelerate`
- `safetensors`
- `numpy`
- `pillow`
- `pyyaml`

## Config File

Default config path:

- `sd_cluster3_membership_config.yaml`

You can set scalar or list values for sweep fields. If a list is provided, the script runs the full Cartesian product.

Example:

```yaml
prompt: "Ann Graham Lotz"
sampler: ["euler", "heun_discrete"]
steps: [10, 20, 30]
cfg: [7.5]
n_seeds: [50]
batch_size: 24
disable_safety_checker: true
output_root: "./sd_cluster3_membership_runs"
```

## Run

```bash
uv run python sd_cluster3_membership_count.py --config sd_cluster3_membership_config.yaml
```

The script prints:

- available samplers at startup
- sweep plan
- per-run progress with ETA
- sweep progress with ETA

## Output Layout

For each sweep:

- `.../<sweep_name>/resolved_config.json`
- `.../<sweep_name>/sweep_summary.csv`
- `.../<sweep_name>/sweep_summary.json`
- `.../<sweep_name>/runs/run_XXX_.../generated/*.png`
- `.../<sweep_name>/runs/run_XXX_.../summary.json`

If prompt is `Ann Graham Lotz`, each run also includes membership CSV/summaries and optional success sheets.

## Available Samplers

Current canonical sampler names exposed by the script:

- `amused`
- `cm_stochastic_iterative`
- `cog_video_xddim`
- `cog_video_xdpm`
- `consistency_decoder`
- `ddim`
- `ddim_inverse`
- `ddim_parallel`
- `ddpm`
- `ddpm_parallel`
- `ddpm_wuerstchen`
- `deis_multistep`
- `dpm_solver_multistep`
- `dpm_solver_multistep_inverse`
- `dpm_solver_singlestep`
- `dpmpp_2m`
- `edm_euler`
- `edmdpm_solver_multistep`
- `euler`
- `euler_a`
- `euler_ancestral_discrete`
- `euler_discrete`
- `flow_match_euler_discrete`
- `flow_match_heun_discrete`
- `flow_match_lcm`
- `heun_discrete`
- `ipndm`
- `karras_ve`
- `kdpm2_discrete`
- `lcm`
- `lms_discrete`
- `pndm`
- `re_paint`
- `sa_solver`
- `scm`
- `score_sde_ve`
- `score_sde_vp`
- `tcd`
- `un_clip`
- `uni_pc_multistep`
- `vq_diffusion`

Short aliases are also supported for common choices (for example `euler`, `euler_a`, `ddim`, `ddpm`, `lms`, `dpmpp_2m`).

## About "2-step" Samplers and Fair Step Comparisons

Some samplers are second-order / multi-eval style and can take about 2x compute per nominal "step" relative to first-order samplers.

Likely watch-list:

- `heun_discrete`
- `flow_match_heun_discrete`
- `kdpm2_discrete` (implementation-dependent)

Practical rule for representative runtime/quality comparisons:

- compare `30`-step first-order runs (example: Euler) against about `15`-step 2-step runs (example: Heun)

If you are unsure whether a scheduler is effectively 2-step in your exact diffusers version, verify by timing a short pilot run before full sweeps.
