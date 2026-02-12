# LAION Shard Runner Guide

## 1) Setup

1. Install `uv` if needed. Highly recommended as a package manager. You can also use `pip`, but uv is easier.
2. In the project folder, install dependencies:

```bash
uv sync
```

## 2) Pick Your Shard Index

Each person uses a unique shard index.

- Edit the provided `dl_config.yaml` and `config_embed.yaml`.
- Set the same `shard_index` in both files.
- If your index is `2`, set `shard_index: 2`.
- Do not reuse someone else's shard index.

## 3) Download Your Shard Subset

The downloader assigns disjoint parquet-file subsets per shard index.

Run:

```bash
uv run python prepare_laion_dataset.py --config dl_config.yaml
```

Notes:
- Downloads are resumable. Re-running continues from existing files.
- Resume starts from `(latest downloaded index + 1)` and does not backfill older missing indices.
- If you cannot reach `target_images`, increase `max_records` in `dl_config.yaml`.
- CLI only accepts `--config`; put every setting in YAML.

## 4) Edit Embedding Config

In the provided `config_embed.yaml`, update:

- `dataset_dir` to `./data/laion2b_aesthetic/shard_<YOUR_INDEX>/source`
- `shard_index` to your assigned index
- `batch_size` for your GPU
- `images_per_output_file` as needed
- `max_embeds` (optional cap; set `null` for no cap)

## 5) Run Embedding

```bash
uv run python main.py --config config_embed.yaml
```

Embedding resumes automatically from existing output parts:
- finds the highest existing `part_<k>` for that shard
- starts writing at `part_<k+1>`
- skips the first `(k+1) * images_per_output_file` input images (zero-based part indexing)

Output files are `.npz` parts containing:
- `filenames` (for example `laion_00000500.jpg`)
- `embeddings` (512-d CLIP vectors)

`laion_<N>.jpg` uses the 1-based global LAION row index `N`, not a shard-local counter.
So `laion_00000500.jpg` corresponds to the 500th LAION record in this indexing scheme.


## 6) Batch Size Guidance

Start conservative (256-512) and scale up:

During execution, run `nvidia-smi` to monitor VRAM usage.
If you still have free VRAM, increase `batch_size` by 2x until you start to hit CUDA OOM.

## 7) Useful Checks

Count downloaded images:

```bash
find data/laion2b_aesthetic/shard_<YOUR_INDEX>/source -type f -name '*.jpg' | wc -l
```

Inspect one output file:

```bash
uv run python - <<'PY'
import numpy as np
d=np.load("embeddings/shard_<YOUR INDEX>_part_0.npz")
print(d.files)
print(d["filenames"].shape, d["embeddings"].shape)
print(d["filenames"][:3])
print(d["embeddings"][:3])
PY
```
