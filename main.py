import argparse
import re
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoProcessor, CLIPModel

DEFAULT_MODEL = "openai/clip-vit-base-patch32"
DEFAULT_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
LAION_FILENAME_PATTERN = re.compile(r"^laion_(\d+)\.[^.]+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed an image dataset shard with CLIP and save 512-d vectors."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config file.")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    required = ["dataset_dir", "batch_size"]
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    shard_index = int(raw.get("shard_index", 0))
    batch_size = int(raw["batch_size"])
    images_per_output_file = int(raw.get("images_per_output_file", 50000))
    max_embeds_raw = raw.get("max_embeds")
    max_embeds = None if max_embeds_raw is None else int(max_embeds_raw)
    if shard_index < 0:
        raise ValueError(f"shard_index must be >= 0, got {shard_index}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if images_per_output_file <= 0:
        raise ValueError(
            f"images_per_output_file must be > 0, got {images_per_output_file}"
        )
    if max_embeds is not None and max_embeds <= 0:
        raise ValueError(f"max_embeds must be > 0 when set, got {max_embeds}")

    cfg = {
        "dataset_dir": Path(raw["dataset_dir"]).expanduser().resolve(),
        "shard_index": shard_index,
        "batch_size": batch_size,
        "images_per_output_file": images_per_output_file,
        "max_embeds": max_embeds,
        "model_name": raw.get("model_name", DEFAULT_MODEL),
        "device": raw.get("device", "auto"),
        "output_file_template": raw.get(
            "output_file_template", "embeddings/shard_{shard_index}_part_{part_index}.npz"
        ),
        "image_extensions": tuple(
            ext.lower() for ext in raw.get("image_extensions", DEFAULT_EXTENSIONS)
        ),
    }
    return cfg


def resolve_device(device_name: str) -> str:
    if device_name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable. Falling back to CPU.")
        return "cpu"
    return device_name


def list_images(dataset_dir: Path, image_extensions: Sequence[str]) -> List[Path]:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset_dir does not exist: {dataset_dir}")

    ext_set = set(image_extensions)
    images = [
        p
        for p in dataset_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in ext_set
    ]
    images.sort()
    return images


def render_output_file(
    output_file_template: str, shard_index: int, part_index: int
) -> Path:
    if "{part_index}" in output_file_template:
        rendered = output_file_template.format(
            shard_index=shard_index, part_index=part_index
        )
        return Path(rendered).expanduser()

    rendered = output_file_template.format(shard_index=shard_index)
    path = Path(rendered).expanduser()
    if part_index == 0:
        return path
    return path.with_name(f"{path.stem}_part_{part_index}{path.suffix}")


def canonical_laion_filename(image_path: Path) -> str:
    filename = image_path.name
    match = LAION_FILENAME_PATTERN.match(filename)
    if match:
        return filename
    raise ValueError(
        "Could not parse LAION global index from filename. Expected names like "
        "'laion_<global_index>.jpg'. "
        f"Got: {filename}"
    )


def find_last_saved_part_index(output_file_template: str, shard_index: int) -> Optional[int]:
    if "{part_index}" in output_file_template:
        token = "__PART_INDEX__"
        template_path = Path(
            output_file_template.format(shard_index=shard_index, part_index=token)
        ).expanduser()
        parent = template_path.parent
        if not parent.exists():
            return None

        pattern = re.compile(
            "^"
            + re.escape(template_path.name).replace(re.escape(token), r"(\d+)")
            + "$"
        )
        last_part_index: Optional[int] = None
        for candidate in parent.iterdir():
            if not candidate.is_file():
                continue
            match = pattern.fullmatch(candidate.name)
            if match is None:
                continue
            part_index = int(match.group(1))
            if last_part_index is None or part_index > last_part_index:
                last_part_index = part_index
        return last_part_index

    base_path = render_output_file(output_file_template, shard_index, 0)
    parent = base_path.parent
    if not parent.exists():
        return None

    pattern = re.compile(
        rf"^{re.escape(base_path.stem)}(?:_part_(\d+))?{re.escape(base_path.suffix)}$"
    )
    last_part_index: Optional[int] = None
    for candidate in parent.iterdir():
        if not candidate.is_file():
            continue
        match = pattern.fullmatch(candidate.name)
        if match is None:
            continue
        part_index = int(match.group(1)) if match.group(1) is not None else 0
        if last_part_index is None or part_index > last_part_index:
            last_part_index = part_index
    return last_part_index


def compute_resume_state(
    output_file_template: str,
    shard_index: int,
    images_per_output_file: int,
) -> Tuple[int, int]:
    last_part_index = find_last_saved_part_index(output_file_template, shard_index)
    if last_part_index is None:
        return 0, 0

    next_part_index = last_part_index + 1
    resume_image_index = next_part_index * images_per_output_file
    return next_part_index, resume_image_index


def run_embedding_pipeline(
    image_paths: Sequence[Path],
    model: CLIPModel,
    processor: AutoProcessor,
    batch_size: int,
    device: str,
    shard_index: int,
    output_file_template: str,
    images_per_output_file: int,
    starting_part_index: int,
) -> int:
    buffered_filenames: List[str] = []
    buffered_chunks: List[np.ndarray] = []
    buffered_count = 0
    part_index = starting_part_index

    def extract_image_embeddings(image_features_output: object) -> torch.Tensor:
        if isinstance(image_features_output, torch.Tensor):
            return image_features_output
        if hasattr(image_features_output, "image_embeds"):
            return image_features_output.image_embeds
        if hasattr(image_features_output, "pooler_output"):
            pooled = image_features_output.pooler_output
            if pooled.ndim != 2:
                raise TypeError(
                    "Unsupported pooler_output shape: "
                    f"{tuple(pooled.shape)}"
                )
            if pooled.shape[-1] == 512:
                return pooled
            if hasattr(model, "visual_projection"):
                in_features = model.visual_projection.in_features
                if pooled.shape[-1] == in_features:
                    return model.visual_projection(pooled)
            raise TypeError(
                "Unsupported pooled embedding size: "
                f"{pooled.shape[-1]}"
            )
        raise TypeError(
            "Unsupported get_image_features output type: "
            f"{type(image_features_output).__name__}"
        )

    def flush_part(num_rows: int) -> None:
        nonlocal buffered_filenames, buffered_chunks, buffered_count, part_index
        stacked = np.concatenate(buffered_chunks, axis=0)
        part_filenames = buffered_filenames[:num_rows]
        part_embeddings = stacked[:num_rows].astype(np.float32)
        output_file = render_output_file(output_file_template, shard_index, part_index)
        save_embeddings(output_file, part_filenames, part_embeddings)
        part_index += 1

        remaining_filenames = buffered_filenames[num_rows:]
        remaining_embeddings = stacked[num_rows:]
        buffered_filenames = remaining_filenames
        buffered_chunks = [remaining_embeddings] if len(remaining_filenames) > 0 else []
        buffered_count = len(remaining_filenames)

    with tqdm(
        range(0, len(image_paths), batch_size),
        desc="Embed progress",
        unit="batch",
    ) as batch_starts, torch.inference_mode():
        for start in batch_starts:
            batch_paths = image_paths[start : start + batch_size]
            batch_images = []
            batch_filenames = []

            for img_path in batch_paths:
                filename = canonical_laion_filename(img_path)
                try:
                    with Image.open(img_path) as img:
                        batch_images.append(img.convert("RGB"))
                except Exception:
                    continue
                batch_filenames.append(filename)

            if batch_images:
                inputs = processor(images=batch_images, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(device)
                image_features_output = model.get_image_features(pixel_values=pixel_values)
                image_features = extract_image_embeddings(image_features_output)
                batch_embeddings = image_features.cpu().numpy().astype(np.float32)

                if batch_embeddings.shape[1] != 512:
                    raise RuntimeError(
                        f"Expected 512-d embeddings from CLIP, got shape {batch_embeddings.shape}"
                    )

                buffered_chunks.append(batch_embeddings)
                buffered_filenames.extend(batch_filenames)
                buffered_count += batch_embeddings.shape[0]

                while buffered_count >= images_per_output_file:
                    flush_part(images_per_output_file)

    if buffered_count > 0:
        flush_part(buffered_count)

    return part_index


def save_embeddings(
    output_file: Path,
    filenames: Sequence[str],
    embeddings: np.ndarray,
) -> None:
    if len(filenames) != embeddings.shape[0]:
        raise ValueError(
            "filenames length must match embedding rows: "
            f"{len(filenames)} vs {embeddings.shape[0]}"
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_file,
        filenames=np.array(filenames, dtype=str),
        embeddings=embeddings,
    )


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config))

    all_images = list_images(cfg["dataset_dir"], cfg["image_extensions"])

    max_embeds = cfg["max_embeds"]
    dataset_images = all_images if max_embeds is None else all_images[:max_embeds]
    total_candidate_images = len(dataset_images)
    start_part_index, resume_image_index = compute_resume_state(
        output_file_template=cfg["output_file_template"],
        shard_index=cfg["shard_index"],
        images_per_output_file=cfg["images_per_output_file"],
    )
    if start_part_index == 0:
        print(
            "Embedding start: no prior part files found. "
            f"Processing up to {total_candidate_images} images."
        )
    else:
        skipped_images = min(resume_image_index, total_candidate_images)
        print(
            "Embedding resume: "
            f"last_part={start_part_index - 1}, "
            f"next_part={start_part_index}, "
            f"skipping_first_images={skipped_images}."
        )
    dataset_images = dataset_images[resume_image_index:]

    if not dataset_images:
        if resume_image_index > 0:
            print("Embedding resume: nothing left to process after skip window.")
            return
        output_file = render_output_file(
            output_file_template=cfg["output_file_template"],
            shard_index=cfg["shard_index"],
            part_index=0,
        )
        save_embeddings(output_file, [], np.zeros((0, 512), dtype=np.float32))
        return

    device = resolve_device(cfg["device"])

    processor = AutoProcessor.from_pretrained(cfg["model_name"])
    model = CLIPModel.from_pretrained(cfg["model_name"]).to(device)
    model.eval()

    run_embedding_pipeline(
        image_paths=dataset_images,
        model=model,
        processor=processor,
        batch_size=cfg["batch_size"],
        device=device,
        shard_index=cfg["shard_index"],
        output_file_template=cfg["output_file_template"],
        images_per_output_file=cfg["images_per_output_file"],
        starting_part_index=start_part_index,
    )


if __name__ == "__main__":
    main()
