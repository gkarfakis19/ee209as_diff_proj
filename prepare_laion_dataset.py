import argparse
import html
import io
import math
import re
import threading
from bisect import bisect_right
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import requests
import pyarrow.parquet as pq
import yaml
from datasets import load_dataset
from huggingface_hub import list_repo_files
from PIL import Image
from tqdm.auto import tqdm

DEFAULT_DATASET = "laion/laion2B-en-aesthetic"
DEFAULT_TOTAL_IMAGES_ESTIMATE = 51_800_000
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/123.0 Safari/537.36"
)
_thread_local = threading.local()
LAION_FILENAME_PATTERN = re.compile(r"^laion_(\d+)\.[^.]+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download a sharded LAION subset with minimal overlap across workers. "
            "Config is loaded from YAML."
        )
    )
    parser.add_argument("--config", default="dl_config.yaml", help="Path to YAML config.")
    return parser.parse_args()


def load_config(path: Path) -> Dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    cfg: Dict[str, object] = {
        "dataset_name": raw.get("dataset_name", DEFAULT_DATASET),
        "total_images_estimate": int(
            raw.get("total_images_estimate", DEFAULT_TOTAL_IMAGES_ESTIMATE)
        ),
        "num_shards": int(raw.get("num_shards", 5)),
        "shard_index": int(raw.get("shard_index", 0)),
        "target_images": int(raw.get("target_images", 1_000_000)),
        "max_records": int(raw.get("max_records", 10_000_000)),
        "workers": int(raw.get("workers", 64)),
        "timeout": float(raw.get("timeout", 12.0)),
        "progress_every": int(raw.get("progress_every", 1000)),
        "max_download_bytes": int(raw.get("max_download_bytes", 25 * 1024 * 1024)),
        "source_dir": str(
            raw.get("source_dir", "./data/laion2b_aesthetic/shard_{shard_index}/source")
        ),
        "user_agent": str(raw.get("user_agent", DEFAULT_USER_AGENT)),
    }

    num_shards = int(cfg["num_shards"])
    shard_index = int(cfg["shard_index"])
    if num_shards <= 0:
        raise ValueError("num_shards must be > 0")
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index must be in [0, {num_shards - 1}]")
    if int(cfg["target_images"]) <= 0:
        raise ValueError("target_images must be > 0")
    if int(cfg["max_records"]) <= 0:
        raise ValueError("max_records must be > 0")
    if int(cfg["workers"]) <= 0:
        raise ValueError("workers must be > 0")
    if float(cfg["timeout"]) <= 0:
        raise ValueError("timeout must be > 0")
    if int(cfg["progress_every"]) <= 0:
        raise ValueError("progress_every must be > 0")
    if int(cfg["max_download_bytes"]) <= 0:
        raise ValueError("max_download_bytes must be > 0")

    return cfg


def resolve_path(template: str, shard_index: int) -> Path:
    return Path(template.format(shard_index=shard_index)).expanduser().resolve()


def get_session(user_agent: str) -> requests.Session:
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": user_agent})
        _thread_local.session = session
    return session


def assign_parquet_files(
    dataset_name: str,
    num_shards: int,
    shard_index: int,
) -> Tuple[List[str], List[str], int, int, int]:
    all_files = sorted(
        f
        for f in list_repo_files(dataset_name, repo_type="dataset")
        if f.endswith(".parquet")
    )
    if not all_files:
        raise RuntimeError(f"No parquet files found for dataset: {dataset_name}")

    total_files = len(all_files)
    start_idx = (total_files * shard_index) // num_shards
    end_idx = (total_files * (shard_index + 1)) // num_shards
    assigned_files = all_files[start_idx:end_idx]
    return all_files, assigned_files, total_files, start_idx, end_idx


def get_parquet_row_counts(dataset_name: str, parquet_files: Sequence[str]) -> List[int]:
    counts: List[int] = []
    for file_name in parquet_files:
        path = f"hf://datasets/{dataset_name}/{file_name}"
        metadata = pq.read_metadata(path)
        counts.append(int(metadata.num_rows))
    return counts


def iter_candidate_urls(
    dataset_name: str,
    all_files: Sequence[str],
    start_file_idx: int,
    end_file_idx: int,
    row_prefix: Sequence[int],
    start_global_index: int,
    max_records: int,
) -> Iterator[Tuple[int, str]]:
    if start_global_index < 1:
        raise ValueError(f"start_global_index must be >= 1, got {start_global_index}")

    start_zero_based = start_global_index - 1
    effective_start_file_idx = max(start_file_idx, bisect_right(row_prefix, start_zero_based) - 1)
    scanned_rows = 0
    for file_idx in range(effective_start_file_idx, end_file_idx):
        file_name = all_files[file_idx]
        ds = load_dataset(
            dataset_name,
            split="train",
            streaming=True,
            data_files=[file_name],
        )
        base_global_idx = int(row_prefix[file_idx])
        row_offset = 0
        if file_idx == effective_start_file_idx:
            row_offset = max(0, start_zero_based - base_global_idx)
        for row_in_file, row in enumerate(ds):
            if row_in_file < row_offset:
                continue
            if scanned_rows >= max_records:
                return
            scanned_rows += 1
            url = row.get("URL")
            if not url:
                continue
            # 1-based global index so laion_00000500.jpg means the 500th LAION record.
            global_idx = base_global_idx + row_in_file + 1
            yield global_idx, html.unescape(str(url))


def fetch_image(
    record: Tuple[int, str],
    source_dir: Path,
    timeout: float,
    max_download_bytes: int,
    shard_index: int,
    user_agent: str,
) -> Optional[Path]:
    idx, url = record
    out_path = source_dir / f"laion_{idx:08d}.jpg"
    if out_path.exists():
        return None

    try:
        session = get_session(user_agent=user_agent)
        with session.get(url, timeout=timeout, stream=True, allow_redirects=True) as resp:
            if resp.status_code != 200:
                return None

            content_type = resp.headers.get("Content-Type", "").lower()
            if content_type and "image" not in content_type and "octet-stream" not in content_type:
                return None

            data = bytearray()
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                data.extend(chunk)
                if len(data) > max_download_bytes:
                    return None
            if len(data) < 1024:
                return None

        with Image.open(io.BytesIO(bytes(data))) as image:
            rgb = image.convert("RGB")
            tmp_path = out_path.with_suffix(".tmp")
            rgb.save(tmp_path, format="JPEG", quality=92)
            tmp_path.replace(out_path)
        return out_path
    except Exception:
        return None


def scan_downloaded_index_state(source_dir: Path) -> Tuple[int, Optional[int]]:
    count = 0
    latest_index: Optional[int] = None
    for path in source_dir.glob("laion_*.jpg"):
        match = LAION_FILENAME_PATTERN.match(path.name)
        if not match:
            continue
        idx = int(match.group(1))
        count += 1
        if latest_index is None or idx > latest_index:
            latest_index = idx
    return count, latest_index


def download_source_images(cfg: Dict[str, object], source_dir: Path) -> None:
    target_images = int(cfg["target_images"])
    max_records = int(cfg["max_records"])
    workers = int(cfg["workers"])
    timeout = float(cfg["timeout"])
    progress_every = int(cfg["progress_every"])
    max_download_bytes = int(cfg["max_download_bytes"])
    dataset_name = str(cfg["dataset_name"])
    shard_index = int(cfg["shard_index"])
    num_shards = int(cfg["num_shards"])
    user_agent = str(cfg["user_agent"])
    source_dir.mkdir(parents=True, exist_ok=True)
    current_count, latest_index = scan_downloaded_index_state(source_dir)
    if current_count >= target_images:
        print(
            "Download skip: target already satisfied. "
            f"existing_images={current_count}, target_images={target_images}."
        )
        return

    all_files, assigned_files, _total_parquet_files, start_idx, end_idx = assign_parquet_files(
        dataset_name=dataset_name,
        num_shards=num_shards,
        shard_index=shard_index,
    )
    if not assigned_files:
        raise RuntimeError(
            f"No parquet files assigned for shard {shard_index} out of {num_shards}."
        )
    row_counts = get_parquet_row_counts(dataset_name=dataset_name, parquet_files=all_files)
    row_prefix: List[int] = [0]
    for c in row_counts:
        row_prefix.append(row_prefix[-1] + c)
    estimated_row_start = row_prefix[start_idx] + 1
    estimated_row_end = row_prefix[end_idx]
    resume_start_index = estimated_row_start
    if latest_index is not None:
        resume_start_index = max(resume_start_index, latest_index + 1)

    print(
        f"Shard {shard_index}/{num_shards - 1}: "
        f"parquet files [{start_idx}:{end_idx}] => {len(assigned_files)} files; "
        f"estimated 1-based row range [{estimated_row_start}:{estimated_row_end}]"
    )
    if latest_index is None:
        print(f"Download start: no existing files found. start_index={resume_start_index}.")
    else:
        skipped_indices = max(0, resume_start_index - estimated_row_start)
        print(
            "Resuming from latest downloaded index "
            f"{latest_index}; next attempted index={resume_start_index}."
        )
        print(
            "Download resume: "
            f"skipping_assigned_prefix={skipped_indices} indices "
            f"(from {estimated_row_start} to {resume_start_index - 1})."
        )

    if resume_start_index > estimated_row_end:
        raise RuntimeError(
            "Resume index is beyond this shard's assigned range. "
            f"latest_index={latest_index}, shard_range=[{estimated_row_start}:{estimated_row_end}]."
        )

    print(
        f"Downloading into {source_dir} "
        f"(target={target_images}, max_records={max_records}, workers={workers})"
    )

    url_iter = iter_candidate_urls(
        dataset_name=dataset_name,
        all_files=all_files,
        start_file_idx=start_idx,
        end_file_idx=end_idx,
        row_prefix=row_prefix,
        start_global_index=resume_start_index,
        max_records=max_records,
    )
    submitted = 0
    saved_total = current_count
    saved_this_run = 0
    futures = set()
    exhausted = False
    images_needed = target_images - current_count
    total_ticks = math.ceil(images_needed / progress_every)
    completed_ticks = 0

    with tqdm(
        total=total_ticks,
        desc="Download progress",
        unit=f"{progress_every}img",
    ) as progress_bar, ThreadPoolExecutor(max_workers=workers) as executor:
        while saved_total < target_images:
            while len(futures) < workers * 3 and submitted < max_records:
                try:
                    record = next(url_iter)
                except StopIteration:
                    exhausted = True
                    break
                futures.add(
                    executor.submit(
                        fetch_image,
                        record,
                        source_dir,
                        timeout,
                        max_download_bytes,
                        shard_index,
                        user_agent,
                    )
                )
                submitted += 1

            if not futures:
                break

            done, futures = wait(futures, return_when=FIRST_COMPLETED)
            for fut in done:
                out_path = fut.result()
                if out_path is not None:
                    saved_total += 1
                    saved_this_run += 1
                    desired_ticks = saved_this_run // progress_every
                    if saved_total >= target_images and (saved_this_run % progress_every) != 0:
                        desired_ticks += 1
                    if desired_ticks > completed_ticks:
                        progress_bar.update(desired_ticks - completed_ticks)
                        completed_ticks = desired_ticks
                if saved_total >= target_images:
                    break

            if exhausted and not futures:
                break

    final_count, _final_latest = scan_downloaded_index_state(source_dir)
    if final_count < target_images:
        raise RuntimeError(
            "Not enough successful image downloads for this shard. "
            f"Downloaded {final_count}/{target_images}. "
            "Increase max_records or use fewer target_images per shard."
        )
    print(f"Download complete: {final_count} images in {source_dir}")


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config))

    shard_index = int(cfg["shard_index"])
    num_shards = int(cfg["num_shards"])
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index must be in [0, {num_shards - 1}]")
    if int(cfg["target_images"]) <= 0:
        raise ValueError("target_images must be > 0")
    if int(cfg["max_records"]) <= 0:
        raise ValueError("max_records must be > 0")

    source_dir = resolve_path(str(cfg["source_dir"]), shard_index=shard_index)

    download_source_images(cfg=cfg, source_dir=source_dir)


if __name__ == "__main__":
    main()
