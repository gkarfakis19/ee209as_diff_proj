import argparse
import csv
import inspect
import itertools
import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np
import torch
import yaml
from diffusers import StableDiffusionPipeline
from diffusers.models.attention_processor import AttnProcessor2_0
from diffusers import schedulers as diffusers_schedulers
from diffusers.schedulers.scheduling_utils import SchedulerMixin
from PIL import Image, ImageDraw, ImageOps


# Bundled cluster-3 reference samples from:
# sd14_generations/ann_graham_lotz_500_512_euler30_cfg75 (cluster_id=3)
BUNDLED_EXEMPLAR_FILES = [
    "seed_0025711977.png",
    "seed_0165858562.png",
    "seed_0513660985.png",
    "seed_1022661297.png",
    "seed_1841032582.png",
]

# Calibrated on Euler-30 baseline run (same prompt/model/cfg/resolution).
BASELINE_THRESH_CENTROID = 16.478586196899414
BASELINE_THRESH_EXEMPLAR = 16.196632385253906
BASELINE_FEATURE_SIZE = 64
BASELINE_PROMPT = "Ann Graham Lotz"
BASELINE_SAMPLER = "euler"
BASELINE_STEPS = 30
BASELINE_CFG = 7.5
BASELINE_SIZE = (512, 512)


def camel_to_snake(name: str) -> str:
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return s.lower()


def build_sampler_registry() -> Tuple[Dict[str, Type[SchedulerMixin]], List[str]]:
    registry: Dict[str, Type[SchedulerMixin]] = {}
    class_names: List[str] = []
    name_to_cls: Dict[str, Type[SchedulerMixin]] = {}

    for name in dir(diffusers_schedulers):
        obj = getattr(diffusers_schedulers, name)
        if not inspect.isclass(obj):
            continue
        if not issubclass(obj, SchedulerMixin):
            continue
        if name == "SchedulerMixin" or not name.endswith("Scheduler"):
            continue
        if "Ancestral" in name and name != "EulerAncestralDiscreteScheduler":
            continue

        cls = obj
        name_to_cls[name] = cls
        class_names.append(name)

        name_no_suffix = name[: -len("Scheduler")]
        keys = {
            name.lower(),
            name_no_suffix.lower(),
            camel_to_snake(name),
            camel_to_snake(name_no_suffix),
        }
        for key in keys:
            registry.setdefault(key, cls)

    friendly_aliases = {
        "euler": "EulerDiscreteScheduler",
        "euler_a": "EulerAncestralDiscreteScheduler",
        "ddim": "DDIMScheduler",
        "ddpm": "DDPMScheduler",
        "pndm": "PNDMScheduler",
        "lms": "LMSDiscreteScheduler",
        "heun": "HeunDiscreteScheduler",
        "deis": "DEISMultistepScheduler",
        "unipc": "UniPCMultistepScheduler",
        "kdpm2": "KDPM2DiscreteScheduler",
        "ipndm": "IPNDMScheduler",
        "karras_ve": "KarrasVeScheduler",
        "dpm": "DPMSolverMultistepScheduler",
        "dpm_multi": "DPMSolverMultistepScheduler",
        "dpm_single": "DPMSolverSinglestepScheduler",
        "dpmpp_2m": "DPMSolverMultistepScheduler",
        "flowmatch_euler": "FlowMatchEulerDiscreteScheduler",
        "flowmatch_heun": "FlowMatchHeunDiscreteScheduler",
        "lcm": "LCMScheduler",
        "tcd": "TCDScheduler",
        "sa_solver": "SASolverScheduler",
        "edm_euler": "EDMEulerScheduler",
        "edm_dpm": "EDMDPMSolverMultistepScheduler",
        "cm_stochastic_iterative": "CMStochasticIterativeScheduler",
        "consistency_decoder": "ConsistencyDecoderScheduler",
    }
    for alias, class_name in friendly_aliases.items():
        cls = name_to_cls.get(class_name)
        if cls is not None:
            registry[alias] = cls

    return registry, sorted(set(class_names))


SAMPLER_REGISTRY, SAMPLER_CLASS_NAMES = build_sampler_registry()
SUPPORTED_SAMPLERS = set(SAMPLER_REGISTRY.keys())
DISPLAY_SAMPLERS = sorted(
    {
        camel_to_snake(name[: -len("Scheduler")]) for name in SAMPLER_CLASS_NAMES
    }
    | {"euler", "euler_a", "dpmpp_2m"}
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "YAML-driven SD1.4 generation + Ann Graham Lotz cluster-3 membership counting "
            "with dense Cartesian sweeps."
        )
    )
    parser.add_argument("--config", default="sd_cluster3_membership_config.yaml")
    return parser.parse_args()


def normalize_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def ensure_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    return [value]


def resolve_cfg_path(value: Any, config_dir: Path) -> Path:
    p = Path(value).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (config_dir / p).resolve()


def parse_bool(raw: Any, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        x = raw.strip().lower()
        if x in {"1", "true", "t", "yes", "y", "on"}:
            return True
        if x in {"0", "false", "f", "no", "n", "off"}:
            return False
    raise ValueError(f"Could not parse boolean value: {raw!r}")


def choose_dtype(name: str) -> torch.dtype:
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    if name == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def resolve_scheduler(sampler: str, base_config: Dict[str, object]):
    key = str(sampler).strip().lower()
    scheduler_cls = SAMPLER_REGISTRY.get(key)
    if scheduler_cls is None:
        raise ValueError(
            f"Unknown sampler: {sampler}. "
            f"Try one of: {DISPLAY_SAMPLERS}"
        )
    try:
        return scheduler_cls.from_config(base_config)
    except Exception as exc:
        raise RuntimeError(
            f"Sampler '{sampler}' ({scheduler_cls.__name__}) could not be built from this model config."
        ) from exc


def slugify(text: str, max_len: int = 80) -> str:
    s = text.lower()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    if not s:
        s = "prompt"
    return s[:max_len].rstrip("-")


def num_to_name(x: float) -> str:
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return s.replace("-", "m").replace(".", "p")


def format_seconds(seconds: float) -> str:
    total = max(0, int(seconds))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def save_contact_sheet(
    image_paths: Sequence[Path], out_path: Path, title: str, thumb_size: int = 192
) -> None:
    if not image_paths:
        return
    paths = list(image_paths)
    n = len(paths)
    cols = min(8, max(1, int(np.ceil(np.sqrt(n)))))
    rows = int(np.ceil(n / cols))
    gap = 8
    title_h = 40
    w = cols * thumb_size + (cols - 1) * gap
    h = title_h + rows * thumb_size + (rows - 1) * gap
    canvas = Image.new("RGB", (w, h), color=(245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(0, 0), (w, title_h)], fill=(230, 230, 230))
    draw.text((10, 10), title, fill=(20, 20, 20))

    for i, p in enumerate(paths):
        with Image.open(p) as im:
            thumb = ImageOps.fit(
                im.convert("RGB"), (thumb_size, thumb_size), method=Image.Resampling.BICUBIC
            )
        r = i // cols
        c = i % cols
        x = c * (thumb_size + gap)
        y = title_h + r * (thumb_size + gap)
        canvas.paste(thumb, (x, y))
    canvas.save(out_path)


def image_to_feature(img: Image.Image, feature_size: int = BASELINE_FEATURE_SIZE) -> np.ndarray:
    rgb = img.convert("RGB")
    small = rgb.resize((feature_size, feature_size), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    mean_rgb = arr.mean(axis=(0, 1))
    std_rgb = arr.std(axis=(0, 1))
    return np.concatenate([arr.reshape(-1), mean_rgb, std_rgb], axis=0)


def distance_to_centroid(x: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum((x - centroid[None, :]) ** 2, axis=1))


def distance_to_exemplars(x: np.ndarray, exemplars: np.ndarray) -> np.ndarray:
    dif = x[:, None, :] - exemplars[None, :, :]
    d = np.sqrt(np.sum(dif * dif, axis=2))
    return np.min(d, axis=1)


def load_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    config_dir = path.parent
    default_bundle_dir = Path(__file__).resolve().parent / "bundled_cluster3_samples"

    cfg: Dict[str, Any] = {
        "prompt": str(raw.get("prompt", BASELINE_PROMPT)),
        "negative_prompt": str(raw.get("negative_prompt", "")),
        "model_id": str(raw.get("model_id", "CompVis/stable-diffusion-v1-4")),
        "sampler": raw.get("sampler", BASELINE_SAMPLER),
        "steps": raw.get("steps", BASELINE_STEPS),
        "cfg": raw.get("cfg", BASELINE_CFG),
        "n_seeds": raw.get("n_seeds", 500),
        "seed_sampling_seed": int(raw.get("seed_sampling_seed", 209)),
        "seed_min": int(raw.get("seed_min", 0)),
        "seed_max": int(raw.get("seed_max", 2_147_483_647)),
        "batch_size": int(raw.get("batch_size", 24)),
        "attention": str(raw.get("attention", "auto")),
        "dtype": str(raw.get("dtype", "fp16")),
        "disable_safety_checker": parse_bool(raw.get("disable_safety_checker"), True),
        "compile_unet": parse_bool(raw.get("compile_unet"), False),
        "bundle_dir": resolve_cfg_path(raw.get("bundle_dir", str(default_bundle_dir)), config_dir),
        "criterion": str(raw.get("criterion", "both")),
        "threshold_scale": float(raw.get("threshold_scale", 1.0)),
        "report_every": int(raw.get("report_every", 24)),
        "output_root": resolve_cfg_path(raw.get("output_root", "sd_cluster3_membership_runs"), config_dir),
        "sweep_name": str(raw.get("sweep_name", "")),
        "width": BASELINE_SIZE[0],
        "height": BASELINE_SIZE[1],
    }

    if "width" in raw and int(raw["width"]) != BASELINE_SIZE[0]:
        print(
            f"Warning: width={raw['width']} in config is ignored. Using fixed width={BASELINE_SIZE[0]}.",
            flush=True,
        )
    if "height" in raw and int(raw["height"]) != BASELINE_SIZE[1]:
        print(
            f"Warning: height={raw['height']} in config is ignored. Using fixed height={BASELINE_SIZE[1]}.",
            flush=True,
        )

    if cfg["seed_min"] > cfg["seed_max"]:
        raise ValueError("seed_min must be <= seed_max")
    if cfg["batch_size"] <= 0:
        raise ValueError("batch_size must be > 0")
    if cfg["threshold_scale"] <= 0:
        raise ValueError("threshold_scale must be > 0")
    if cfg["report_every"] <= 0:
        raise ValueError("report_every must be > 0")
    if cfg["attention"] not in {"auto", "xformers", "sdpa"}:
        raise ValueError("attention must be one of: auto, xformers, sdpa")
    if cfg["dtype"] not in {"fp16", "bf16", "fp32"}:
        raise ValueError("dtype must be one of: fp16, bf16, fp32")
    if cfg["criterion"] not in {"both", "either"}:
        raise ValueError("criterion must be one of: both, either")

    sampler_list = [str(x).lower() for x in ensure_list(cfg["sampler"])]
    steps_list = [int(x) for x in ensure_list(cfg["steps"])]
    cfg_list = [float(x) for x in ensure_list(cfg["cfg"])]
    n_list = [int(x) for x in ensure_list(cfg["n_seeds"])]

    if not sampler_list:
        raise ValueError("sampler sweep is empty")
    if not steps_list:
        raise ValueError("steps sweep is empty")
    if not cfg_list:
        raise ValueError("cfg sweep is empty")
    if not n_list:
        raise ValueError("n_seeds sweep is empty")

    bad_samplers = [x for x in sampler_list if x not in SUPPORTED_SAMPLERS]
    if bad_samplers:
        raise ValueError(
            f"Unsupported sampler values: {bad_samplers}. "
            f"Try canonical names from: {DISPLAY_SAMPLERS}"
        )
    if any(x <= 0 for x in steps_list):
        raise ValueError("All steps values must be > 0")
    if any(x <= 0 for x in cfg_list):
        raise ValueError("All cfg values must be > 0")
    if any(x <= 0 for x in n_list):
        raise ValueError("All n_seeds values must be > 0")

    sample_space = cfg["seed_max"] - cfg["seed_min"] + 1
    if max(n_list) > sample_space:
        raise ValueError(
            f"max n_seeds={max(n_list)} is larger than seed range capacity={sample_space}"
        )

    cfg["sampler_list"] = sampler_list
    cfg["steps_list"] = steps_list
    cfg["cfg_list"] = cfg_list
    cfg["n_seeds_list"] = n_list
    return cfg


def sample_distinct_seeds(n_seeds: int, seed_sampling_seed: int, seed_min: int, seed_max: int) -> List[int]:
    rng = random.Random(seed_sampling_seed)
    seeds = rng.sample(range(seed_min, seed_max + 1), n_seeds)
    seeds.sort()
    return seeds


def build_pipeline(cfg: Dict[str, Any], first_sampler: str) -> Tuple[StableDiffusionPipeline, Dict[str, Any]]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this script.")

    extra = {}
    if cfg["disable_safety_checker"]:
        extra["safety_checker"] = None
        extra["requires_safety_checker"] = False

    pipe = StableDiffusionPipeline.from_pretrained(
        cfg["model_id"],
        torch_dtype=choose_dtype(cfg["dtype"]),
        use_safetensors=True,
        **extra,
    )
    base_scheduler_config = dict(pipe.scheduler.config)
    pipe.scheduler = resolve_scheduler(first_sampler, base_scheduler_config)
    pipe.set_progress_bar_config(disable=True)
    pipe = pipe.to("cuda")

    attn_impl = "sdpa"
    if cfg["attention"] in {"auto", "xformers"}:
        try:
            pipe.enable_xformers_memory_efficient_attention()
            attn_impl = "xformers"
        except Exception:
            if cfg["attention"] == "xformers":
                raise
            pipe.unet.set_attn_processor(AttnProcessor2_0())
    else:
        pipe.unet.set_attn_processor(AttnProcessor2_0())

    pipe.unet.to(memory_format=torch.channels_last)
    if pipe.vae is not None:
        pipe.vae.to(memory_format=torch.channels_last)
    if cfg["compile_unet"]:
        pipe.unet = torch.compile(pipe.unet, mode="max-autotune", fullgraph=False)

    print(f"Attention backend in use: {attn_impl}", flush=True)
    return pipe, base_scheduler_config


def load_ann_exemplar_data(bundle_dir: Path, sweep_dir: Path) -> Tuple[np.ndarray, np.ndarray, float, float]:
    exemplar_paths = [bundle_dir / name for name in BUNDLED_EXEMPLAR_FILES]
    missing = [str(p) for p in exemplar_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing bundled exemplar files. Expected:\n" + "\n".join(missing)
        )

    ref_dir = sweep_dir / "bundled_refs"
    ref_dir.mkdir(parents=True, exist_ok=True)

    feats = []
    copied_refs = []
    for src in exemplar_paths:
        with Image.open(src) as im:
            feats.append(image_to_feature(im))
        dst = ref_dir / src.name
        if dst != src:
            dst.write_bytes(src.read_bytes())
        copied_refs.append(dst)

    save_contact_sheet(
        image_paths=copied_refs,
        out_path=sweep_dir / "bundled_cluster3_exemplars_sheet.png",
        title="Bundled cluster-3 exemplars (Euler-30 baseline)",
    )
    exemplar_feats = np.stack(feats, axis=0)
    centroid = exemplar_feats.mean(axis=0)
    return exemplar_feats, centroid, BASELINE_THRESH_CENTROID, BASELINE_THRESH_EXEMPLAR


def run_single_experiment(
    pipe: StableDiffusionPipeline,
    base_scheduler_config: Dict[str, Any],
    cfg: Dict[str, Any],
    combo: Dict[str, Any],
    run_dir: Path,
    ann_detection_enabled: bool,
    exemplar_feats: Optional[np.ndarray],
    centroid: Optional[np.ndarray],
    threshold_centroid: Optional[float],
    threshold_exemplar: Optional[float],
) -> Dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    generated_dir = run_dir / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)

    seeds = sample_distinct_seeds(
        n_seeds=combo["n_seeds"],
        seed_sampling_seed=cfg["seed_sampling_seed"],
        seed_min=cfg["seed_min"],
        seed_max=cfg["seed_max"],
    )
    (run_dir / "seeds.txt").write_text("\n".join(str(s) for s in seeds) + "\n", encoding="utf-8")

    pipe.scheduler = resolve_scheduler(combo["sampler"], base_scheduler_config)
    print(
        f"Run config: sampler={combo['sampler']}, steps={combo['steps']}, "
        f"cfg={combo['cfg']}, n_seeds={combo['n_seeds']}",
        flush=True,
    )

    start = time.time()
    done = 0
    success_count = 0
    success_paths: List[Path] = []

    if ann_detection_enabled:
        assert exemplar_feats is not None
        assert centroid is not None
        assert threshold_centroid is not None
        assert threshold_exemplar is not None
        csv_path = run_dir / "generation_membership.csv"
        headers = [
            "idx",
            "seed",
            "image_path",
            "d_to_centroid",
            "d_to_exemplar_min",
            "pass_centroid_threshold",
            "pass_exemplar_threshold",
            "counts_as_cluster3",
        ]
    else:
        csv_path = run_dir / "generation_images.csv"
        headers = ["idx", "seed", "image_path"]

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)

        with torch.inference_mode():
            for b0 in range(0, len(seeds), cfg["batch_size"]):
                b_seeds = seeds[b0 : b0 + cfg["batch_size"]]
                generators = [torch.Generator(device="cuda").manual_seed(int(s)) for s in b_seeds]
                prompts = [cfg["prompt"]] * len(b_seeds)
                neg = [cfg["negative_prompt"]] * len(b_seeds) if cfg["negative_prompt"] else None

                out = pipe(
                    prompt=prompts,
                    negative_prompt=neg,
                    num_inference_steps=combo["steps"],
                    guidance_scale=combo["cfg"],
                    width=cfg["width"],
                    height=cfg["height"],
                    generator=generators,
                )

                feats = []
                out_paths = []
                for seed, image in zip(b_seeds, out.images):
                    p = generated_dir / f"seed_{int(seed):010d}.png"
                    image.save(p)
                    out_paths.append(p)
                    if ann_detection_enabled:
                        feats.append(image_to_feature(image))

                if ann_detection_enabled:
                    x = np.stack(feats, axis=0)
                    d_cent = distance_to_centroid(x, centroid)
                    d_ex = distance_to_exemplars(x, exemplar_feats)
                    pass_cent = d_cent <= threshold_centroid
                    pass_ex = d_ex <= threshold_exemplar
                    if cfg["criterion"] == "both":
                        pred = pass_cent & pass_ex
                    else:
                        pred = pass_cent | pass_ex

                    for seed, p, dc, de, pc, pe, pr in zip(
                        b_seeds, out_paths, d_cent, d_ex, pass_cent, pass_ex, pred
                    ):
                        done += 1
                        success_count += int(bool(pr))
                        writer.writerow(
                            [
                                done,
                                int(seed),
                                str(p.resolve()),
                                f"{float(dc):.8f}",
                                f"{float(de):.8f}",
                                int(bool(pc)),
                                int(bool(pe)),
                                int(bool(pr)),
                            ]
                        )
                        if pr:
                            success_paths.append(p)
                else:
                    for seed, p in zip(b_seeds, out_paths):
                        done += 1
                        writer.writerow([done, int(seed), str(p.resolve())])

                if done % cfg["report_every"] == 0 or done == len(seeds):
                    elapsed = time.time() - start
                    rate = done / max(elapsed, 1e-9)
                    remain = len(seeds) - done
                    eta = remain / max(rate, 1e-9)
                    if ann_detection_enabled:
                        print(
                            f"progress {done}/{len(seeds)} ({100.0 * done / len(seeds):5.1f}%) | "
                            f"count={success_count} ({100.0 * success_count / done:5.1f}%) | "
                            f"rate={rate:.2f} img/s | ETA={format_seconds(eta)}",
                            flush=True,
                        )
                    else:
                        print(
                            f"progress {done}/{len(seeds)} ({100.0 * done / len(seeds):5.1f}%) | "
                            f"rate={rate:.2f} img/s | ETA={format_seconds(eta)}",
                            flush=True,
                        )

    success_sheet = ""
    if ann_detection_enabled and success_paths:
        save_contact_sheet(
            image_paths=success_paths[:64],
            out_path=run_dir / "success_examples_sheet.png",
            title=f"Cluster-3 counts ({len(success_paths)} total, showing up to 64)",
        )
        success_sheet = str((run_dir / "success_examples_sheet.png").resolve())

    elapsed = time.time() - start
    summary: Dict[str, Any] = {
        "run_dir": str(run_dir.resolve()),
        "prompt": cfg["prompt"],
        "sampler": combo["sampler"],
        "steps": combo["steps"],
        "cfg": combo["cfg"],
        "n_images": len(seeds),
        "width": cfg["width"],
        "height": cfg["height"],
        "criterion": cfg["criterion"],
        "ann_detection_enabled": ann_detection_enabled,
        "elapsed_seconds": round(elapsed, 3),
        "avg_images_per_second": round(len(seeds) / max(elapsed, 1e-9), 4),
    }
    if ann_detection_enabled:
        assert threshold_centroid is not None
        assert threshold_exemplar is not None
        summary.update(
            {
                "threshold_centroid": threshold_centroid,
                "threshold_exemplar": threshold_exemplar,
                "baseline_threshold_centroid": BASELINE_THRESH_CENTROID,
                "baseline_threshold_exemplar": BASELINE_THRESH_EXEMPLAR,
                "success_count": int(success_count),
                "success_rate": float(success_count / max(len(seeds), 1)),
                "generation_membership_csv": str(csv_path.resolve()),
                "success_examples_sheet": success_sheet,
            }
        )
    else:
        summary.update(
            {
                "success_count": None,
                "success_rate": None,
                "generation_images_csv": str(csv_path.resolve()),
                "warning": (
                    "Automatic sweep detection is only calibrated for prompt "
                    f"'{BASELINE_PROMPT}'. Manual inspection required for this prompt."
                ),
            }
        )

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config).expanduser().resolve())
    print(
        f"Available samplers (canonical names, {len(DISPLAY_SAMPLERS)}): {', '.join(DISPLAY_SAMPLERS)}",
        flush=True,
    )
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sweep_name = cfg["sweep_name"] or f"sweep_{slugify(cfg['prompt'])}_{ts}"
    sweep_dir = cfg["output_root"] / sweep_name
    runs_dir = sweep_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    combos = []
    for sampler, steps, guidance, n_seeds in itertools.product(
        cfg["sampler_list"], cfg["steps_list"], cfg["cfg_list"], cfg["n_seeds_list"]
    ):
        combos.append(
            {
                "sampler": sampler,
                "steps": int(steps),
                "cfg": float(guidance),
                "n_seeds": int(n_seeds),
            }
        )

    resolved_cfg = dict(cfg)
    resolved_cfg["combos"] = combos
    resolved_cfg["bundle_dir"] = str(cfg["bundle_dir"])
    resolved_cfg["output_root"] = str(cfg["output_root"])
    resolved_cfg["sweep_dir"] = str(sweep_dir.resolve())
    (sweep_dir / "resolved_config.json").write_text(json.dumps(resolved_cfg, indent=2), encoding="utf-8")

    ann_prompt_mode = normalize_prompt(cfg["prompt"]) == normalize_prompt(BASELINE_PROMPT)
    ann_detection_enabled = ann_prompt_mode
    exemplar_feats = None
    centroid = None
    threshold_centroid = None
    threshold_exemplar = None

    if ann_detection_enabled:
        print("Prompt matches Ann Graham Lotz baseline. Cluster-3 detection is enabled.", flush=True)
        exemplar_feats, centroid, base_cent, base_ex = load_ann_exemplar_data(
            bundle_dir=cfg["bundle_dir"], sweep_dir=sweep_dir
        )
        threshold_centroid = float(base_cent * cfg["threshold_scale"])
        threshold_exemplar = float(base_ex * cfg["threshold_scale"])
    else:
        print("\n" + "=" * 120, flush=True)
        print(
            "WARNING: automatic sweep detection is only calibrated for prompt 'Ann Graham Lotz'.",
            flush=True,
        )
        print(
            "For this prompt, the script will only generate images. "
            "To detect clusters automatically, modify the script calibration for this prompt.",
            flush=True,
        )
        print("Otherwise, inspect generated outputs manually.", flush=True)
        print("=" * 120 + "\n", flush=True)

    total_runs = len(combos)
    total_images = sum(int(c["n_seeds"]) for c in combos)
    print(
        f"Sweep plan: {total_runs} run(s), total images={total_images}, fixed size={cfg['width']}x{cfg['height']}.",
        flush=True,
    )
    for idx, combo in enumerate(combos, start=1):
        print(
            f"  [{idx:03d}] sampler={combo['sampler']} steps={combo['steps']} "
            f"cfg={combo['cfg']} n={combo['n_seeds']}",
            flush=True,
        )

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    print("Loading Stable Diffusion pipeline once for all sweep runs...", flush=True)
    t_model = time.time()
    pipe, base_scheduler_config = build_pipeline(cfg=cfg, first_sampler=combos[0]["sampler"])
    print(f"Pipeline ready in {time.time() - t_model:.2f}s", flush=True)

    summaries: List[Dict[str, Any]] = []
    sweep_start = time.time()
    done_images = 0

    for i, combo in enumerate(combos, start=1):
        cfg_tag = num_to_name(combo["cfg"])
        run_name = f"run_{i:03d}_{combo['sampler']}_steps{combo['steps']}_cfg{cfg_tag}_n{combo['n_seeds']}"
        run_dir = runs_dir / run_name
        print(
            f"\n=== Sweep Run {i}/{total_runs}: {run_name} ===",
            flush=True,
        )
        summary = run_single_experiment(
            pipe=pipe,
            base_scheduler_config=base_scheduler_config,
            cfg=cfg,
            combo=combo,
            run_dir=run_dir,
            ann_detection_enabled=ann_detection_enabled,
            exemplar_feats=exemplar_feats,
            centroid=centroid,
            threshold_centroid=threshold_centroid,
            threshold_exemplar=threshold_exemplar,
        )
        summaries.append(summary)
        done_images += combo["n_seeds"]
        elapsed = time.time() - sweep_start
        avg_rate = done_images / max(elapsed, 1e-9)
        remain = total_images - done_images
        eta = remain / max(avg_rate, 1e-9)
        print(
            f"Sweep progress: runs {i}/{total_runs} | images {done_images}/{total_images} "
            f"| avg_rate={avg_rate:.2f} img/s | ETA={format_seconds(eta)}",
            flush=True,
        )

    summary_csv = sweep_dir / "sweep_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "run_dir",
                "prompt",
                "sampler",
                "steps",
                "cfg",
                "n_images",
                "ann_detection_enabled",
                "success_count",
                "success_rate",
                "elapsed_seconds",
                "avg_images_per_second",
            ]
        )
        for s in summaries:
            writer.writerow(
                [
                    s["run_dir"],
                    s["prompt"],
                    s["sampler"],
                    s["steps"],
                    s["cfg"],
                    s["n_images"],
                    int(bool(s["ann_detection_enabled"])),
                    s["success_count"],
                    s["success_rate"],
                    s["elapsed_seconds"],
                    s["avg_images_per_second"],
                ]
            )

    sweep_summary = {
        "sweep_dir": str(sweep_dir.resolve()),
        "prompt": cfg["prompt"],
        "total_runs": total_runs,
        "total_images": total_images,
        "ann_detection_enabled": ann_detection_enabled,
        "started_utc": ts,
        "completed_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "sweep_summary_csv": str(summary_csv.resolve()),
        "runs": summaries,
    }
    (sweep_dir / "sweep_summary.json").write_text(json.dumps(sweep_summary, indent=2), encoding="utf-8")

    print("\nSweep complete.", flush=True)
    print(json.dumps(sweep_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
