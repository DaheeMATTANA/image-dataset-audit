"""Time the embedding path one stage at a time, for CLIP and DINOv2.

Each case runs in a new Python process, so each starts with a fresh CUDA
context and memory allocator. Stages:
    cpu     decode + preprocess through a DataLoader (worker processes), no GPU
    copy    one preprocessed fp32 batch from RAM to the GPU, pageable vs pinned
    gpu     forward pass on a batch already on the GPU, fp32 vs fp16
    full    the whole path: DataLoader -> pinned copy -> fp16 forward pass
GPU calls return before the GPU has finished, so GPU times use CUDA events
and wait with torch.cuda.synchronize(). Every file is read once before timing
(warm page cache). Output, one row per case: benchmark_embeddings.csv, written
to scratch/, or to reports/ with --save.
"""

import json
import os
import statistics
import subprocess
import sys
import time

import open_clip
import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from bench_workers import cpu_name
from image_dataset_audit.dataset import REPORTS, SCRATCH, sample_images

MODELS = ["clip_b32", "dinov2_b14"]
BATCH_SIZES = [64, 128, 256, 512]
DTYPES = {"fp32": torch.float32, "fp16": torch.float16}
WORKERS = 14  # DataLoader worker processes, as in the full integrity run
REPEATS = 10  # timed copies or forward passes per case, after one warm-up
MB = 1e6


def load_model(name: str) -> tuple[torch.nn.Module, object]:
    """Image encoder and its own preprocessing, never a hand-written copy."""
    if name == "clip_b32":
        # OpenAI's weights were trained with QuickGELU: the plain "ViT-B-32"
        # config uses GELU and only warns about the mismatch
        model, _, transform = open_clip.create_model_and_transforms(
            "ViT-B-32-quickgelu", pretrained="openai"
        )
        model = model.visual  # image tower only: the text tower is never used
    elif name == "dinov2_b14":
        # 224 px input (257 tokens), not timm's 518 px default (1,370 tokens)
        model = timm.create_model(
            "vit_base_patch14_dinov2.lvd142m",
            pretrained=True,
            img_size=224,
            # no classifier head (already timm's default here):
            # forward returns the embedding
            num_classes=0,
        )
        # without the override, the transform keeps the 518 px default
        config = timm.data.resolve_data_config(
            {"input_size": (3, 224, 224)}, model=model
        )
        transform = timm.data.create_transform(**config)
    else:
        raise ValueError(f"Unknown model: {name}")
    return model.eval(), transform


class ImageFiles(Dataset):
    """Images decoded as in the other stages (RGB, no EXIF rotation), preprocessed."""

    def __init__(self, paths: list, transform) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        with Image.open(self.paths[i]) as image:
            return self.transform(image.convert("RGB"))


def gpu_seconds(fn, repeats: int = REPEATS) -> float:
    """Median GPU time of fn() in seconds, measured with CUDA events."""
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()  # wait until the GPU has finished
        times.append(start.elapsed_time(end) / 1000)  # elapsed_time is in ms
    return statistics.median(times)


def measure_cpu(model: str, batch: int, n: int) -> dict:
    """Decode + preprocess n images with WORKERS processes (worker start included)."""
    _, transform = load_model(model)
    dataset = ImageFiles(sample_images(n), transform)
    start = time.perf_counter()
    loader = DataLoader(dataset, batch_size=batch, num_workers=WORKERS)
    images = sum(len(x) for x in loader)
    return {"images": images, "seconds": time.perf_counter() - start}


def measure_copy(batch: int, pinned: bool) -> dict:
    """Copy one fp32 batch from RAM to the GPU, from pageable or pinned memory."""
    x = torch.randn(batch, 3, 224, 224)
    if pinned:
        x = x.pin_memory()
    x.to("cuda")  # warm-up; also creates the CUDA context
    seconds = gpu_seconds(lambda: x.to("cuda", non_blocking=pinned))
    return {"images": batch, "seconds": seconds, "gb_per_s": x.nbytes / seconds / 1e9}


def measure_gpu(model: str, batch: int, precision: str) -> dict:
    """Forward pass on a random batch already on the GPU; peak memory."""
    encoder, _ = load_model(model)
    dtype = DTYPES[precision]
    encoder = encoder.to("cuda", dtype)
    weights_mb = torch.cuda.memory_allocated() / MB
    x = torch.randn(batch, 3, 224, 224, device="cuda", dtype=dtype)
    torch.cuda.reset_peak_memory_stats()  # peak starts at weights + input
    with torch.inference_mode():
        encoder(x)  # warm-up
        seconds = gpu_seconds(lambda: encoder(x))
    return {
        "images": batch,
        "seconds": seconds,
        "weights_mb": weights_mb,
        "peak_mb": torch.cuda.max_memory_allocated() / MB,
        "reserved_mb": torch.cuda.memory_reserved() / MB,
        "process_mb": process_mb(),
    }


def process_mb() -> float:
    """GPU memory nvidia-smi shows for this process: CUDA context + PyTorch's pool."""
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    for line in out.splitlines():
        pid, mib = line.split(", ")
        if int(pid) == os.getpid():
            return int(mib) * 2**20 / MB  # MiB -> MB
    raise RuntimeError(f"Process {os.getpid()} not listed by nvidia-smi")


def measure_full(model: str, batch: int, precision: str, n: int) -> dict:
    """The whole path: DataLoader workers -> pinned copy -> forward pass."""
    encoder, transform = load_model(model)
    dtype = DTYPES[precision]
    encoder = encoder.to("cuda", dtype)
    with torch.inference_mode():  # warm-up on a random batch, before the timer
        encoder(torch.randn(batch, 3, 224, 224, device="cuda", dtype=dtype))
    torch.cuda.synchronize()
    dataset = ImageFiles(sample_images(n), transform)
    start = time.perf_counter()
    loader = DataLoader(dataset, batch_size=batch, num_workers=WORKERS, pin_memory=True)
    images = 0
    with torch.inference_mode():
        for x in loader:
            encoder(x.to("cuda", non_blocking=True).to(dtype))
            images += len(x)
    torch.cuda.synchronize()
    return {
        "images": images,
        "seconds": time.perf_counter() - start,
        "peak_mb": torch.cuda.max_memory_allocated() / MB,
    }


def measure(stage: str, model: str, batch: int, precision: str, pinned: bool, n: int):
    """Run one case in this process; an out-of-memory error is a result, not a crash."""
    case = {
        "stage": stage,
        "model": model,
        "batch": batch,
        "precision": precision,
        "pinned": pinned,
    }
    try:
        if stage == "cpu":
            result = measure_cpu(model, batch, n)
        elif stage == "copy":
            result = measure_copy(batch, pinned)
        elif stage == "gpu":
            result = measure_gpu(model, batch, precision)
        else:
            result = measure_full(model, batch, precision, n)
    except torch.OutOfMemoryError:
        result = {"error": "out of memory"}
    return case | result


def run_case(case: dict) -> dict:
    """Run measure(**case) in a new Python process."""
    out = subprocess.run(
        [sys.executable, __file__, "--case", json.dumps(case)],
        stdout=subprocess.PIPE,  # stderr not captured: a crash shows its traceback
        text=True,
        check=True,
    )
    return json.loads(out.stdout.splitlines()[-1])  # last line: libraries may print


def make_cases(models: list[str], n: int) -> list[dict]:
    """All cases: CPU per model, copy per batch size, GPU and full per model."""

    def case(stage, batch, model=None, precision=None, pinned=None) -> dict:
        return {
            "stage": stage,
            "model": model,
            "batch": batch,
            "precision": precision,
            "pinned": pinned,
            "n": n,
        }

    cases = [case("cpu", 64, m) for m in models]
    for batch in BATCH_SIZES:
        cases += [case("copy", batch, None, "fp32", p) for p in (False, True)]
    for m in models:
        for batch in BATCH_SIZES:
            cases += [case("gpu", batch, m, precision) for precision in DTYPES]
            cases.append(case("full", batch, m, "fp16", pinned=True))
    return cases


def parse_args():
    """The options of the run you start (the per-case processes take --case)."""
    import argparse  # parent only, so the measured process loads the same modules

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample", type=int, default=5000, help="images (default: %(default)s)"
    )
    parser.add_argument(
        "--models", nargs="+", choices=MODELS, default=MODELS, help="models to time"
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="write the CSV to reports/ (committed results); default: scratch/",
    )
    args = parser.parse_args()
    if args.sample < 2 * max(BATCH_SIZES):
        parser.error(f"--sample must be at least {2 * max(BATCH_SIZES)}")
    return args


def main() -> None:
    args = parse_args()
    machine = {
        "gpu": torch.cuda.get_device_name(0),
        "cpu": cpu_name(),
        "torch": torch.__version__,
        "workers": WORKERS,
    }
    print(" | ".join(f"{k}: {v}" for k, v in machine.items()))
    for p in sample_images(args.sample):  # warm the page cache
        p.read_bytes()

    rows = []
    for case in make_cases(args.models, args.sample):
        rows.append(run_case(case))
        print(rows[-1])
    table = pd.DataFrame(rows)
    table["images_per_s"] = table["images"] / table["seconds"]
    table["context_mb"] = table["process_mb"] - table["reserved_mb"]
    table["ms_per_batch"] = 1000 * table["batch"] / table["images_per_s"]
    table = table.assign(**machine).round(2)
    print(table.drop(columns=list(machine)).to_string(index=False))

    out = (REPORTS if args.save else SCRATCH) / "benchmark_embeddings.csv"
    out.parent.mkdir(exist_ok=True)
    table.to_csv(out, index=False)
    print(f"Saved: {out}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--case"]:  # new process started by run_case: one case
        print(json.dumps(measure(**json.loads(sys.argv[2]))))
    else:
        main()
