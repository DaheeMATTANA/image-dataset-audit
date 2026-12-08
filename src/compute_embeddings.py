"""
Embed every image with CLIP ViT-B/32 and DINOv2 ViT-B/14, in fp16 on the GPU.
Pixels after convert("RGB"), EXIF orientation not applied (same rule as
check_integrity.py).

Vectors are stored at unit length (divided by their norm, so a dot product is
the cosine), in fp16, in shards of SHARD images. The norm before dividing is
kept, so the original vector can be rebuilt as unit vector x norm.

Output, per model, in outputs/embeddings/<model>/:
    image_ids.csv           one image_id per row, same order as the vector rows
    vectors_00000.npy ...   fp16, shape (rows, dim), unit length
    norms_00000.npy ...     fp32, length of each vector before normalizing
An image that fails to decode gets a NaN vector and a NaN norm.
Finished shards are skipped on a rerun; delete the folder to start over.
With --sample N: outputs/embeddings_sampleN/<model>/

Full run only: reports/embeddings_summary.csv, one row per model folder on disk
(images, failed decodes, shards, vector size, bytes, stored length range).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import ImageFile
from torch.utils.data import DataLoader
from tqdm import tqdm

from image_dataset_audit.dataset import OUTPUTS, REPORTS, list_images, sample_images
from image_dataset_audit.embeddings import MODELS, WORKERS, ImageFiles, load_model

# Truncated files must raise an error, never be silently padded.
ImageFile.LOAD_TRUNCATED_IMAGES = False

BATCH = 64  # fastest batch size for both models in benchmark_embeddings.csv
SHARD = 10_000  # images per file: a crash loses at most one shard of work
SIZE = 224  # both transforms output 3 x 224 x 224


class CheckedImageFiles(ImageFiles):
    """ImageFiles plus an ok flag: a file that fails to decode gives a blank image."""

    def __getitem__(self, i: int) -> tuple[torch.Tensor, bool]:
        try:
            return super().__getitem__(i), True
        except Exception:
            return torch.zeros(3, SIZE, SIZE), False


def embed(
    model: torch.nn.Module, x: torch.Tensor, ok: torch.Tensor, device: str = "cuda"
) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors (fp16) and norms (fp32) of one batch; NaN where ok is False."""
    with torch.inference_mode():
        v = model(x.to(device, torch.float16, non_blocking=True)).float().cpu()
        norm = v.norm(dim=1)
        unit = v / norm[:, None]
        unit[~ok] = float("nan")
        norm[~ok] = float("nan")
    return unit.half().numpy(), norm.numpy()


def shard_rows(k: int, total: int) -> int:
    """Number of images in shard k (the last shard may be shorter)."""
    return min(SHARD, total - k * SHARD)


def save_atomic(path: Path, array: np.ndarray) -> None:
    """Write under a temporary name, then rename: a crash never leaves a half file."""
    tmp = path.with_name(path.stem + ".tmp.npy")  # np.save adds .npy otherwise
    np.save(tmp, array)
    tmp.replace(path)


def write_shard(out_dir: Path, k: int, unit: np.ndarray, norm: np.ndarray) -> None:
    """Norms first, vectors last: the vectors file marks the shard as done."""
    save_atomic(out_dir / f"norms_{k:05d}.npy", norm)
    save_atomic(out_dir / f"vectors_{k:05d}.npy", unit)


def embed_model(
    name: str, paths: list[Path], out_dir: Path, device: str = "cuda"
) -> None:
    """Embed paths with one model, writing the shards that are not done yet.

    device is "cuda" for real runs; tests pass "cpu" with a small fake model,
    so the shard logic is checked without a GPU (e.g. in CI).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # the link between a row and its image is the position: the list must not
    # change between runs, or finished shards would belong to other images
    ids = pd.Series([f"{p.parent.name}/{p.stem}" for p in paths], name="image_id")
    ids_path = out_dir / "image_ids.csv"
    if ids_path.exists() and not pd.read_csv(ids_path)["image_id"].equals(ids):
        sys.exit(f"{ids_path} lists other images: delete {out_dir} to start over")
    ids.to_csv(ids_path, index=False)

    n_shards = -(-len(paths) // SHARD)  # rounded up
    done = {p.name for p in out_dir.glob("vectors_*.npy")}
    todo = [k for k in range(n_shards) if f"vectors_{k:05d}.npy" not in done]
    if todo:
        # one DataLoader for all remaining shards: restarting the workers per
        # shard costs ~0.8 s each
        todo_paths = [p for k in todo for p in paths[k * SHARD : (k + 1) * SHARD]]
        model, transform = load_model(name)
        model = model.to(device, torch.float16)
        start = time.perf_counter()
        loader = DataLoader(
            CheckedImageFiles(todo_paths, transform),
            batch_size=BATCH,
            num_workers=WORKERS,
            pin_memory=device == "cuda",  # pinned memory only helps GPU copies
        )

        units, norms = [], []  # rows embedded but not written yet
        pending = 0
        with tqdm(total=len(todo_paths), desc=name, unit="img") as bar:
            for x, ok in loader:
                unit, norm = embed(model, x, ok, device)
                units.append(unit)
                norms.append(norm)
                pending += len(norm)
                bar.update(len(norm))
                # a batch can end inside a shard: write each shard once full
                while todo and pending >= shard_rows(todo[0], len(paths)):
                    k = todo.pop(0)
                    n = shard_rows(k, len(paths))
                    unit, norm = np.concatenate(units), np.concatenate(norms)
                    write_shard(out_dir, k, unit[:n], norm[:n])
                    units, norms = [unit[n:]], [norm[n:]]
                    pending -= n
        elapsed = time.perf_counter() - start
        print(
            f"{name}: {len(todo_paths)} images in {elapsed:.1f} s "
            f"({len(todo_paths) / elapsed:.0f} img/s)"
        )

    # every image must have exactly one row
    vectors = [np.load(p, mmap_mode="r") for p in sorted(out_dir.glob("vectors_*.npy"))]
    rows = sum(len(v) for v in vectors)
    if rows != len(ids):
        sys.exit(f"{out_dir}: {rows} vector rows for {len(ids)} images")
    failed = sum(int(np.isnan(np.load(p)).sum()) for p in out_dir.glob("norms_*.npy"))
    print(f"{name}: {rows} rows in {len(vectors)} shards, {failed} failed to decode")
    print(f"Saved: {out_dir}")


def summarize(name: str, out_dir: Path) -> dict:
    """One summary row, read back from the shards, one shard in memory at a time."""
    shards = sorted(out_dir.glob("vectors_*.npy"))
    images = failed = dim = 0
    low, high = np.inf, -np.inf
    for path in shards:
        unit = np.load(path).astype(np.float32)
        lengths = np.linalg.norm(unit, axis=1)  # NaN for images that failed to decode
        ok = lengths[~np.isnan(lengths)]
        images += len(unit)
        failed += len(unit) - len(ok)
        dim = unit.shape[1]
        if len(ok):
            low, high = min(low, ok.min()), max(high, ok.max())
    return {
        "model": name,
        "images": images,
        "failed": failed,
        "shards": len(shards),
        "dim": dim,
        "bytes": sum(p.stat().st_size for p in out_dir.iterdir()),
        # stored vectors are unit length up to fp16 rounding
        "min_length": round(float(low), 6),
        "max_length": round(float(high), 6),
    }


def parse_args() -> argparse.Namespace:
    """Command-line options; exits with a usage error on invalid values."""
    parser = argparse.ArgumentParser(
        description="CLIP and DINOv2 embeddings for every Food-101 image."
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="embed a random sample of N files (fixed seed) instead of all; "
        "writes outputs/embeddings_sampleN/",
    )
    parser.add_argument(
        "--models", nargs="+", choices=MODELS, default=MODELS, help="models to run"
    )
    args = parser.parse_args()
    if args.sample is not None and args.sample <= 0:
        parser.error("--sample must be a positive integer")
    return args


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found: this stage runs the models on the GPU.")

    if args.sample is None:
        paths, folder = list_images(), "embeddings"
    else:
        # sorted, so rows follow image_id order like the full run
        paths = sorted(sample_images(args.sample))
        folder = f"embeddings_sample{args.sample}"

    for name in args.models:
        embed_model(name, paths, OUTPUTS / folder / name)

    if args.sample is None:  # a sample run checks the code: reports/ is not touched
        # every model folder on disk, so a run with --models keeps the other's row
        summary = pd.DataFrame(
            [
                summarize(name, OUTPUTS / folder / name)
                for name in MODELS
                if (OUTPUTS / folder / name / "image_ids.csv").exists()
            ]
        )
        summary.to_csv(REPORTS / "embeddings_summary.csv", index=False)
        print(summary.to_string(index=False))
        print(f"Saved: {REPORTS / 'embeddings_summary.csv'}")


if __name__ == "__main__":
    main()
