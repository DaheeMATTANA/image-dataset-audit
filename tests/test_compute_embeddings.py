"""Tests for the embedding stage, on synthetic JPEGs in tmp_path, on the CPU.

A small fake model stands in for CLIP and DINOv2: the shard, order and resume
logic is the same, and no GPU or model download is needed (runs in CI).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

import compute_embeddings as stage

SIZE = 8  # fake transform output: 3 x 8 x 8


class FakeModel(torch.nn.Module):
    """Flattens the image: different images give different vectors."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.flatten(1)


def fake_transform(image: Image.Image) -> torch.Tensor:
    """Resize to SIZE x SIZE, scale to 0-1, channels first, like a real transform."""
    pixels = np.asarray(image.resize((SIZE, SIZE)), dtype=np.float32) / 255
    return torch.from_numpy(pixels).permute(2, 0, 1)


@pytest.fixture
def fake_stage(monkeypatch):
    """Fake model, no worker processes, and batches of 3 with shards of 4,
    so batches end inside shards as with 64 and 10,000."""
    monkeypatch.setattr(stage, "load_model", lambda name: (FakeModel(), fake_transform))
    monkeypatch.setattr(stage, "WORKERS", 0)
    monkeypatch.setattr(stage, "BATCH", 3)
    monkeypatch.setattr(stage, "SHARD", 4)
    monkeypatch.setattr(stage, "SIZE", SIZE)


def make_images(folder: Path, n: int) -> list[Path]:
    """n random-noise JPEGs (fixed seed) as pie/0.jpg ... pie/<n-1>.jpg, sorted."""
    rng = np.random.default_rng(42)
    (folder / "pie").mkdir(parents=True)
    paths = []
    for i in range(n):
        path = folder / "pie" / f"{i}.jpg"
        Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)).save(path)
        paths.append(path)
    return sorted(paths)


def load_output(out_dir: Path) -> tuple[pd.Series, np.ndarray, np.ndarray]:
    """image_ids, vectors and norms, shards joined in file-name order."""
    ids = pd.read_csv(out_dir / "image_ids.csv")["image_id"]
    vectors = np.concatenate(
        [np.load(p) for p in sorted(out_dir.glob("vectors_*.npy"))]
    )
    norms = np.concatenate([np.load(p) for p in sorted(out_dir.glob("norms_*.npy"))])
    return ids, vectors, norms


def test_one_unit_row_per_image_in_order(tmp_path, fake_stage):
    paths = make_images(tmp_path / "images", 10)
    out = tmp_path / "out"
    stage.embed_model("fake", paths, out, device="cpu")
    ids, vectors, norms = load_output(out)

    assert len(list(out.glob("vectors_*.npy"))) == 3  # shards of 4, 4, 2
    assert list(ids) == [f"pie/{p.stem}" for p in paths]
    assert vectors.shape == (10, 3 * SIZE * SIZE)
    lengths = np.linalg.norm(vectors.astype(np.float32), axis=1)
    np.testing.assert_allclose(lengths, 1, atol=1e-3)
    # row i is image i: embed each image alone and compare with its row
    dataset = stage.CheckedImageFiles(paths, fake_transform)
    for i in range(len(paths)):
        x, ok = dataset[i]
        alone, _ = stage.embed(FakeModel(), x[None], torch.tensor([ok]), device="cpu")
        np.testing.assert_allclose(alone[0], vectors[i], atol=1e-3)


def test_broken_file_gives_nan_row_in_place(tmp_path, fake_stage):
    paths = make_images(tmp_path / "images", 10)
    paths[5].write_bytes(b"not a jpeg")
    stage.embed_model("fake", paths, tmp_path / "out", device="cpu")
    _, vectors, norms = load_output(tmp_path / "out")

    assert np.isnan(vectors[5]).all()
    assert np.isnan(norms[5])
    others = np.arange(10) != 5
    assert not np.isnan(vectors[others]).any()
    assert not np.isnan(norms[others]).any()


def test_rerun_redoes_only_the_missing_shard(tmp_path, fake_stage):
    paths = make_images(tmp_path / "images", 10)
    out = tmp_path / "out"
    stage.embed_model("fake", paths, out, device="cpu")
    first = np.load(out / "vectors_00001.npy")
    kept = (out / "vectors_00000.npy").stat().st_mtime_ns

    # crash in the middle of shard 1: only a half-written temporary file
    (out / "vectors_00001.npy").unlink()
    (out / "vectors_00001.tmp.npy").write_bytes(b"half a file")
    stage.embed_model("fake", paths, out, device="cpu")

    np.testing.assert_array_equal(np.load(out / "vectors_00001.npy"), first)
    assert (out / "vectors_00000.npy").stat().st_mtime_ns == kept  # not rewritten
    assert not list(out.glob("*.tmp.npy"))


def test_changed_image_list_stops(tmp_path, fake_stage):
    paths = make_images(tmp_path / "images", 10)
    out = tmp_path / "out"
    stage.embed_model("fake", paths, out, device="cpu")
    with pytest.raises(SystemExit, match="lists other images"):
        stage.embed_model("fake", paths[1:], out, device="cpu")


def test_summary_counts_rows_failures_and_lengths(tmp_path, fake_stage):
    paths = make_images(tmp_path / "images", 10)
    paths[5].write_bytes(b"not a jpeg")
    out = tmp_path / "out"
    stage.embed_model("fake", paths, out, device="cpu")
    row = stage.summarize("fake", out)

    assert (row["images"], row["failed"], row["shards"]) == (10, 1, 3)
    assert row["dim"] == 3 * SIZE * SIZE
    assert row["bytes"] == sum(p.stat().st_size for p in out.iterdir())
    # the NaN row is left out of the length range
    assert 0.999 < row["min_length"] <= row["max_length"] < 1.001
