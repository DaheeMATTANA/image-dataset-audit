"""Tests for bench_embeddings: process_mb() with fake nvidia-smi output, and use
of the package helpers. No GPU needed."""

import os
import subprocess

import pytest

import bench_embeddings
from bench_embeddings import process_mb
from image_dataset_audit import embeddings


def fake_nvidia_smi(monkeypatch, stdout: str) -> None:
    """Make subprocess.run return stdout instead of calling nvidia-smi."""
    result = subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout)
    monkeypatch.setattr(bench_embeddings.subprocess, "run", lambda *a, **k: result)


def test_process_mb_reads_own_process(monkeypatch):
    fake_nvidia_smi(monkeypatch, f"1234, 500\n{os.getpid()}, 100\n")
    assert process_mb() == pytest.approx(104.8576)  # 100 MiB = 104.8576 MB


def test_process_mb_raises_when_process_missing(monkeypatch):
    fake_nvidia_smi(monkeypatch, "1234, 500\n")
    with pytest.raises(RuntimeError, match="not listed"):
        process_mb()


def test_benchmark_uses_package_helpers():
    # a local copy could drift and time different preprocessing than the stage
    assert bench_embeddings.load_model is embeddings.load_model
    assert bench_embeddings.ImageFiles is embeddings.ImageFiles
    assert bench_embeddings.MODELS is embeddings.MODELS
