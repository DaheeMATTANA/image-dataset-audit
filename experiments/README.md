# Experiments

One-off investigations, separate from the pipeline. Each one answers a single question about an image format, a hashing method or a performance result, on one image or a small sample. Experiments are not pipeline stages (those are in [`src/`](../src/)) and not benchmarks (those time pipeline stages and write `reports/benchmark_*`; see [`benchmarks/`](../benchmarks/)).

| Experiment | Question | Scripts | Output |
|---|---|---|---|
| [JPEG vs PNG](#jpeg-vs-png) | How do JPEG quality and repeated re-saving change file size and pixel values? | `jpeg_png_experiment.py` | `reports/jpeg_quality_iteration_experiment.png` |
| [Hashing and corruption checks](#hashing-and-corruption-checks) | Which changes do a file hash and a pixel hash detect, and which damaged files does each Pillow check catch? | `hashing_experiment.py` | Printed tables only |
| [Serial throughput and the memory allocator](#serial-throughput-and-the-memory-allocator) | Why does the same serial loop over the same files run at two different speeds? | `time_serial_case.py`, `time_warmup_case.py`, `time_sample_size_case.py`, `time_malloc_threshold_case.py` | `reports/experiment_*.csv` |
| [Why pixel-identical copies differ in bytes](#why-pixel-identical-copies-differ-in-bytes) | When two files decode to the same pixels but have different file hashes, what differs? | `duplicate_bytes_experiment.py` | `reports/experiment_duplicate_bytes.csv` |
| [Truncated hash collisions](#truncated-hash-collisions) | How many bits of a hash does an index need before different images share a value by chance? | `truncated_hash_experiment.py` | `reports/experiment_truncated_hash.csv` |
| [Hash index entry size](#hash-index-entry-size) | How much memory does one entry of an in-memory hash index take, and does a smaller entry format change the total much? | `index_entry_size_experiment.py` | `reports/experiment_index_entry_size.csv` |
| [Perceptual hashes on edited copies](#perceptual-hashes-on-edited-copies) | How far do aHash, dHash and pHash move when an image is resized, re-encoded, cropped or rotated, compared with unrelated images? | `perceptual_hash_experiment.py` | `reports/experiment_perceptual_hash.csv` |
| [Hamming distances: Python loop vs NumPy](#hamming-distances-python-loop-vs-numpy) | How fast can all pairs of 64-bit hashes be compared in a pure Python loop, and with NumPy? | `time_hamming_case.py` | `reports/experiment_hamming_loop.csv` |
| [Embedding cosines: fp16 vs fp32, known pairs, crops](#embedding-cosines-fp16-vs-fp32-known-pairs-crops) | How much does fp16 change an image embedding, and how close do two embedding models place copies, crops and unrelated images? | `embedding_cosine_experiment.py` | `reports/experiment_embedding_{precision,pairs,crops}.csv` |

Conventions:

- **Two kinds of scripts.** `jpeg_png_experiment.py`, `hashing_experiment.py`, `perceptual_hash_experiment.py` and `embedding_cosine_experiment.py` are exploration files with `# %%` cells, meant to be run cell by cell (VS Code, `ipykernel`). The `time_*_case.py` scripts are run whole from the terminal.
- **Timed cases run in a new process,** never in an interactive kernel: earlier work in the same process (for example the state of glibc `malloc`) changes the speed.
- **Run timings on AC power, with nothing else running.** On battery the laptop lowers CPU clock speeds, and other programs compete for cores and for the CPU's power budget; either makes cases slower and less stable.
- **Outputs.** Intermediate files go to `scratch/` (git-ignored). Results quoted in this file are saved in `reports/`. The `time_*_case.py` scripts write their CSV to `scratch/` by default, since timings change from run to run; `--save` writes it to `reports/`.

---

## JPEG vs PNG

**Question.** How much do JPEG quality and repeated re-saving change file size and pixel values, compared with lossless PNG?

**What it does.** Takes one Food-101 image, saves it as JPEG at quality 95, 50 and 10 and as PNG, and measures file size and mean absolute pixel error against the original pixels. It then re-saves the image 10 times in a row at a fixed quality (95 and 80), each time from the previous copy.

**Observed** ([plot](../reports/jpeg_quality_iteration_experiment.png)):

- At quality 80, error and file size are the same at every generation: after the first save, re-saving gives back the same pixels.
- At quality 95, error rises over the generations and levels off near generation 10, while file size stays almost constant.
- PNG has zero pixel error: it is lossless.

**Run.** Open `experiments/jpeg_png_experiment.py` in VS Code and run the cells in order. Intermediate files go to `scratch/toy_jpeg/`.

---

## Hashing and corruption checks

**Question.** What does a SHA-256 hash of the file detect, compared with a hash of the decoded pixels? Which damaged files does each Pillow check (`open`, `verify`, `load`) catch?

**What it does.**

1. **File hash.** Copies an image (same hash), then flips one bit and counts how many of the 256 output bits change, over 1,000 random flips (avalanche effect).
2. **File hash vs pixel hash.** Compares an exact copy, a copy with extra bytes appended, and a copy re-saved at quality 95. The pixel hash is the SHA-256 of the RGB pixels after decoding, the same pixels a training loader sees.
3. **Corruption checks.** Builds damaged copies (truncated to 50% and 99%, empty file, 1,000 random bytes mid-file, a PNG named `.jpg`) and runs each Pillow check level on each.

This is the basis for `src/check_integrity.py`, which records both hashes and runs a full decode (`load`) on every image.

**Run.** Open `experiments/hashing_experiment.py` in VS Code and run the cells in order. Damaged copies go to `scratch/hashing/` and `scratch/bad_copies/`.

---

## Serial throughput and the memory allocator

**Observation.** Before the allocator settings were fixed for benchmarks, the 1-worker baseline in `benchmarks/bench_workers.py` ran at different speeds depending on the sample sizes requested: slower with `--sample 5000` than with `--sample 1000 5000 20000`, on the same first 5,000 files. The two runs differed in three ways, each a possible cause, and each tested here with one script that changes only that one thing.

**Setup** (shared by the four scripts, in `time_serial_case.py`):

- The timed loop runs `check_integrity` (stage 2: full decode and two hashes) serially on 5,000 files: the first 5,000 of `random.Random(42).sample(files, k)`. With seed 42, `k=5000` and `k=20000` give the same first 5,000 files.
- Every file is read once before timing, so the page cache is warm.
- Each case runs in a new Python process with the default glibc `malloc` settings (no `MALLOC_*` variables), except in the `malloc` threshold cases.
- Each case runs 3 times; cases alternate (A, B, C, A, B, C, …) so a slow drift does not affect one case only. The `malloc` threshold cases run once each: their page-fault counts are exact, and the gaps between cases are far larger than run-to-run noise.
- Machine: Intel Core i7-13650HX. CPUs 0–11 are the 6 performance cores (P-cores, 2 threads each, up to 4.7–4.9 GHz); CPUs 12–19 are the 8 efficiency cores (E-cores, up to 3.6 GHz). Python 3.12, AC power, no other programs running.

**Results** (img/s, median of 3 runs, min–max in brackets):

| Possible cause | Script | Cases | img/s | Result |
|---|---|---|---|---|
| Core type: the slow runs ran on efficiency cores | `time_serial_case.py` | Pinned to CPU 4 (P-core) / CPU 12 (E-core) / not pinned; `k=5000` | 529 (528–532) / 345 (345–359) / 509 (509–532) | Not the cause. E-cores are slower, but on a P-core the loop stays far below the fast speed (707) |
| Warm-up size: the 20,000-file run decoded more files first | `time_warmup_case.py` | Pool warm-up of 0 / 5,000 / 20,000 files in the same process, before the timed loop; `k=5000` | 530 (513–531) / 523 (510–530) / 507 (505–512) | Not the cause: all three stay at the slow speed; the 20,000-file warm-up is slightly slower, not faster |
| Sample size: the size of the list `random.sample` builds | `time_sample_size_case.py` | `k=5000` / `k=20000`, same 5,000 timed files | 511 (511–531) / 704 (673–706); page faults per image: 526 / 0 | The cause: only `k` changes; the loop is 1.4× faster and has no page faults |

**Page faults.** A minor page fault happens when a process first touches memory the kernel has not mapped to RAM yet. With `k=5000`, every run has 526 faults per image: about 2.2 MB (526 × 4 KB pages) of memory mapped again for each image. With `k=20000`, there are none. Counted with `resource.getrusage().ru_minflt` before and after the timed loop.

### Which `malloc` setting removes the page faults

glibc `malloc` uses two size thresholds:

- **mmap threshold:** a request larger than this gets its own block of memory from the kernel, returned to the kernel when freed.
- **Trim threshold:** when more free memory than this piles up at the end of the heap (the area `malloc` reuses), it is returned to the kernel.

Memory returned to the kernel has to be mapped again, page by page, the next time it is used. By default glibc adjusts both thresholds to the earlier allocations of the process. Setting either one with a `MALLOC_*` variable switches that adjustment off for both (glibc `mallopt(3)`).

`time_malloc_threshold_case.py` runs the slow case (`k=5000`) with fixed thresholds, one run per case ("default" = not set, glibc adjusts it):

| mmap threshold | Trim threshold | img/s | Page faults per image | Reading |
|---|---|---|---|---|
| default | default | 508 | 526 | The slow case |
| 16.8 MB | default | 501 | 593 | mmap alone: worse than default |
| default | 134.2 MB | 654 | 123 | Trim alone: most faults removed, not all |
| 16.8 MB | 134.2 MB | 676 | 0 | Both: no faults |
| 67.1 MB | 134.2 MB | 709 | 0 | Both, mmap above the documented maximum |
| 16.8 MB | 1.0 MB | 503 | 593 | Trim below what one image frees |
| 16.8 MB | 2.1 MB | 529 | 527 | Trim just below what one image frees |
| 16.8 MB | 4.2 MB | 700 | 0 | Smallest tested trim value with no faults |
| 16.8 MB | 8.4 MB | 675 | 0 | The values used in the [benchmark commands](../README.md#benchmarks) |

- **Both thresholds are needed.** The rows with only one threshold set are tests, not usable settings: neither removes the faults on its own.
- **The trim threshold must be larger than what one image frees** (about 2.2 MB): 2.1 MB still gives a fault count close to default; 4.2 MB and above give none. Larger values add no speed, but each process may keep up to that much unused memory instead of returning it.
- **glibc 2.43 accepts an mmap threshold of 67.1 MB,** above the 33.6 MB maximum given in the `mallopt(3)` documentation: with it, the faults disappear, as with 16.8 MB.
- With one run per case, img/s of the no-fault cases varies from 675 to 709; compare cases by page faults, which are exact counts.

**Not shown yet.** How the sample size `k` sets the thresholds in the default case, before any image is decoded.

Data: [`experiment_core_type.csv`](../reports/experiment_core_type.csv), [`experiment_warmup.csv`](../reports/experiment_warmup.csv), [`experiment_sample_size.csv`](../reports/experiment_sample_size.csv), [`experiment_malloc_threshold.csv`](../reports/experiment_malloc_threshold.csv). One row per run. `cpu` is the CPU the process was pinned to (empty if not pinned), `ran_on` the CPUs it was seen on during the loop, `env` the extra environment variables (`default` if none), `faults_per_image` the minor page faults during the loop divided by the number of images (sample-size and threshold runs), `mmap_threshold_mb` and `trim_threshold_mb` the thresholds set, in MB (empty if not set).

**Run** (from the repo root, on AC power with nothing else running, about 2 minutes each; no `MALLOC_*` variable exported in the shell):

```bash
uv run python experiments/time_serial_case.py --save            # core type → reports/experiment_core_type.csv
uv run python experiments/time_warmup_case.py --save            # warm-up size → reports/experiment_warmup.csv
uv run python experiments/time_sample_size_case.py --save       # sample size → reports/experiment_sample_size.csv
uv run python experiments/time_malloc_threshold_case.py --save  # malloc thresholds → reports/experiment_malloc_threshold.csv
```

---

## Why pixel-identical copies differ in bytes

**Question.** Stage 2 finds groups of images with the same pixel hash. In some groups the files are not byte-identical (different file hashes). What differs between those files, if the decoded pixels are the same?

**What it does.** Takes the pixel-hash groups with more than one file hash (from `annotations/exact_duplicate_review.csv`) and compares each copy with its group's first image. Each file is read and parsed once. A JPEG file is a sequence of blocks: metadata blocks (EXIF, XMP, Photoshop, ICC, comments), which the decoder skips, and decoder blocks (quantization tables, Huffman tables, frame header, image data). For each pair:

- **Category:** `identical`; `metadata` (only metadata blocks differ); `coding` (same quantization tables, other decoder blocks differ: likely the same image compressed another way); `quantization` (quantization tables differ: likely saved again). The categories describe what differs, not the file's history.
- **Reason:** which metadata blocks differ and, inside EXIF, which tags differ. When EXIF bytes differ but no tag value does, and the differing bytes are zero in one copy, the reason is `unused bytes`.
- **Flags:** different file sizes; orientation tag differs as stored; the copies would display rotated differently in software that applies the tag (missing or invalid values count as upright).

**Observed** (50 groups, 52 compared pairs):

| Category | Pairs |
|---|---|
| identical | 0 |
| metadata | 52 |
| coding | 0 |
| quantization | 0 |

In every pair the decoder blocks, including the encoded image data, are byte-identical: the copies differ only in metadata.

| Reason | Pairs |
|---|---|
| EXIF date tags only (`DateTime`, `DateTimeDigitized`, `DateTimeOriginal`) | 43 |
| EXIF GPS position tags (with or without a date tag) | 6 |
| EXIF date tag and GPS method text | 1 |
| Photoshop and XMP blocks (EXIF identical) | 1 |
| EXIF unused bytes (no tag value differs) | 1 |

- In the 50 pairs of same-size files, 2 to 39 bytes differ (median 5).
- File sizes differ in 2 pairs, in both because a metadata block is longer in one copy.
- The orientation tag differs in 1 pair (present in one copy, missing in the other), but both values mean upright: 0 pairs would display rotated differently.
- Some files have damaged EXIF tags, which Pillow skips; a difference inside a skipped tag cannot be named. The category is not affected: it compares bytes.

The report holds tag and block names only, no metadata values (dates, GPS positions).

**Run** (reads `annotations/exact_duplicate_review.csv` and the images in `data/`):

```bash
uv run python experiments/duplicate_bytes_experiment.py
```

---

## Truncated hash collisions

**Question.** An index of hashes could store only the first bits of each SHA-256 to save memory. How many bits does it need before different images start sharing a value by chance, at Food-101's size and at 10M and 1B images?

**What it does.** Reads `file_sha256` and `pixel_sha256` from `outputs/integrity.csv` (stage 2), keeps the first N bits of each (N = 20, 24, 28, 32, 64, 256; one hex character holds 4 bits) and counts image pairs that share them. Pairs whose full 256-bit hashes also match are identical images; the others are chance collisions. Each count is compared with the expected number of chance collisions among n hashes of N bits:

```
expected = n (n − 1) / 2  ÷  2^N
         = number of pairs × chance that one pair of different images matches
```

Fewer bits on the same images give as many expected collisions as 32 bits on a larger dataset: at 101,000 images, 28 bits behave like 32 bits at about 400,000 images, 24 bits like about 1.6M, 20 bits like about 6.5M. These rows check the formula on large measured counts. At 10M and 1B images there is no data: the table gives the formula only, for 32, 64 and 256 bits.

**Observed** (101,000 images; chance pairs, expected in brackets):

| Bits | File hash | Pixel hash |
|---|---|---|
| 20 | 4,927 (4,864) | 4,833 (4,864) |
| 24 | 307 (304) | 309 (304) |
| 28 | 23 (19) | 23 (19) |
| 32 | 3 (1.19) | 4 (1.19) |
| 64 | 0 (1 in 3.6 billion) | 0 (1 in 3.6 billion) |
| 256 | 0 | 0 |

Identical pairs, at every width: 8 for the file hash, 62 for the pixel hash (the pixel-hash groups include copies that differ only in metadata bytes; see [Why pixel-identical copies differ in bytes](#why-pixel-identical-copies-differ-in-bytes)).

- At 20, 24 and 28 bits, every measured count is within one standard deviation of the expected value (√expected: about 70, 17 and 4).
- At 32 bits the counts are small (3 and 4 against 1.19), where a few pairs more or fewer than expected are common.

**Expected at larger sizes** (formula only, the same for both hashes; below 1, the value is about the chance of seeing even one chance pair):

| Images | 32 bits | 64 bits | 256 bits |
|---|---|---|---|
| 101,000 | 1.19 | 1 in 3.6 billion | < 1 in a trillion |
| 10M | 11,642 | 1 in 369,000 | < 1 in a trillion |
| 1B | 116 million | 1 in 37 | < 1 in a trillion |

The number of pairs grows with the square of the number of images, so 100× more images give about 10,000× more chance collisions at the same width. A 32-bit prefix already gives chance collisions at Food-101's size; 64 bits keep them unlikely at 10M but not at 1B; the full 256-bit hash keeps them negligible at every size shown.

Data: [`experiment_truncated_hash.csv`](../reports/experiment_truncated_hash.csv). One row per hash, width and dataset size. `pairs_sharing_bits` = `identical_pairs` + `chance_pairs`; these three are empty in the 10M and 1B rows. `expected_chance_pairs` is stored unrounded.

**Run** (reads `outputs/integrity.csv`, written by `src/check_integrity.py`; a few seconds):

```bash
uv run python experiments/truncated_hash_experiment.py
```

---

## Hash index entry size

**Question.** Finding exact duplicates needs an index from pixel hash to image: a hash already in the index is a duplicate. Kept in memory as a Python `dict`, how many bytes does one entry take, and how much do smaller key or value formats save?

**What it does.** Builds a `dict` from `pixel_sha256` to image for all images in `outputs/integrity.csv`, in 5 formats, and measures the bytes per entry with `sys.getsizeof`, in three parts:

- **Key:** the hash object. Hex string: the 64-character text stored in the CSV. 32-byte digest: the same hash as raw bytes. 8- and 4-byte prefixes: the first 64 and 32 bits of the digest.
- **Value:** the image. ID string: the image ID (e.g. `apple_pie/1005649`). Row number: the image's position in the main table, which is needed to look up the ID.
- **Slot:** the dict's own table, one row per entry pointing to the key and the value. `sys.getsizeof` on a dict counts only this table, so key and value objects are measured one by one.

Identical images share a key, so the dict holds one entry per unique hash: 100,940 for 101,000 images. The projections at 10M and 1B multiply the bytes per entry by the number of images.

**Observed** (bytes per entry):

| Key | Value | Entries | Key | Value | Slot | Total | At 10M | At 1B |
|---|---|---|---|---|---|---|---|---|
| hex string | ID string | 100,940 | 105.0 | 59.4 | 38.1 | 202.5 | 2.02 GB | 202.5 GB |
| 32-byte digest | ID string | 100,940 | 65.0 | 59.4 | 51.9 | 176.3 | 1.76 GB | 176.3 GB |
| 8-byte prefix | ID string | 100,940 | 41.0 | 59.4 | 51.9 | 152.3 | 1.52 GB | 152.3 GB |
| 4-byte prefix | ID string | 100,936 | 37.0 | 59.4 | 51.9 | 148.3 | 1.48 GB | 148.3 GB |
| 32-byte digest | row number | 100,940 | 65.0 | 28.0 | 51.9 | 144.9 | 1.45 GB | 144.9 GB |

- **Most of an entry is Python overhead, not data.** Every object carries a fixed header of about 33 to 41 bytes whatever its content: a 32-byte digest takes 65 bytes, a 4-byte prefix 37, a 17-character ID 58.
- **Smaller formats change the total by at most 18%** against the full digest with the ID string (176.3 → 144.9 bytes, with a row number as value). Truncating the key to 4 bytes saves 28 bytes per entry and merges different images: 100,936 entries instead of 100,940, the 4 chance pairs of the pixel hash at 32 bits (see [Truncated hash collisions](#truncated-hash-collisions)).
- **Text keys use smaller table rows** (38.1 vs 51.9 bytes). A `str` object stores its own hash, so a dict whose keys are all strings keeps two pointers per row (16 bytes) instead of the hash and two pointers (24 bytes). The 40 extra bytes of the hex string itself outweigh the gain.
- **At 10M, every format fits in memory on one machine** (1.45–2.02 GB). At 1B, none does (145–203 GB).

The projections are approximate. The dict reserves its table in steps (powers of two), so slot bytes per entry change with the number of entries, and they assume IDs as long as Food-101's.

Data: [`experiment_index_entry_size.csv`](../reports/experiment_index_entry_size.csv). One row per format. Byte columns are averages per entry; `gb_at_10m` and `gb_at_1b` are in GB (10⁹ bytes).

**Run** (reads `outputs/integrity.csv`, written by `src/check_integrity.py`; a few seconds):

```bash
uv run python experiments/index_entry_size_experiment.py
```

---

## Perceptual hashes on edited copies

**Question.** A perceptual hash should stay close when an image is edited but still shows the same photo, and be far for a different photo. How far do three 64-bit perceptual hashes (aHash, dHash, pHash) move for common edits, compared with unrelated images?

**What it does.** All three hashes convert the image to grayscale, shrink it, and keep one bit per cell:

- **dHash** resizes to 9 × 8 pixels (Lanczos filter) and compares each pixel with its left neighbor: 8 rows × 8 comparisons give 64 bits, 1 where the right pixel is brighter.
- **aHash** (`imagehash.average_hash`) resizes to 8 × 8 pixels: 1 where the pixel is brighter than the mean of the 64.
- **pHash** (`imagehash.phash`) resizes to 32 × 32 pixels, applies a discrete cosine transform (which describes the image as coarse-to-fine brightness patterns) and keeps the 8 × 8 coarsest patterns: 1 where the coefficient is above their median.

The Hamming distance between two hashes is the number of bits that differ: 0 for the same hash, 32 on average for two random 64-bit values.

The script computes dHash with NumPy and checks it against `imagehash.dhash`: same 64 bits on all 7 images, in all 4 rotations. aHash and pHash come from `imagehash`. It then compares one image (`apple_pie/1005649`) with four edited versions of it (resized from 512 to 256 px on the long side, re-saved as JPEG at quality 50, cropped by 10% on each side, rotated 90°), another image of the same class (`apple_pie/1011328`) and an image of another class (`pizza/1001116`). Each comparison is also made rotation-aware ("best of 4"): the second image is hashed at 0°, 90°, 180° and 270°, and the smallest distance is kept.

**Observed** (Hamming distance to the original, out of 64 bits; as is / best of 4 rotations):

| Compared image | dHash | aHash | pHash |
|---|---|---|---|
| Resized to 256 px | 0 / 0 | 0 / 0 | 0 / 0 |
| Re-saved at JPEG quality 50 | 0 / 0 | 0 / 0 | 0 / 0 |
| Cropped 10% per side | 14 / 14 | 11 / 11 | 12 / 12 |
| Rotated 90° | 33 / 0 | 32 / 0 | 28 / 0 |
| Same class, other image | 27 / 27 | 29 / 29 | 32 / 32 |
| Other class | 41 / 31 | 37 / 29 | 36 / 34 |

- **Resizing and re-encoding change no bit in any of the three hashes.** Each cell of the small image averages a block of thousands of original pixels; these edits move the averages too little to flip a bit.
- **Cropping changes 11 to 14 bits.** Pixel values stay the same, but each cell now covers a different part of the photo.
- **A 90° rotation gives 28 to 33, as far as the unrelated images, for all three hashes.** Each bit is tied to a position in the image; rotation moves the content to other positions. Hashing all 4 rotations brings it to 0 for all three: rotating in 90° steps only moves pixels, so turning the copy back gives the original pixels.
- **Rotation-aware matching also lowers unrelated pairs:** the other-class image drops by 10 bits (dHash), 8 (aHash) and 2 (pHash). The smallest of 4 distances is never larger than one of them, so rotated copies are caught at the cost of more unrelated pairs falling under a given threshold.
- **Gap between edited copies and other images** (smallest distance to a different image minus largest distance to an edited copy, rotated copy left out): 13 bits for dHash, 18 for aHash, 20 for pHash, set by the crop and the same-class image. With best of 4 rotations, the rotated copy is at 0 and the gaps are the same. The rotated copy is left out of the as-is gap because all three hashes place it at the distance of an unrelated image.
- One image per case: the distances show how each edit acts on each hash, not how often each edit occurs in Food-101 or how the hashes rank in general. No near-duplicate threshold is chosen here.

Data: [`experiment_perceptual_hash.csv`](../reports/experiment_perceptual_hash.csv). One row per compared image; `dhash`, `ahash`, `phash` are the distances to the original as is, `<hash>_best_of_4` the smallest distance over the 4 rotations of the compared image. The gaps are printed by the script.

**Run** (reads 3 images from `data/`; about a second). Open `experiments/perceptual_hash_experiment.py` in VS Code and run the cells in order, or:

```bash
uv run python experiments/perceptual_hash_experiment.py
```

---

## Hamming distances: Python loop vs NumPy

**Question.** Finding near-duplicates by brute force means computing the Hamming distance of every pair of perceptual hashes: n (n − 1) / 2 pairs, 5,100,449,500 at 101,000 images. How fast is that comparison in a pure Python loop, and with NumPy?

**What it does.** Draws 5,000 dHashes from `outputs/perceptual_hashes.csv` (random rows, seed 42) and compares all 12,497,500 pairs in two ways. Both count the pairs per distance (0 to 64):

- **Python loop:** two nested loops over Python `int`s, `(a ^ b).bit_count()` for each pair.
- **NumPy:** one row at a time. The hash of image i is XORed with the hashes of all later images in one call (`h[i] ^ h[i + 1 :]` on a `uint64` array), then `np.bitwise_count` gives the distances and `np.bincount` adds them to the counts.

Each run is a new process, 3 runs per method, alternating. Loading the hashes is not timed. The script checks that both methods give the same counts in every run.

**Observed** (5,000 images, 12,497,500 pairs; median of 3 runs, min–max in brackets):

| Method | Time | Pairs per second |
|---|---|---|
| Python loop | 0.758 s (0.755–0.759) | 16.5 million (16.47–16.56) |
| NumPy | 0.031 s (0.030–0.033) | 403 million (382–420) |

- **NumPy is 24.5× faster on the same pairs**, with identical counts. The Python loop goes through the interpreter for every pair: each XOR creates a new `int` object, and `.bit_count()` is a method call. NumPy stores the hashes as raw 8-byte values side by side, makes one call per row, and runs the per-pair work in compiled code, with no object per pair.
- **Extrapolated at these speeds**, one hash at 101,000 images takes about 5.2 min with the loop and 13 s with NumPy; at 10M images (5 × 10¹³ pairs), about 840 h and 34 h. The loop's cost is per pair, so its extrapolation holds at any size. NumPy also pays a fixed cost per row (the Python calls), shared by the pairs in that row: rows are longer at 101,000 images (50,500 hashes on average, against 2,500 here), so its extrapolated times are upper bounds.
- Even with NumPy, the time grows with the square of the number of images: 100× more images give about 10,000× more pairs. At 10M images, comparing all pairs still takes tens of hours per hash at NumPy's speed.

Data: [`experiment_hamming_loop.csv`](../reports/experiment_hamming_loop.csv). One row per run; `pairs_per_s` = `pairs` / `seconds`, computed before `seconds` is rounded.

**Run** (reads `outputs/perceptual_hashes.csv`, written by `src/compute_perceptual_hashes.py`; a few seconds):

```bash
uv run python experiments/time_hamming_case.py --save
```

---

## Embedding cosines: fp16 vs fp32, known pairs, crops

**Question.** An embedding model turns an image into a vector; two images count as close when the cosine of their vectors is high (1 = same direction). Computing embeddings in fp16 (16-bit floats) instead of fp32 is several times faster on the GPU, but rounds every number. How much does fp16 move an embedding? And how do two models, CLIP ViT-B/32 (OpenAI weights) and DINOv2 ViT-B/14 (224 px input), place pairs whose relation is known: copies, crops, the same dish, unrelated images?

**What it does.** Both models load with the same code and preprocessing as the embedding stage and its benchmark (`image_dataset_audit.embeddings`): the short side is resized to 224 px and the center 224 × 224 kept. Cosines are computed in fp32, from fp32 vectors (fp16 embeddings are converted first).

- **(a) fp16 vs fp32:** 5,000 sampled images (seed 42), each embedded by the fp32 model and by an fp16 copy of it, from the same preprocessed batch. One cosine per image, between its two embeddings.
- **(b) Known pairs:** 7 pairs, each embedded in fp32 and in fp16. Four come from the hand labels in [`annotations/near_duplicate_review.csv`](../annotations/near_duplicate_review.csv), one pair per label drawn with seed 42 (`copy` with pHash distance ≤ 4, `near_copy` with note `crop`, `same_dish`, `unrelated`). Three are the images of the [perceptual hash experiment](#perceptual-hashes-on-edited-copies): `apple_pie/1005649` against its 10%-per-side crop, another apple pie and a pizza.
- **(c) Crops:** 20 sampled images (seed 42), each compared with crops of itself that cut 5%, 10%, 20% and 30% of the width and height from each side (81%, 64%, 36% and 16% of the area kept). fp32.

**Observed: (a) fp16 vs fp32** (cosine between the fp32 and fp16 embeddings of the same image, 5,000 images):

| Model | Min cosine | Median cosine | Images below 0.999 |
|---|---|---|---|
| CLIP B/32 | 0.999767 | 0.999998 | 0 |
| DINOv2 B/14 | 0.999753 | 0.999998 | 0 |

**Observed: (b) known pairs** (cosine in fp32; fp16 − fp32 in brackets):

| Pair | Images | CLIP B/32 | DINOv2 B/14 |
|---|---|---|---|
| Copy (pHash ≤ 4) | `pulled_pork_sandwich/3318161`, `3318245` | 0.9953 (+0.000021) | 0.9979 (−0.000055) |
| Near copy, crop (hand label) | `seaweed_salad/1204673`, `2944779` | 0.9780 (−0.000084) | 0.9804 (−0.000083) |
| Crop 10% per side | `apple_pie/1005649` and its crop | 0.9394 (−0.000056) | 0.9113 (−0.000012) |
| Same dish (hand label) | `cannoli/561244`, `585560` | 0.8182 (−0.000066) | 0.6708 (+0.000018) |
| Unrelated (hand label) | `creme_brulee/1816938`, `garlic_bread/793782` | 0.7434 (−0.000190) | 0.1543 (+0.000145) |
| Same class, other image | `apple_pie/1005649`, `apple_pie/1011328` | 0.7423 (+0.000037) | 0.1693 (−0.000143) |
| Other class | `apple_pie/1005649`, `pizza/1001116` | 0.6055 (+0.000060) | 0.0956 (+0.000122) |

**Observed: (c) crops** (cosine between an image and its crop, 20 images):

| Cut per side | Area kept | CLIP min / median / max | DINOv2 min / median / max |
|---|---|---|---|
| 5% | 81% | 0.9115 / 0.9578 / 0.9838 | 0.9330 / 0.9580 / 0.9942 |
| 10% | 64% | 0.8746 / 0.9374 / 0.9676 | 0.8960 / 0.9539 / 0.9893 |
| 20% | 36% | 0.7785 / 0.9042 / 0.9545 | 0.8002 / 0.8880 / 0.9709 |
| 30% | 16% | 0.6851 / 0.8096 / 0.9248 | 0.3737 / 0.7545 / 0.9285 |

- **fp16 moves an embedding by at most 0.000247 in cosine** (1 − 0.999753, DINOv2) over the 5,000 images. On the pairs, the largest change is 0.000190 (CLIP) and 0.000145 (DINOv2). No pair changes rank in either model; the closest two rows, CLIP's unrelated and same-class pairs, are 0.001154 apart in fp32 and 0.000927 in fp16.
- **The two models use different scales.** CLIP gives the unrelated, same-class and other-class pairs 0.61–0.74; DINOv2 gives them 0.10–0.17. A cosine threshold set for one model does not carry over to the other.
- **In both models, the copy, near-copy and crop pairs (≥ 0.91) are above all four other pairs (≤ 0.82).** The space between them is 0.9394 − 0.8182 = 0.1212 for CLIP and 0.9113 − 0.6708 = 0.2405 for DINOv2, about 520 times (CLIP: 0.1212 ÷ 0.000233) and 970 times (DINOv2: 0.2405 ÷ 0.000247) the largest fp16 change over the 5,000 images.
- **Same class looks like unrelated:** two apple pie photos score 0.7423 (CLIP) and 0.1693 (DINOv2), next to the crème brûlée and garlic bread pair (0.7434 and 0.1543).
- **The cosine falls as the crop grows, and its spread across images widens.** Up to 20% per side, all 20 DINOv2 crops stay above its same-dish pair (min 0.8002 vs 0.6708); CLIP's lowest crop falls below its own (0.7785 vs 0.8182). At 30%, CLIP's median (0.8096) is below its same-dish pair, and DINOv2's crops range from 0.3737 to 0.9285.
- One pair per case and 20 images for the crops: the cosines show how each model places these examples, not a threshold or a ranking of the models. No duplicate threshold is chosen here.

Data: [`experiment_embedding_precision.csv`](../reports/experiment_embedding_precision.csv) (one row per model), [`experiment_embedding_pairs.csv`](../reports/experiment_embedding_pairs.csv) (one row per pair and model; `cosine_fp32`, `cosine_fp16`, `fp16_minus_fp32`), [`experiment_embedding_crops.csv`](../reports/experiment_embedding_crops.csv) (one row per model and crop size; `crop_per_side` is the share cut from each side, `kept_area` = (1 − 2 × `crop_per_side`)²).

**Run** (needs a CUDA GPU; reads 5,000 images from `data/` with 14 decode workers; about a minute, most of it for DINOv2). Open `experiments/embedding_cosine_experiment.py` in VS Code and run the cells in order, or:

```bash
uv run python experiments/embedding_cosine_experiment.py
```
