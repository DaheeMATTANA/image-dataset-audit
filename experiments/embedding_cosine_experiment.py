# %% [markdown]
# # Embedding cosines: fp16 vs fp32, and pairs with a known answer
# (a) Each sample image is embedded twice by the same model, in fp32 and fp16;
# the cosine between the two vectors shows how much fp16 moves the embedding.
# (b) Cosine between pairs whose answer is known (hand labels, edited copies),
# for CLIP B/32 and DINOv2 B/14, in fp32 and in fp16.
#
# (c) Cosine between an image and crops of it (5-30% cut per side), on 20
# sampled images, to see how fast the cosine drops as the crop grows.
#
# Writes reports/experiment_embedding_precision.csv,
# reports/experiment_embedding_pairs.csv and reports/experiment_embedding_crops.csv.

# %%
import copy
import sys

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from image_dataset_audit.dataset import IMAGES, REPORTS, ROOT, sample_images

# %%
# same model loading and preprocessing as the benchmark
sys.path.insert(0, str(ROOT / "benchmarks"))
from bench_embeddings import MODELS, WORKERS, ImageFiles, load_model  # noqa: E402

N = 5000  # images for the fp16 vs fp32 comparison
BATCH = 64

# %% [markdown]
# ## Embedding and cosine


# %%
def embed(
    encoder: torch.nn.Module, x: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """One embedding per image of batch x, returned as fp32 on the CPU."""
    with torch.inference_mode():
        return encoder(x.to("cuda", dtype)).float().cpu()


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosine similarity between each row of a and the same row of b."""
    return (a * b).sum(dim=1) / (a.norm(dim=1) * b.norm(dim=1))


# %% [markdown]
# ## Pairs with a known answer
# Four pairs from the hand labels, three from the perceptual hash experiment.

# %%
review = pd.read_csv(ROOT / "annotations" / "near_duplicate_review.csv")


def labeled_pair(mask: pd.Series) -> tuple[str, str]:
    """One labeled pair matching mask, drawn with a fixed seed."""
    row = review[mask].sample(1, random_state=42).iloc[0]
    return row.image_id_a, row.image_id_b


# %%
is_copy = (review.label == "copy") & (review.phash_distance <= 4)
is_crop = (review.label == "near_copy") & (review.note == "crop")
CROP = "apple_pie/1005649 cropped 10% per side"
PAIRS = [
    ("copy, pHash <= 4", *labeled_pair(is_copy)),
    ("near copy, crop", *labeled_pair(is_crop)),
    ("same dish", *labeled_pair(review.label == "same_dish")),
    ("unrelated", *labeled_pair(review.label == "unrelated")),
    ("crop 10% per side", "apple_pie/1005649", CROP),
    ("same class", "apple_pie/1005649", "apple_pie/1011328"),
    ("other class", "apple_pie/1005649", "pizza/1001116"),
]


# %%
def load(image_id: str) -> Image.Image:
    """An image decoded as in the other stages (RGB, no EXIF rotation)."""
    with Image.open(IMAGES / f"{image_id}.jpg") as image:
        return image.convert("RGB")


images = {key: load(key) for _, a, b in PAIRS for key in (a, b) if key != CROP}
w, h = images["apple_pie/1005649"].size
images[CROP] = images["apple_pie/1005649"].crop(
    (w // 10, h // 10, w - w // 10, h - h // 10)
)

# %% [markdown]
# ## Both measurements, one model at a time


# %%
def precision_cosines(fp32, fp16, transform) -> torch.Tensor:
    """Cosine between the fp32 and fp16 embedding of each sample image."""
    dataset = ImageFiles(sample_images(N), transform)
    loader = DataLoader(dataset, batch_size=BATCH, num_workers=WORKERS)
    cosines = [
        cosine(embed(fp32, x, torch.float32), embed(fp16, x, torch.float16))
        for x in tqdm(loader)
    ]
    return torch.cat(cosines)


# %%
def pair_cosines(encoder, transform, dtype: torch.dtype) -> list[float]:
    """Cosine of each pair in PAIRS, embeddings computed in dtype."""
    keys = list(images)
    x = torch.stack([transform(images[key]) for key in keys])
    vectors = dict(zip(keys, embed(encoder, x, dtype), strict=True))
    return [cosine(vectors[a][None], vectors[b][None]).item() for _, a, b in PAIRS]


# %% [markdown]
# ## Tests for crops to identify where cosine starts to drop significantly

# %%
CROP_IMAGES = 20  # sampled images for the crop curve
CROP_SIDES = [0.05, 0.10, 0.20, 0.30]  # share of width and height cut from each side


# %%
def crop(img: Image.Image, side: float) -> Image.Image:
    """img with the share `side` of its width and height cut from each side."""
    w, h = img.size
    dx, dy = round(w * side), round(h * side)
    return img.crop((dx, dy, w - dx, h - dy))


def crop_cosines(encoder, transform) -> torch.Tensor:
    """Cosine between each sampled image and its crops, fp32 embeddings.

    One row per image, one column per crop size in CROP_SIDES.
    """
    rows = []
    for path in sample_images(CROP_IMAGES):
        with Image.open(path) as image:
            img = image.convert("RGB")
        versions = [img] + [crop(img, side) for side in CROP_SIDES]
        v = embed(encoder, torch.stack([transform(x) for x in versions]), torch.float32)
        rows.append(cosine(v[:1], v[1:]))  # the original row is compared with each crop
    return torch.stack(rows)


# %%
precision_rows, pair_rows, crop_rows = [], [], []
for model in MODELS:
    encoder, transform = load_model(model)
    fp16 = copy.deepcopy(encoder).to("cuda", torch.float16)
    fp32 = encoder.to("cuda")

    c = precision_cosines(fp32, fp16, transform)
    precision_rows.append(
        {
            "model": model,
            "images": len(c),
            "min_cosine": c.min().item(),
            "median_cosine": c.median().item(),
            "below_0_999": (c < 0.999).sum().item(),
        }
    )
    in_fp32 = pair_cosines(fp32, transform, torch.float32)
    in_fp16 = pair_cosines(fp16, transform, torch.float16)
    for (case, a, b), c32, c16 in zip(PAIRS, in_fp32, in_fp16, strict=True):
        pair_rows.append(
            {
                "case": case,
                "image_a": a,
                "image_b": b,
                "model": model,
                "cosine_fp32": c32,
                "cosine_fp16": c16,
                "fp16_minus_fp32": c16 - c32,
            }
        )
    by_size = crop_cosines(fp32, transform)
    for side, values in zip(CROP_SIDES, by_size.T, strict=True):
        crop_rows.append(
            {
                "model": model,
                "crop_per_side": side,
                "kept_area": (1 - 2 * side) ** 2,
                "images": len(values),
                "min_cosine": values.min().item(),
                "median_cosine": values.median().item(),
                "max_cosine": values.max().item(),
            }
        )
    del encoder, fp16, fp32
    torch.cuda.empty_cache()

# %% [markdown]
# ## Results

# %%
precision = pd.DataFrame(precision_rows).round(6)
precision.to_csv(REPORTS / "experiment_embedding_precision.csv", index=False)
print(precision.to_string(index=False))

# %%
# 6 decimals: fp16 changes a cosine by about 1e-4, which 4 decimals would hide
pairs = pd.DataFrame(pair_rows).round(6)
pairs.to_csv(REPORTS / "experiment_embedding_pairs.csv", index=False)
order = [case for case, _, _ in PAIRS]
columns = ["cosine_fp32", "cosine_fp16", "fp16_minus_fp32"]
for model in MODELS:
    print(f"\n{model}")
    print(pairs[pairs.model == model].set_index("case").loc[order, columns])

# %%
crops = pd.DataFrame(crop_rows).round(4)
crops.to_csv(REPORTS / "experiment_embedding_crops.csv", index=False)
print(crops.to_string(index=False))

# %%
