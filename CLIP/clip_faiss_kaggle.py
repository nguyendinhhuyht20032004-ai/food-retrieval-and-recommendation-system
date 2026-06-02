"""
CLIP + FAISS pipeline for multimodal recipe retrieval on Kaggle.

What this script does:
1. Load recipe CSV.
2. Match each row with its image file.
3. Encode recipe text and images with OpenAI CLIP.
4. L2-normalize embeddings so inner product equals cosine similarity.
5. Build FAISS indexes for text and image embeddings.
6. Save embeddings, indexes, and metadata to /kaggle/working.

Run on Kaggle:
    !pip install -q transformers faiss-cpu
    !python /kaggle/working/clip_faiss_kaggle.py

Before running, update CSV_PATH and IMAGE_ROOT if auto-discovery does not
find the correct files.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable

import faiss
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from tqdm.auto import tqdm
from transformers import CLIPModel, CLIPProcessor


ImageFile.LOAD_TRUNCATED_IMAGES = True


# =========================
# 1. Kaggle configuration
# =========================

# Option A: set exact paths here.
CSV_PATH = None
IMAGE_ROOT = None

# Option B: let the script search under /kaggle/input.
KAGGLE_INPUT_ROOT = Path("/kaggle/input")
OUTPUT_DIR = Path("/kaggle/working/clip_outputs")

MODEL_NAME = "openai/clip-vit-base-patch32"
BATCH_SIZE_TEXT = 64
BATCH_SIZE_IMAGE = 32
TOP_K = 5


# =========================
# 2. Utility functions
# =========================

def find_first_csv(root: Path) -> Path:
    csv_files = sorted(root.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV file found under {root}")

    preferred = [
        p for p in csv_files
        if "cleaned" in p.name.lower() and "food" in p.name.lower()
    ]
    return preferred[0] if preferred else csv_files[0]


def find_probable_image_root(root: Path) -> Path:
    image_exts = {".jpg", ".jpeg", ".png", ".webp"}
    candidates = {}

    for image_path in root.rglob("*"):
        if image_path.is_file() and image_path.suffix.lower() in image_exts:
            parent = image_path.parent
            candidates[parent] = candidates.get(parent, 0) + 1

    if not candidates:
        raise FileNotFoundError(f"No image files found under {root}")

    return max(candidates.items(), key=lambda item: item[1])[0]


def build_image_lookup(image_root: Path) -> dict[str, Path]:
    image_exts = {".jpg", ".jpeg", ".png", ".webp"}
    lookup: dict[str, Path] = {}

    for path in image_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in image_exts:
            continue

        stem = path.stem.lower()
        filename = path.name.lower()
        lookup.setdefault(stem, path)
        lookup.setdefault(filename, path)

    return lookup


def resolve_image_path(image_name: str, lookup: dict[str, Path]) -> str | None:
    if pd.isna(image_name):
        return None

    raw = str(image_name).strip()
    if not raw:
        return None

    key = raw.lower()
    stem = Path(raw).stem.lower()

    path = lookup.get(key) or lookup.get(stem)
    return str(path) if path else None


def make_recipe_text(row: pd.Series) -> str:
    title = str(row.get("IR_Ready_Title") or row.get("Title") or "").strip()
    ingredients = str(
        row.get("IR_Ready_Ingredients")
        or row.get("Cleaned_Ingredients")
        or row.get("Ingredients")
        or ""
    ).strip()

    text = f"{title}. Ingredients: {ingredients}".strip()
    return text[:2000]


def iter_batches(items: list, batch_size: int) -> Iterable[list]:
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype("float32", copy=False)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def load_image(path: str) -> Image.Image | None:
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


# =========================
# 3. CLIP encoding
# =========================

@torch.no_grad()
def encode_texts(
    texts: list[str],
    model: CLIPModel,
    processor: CLIPProcessor,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    vectors = []

    for batch in tqdm(list(iter_batches(texts, batch_size)), desc="Encoding text"):
        inputs = processor(
            text=batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        features = model.get_text_features(**inputs)
        vectors.append(features.cpu().numpy())

    return l2_normalize(np.vstack(vectors))


@torch.no_grad()
def encode_images(
    image_paths: list[str],
    model: CLIPModel,
    processor: CLIPProcessor,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, list[int]]:
    vectors = []
    valid_indices = []

    for batch_start in tqdm(range(0, len(image_paths), batch_size), desc="Encoding images"):
        batch_paths = image_paths[batch_start:batch_start + batch_size]
        images = []
        local_valid_indices = []

        for local_idx, path in enumerate(batch_paths):
            image = load_image(path)
            if image is None:
                continue
            images.append(image)
            local_valid_indices.append(batch_start + local_idx)

        if not images:
            continue

        inputs = processor(images=images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        features = model.get_image_features(**inputs)

        vectors.append(features.cpu().numpy())
        valid_indices.extend(local_valid_indices)

    if not vectors:
        raise RuntimeError("No images could be encoded.")

    return l2_normalize(np.vstack(vectors)), valid_indices


# =========================
# 4. FAISS indexing
# =========================

def build_ip_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype("float32"))
    return index


def save_outputs(
    output_dir: Path,
    metadata: pd.DataFrame,
    text_embeddings: np.ndarray,
    image_embeddings: np.ndarray,
    text_index: faiss.Index,
    image_index: faiss.Index,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata.to_csv(output_dir / "metadata.csv", index=False)
    np.save(output_dir / "text_embeddings.npy", text_embeddings)
    np.save(output_dir / "image_embeddings.npy", image_embeddings)
    faiss.write_index(text_index, str(output_dir / "text.index"))
    faiss.write_index(image_index, str(output_dir / "image.index"))

    info = {
        "model_name": MODEL_NAME,
        "num_items": int(len(metadata)),
        "embedding_dim": int(text_embeddings.shape[1]),
        "similarity": "cosine via L2-normalized vectors + FAISS IndexFlatIP",
    }
    with open(output_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)


# =========================
# 5. Search helpers
# =========================

@torch.no_grad()
def search_by_text(
    query: str,
    target_index: faiss.Index,
    metadata: pd.DataFrame,
    model: CLIPModel,
    processor: CLIPProcessor,
    device: torch.device,
    top_k: int = 5,
) -> pd.DataFrame:
    inputs = processor(
        text=[query],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    query_vec = model.get_text_features(**inputs).cpu().numpy()
    query_vec = l2_normalize(query_vec)

    scores, indices = target_index.search(query_vec.astype("float32"), top_k)
    results = metadata.iloc[indices[0]].copy()
    results.insert(0, "score", scores[0])
    return results


@torch.no_grad()
def search_by_image(
    image_path: str,
    target_index: faiss.Index,
    metadata: pd.DataFrame,
    model: CLIPModel,
    processor: CLIPProcessor,
    device: torch.device,
    top_k: int = 5,
) -> pd.DataFrame:
    image = load_image(image_path)
    if image is None:
        raise ValueError(f"Cannot load image: {image_path}")

    inputs = processor(images=[image], return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    query_vec = model.get_image_features(**inputs).cpu().numpy()
    query_vec = l2_normalize(query_vec)

    scores, indices = target_index.search(query_vec.astype("float32"), top_k)
    results = metadata.iloc[indices[0]].copy()
    results.insert(0, "score", scores[0])
    return results


# =========================
# 6. Main pipeline
# =========================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-path", default=CSV_PATH)
    parser.add_argument("--image-root", default=IMAGE_ROOT)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--batch-size-text", type=int, default=BATCH_SIZE_TEXT)
    parser.add_argument("--batch-size-image", type=int, default=BATCH_SIZE_IMAGE)
    parser.add_argument("--sample-size", type=int, default=0)
    args = parser.parse_args()

    csv_path = Path(args.csv_path) if args.csv_path else find_first_csv(KAGGLE_INPUT_ROOT)
    image_root = Path(args.image_root) if args.image_root else find_probable_image_root(KAGGLE_INPUT_ROOT)
    output_dir = Path(args.output_dir)

    print(f"CSV path: {csv_path}")
    print(f"Image root: {image_root}")
    print(f"Output dir: {output_dir}")

    df = pd.read_csv(csv_path)
    df = df.reset_index(drop=True)
    df.insert(0, "recipe_id", df.index)

    if args.sample_size and args.sample_size > 0:
        df = df.head(args.sample_size).copy()

    image_lookup = build_image_lookup(image_root)
    df["image_path"] = df["Image_Name"].apply(lambda x: resolve_image_path(x, image_lookup))
    df["clip_text"] = df.apply(make_recipe_text, axis=1)

    paired = df[df["image_path"].notna()].copy().reset_index(drop=True)
    missing_count = len(df) - len(paired)

    print(f"Rows in CSV: {len(df)}")
    print(f"Rows with matched image: {len(paired)}")
    print(f"Rows missing image: {missing_count}")

    if paired.empty:
        raise RuntimeError("No CSV rows matched with image files.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = CLIPModel.from_pretrained(MODEL_NAME).to(device)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model.eval()

    text_embeddings = encode_texts(
        paired["clip_text"].tolist(),
        model,
        processor,
        device,
        args.batch_size_text,
    )

    raw_image_embeddings, valid_image_indices = encode_images(
        paired["image_path"].tolist(),
        model,
        processor,
        device,
        args.batch_size_image,
    )

    metadata = paired.iloc[valid_image_indices].copy().reset_index(drop=True)
    text_embeddings = text_embeddings[valid_image_indices]
    image_embeddings = raw_image_embeddings

    text_index = build_ip_index(text_embeddings)
    image_index = build_ip_index(image_embeddings)

    save_outputs(
        output_dir=output_dir,
        metadata=metadata,
        text_embeddings=text_embeddings,
        image_embeddings=image_embeddings,
        text_index=text_index,
        image_index=image_index,
    )

    print("Saved:")
    print(f"- {output_dir / 'metadata.csv'}")
    print(f"- {output_dir / 'text_embeddings.npy'}")
    print(f"- {output_dir / 'image_embeddings.npy'}")
    print(f"- {output_dir / 'text.index'}")
    print(f"- {output_dir / 'image.index'}")

    print("\nText query -> image index demo:")
    demo = search_by_text(
        query="spicy chicken with rice",
        target_index=image_index,
        metadata=metadata,
        model=model,
        processor=processor,
        device=device,
        top_k=TOP_K,
    )
    print(demo[["score", "recipe_id", "Title", "Image_Name"]].to_string(index=False))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
