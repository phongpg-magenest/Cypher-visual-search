"""
Batch embed product images using CLIP (patrickjohncyh/fashion-clip).

Reads data/products.json → downloads images → generates embeddings →
saves to data/embeddings.npz + data/metadata.json
"""

import json
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

PRODUCTS_FILE = Path("data/products.json")
EMBEDDINGS_FILE = Path("data/embeddings.npz")
METADATA_FILE = Path("data/metadata.json")
MODEL_NAME = "patrickjohncyh/fashion-clip"
BATCH_SIZE = 16
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
}


def load_model():
    print(f"Loading CLIP model: {MODEL_NAME}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")
    model = CLIPModel.from_pretrained(MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model = model.to(device)
    model.eval()
    return model, processor, device


def download_image(url: str, timeout: int = 10) -> Image.Image | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        r.raise_for_status()
        img = Image.open(BytesIO(r.content)).convert("RGB")
        return img
    except Exception as e:
        print(f"    [WARN] Failed to download {url}: {e}")
        return None


def embed_images(images: list[Image.Image], model, processor, device: str) -> np.ndarray:
    """Embed a batch of PIL images, return (N, 512) float32 array."""
    with torch.no_grad():
        inputs = processor(images=images, return_tensors="pt", padding=True).to(device)
        out = model.get_image_features(**inputs)
        # transformers 5.x returns BaseModelOutputWithPooling; extract tensor
        if isinstance(out, torch.Tensor):
            features = out
        elif hasattr(out, 'pooler_output') and out.pooler_output is not None:
            features = out.pooler_output
        else:
            features = out.last_hidden_state[:, 0, :]  # CLS token fallback
        # L2 normalize for cosine similarity
        features = features / features.norm(dim=-1, keepdim=True)
    return features.cpu().numpy().astype(np.float32)


def main():
    if not PRODUCTS_FILE.exists():
        print(f"Products file not found: {PRODUCTS_FILE}")
        print("Run scraper.py first.")
        return

    with open(PRODUCTS_FILE) as f:
        products = json.load(f)

    print(f"Loaded {len(products)} products")

    # Load existing embeddings to resume
    existing_keys = set()
    all_embeddings = []
    all_metadata = []

    if EMBEDDINGS_FILE.exists() and METADATA_FILE.exists():
        saved = np.load(EMBEDDINGS_FILE)
        all_embeddings = [saved["embeddings"]]
        with open(METADATA_FILE) as f:
            all_metadata = json.load(f)
        existing_keys = {m["image_url"] for m in all_metadata}
        print(f"Resuming: {len(existing_keys)} images already embedded")

    model, processor, device = load_model()

    # Flatten: one entry per image (products can have multiple images)
    pending = []
    for product in products:
        for img_url in product.get("images", []):
            if img_url not in existing_keys:
                pending.append({
                    "image_url": img_url,
                    "sku": product.get("sku"),
                    "name": product.get("name"),
                    "product_url": product.get("url"),
                    "price": product.get("price"),
                })

    print(f"Images to embed: {len(pending)} (skipping {len(existing_keys)} existing)")

    batch_images = []
    batch_meta = []

    def flush_batch():
        nonlocal batch_images, batch_meta
        if not batch_images:
            return
        embeddings = embed_images(batch_images, model, processor, device)
        all_embeddings.append(embeddings)
        all_metadata.extend(batch_meta)
        batch_images = []
        batch_meta = []

    start = time.time()
    for i, item in enumerate(pending):
        img = download_image(item["image_url"])
        if img is None:
            continue

        batch_images.append(img)
        batch_meta.append(item)

        if len(batch_images) >= BATCH_SIZE:
            flush_batch()
            elapsed = time.time() - start
            rate = (i + 1) / elapsed
            remaining = (len(pending) - i - 1) / rate if rate > 0 else 0
            print(f"  [{i+1}/{len(pending)}] {rate:.1f} img/s, ETA: {remaining/60:.1f}min")

            # Save incrementally
            if len(all_metadata) % 100 == 0:
                _save(all_embeddings, all_metadata)

    flush_batch()
    _save(all_embeddings, all_metadata)

    total_time = time.time() - start
    print(f"\nDone! {len(all_metadata)} image embeddings in {total_time:.1f}s")
    print(f"Saved to: {EMBEDDINGS_FILE}, {METADATA_FILE}")


def _save(all_embeddings: list, all_metadata: list):
    if not all_embeddings:
        return
    combined = np.vstack([e for e in all_embeddings if len(e) > 0])
    np.savez_compressed(EMBEDDINGS_FILE, embeddings=combined)
    with open(METADATA_FILE, "w") as f:
        json.dump(all_metadata, f, ensure_ascii=False, indent=2)
    print(f"  [Saved {len(all_metadata)} embeddings]")


if __name__ == "__main__":
    main()
