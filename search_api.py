"""
Visual Search API — FastAPI server.

POST /search
  - multipart file upload (image)
  - returns top-K similar products from Qdrant

GET /health
  - check model + qdrant status
"""

import base64
import io
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from qdrant_client import QdrantClient
from transformers import CLIPModel, CLIPProcessor

COLLECTION_NAME = "cypher_products"
QDRANT_URL = "http://localhost:6333"
MODEL_NAME = "patrickjohncyh/fashion-clip"

# Globals loaded at startup
_model = None
_processor = None
_device = None
_qdrant = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model, _processor, _device, _qdrant
    print("Loading CLIP model...")
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _model = CLIPModel.from_pretrained(MODEL_NAME).to(_device)
    _processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    _model.eval()
    print(f"CLIP loaded on {_device}")

    _qdrant = QdrantClient(url=QDRANT_URL)
    try:
        info = _qdrant.get_collection(COLLECTION_NAME)
        print(f"Qdrant collection '{COLLECTION_NAME}': {info.points_count} points")
    except Exception as e:
        print(f"[WARN] Qdrant not ready: {e}")

    yield

    print("Shutting down...")


app = FastAPI(title="Cypher Visual Search", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def embed_image(pil_image: Image.Image) -> np.ndarray:
    with torch.no_grad():
        inputs = _processor(images=pil_image, return_tensors="pt").to(_device)
        out = _model.get_image_features(**inputs)
        features = out if isinstance(out, torch.Tensor) else (
            out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0, :]
        )
        features = features / features.norm(dim=-1, keepdim=True)
    return features.cpu().numpy()[0].astype(np.float32)


@app.get("/health")
async def health():
    qdrant_ok = False
    points_count = 0
    try:
        info = _qdrant.get_collection(COLLECTION_NAME)
        qdrant_ok = True
        points_count = info.points_count
    except Exception:
        pass

    return {
        "model": MODEL_NAME,
        "device": _device,
        "qdrant": qdrant_ok,
        "indexed_images": points_count,
    }


@app.post("/search")
async def search(
    file: UploadFile = File(...),
    top_k: Annotated[int, Form()] = 10,
):
    """Upload an image and find visually similar products."""
    if _qdrant is None or _model is None:
        raise HTTPException(503, "Service not ready")

    # Read and validate image
    content = await file.read()
    try:
        img = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid image file")

    # Embed
    query_vec = embed_image(img)

    # Search Qdrant
    try:
        result = _qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vec.tolist(),
            limit=top_k,
            with_payload=True,
        )
        hits = result.points
    except Exception as e:
        raise HTTPException(500, f"Search failed: {e}")

    results = []
    seen_skus = set()
    for hit in hits:
        payload = hit.payload or {}
        sku = payload.get("sku")

        # Deduplicate by SKU (product can have multiple images)
        if sku and sku in seen_skus:
            continue
        if sku:
            seen_skus.add(sku)

        results.append({
            "score": round(hit.score, 4),
            "sku": sku,
            "name": payload.get("name"),
            "product_url": payload.get("product_url"),
            "image_url": payload.get("image_url"),
            "price": payload.get("price"),
        })

    return {"results": results, "total": len(results)}


class SearchBase64Request(BaseModel):
    image_base64: str   # raw base64 string only, no data URI prefix
    image_type: str = "jpeg"  # jpeg | png | webp
    top_k: int = 10


@app.post("/search/base64")
async def search_base64(body: SearchBase64Request):
    """Search by base64-encoded image."""
    if _qdrant is None or _model is None:
        raise HTTPException(503, "Service not ready")

    try:
        img_bytes = base64.b64decode(body.image_base64)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid base64 image")

    query_vec = embed_image(img)

    try:
        result = _qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vec.tolist(),
            limit=body.top_k,
            with_payload=True,
        )
        hits = result.points
    except Exception as e:
        raise HTTPException(500, f"Search failed: {e}")

    results = []
    seen_skus = set()
    for hit in hits:
        payload = hit.payload or {}
        sku = payload.get("sku")
        if sku and sku in seen_skus:
            continue
        if sku:
            seen_skus.add(sku)
        results.append({
            "score": round(hit.score, 4),
            "sku": sku,
            "name": payload.get("name"),
            "product_url": payload.get("product_url"),
            "image_url": payload.get("image_url"),
            "price": payload.get("price"),
        })

    return {"results": results, "total": len(results)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8010)
