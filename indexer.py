"""
Index embeddings into Qdrant vector database.

Reads data/embeddings.npz + data/metadata.json →
creates Qdrant collection → upserts all vectors.

Run after embedder.py.
"""

import json
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

EMBEDDINGS_FILE = Path("data/embeddings.npz")
METADATA_FILE = Path("data/metadata.json")
COLLECTION_NAME = "cypher_products"
QDRANT_URL = "http://localhost:6333"
VECTOR_DIM = 512  # CLIP ViT-B/32
BATCH_SIZE = 256


def main():
    if not EMBEDDINGS_FILE.exists() or not METADATA_FILE.exists():
        print("Run embedder.py first.")
        return

    data = np.load(EMBEDDINGS_FILE)
    embeddings = data["embeddings"]  # (N, 512)

    with open(METADATA_FILE) as f:
        metadata = json.load(f)

    assert len(embeddings) == len(metadata), (
        f"Mismatch: {len(embeddings)} embeddings vs {len(metadata)} metadata"
    )

    print(f"Indexing {len(embeddings)} vectors into Qdrant...")

    client = QdrantClient(url=QDRANT_URL)

    # Recreate collection
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
    )
    print(f"Created collection: {COLLECTION_NAME}")

    # Upsert in batches
    for i in range(0, len(embeddings), BATCH_SIZE):
        batch_emb = embeddings[i : i + BATCH_SIZE]
        batch_meta = metadata[i : i + BATCH_SIZE]

        points = [
            PointStruct(
                id=i + j,
                vector=batch_emb[j].tolist(),
                payload=batch_meta[j],
            )
            for j in range(len(batch_emb))
        ]

        client.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"  Indexed {min(i + BATCH_SIZE, len(embeddings))}/{len(embeddings)}")

    info = client.get_collection(COLLECTION_NAME)
    print(f"\nCollection info: {info.points_count} points")
    print(f"Done! Collection '{COLLECTION_NAME}' ready at {QDRANT_URL}")


if __name__ == "__main__":
    main()
