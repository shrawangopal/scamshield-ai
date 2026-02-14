import os
import time
import hashlib
from typing import List, Dict, Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct

QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "scamshield_examples")

def _client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)

def ensure_collection(vector_size: int):
    c = _client()
    existing = [col.name for col in c.get_collections().collections]
    if COLLECTION not in existing:
        c.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

def _stable_id(text: str, source: str = "seed") -> int:
    h = hashlib.sha256((source + "::" + text).encode("utf-8")).hexdigest()
    # fit into signed 64-bit range
    return int(h[:16], 16)

def upsert_examples(examples: List[Dict[str, Any]]):
    """
    examples: [{text: str, label: int, source: str, mode: str}]
    """
    c = _client()
    points = []
    for ex in examples:
        pid = _stable_id(ex["text"], ex.get("source", "seed"))
        points.append(
            PointStruct(
                id=pid,
                vector=ex["vector"],
                payload={
                    "text": ex["text"],
                    "label": int(ex["label"]),
                    "source": ex.get("source", "seed"),
                    "mode": ex.get("mode", "listing"),
                    "ts": ex.get("ts", int(time.time())),
                },
            )
        )
    c.upsert(collection_name=COLLECTION, points=points)

def search_similar(query_vector: List[float], limit: int = 5) -> List[Dict[str, Any]]:
    c = _client()

    # Newer/alternate API: query_points()
    if hasattr(c, "query_points"):
        res = c.query_points(
            collection_name=COLLECTION,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )
        # res.points is the list of hits
        hits = getattr(res, "points", []) or []
        out = []
        for h in hits:
            payload = getattr(h, "payload", {}) or {}
            score = getattr(h, "score", None)
            out.append(
                {
                    "score": float(score) if score is not None else 0.0,
                    "text": payload.get("text", ""),
                    "label": payload.get("label", None),
                    "source": payload.get("source", ""),
                    "mode": payload.get("mode", ""),
                }
            )
        return out

    # Older API: search()
    if hasattr(c, "search"):
        hits = c.search(
            collection_name=COLLECTION,
            query_vector=query_vector,
            limit=limit,
            with_payload=True,
        )
        out = []
        for h in hits:
            payload = getattr(h, "payload", {}) or {}
            out.append(
                {
                    "score": float(getattr(h, "score", 0.0)),
                    "text": payload.get("text", ""),
                    "label": payload.get("label", None),
                    "source": payload.get("source", ""),
                    "mode": payload.get("mode", ""),
                }
            )
        return out

    raise RuntimeError("Unsupported qdrant-client version: no search() or query_points().")
