from typing import List, Dict, Any

from scamshield.core.embeddings import embed_texts, DEFAULT_MODEL
from scamshield.core.vectorstore import ensure_collection, upsert_examples, search_similar

VECTOR_SIZE = 384  # all-MiniLM-L6-v2

def bootstrap_index(seed_texts: List[str], seed_labels: List[int], mode: str = "listing") -> Dict[str, Any]:
    ensure_collection(VECTOR_SIZE)

    vecs = embed_texts(seed_texts, model_name=DEFAULT_MODEL)
    examples = []
    for t, y, v in zip(seed_texts, seed_labels, vecs):
        examples.append({"text": t, "label": int(y), "vector": v, "source": "seed", "mode": mode})
    upsert_examples(examples)
    return {"ok": True, "count": len(examples)}

def retrieve_similar(text: str, k: int = 5) -> List[Dict[str, Any]]:
    ensure_collection(VECTOR_SIZE)
    qv = embed_texts([text], model_name=DEFAULT_MODEL)[0]
    return search_similar(qv, limit=k)
