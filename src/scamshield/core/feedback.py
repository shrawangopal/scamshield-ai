import os
import json
import time
from typing import Dict, Any

from scamshield.core.embeddings import embed_texts
from scamshield.core.vectorstore import ensure_collection, upsert_examples
from scamshield.core.rag import VECTOR_SIZE

FEEDBACK_PATH = "workspace/feedback.jsonl"

def save_feedback(text: str, label: int, mode: str) -> Dict[str, Any]:
    os.makedirs("workspace", exist_ok=True)
    rec = {
        "ts": int(time.time()),
        "text": text,
        "label": int(label),
        "mode": mode,
        "source": "feedback",
    }
    with open(FEEDBACK_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Also push into Qdrant for future retrieval
    try:
        ensure_collection(VECTOR_SIZE)
        vec = embed_texts([text])[0]
        upsert_examples([{"text": text, "label": int(label), "vector": vec, "source": "feedback", "mode": mode, "ts": rec["ts"]}])
        rec["indexed"] = True
    except Exception:
        rec["indexed"] = False

    return {"ok": True, "saved": True, "indexed": rec["indexed"]}

def load_feedback(max_items: int = 2000):
    if not os.path.exists(FEEDBACK_PATH):
        return []
    out = []
    with open(FEEDBACK_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out[-max_items:]
