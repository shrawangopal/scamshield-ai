import threading
from sentence_transformers import SentenceTransformer

_model = None
_lock = threading.Lock()

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384 dims

def get_model(model_name: str = DEFAULT_MODEL) -> SentenceTransformer:
    global _model
    with _lock:
        if _model is None:
            _model = SentenceTransformer(model_name)
        return _model

def embed_texts(texts, model_name: str = DEFAULT_MODEL):
    m = get_model(model_name)
    # normalize_embeddings=True makes cosine similarity sane
    vecs = m.encode(texts, normalize_embeddings=True)
    return vecs.tolist()
