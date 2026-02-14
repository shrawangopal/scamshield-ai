import os
import tempfile
import numpy as np
import torch
import torch.nn as nn
import threading

from scamshield.core.text import tokenize
from scamshield.core.data_synth import make_dataset

MODEL_PATH = "artifacts/scam_model.pt"
VOCAB_PATH = "artifacts/vocab.txt"

_lock = threading.Lock()
_cached_model = None
_cached_vocab = None

class BoWNet(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vocab_size, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )
    def forward(self, x):
        return self.net(x)

def build_vocab(texts, max_vocab=2000):
    freq = {}
    for t in texts:
        for w in tokenize(t):
            freq[w] = freq.get(w, 0) + 1
    vocab = [w for w,_ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:max_vocab]]
    return vocab

def vectorize(texts, vocab):
    idx = {w:i for i,w in enumerate(vocab)}
    X = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i,t in enumerate(texts):
        for w in tokenize(t):
            j = idx.get(w)
            if j is not None:
                X[i,j] += 1.0
    return np.log1p(X)

def _atomic_write(path: str, data: bytes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp_", suffix=".bin")
    os.close(fd)
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def save_vocab(vocab):
    os.makedirs("artifacts", exist_ok=True)
    payload = ("\n".join(vocab) + "\n").encode("utf-8")
    _atomic_write(VOCAB_PATH, payload)

def load_vocab():
    if not os.path.exists(VOCAB_PATH):
        return []
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def model_info():
    return {
        "model_exists": os.path.exists(MODEL_PATH),
        "vocab_exists": os.path.exists(VOCAB_PATH),
        "model_path": MODEL_PATH,
        "cached_loaded": _cached_model is not None and _cached_vocab is not None,
        "cached_vocab_size": len(_cached_vocab) if _cached_vocab else 0,
    }

def _load_to_cache():
    global _cached_model, _cached_vocab

    vocab = load_vocab()
    if not vocab:
        vocab = ["zelle","deposit","whatsapp","telegram","gift","card","ship","code","cash","meet"]
        save_vocab(vocab)

    m = BoWNet(len(vocab))
    if os.path.exists(MODEL_PATH):
        ckpt = torch.load(MODEL_PATH, map_location="cpu")
        m.load_state_dict(ckpt["state_dict"])
    m.eval()

    _cached_model = m
    _cached_vocab = vocab

def ensure_loaded():
    global _cached_model, _cached_vocab
    with _lock:
        if _cached_model is None or _cached_vocab is None:
            _load_to_cache()

def train_model():
    # Deterministic training
    torch.manual_seed(7)
    np.random.seed(7)

    # Base synthetic data
    texts, y = make_dataset()

    # Add feedback if it exists
    try:
        from scamshield.core.feedback import load_feedback
        fb = load_feedback(max_items=1500)
        if fb:
            fb_texts = [r["text"] for r in fb]
            fb_y = np.array([int(r["label"]) for r in fb], dtype=np.int64)

            # Mix in feedback (oversample so it matters)
            texts = list(texts) + (fb_texts * 3)
            y = np.concatenate([y, np.tile(fb_y, 3)])
    except Exception:
        pass

    vocab = build_vocab(texts)
    save_vocab(vocab)
    X = vectorize(texts, vocab)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    m = BoWNet(X.shape[1]).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)

    X_t = torch.tensor(X, dtype=torch.float32).to(device)
    y_t = torch.tensor(y, dtype=torch.long).to(device)

    for _ in range(120):
        m.train()
        logits = m(X_t)
        loss = torch.nn.functional.cross_entropy(logits, y_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    m.eval()
    with torch.no_grad():
        pred = torch.argmax(m(X_t), dim=-1)
        acc = (pred == y_t).float().mean().item()

    # Write atomically under lock, then reload cache
    with _lock:
        save_vocab(vocab)
        buf = tempfile.NamedTemporaryFile(delete=False)
        buf.close()
        torch.save({"state_dict": m.cpu().state_dict()}, buf.name)
        with open(buf.name, "rb") as f:
            data = f.read()
        os.remove(buf.name)
        _atomic_write(MODEL_PATH, data)

        _load_to_cache()

    return {"ok": True, "acc": float(acc), "examples": int(len(texts)), "device": device, "vocab_size": int(X.shape[1])}

def predict_risk(text: str):
    ensure_loaded()
    # No lock needed for reading cached objects (they only swap under lock)
    vocab = _cached_vocab
    m = _cached_model
    X = vectorize([text], vocab)

    with torch.no_grad():
        logits = m(torch.tensor(X, dtype=torch.float32))
        p = torch.softmax(logits, dim=-1)[0,1].item()

    return float(p), int(p >= 0.5)
