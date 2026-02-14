import os, json, time
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from fastapi.responses import JSONResponse
import traceback

from scamshield.core.coordinator import Coordinator
from scamshield.core.modeling import train_model, model_info
from scamshield.core.monitor import stats_summary

from scamshield.core.data_synth import make_dataset
from scamshield.core.rag import bootstrap_index, retrieve_similar
from scamshield.core.feedback import save_feedback
from scamshield.core.eval import evaluate_model

app = FastAPI(title="ScamShield AI", version="0.8.0")
coord = Coordinator()

LOG_PATH = "logs/requests.jsonl"
os.makedirs("logs", exist_ok=True)

class TextReq(BaseModel):
    text: str

class FeedbackReq(BaseModel):
    text: str
    label: int  # 1=scam, 0=not scam
    mode: str = "listing"

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    resp = await call_next(request)
    dur_ms = (time.time() - start) * 1000.0
    rec = {
        "ts": int(time.time()),
        "method": request.method,
        "path": request.url.path,
        "status": resp.status_code,
        "latency_ms": round(dur_ms, 2),
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return resp

@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse(open("src/scamshield/web/index.html","r",encoding="utf-8").read())

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/analyze/listing")
def analyze_listing(req: TextReq):
    out = coord.analyze(req.text, mode="listing")
    # RAG: attach similar examples (if Qdrant is up)
    try:
        out["similar_examples"] = retrieve_similar(req.text, k=5)
    except Exception as e:
    	out["similar_examples"] = []
    	out["rag_note"] = f"RAG error: {e}"
    return out

@app.post("/analyze/chat")
def analyze_chat(req: TextReq):
    out = coord.analyze(req.text, mode="chat")
    try:
        out["similar_examples"] = retrieve_similar(req.text, k=5)
    except Exception as e:
    	out["similar_examples"] = []
    	out["rag_note"] = f"RAG error: {e}"
    return out

@app.post("/rag/bootstrap")
def rag_bootstrap():
    # Seed Qdrant with examples so retrieval works immediately
    texts, y = make_dataset(n=800, seed=7)
    return bootstrap_index(texts, y.tolist(), mode="seed")

@app.get("/rag/similar")
def rag_similar(q: str, k: int = 5):
    try:
        return {"ok": True, "q": q, "hits": retrieve_similar(q, k=k)}
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": str(e), "traceback": traceback.format_exc()},
        )

@app.post("/feedback")
def feedback(req: FeedbackReq):
    return save_feedback(req.text, req.label, req.mode)

@app.post("/model/train")
def train():
    return train_model()

@app.get("/model/info")
def info():
    return model_info()

@app.get("/eval")
def eval():
    return evaluate_model()

@app.get("/stats")
def stats():
    return stats_summary()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8092, reload=False)
