# ScamShield AI 🛡️
A practical scam-risk detector for marketplace listings and chats. It combines a lightweight PyTorch classifier with calibrated rule signals and a RAG layer that retrieves similar examples from Qdrant, then generates safe replies and next steps.

## What it does
- Scores text as LOW / MEDIUM / HIGH scam risk
- Explains *why* with red-flag evidence
- Retrieves similar prior examples using embeddings + Qdrant (RAG)
- Lets users label outcomes (scam / not scam) and feeds that back into training
- Exposes an API (FastAPI) + a simple web UI

## Tech stack
- Python, FastAPI, Uvicorn
- PyTorch (training + inference)
- Sentence-Transformers embeddings
- Qdrant vector database (Docker)
- Active learning feedback loop + evaluation metrics
- Request logging / basic observability

## Quickstart (Windows)
```powershell
cd scamshield-ai

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .

docker compose up -d

.\.venv\Scripts\python.exe -m uvicorn services.api.app:app --host 0.0.0.0 --port 8092
