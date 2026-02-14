# ScamShield AI 🛡️
Detect scammy listings/messages, explain why, and generate safe replies.

## Run locally (Windows PowerShell)
```powershell
cd scamshield-ai
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python services\api\app.py
```

Open:
- UI: http://127.0.0.1:8092/
- API Docs: http://127.0.0.1:8092/docs

## PowerShell test request (listing)
```powershell
$body = @{ text = "Brand new iPhone. Only $300. Deposit via Zelle. WhatsApp me." } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8092/analyze/listing" -ContentType "application/json" -Body $body
```

## Train model
```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8092/model/train"
```
