import os
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

# ================= CONFIG =================
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

if not NVIDIA_API_KEY:
    raise RuntimeError("NVIDIA_API_KEY not set")

# ================= APP =================
app = FastAPI()

# ---------- CORS (IMPORTANT FOR BROWSER) ----------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================= MODELS =================
MODELS = {
    "gpt-oss-120b": "openai/gpt-oss-120b",
    "llama-70b": "meta/llama-3.1-70b-instruct",
    "mixtral": "mistralai/mixtral-8x22b-instruct",
    "gemma": "google/gemma-2-27b-it",
    "llama-405b": "meta/llama-3.1-405b-instruct"
}

HEADERS = {
    "Authorization": f"Bearer {NVIDIA_API_KEY}",
    "Content-Type": "application/json"
}

# ================= ROUTES =================
@app.get("/")
def health():
    return {"status": "QuantumForge backend running"}

@app.post("/chat")
async def chat(req: Request):
    body = await req.json()

    model_key = body.get("model", "gpt-oss-120b")
    messages = body.get("messages", [])

    model = MODELS.get(model_key, MODELS["gpt-oss-120b"])

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.5,
        "max_tokens": 1024,
        "stream": True
    }

    async def stream():
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST",
                NVIDIA_URL,
                headers=HEADERS,
                json=payload
            ) as r:
                async for line in r.aiter_lines():
                    if not line.startswith("data: "):
                        continue

                    data = line.replace("data: ", "").strip()
                    if data == "[DONE]":
                        break

                    yield f"data: {data}\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream"
    )
