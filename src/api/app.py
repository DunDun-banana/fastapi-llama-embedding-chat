import os
import sys
import subprocess
import time
from pathlib import Path

# 1. Thêm thư mục gốc (D:\Call_LLM_API) vào sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from src.core.llama_cpp_client import stream_chat_response, get_embedding

# Biến lưu trữ tiến trình Model Server
llama_process = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global llama_process
    model_path = os.getenv("MODEL_PATH")
    
    print("Đang khởi chạy Llama Model Server (Port 8001)...")
    
    # SỬA TẠI ĐÂY: Dùng sys.executable thay vì "python"
    llama_process = subprocess.Popen([
        sys.executable, "-m", "llama_cpp.server",
        "--model", model_path,
        "--port", "8001",
        "--embedding", "True"
    ])
    
    time.sleep(3)
    yield
    
    if llama_process:
        print("🛑 Đang tắt Llama Model Server...")
        llama_process.terminate()

app = FastAPI(title="Local Qwen2.5 Web Chat", lifespan=lifespan)

SRC_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = SRC_DIR / "ui" / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

class EmbeddingRequest(BaseModel):
    text: str

@app.get("/", response_class=HTMLResponse)
async def get_chat_page(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/api/chat")
async def chat_endpoint(prompt: str = Form(...)):
    return StreamingResponse(
        stream_chat_response(content=prompt),
        media_type="text/plain"
    )

@app.post("/api/embeddings")
async def create_embedding_endpoint(payload: EmbeddingRequest):
    vector = get_embedding(content=payload.text)
    return {
        "text": payload.text,
        "embedding": vector,
        "dimension": len(vector)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.app:app", host="127.0.0.1", port=5000, reload=True)