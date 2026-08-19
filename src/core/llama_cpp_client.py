import os
from typing import Generator, Optional
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_URL = os.getenv("LLAMA_CPP_BASE_URL")
API_KEY="nothing"

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
)


def stream_chat_response(
    content: str,
    system_prompt: str = "Bạn là trợ lý AI thông minh, hỗ trợ bằng tiếng Việt.",
    model: str = "qwen2.5-1.5b",
    temp: float = 0.2
) -> Generator[str, None, None]:
    """Generator trả về từng token câu trả lời từ Llama-cpp Local Server."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content}
    ]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temp,
        stream=True
    )

    for chunk in response:
        text_chunk = chunk.choices[0].delta.content or ""
        if text_chunk:
            yield text_chunk

def get_embedding(
    content: str, 
    model: str = "qwen2.5-1.5b"
) -> list[float]:
    """Gửi request lấy vector embedding từ Llama-cpp Server."""
    response = client.embeddings.create(
        input=content,
        model=model
    )
    return response.data[0].embedding[0]