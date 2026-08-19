import os
import argparse
from dotenv import load_dotenv
from openai import OpenAI
from typing import Optional
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv()

# Địa chỉ Server llama-cpp local (đảm bảo đúng Port 8000)
base_url = os.getenv("LLAMA_CPP_BASE_URL", "http://localhost:8000/v1")
api_key = os.getenv("LLAMA_CPP_API_KEY", "EMPTY")

client = OpenAI(
    api_key=api_key,
    base_url=base_url,
)


def get_models_list():
    """Lấy danh sách các model đang active trên Llama-cpp Local Server."""
    try:
        models = client.models.list()
        print(f"{'MODEL ID':<40} | {'OWNER':<15}")
        print("-" * 60)
        for m in models.data:
            owned_by = getattr(m, 'owned_by', 'local-llama-cpp')
            print(f"{m.id:<40} | {owned_by:<15}")
    except Exception as e:
        print(f"Lỗi kết nối tới Llama-cpp Server tại {base_url}: {e}")
        print("Hãy đảm bảo Terminal 1 đang chạy lệnh: python -m llama_cpp.server ...")


def ask_ai_api(
    content: str,
    system_prompt: Optional[str] = "Bạn là trợ lý AI thông minh, hỗ trợ trả lời ngắn gọn và chính xác.",
    temp: float = 0.2,
    # Đặt model khớp đúng với --model_alias đã khai báo ở Server
    model: str = "qwen2.5-1.5b",
    stream: bool = False
) -> Optional[str]:
    """Gửi prompt văn bản tới Llama-cpp Local Server và nhận câu trả lời."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": content})

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temp,
            stream=stream
        )

        if stream:
            full_response = ""
            for chunk in response:
                text_chunk = chunk.choices[0].delta.content or ""
                print(text_chunk, end="", flush=True)
                full_response += text_chunk
            print()
            return full_response
        else:
            answer = response.choices[0].message.content
            print(answer)
            return answer

    except Exception as e:
        print(f"\nLỗi khi gửi request tới Llama-cpp API: {e}")
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gọi Qwen2.5 1.5B Llama-cpp API từ Terminal")
    parser.add_argument("--content", "-c", type=str, default="Xin chào! Giới thiệu bản thân ngắn gọn.", help="Câu hỏi hoặc prompt")
    parser.add_argument("--system", "-sys", type=str, default=None, help="System prompt tùy chỉnh (nếu muốn)")
    parser.add_argument("--stream", "-s", action="store_true", help="Bật chế độ streaming từng token")
    parser.add_argument("--list", "-l", action="store_true", help="Xem danh sách model đang host trên server")

    args = parser.parse_args()

    if args.list:
        get_models_list()
    else:
        ask_ai_api(
            content=args.content,
            system_prompt=args.system if args.system else "Bạn là trợ lý AI hữu ích.",
            stream=args.stream
        )