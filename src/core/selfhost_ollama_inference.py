import os
import base64
import mimetypes
import argparse
from dotenv import load_dotenv
from openai import OpenAI
from typing import Literal, Optional
from pathlib import Path
from llm_inference_api import prep_image_for_api

# Lấy đường dẫn thư mục cha của thư mục 'src' hiện tại
BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv()

# load API từ Process (RAM)
api = "whatever"
base = os.getenv("BASE_URL_Ollama")

# khởi tạo instance client
client = OpenAI(
   api_key=api,
   base_url=base,)


def get_models_list():
    """Lấy danh sách các model kèm thông tin tag input/output modalities."""

    try:
            models = client.models.list()

            if not models.data:
                print("Chưa có model nào được tải về! Hãy dùng câu lệnh `ollama pull <model_name>` để tải.")
                return
            
            print(f"{'OLLAMA MODEL NAME':<40} | {'OWNER':<15} | {'CREATED'}")
            print("-" * 75)
            
            for m in models.data:
                model_id = m.id
                owned_by = getattr(m, 'owned_by', 'library')
                # Chuyển timestamp thành định dạng đọc được nếu có
                created = getattr(m, 'created', 'N/A')
                
                print(f"{model_id:<40} | {owned_by:<15} | {created}")
                
    except Exception as e:
            print(f"Lỗi kết nối tới Ollama API: {e}")
            print("Hãy đảm bảo ứng dụng Ollama đang chạy (ollama serve).")


def ask_ai_api(
    content: str,
    image_path: Optional[str] = None,
    temp: float = 0.2,
    # 2. Đổi sang tên các model đã pull trong Ollama
    model: str = "qwen3:1.7b",
    role: Literal["system", "user", "assistant"] = "user",
    stream: bool = False
) -> Optional[str]:
    """Gửi prompt (và ảnh) tới Ollama Local và nhận câu trả lời."""

    # Chuẩn bị payload content
    if image_path:
        base64_image = prep_image_for_api(image_path)
        mess_content = [
            {"type": "text", "text": content},
            {"type": "image_url", "image_url": {"url": base64_image}}
        ]
    else:
        mess_content = content

    response = client.chat.completions.create(
        model=model,
        messages=[
            {'role': role, 'content': mess_content}
        ],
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
        print(response.choices[0].message.content)
        return response.choices[0].message.content

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gọi Ollama Local API từ Terminal")
    parser.add_argument("--content", "-c", type=str, default="Xin chào, bạn là ai?", help="Câu hỏi hoặc prompt")
    parser.add_argument("--model", "-m", type=str, default="qwen3:1.7b", help="Tên model Ollama")
    parser.add_argument("--image", "-i", type=str, default=None, help="Tên file ảnh ở thư mục ngoài src")
    parser.add_argument("--stream", "-s", type=bool, default=True, help="Bật chế độ streaming")
    parser.add_argument("--list", "-l", action="store_true", help="Xem danh sách model Ollama hiện có")

    args = parser.parse_args()

    # Nếu truyền cờ --list thì chỉ xem danh sách model
    if args.list:
        get_models_list()
    else:
        # 3. Thực thi hàm ask_ai_api với tham số từ Terminal
        ask_ai_api(
            content=args.content,
            image_path=args.image,
            model=args.model,
            stream=args.stream
        )





