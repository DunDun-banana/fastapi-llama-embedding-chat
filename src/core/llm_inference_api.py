import os
import base64
import mimetypes
import argparse
from dotenv import load_dotenv
from openai import OpenAI
from typing import Literal, Optional
from pathlib import Path

# Lấy đường dẫn thư mục cha của thư mục 'src' hiện tại
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Đọc file .env từ disk (ổ cứng) 
# rồi nạp vào RAM để os.getenv đọc
load_dotenv()

# load API từ Process (RAM)
llm_api = os.getenv("GROQ_API_KEY")
base = os.getenv("BASE_URL_GROQ")

# khởi tạo instance client
client = OpenAI(
   api_key=llm_api,
   base_url=base,)


def get_models_list():
    """Lấy danh sách các model kèm thông tin tag input/output modalities."""
    models = client.models.list()
    
    print(f"{'MODEL ID':<38} | {'INPUT TAGS':<15} | {'OUTPUT TAGS':<15}")
    print("-" * 75)
    
    for m in models.data:
        inputs = getattr(m, 'input_modalities', []) or []
        outputs = getattr(m, 'output_modalities', []) or []
        
        in_str = ", ".join(inputs) if inputs else "N/A"
        out_str = ", ".join(outputs) if outputs else "N/A"
        
        print(f"{m.id:<38} | {in_str:<15} | {out_str:<15}")


def prep_image_for_api(image_name: str = 'image_input.jpg') -> str:

    image_path = BASE_DIR / image_name

    if not image_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file ảnh tại: {image_path}")

    # định dạng image
    mime_type, _ = mimetypes.guess_type(image_path)
    if not mime_type:
        mime_type = "image/jpeg" 

    with open(file=image_path, mode="rb") as image_file:
        base64_str = base64.b64encode(image_file.read()).decode("utf-8")

    return f"data:{mime_type};base64,{base64_str}"


def ask_ai_api(
      content: str,
      image_path: Optional[str] = None,
      temp: float = 0.2,
      model: Literal["qwen/qwen3.6-27b","openai/gpt-oss-120b",'openai/gpt-oss-20b'] = "qwen/qwen3.6-27b",
      role: Literal["system", "user", "assistant"] = "user",
      stream: bool = False):
    
    """
        Gửi prompt tới LLM và nhận câu trả lời.
        Returns:
            str: Câu trả lời dạng text từ LLM.
    """

    # prep content for message
    if image_path:
        base64_image = prep_image_for_api(image_path) 
        mess_content = [
            {"type": "text", "text": content},
            {"type": "image_url", "image_url": {"url": base64_image}}
        ]

    else:
       mess_content = content       
    

    response = client.chat.completions.create(
       model= model,
       messages= [
           {'role': role, 'content': mess_content}
       ],
       temperature= temp,
       stream=stream            
   )

    if stream:
        full_response = ""
        for chunk in response:
            # Lấy token từ từng chunk
            text_chunk = chunk.choices[0].delta.content or ""
            # In token ra ngay lập tức và xả buffer
            print(text_chunk, end="", flush=True)
            full_response += text_chunk
        print()  
        return full_response
    else:
        print(response.choices[0].message.content)
        return response.choices[0].message.content


if __name__ == "__main__":
# Cấu hình argparse để có thể gọi trực tiếp từ Terminal
    parser = argparse.ArgumentParser(description="Gọi Groq LLM / Vision API từ Terminal")
    parser.add_argument("--content", "-c", type=str, default="Mô tả bức ảnh này", help="Câu hỏi hoặc prompt")
    parser.add_argument("--image", "-i", type=str, default='image_input.jpg', help="Tên file ảnh ở thư mục gốc (vd: image_input.jpg)")
    parser.add_argument("--stream", "-s", default=False , action="store_true", help="Bật chế độ streaming")

    args = parser.parse_args()

    # Chạy với các tham số mặc định trong hàm và argparse
    ask_ai_api(
        content=args.content,
        image_path=args.image,
        stream=args.stream
    )

'''
Chạy với tham số điền từ CLI

# Hỏi text
python src/llm_inference_api.py -c "Việt Nam có bao nhiêu tỉnh thành?" -s

# Hỏi kèm ảnh
python src/llm_inference_api.py -c "Phân tích bức ảnh này" -i "image_input.jpg" -s
''' 
   

