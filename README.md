# Local LLM & Embedding Assistant

Ứng dụng hỗ trợ giao tiếp **Chat Streaming** và trích xuất **Vector Embedding** cục bộ (Local) dựa trên mô hình ngôn ngữ lớn (LLM), sử dụng server backend `llama.cpp` tương thích với chuẩn OpenAI API.

![Giao diện ứng dụng](image/UI.png)

---

# Tính năng chính
- REST API & Swagger Docs: FastAPI đóng vai trò API Gateway quản lý các endpoint /chat và /embeddings.
- Streaming Chat (SSE / Chunking): Trả về câu trả lời theo thời gian thực (token-by-token).
- Embedding Service: Chuyển đổi văn bản thành vector 1 chiều 
- Interactive UI

