# app/main.py
from fastapi import FastAPI
from pydantic import BaseModel

# Khởi tạo ứng dụng FastAPI
app = FastAPI()

# Endpoint kiểm tra server
@app.get("/")
def root():
    return {"message": "Server is running"}

# Các biến toàn cục sẽ được khởi tạo trong sự kiện startup
import logging
import threading
import time

# Hoãn import nặng (sentence_transformers, chromadb) cho tới khi server khởi động

client = None
collection = None
model = None
model_ready = False


def init_background():
    """Khởi tạo model và chroma trong thread nền."""
    global client, collection, model, model_ready
    try:
        from sentence_transformers import SentenceTransformer
        import chromadb

        # client = chromadb.Client() tạo client tạm thời in-memory để kiểm tra kết nối
        client = chromadb.PersistentClient(path="chroma_db")
        try:
            collection = client.get_collection(name="standards_docs")
        except Exception:
            collection = client.create_collection(name="standards_docs")

        model = SentenceTransformer("all-MiniLM-L6-v2")
        model_ready = True
        logging.info("Model and Chroma initialized successfully")
    except Exception as e:
        logging.exception("Failed to initialize model or Chroma: %s", e)


@app.on_event("startup")
def startup_event():
    # Bắt thread nền để không chặn quá trình khởi động server
    t = threading.Thread(target=init_background, daemon=True)
    t.start()
    # nhỏ ngủ nhẹ để reloader có thời gian, nhưng không chặn lâu
    time.sleep(0.1)

# Schema cho request
class QueryRequest(BaseModel):
    query: str

@app.post("/chat")
def chat(request: QueryRequest):
    # Kiểm tra nếu model/collection chưa khởi tạo
    if model is None or collection is None:
        return {"error": "Model or collection not initialized. Check server logs."}

    # Sinh embedding cho câu hỏi
    query_embedding = model.encode([request.query])

    # Truy vấn Chroma
    results = collection.query(query_embeddings=query_embedding, n_results=3)

    # Ghép tài liệu liên quan
    try:
        context = "\n".join(results["documents"][0])
    except Exception:
        context = ""

    # Tạm thời trả về context (chưa gọi LLM)
    return {"query": request.query, "context": context}
