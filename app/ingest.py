# app/ingest.py
import os
import chromadb
from sentence_transformers import SentenceTransformer
from splitter import split_text

# Khởi tạo client và collection
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection(name="standards_docs")

# Load model embedding
model = SentenceTransformer("all-MiniLM-L6-v2")

# Đọc tất cả file trong thư mục data
data_dir = "data"
for filename in os.listdir(data_dir):
    filepath = os.path.join(data_dir, filename)
    if os.path.isfile(filepath) and filename.endswith(".txt"):
        print(f"📄 Đang nạp file: {filename}")
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()

        # Tách thành các đoạn nhỏ (chunk)

        documents = split_text(text)

        # Sinh embedding cho từng đoạn
        embeddings = model.encode(documents)

        # Thêm vào collection
        collection.add(
            documents=documents,
            embeddings=embeddings,
            ids=[f"{filename}_{i}" for i in range(len(documents))]
        )

print("✅ Đã nạp toàn bộ dữ liệu trong thư mục data vào Chroma")
