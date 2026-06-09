
import chromadb
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("standards_docs")
print(collection.count())

results = collection.query(
    query_texts=["ISO 9001"],
    n_results=3
)
print(results)
