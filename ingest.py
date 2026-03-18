import os
import chromadb
from chromadb.utils import embedding_functions

# CONFIGURATION
CORPUS_PATH = r"C:\Users\User\Desktop\Human revolution\new human revolution\New_Human_Revolution_Chapters\cleaned_corpus"
DB_PATH = r"C:\Users\User\nhr_vectordb"

client = chromadb.PersistentClient(path=DB_PATH)
ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = client.get_or_create_collection(name="nhr_v1", embedding_function=ef)

def start_ingest():
    files = [f for f in os.listdir(CORPUS_PATH) if f.endswith(".txt")]
    for filename in files:
        with open(os.path.join(CORPUS_PATH, filename), 'r', encoding='utf-8') as f:
            content = f.read()
            collection.add(documents=[content], ids=[filename])
            print(f"✅ Indexed: {filename}")

if __name__ == "__main__":
    start_ingest()