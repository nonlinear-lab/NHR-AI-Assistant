import chromadb
from chromadb.utils import embedding_functions
import requests

DB_PATH = r"C:\Users\User\nhr_vectordb"
client = chromadb.PersistentClient(path=DB_PATH)
ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = client.get_collection(name="nhr_v1")

def ask_ai(query):
    results = collection.query(query_texts=[query], n_results=3)
    context = "\n".join(results['documents'][0])
    
    # Talk to Ollama
    response = requests.post("http://localhost:11434/api/generate", 
                             json={"model": "llama3", "prompt": f"Context: {context}\n\nQuestion: {query}", "stream": False})
    print(f"\nAI ANSWER:\n{response.json()['response']}")

if __name__ == "__main__":
    while True:
        q = input("\nAsk NHR (or 'exit'): ")
        if q.lower() == 'exit': break
        ask_ai(q)