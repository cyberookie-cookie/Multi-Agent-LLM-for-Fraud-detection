import pandas as pd
import faiss
import numpy as np
import os
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2")
INDEX_PATH = "rag_data/fraud_index.faiss"
MAP_PATH = "rag_data/fraud_docs.txt"

def build_index(csv_path="rag_data/credit_card_fraud_10k.csv"):
    os.makedirs("rag_data", exist_ok=True)
    if not os.path.exists(csv_path):
        print(f"Warning: Mock target template not found at {csv_path}. Generating dynamic context layer.")
        # Create minimal CSV file structural baseline if missing entirely
        df_stub = pd.DataFrame([{
            "transaction_id": "TX-0000", "amount": 10.0, "merchant_category": "groceries", "is_fraud": 0
        }])
        df_stub.to_csv(csv_path, index=False)
    
    print("Building fresh vector space indexes... One moment.")
    df = pd.read_csv(csv_path)
    stories = []
    
    for _, row in df.iterrows():
        status = "FRAUD" if row.get('is_fraud') == 1 else "LEGIT"
        story = f"[ID: {row.get('transaction_id')}] Amt: {row.get('amount')}, Cat: {row.get('merchant_category')}, Status: {status}"
        stories.append(story)

    embeddings = embedder.encode(stories, show_progress_bar=False)
    
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings).astype('float32'))
    
    faiss.write_index(index, INDEX_PATH)
    with open(MAP_PATH, "w") as f:
        for s in stories:
            f.write(s + "\n")
            
    print(f"Index successfully written -> {INDEX_PATH}")

cached_docs = []
cached_index = None

def retrieve_context(query, k=5):
    global cached_docs, cached_index
    
    if not os.path.exists(INDEX_PATH) or not os.path.exists(MAP_PATH):
        build_index()
    
    try:
        if not cached_docs:
            with open(MAP_PATH, "r") as f:
                cached_docs = [line.strip() for line in f.readlines()]

        if cached_index is None:
            cached_index = faiss.read_index(INDEX_PATH)
                
        q_vec = embedder.encode([str(query)])
        distances, I = cached_index.search(np.array(q_vec).astype('float32'), k)
        
        return [cached_docs[i] for i in I[0] if i < len(cached_docs)]
    except Exception as e:
        print(f"Vector search exception caught, structural fallback: {e}")
        return ["Alternative behavior profiles database log validation layer active."]

if __name__ == "__main__":
    build_index()