import os
import json
import numpy as np
import pandas as pd
import faiss
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# System Overrides / Configurations used by fusion_layer.py & main.py
HIGH_CERTAINTY_OVERRIDE = 0.90
DISAGREEMENT_THRESHOLD = 0.40
MERCHANT_HIGH_RISK = ["luxury", "electronics", "crypto", "gambling"]

# 1. System Initialization & Clients
client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ.get("GROQ_API_KEY")
)

# Load local embedding model for the RAG lookup
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Load RAG Knowledge Base Paths
RAG_DIR = os.path.join(os.path.dirname(__file__), "rag_data")
FAISS_INDEX_PATH = os.path.join(RAG_DIR, "fraud_index.faiss")
CSV_DATA_PATH = os.path.join(RAG_DIR, "credit_card_fraud_10k.csv")
DOCS_TEXT_PATH = os.path.join(RAG_DIR, "fraud_docs.txt")

# Load FAISS index and transaction logs safely
if os.path.exists(FAISS_INDEX_PATH):
    index = faiss.read_index(FAISS_INDEX_PATH)
else:
    index = None

if os.path.exists(CSV_DATA_PATH):
    fraud_df = pd.read_csv(CSV_DATA_PATH)
else:
    fraud_df = None

def retrieve_rag_context(log_entry: dict, top_k: int = 3) -> str:
    """
    Takes an incoming live log, creates an embedding, queries the FAISS index,
    and returns relevant matching historical entries or fraud guidelines.
    """
    if index is None:
        return "No historical RAG database context available."
    
    # Convert live log values to a searchable text string matching our frontend layout
    search_string = f"Event: Transaction, Amount: {log_entry.get('amount')}, Merchant Category: {log_entry.get('merchant_category')}, Merchant: {log_entry.get('merchant')}, Country: {log_entry.get('country')}"
    
    try:
        # Embed and search
        query_vector = embedding_model.encode([search_string]).astype("float32")
        distances, indices = index.search(query_vector, top_k)
        
        context_chunks = []
        # If we have the plain text data mapping from rag_utils
        if os.path.exists(DOCS_TEXT_PATH):
            with open(DOCS_TEXT_PATH, "r") as f:
                lines = [line.strip() for line in f.readlines()]
            for idx in indices[0]:
                if 0 <= idx < len(lines):
                    context_chunks.append(f"Historical Case -> {lines[idx]}")
        # Fallback to loading CSV directly if text logs aren't fully prepared
        elif fraud_df is not None:
            for idx in indices[0]:
                if 0 <= idx < len(fraud_df):
                    row = fraud_df.iloc[idx]
                    context_chunks.append(f"Past Known Case -> Amount: {row.get('amount')}, Merchant Category: {row.get('merchant_category')}, Class: {row.get('is_fraud')}")
        
        return "\n".join(context_chunks) if context_chunks else "No close matching vectors found."
    except Exception as e:
        return f"Context lookup bypass due to parameter mismatch: {str(e)}"

# 3. Autonomous Agent Framework
AGENT_SPECS = {
    "threat": {
        "model": "llama-3.3-70b-versatile",
        "instruction": """You are an expert Threat Intelligence Analyst Agent operating in an autonomous SOC.
Analyze the incoming live security log alongside the historical RAG context provided.
Look for active adversary indicators: card-testing patterns, infrastructure anomalies, or malicious intent signatures.
Determine an appropriate risk rating strictly based on your analysis.

Respond ONLY with a JSON object containing a float score and a single clear sentence explanation.
Format: {"score": 0.00 to 1.00, "reason": "your reasoning"}"""
    },
    "behavioral": {
        "model": "llama-3.1-8b-instant",
        "instruction": """You are a Behavioral Profiling Agent operating in an autonomous SOC.
Analyze the incoming live security log alongside the historical RAG context provided.
Evaluate statistical deviations, frequency, velocity spikes, and structural behavioral anomalies.
Determine an appropriate risk rating strictly based on mathematical/behavioral variance.

Respond ONLY with a JSON object containing a float score and a single clear sentence explanation.
Format: {"score": 0.00 to 1.00, "reason": "your reasoning"}"""
    },
    "governance": {
        "model": "llama-3.1-8b-instant",
        "instruction": """You are a Compliance and Fraud Governance Agent operating in an autonomous SOC.
Analyze the incoming live security log alongside the historical RAG context provided.
Evaluate policy conformity, cross-border transactional risks, and corporate operational guidelines.
Determine an appropriate risk rating strictly based on regulatory risk limits.

Respond ONLY with a JSON object containing a float score and a single clear sentence explanation.
Format: {"score": 0.00 to 1.00, "reason": "your reasoning"}"""
    }
}