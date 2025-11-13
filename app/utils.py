import os
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Load embedding model
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
embedder = SentenceTransformer(EMBEDDING_MODEL)

def create_vector_index(df: pd.DataFrame, text_column: str = "incident") -> faiss.IndexFlatL2:
    """Create FAISS vector index for similarity search."""
    vectors = embedder.encode(df[text_column].tolist(), show_progress_bar=True)
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(np.array(vectors).astype('float32'))
    return index, vectors

def search_similar_incident(query: str, df: pd.DataFrame, index, top_k=3):
    """Search similar incidents using FAISS."""
    query_vec = embedder.encode([query])
    distances, indices = index.search(np.array(query_vec).astype('float32'), top_k)
    return df.iloc[indices[0]]
