import os
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_db")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CHROMA_DB_DIR, exist_ok=True)

# Model configuration
LLM_MODEL = "qwen2.5:7b"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_BASE_URL = "http://localhost:11434"

# RAG configuration
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 500
SIMILARITY_THRESHOLD = 1.5 
TOP_K = 8 

class QueryRequest(BaseModel):
    query: str
    history: list[dict] = [] # List of {role: 'user'|'bot', content: '...'}
