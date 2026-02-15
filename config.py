import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Options: openai, gemini, groq, ollama
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai") 
    
    # Model Names (LLM)
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4-turbo")
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-pro")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "llama3-70b-8192")
    
    # Vector Store & Embeddings
    CHROMA_PERSIST_DIR = "./chroma_db"
    
    # Switch to a free, local HuggingFace model
    # "all-MiniLM-L6-v2" is fast and effective for this size of task
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2" 

    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")