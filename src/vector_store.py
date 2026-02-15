import os
import shutil
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import Config

class RAGEngine:
    def __init__(self, docs_dir: str):
        self.docs_dir = docs_dir
        
        # This downloads the model once to your machine and runs locally.
        print(f"Initializing Local Embeddings ({Config.EMBEDDING_MODEL})...")
        self.embedding_fn = HuggingFaceEmbeddings(
            model_name=Config.EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'}, # Use 'cuda' if you have an NVIDIA GPU
            encode_kwargs={'normalize_embeddings': True}
        )

        self.vector_store = None

    def ingest(self):
        """Loads docs, splits them, and creates a local vector store."""
        
        # Clear previous DB to avoid duplicates during testing (Optional but recommended for dev)
        if os.path.exists(Config.CHROMA_PERSIST_DIR):
            shutil.rmtree(Config.CHROMA_PERSIST_DIR)

        print(f"Loading documents from {self.docs_dir}...")
        loader = DirectoryLoader(self.docs_dir, glob="*.txt", loader_cls=TextLoader)
        docs = loader.load()
        
        if not docs:
            print("No documents found to ingest.")
            return

        # Splitting: 1000 chars is good for capturing full context of a bug report
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = splitter.split_documents(docs)
        
        print(f"Creating Vector Store with {len(splits)} chunks...")
        self.vector_store = Chroma.from_documents(
            documents=splits,
            embedding=self.embedding_fn,
            collection_name="tech_docs",
            persist_directory=Config.CHROMA_PERSIST_DIR
        )
        print("Ingestion complete. Vector DB persisted locally.")

    def get_retriever(self):
        """Returns the retriever interface for the RAG chain."""
        if not self.vector_store:
            # Reload from disk if not in memory
            self.vector_store = Chroma(
                persist_directory=Config.CHROMA_PERSIST_DIR,
                embedding_function=self.embedding_fn,
                collection_name="tech_docs"
            )
            
        # k=3 retrieves the top 3 most relevant document chunks
        return self.vector_store.as_retriever(search_kwargs={"k": 3})