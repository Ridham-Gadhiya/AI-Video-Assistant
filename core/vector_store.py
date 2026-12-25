from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import os
import shutil
import sqlite3

CHROMA_DIR = 'vector_db'
COLLECTION_NAME = 'meeting_transcript'
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}
    )


def _prune_orphaned_segments(persist_dir: str = CHROMA_DIR) -> None:
    """Remove orphaned HNSW segment directories not referenced in chroma.sqlite3."""
    sqlite_path = os.path.join(persist_dir, "chroma.sqlite3")
    if not os.path.exists(sqlite_path):
        return
    try:
        conn = sqlite3.connect(sqlite_path)
        active_ids = {row[0] for row in conn.execute("SELECT id FROM segments").fetchall()}
        conn.close()
    except Exception:
        return
    for entry in os.listdir(persist_dir):
        full_path = os.path.join(persist_dir, entry)
        if os.path.isdir(full_path) and entry not in active_ids:
            shutil.rmtree(full_path, ignore_errors=True)


def build_vector_store(transcript: str) -> Chroma:
    print("Building Vector Store")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_text(transcript)

    docs = [
        Document(page_content=chunk, metadata={"chunk_index": i}) 
        for i, chunk in enumerate(chunks)
    ]

    embeddings = get_embeddings()

    # Reset existing collection so previous video transcripts do not pollute search results
    try:
        old_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=CHROMA_DIR,
        )
        old_store.delete_collection()
    except Exception:
        pass

    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
    )
    _prune_orphaned_segments(CHROMA_DIR)
    return vector_store

def load_vector_store() -> Chroma:
    embedding = get_embeddings()
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding,
        persist_directory=CHROMA_DIR,
    )
    return vector_store

def get_retriever(vector_store: Chroma, k: int = 6):
    return vector_store.as_retriever(
        search_type='similarity',
        search_kwargs={"k": k}
    )
    
