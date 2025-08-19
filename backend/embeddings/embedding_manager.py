from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from backend.config import settings
import os
from pathlib import Path

def get_embedding_model():
    try:
        return HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
    except Exception as e:
        raise

def build_or_load_vectorstores(chunks):
    try:
        embeddings = get_embedding_model()
        base_dir = Path(__file__).parents[1]
        vector_store_dir = base_dir / settings.VECTOR_DB_PATH
        vector_store_path = vector_store_dir / "faiss_index"
        os.makedirs(vector_store_dir, exist_ok=True)
        if vector_store_path.exists():
            db = FAISS.load_local(
                str(vector_store_path),
                embeddings=embeddings,
                allow_dangerous_deserialization=True
            )
        else:
            if not chunks:
                db = FAISS.from_texts([""], embeddings)
            else:
                db = FAISS.from_documents(chunks, embeddings)
            db.save_local(str(vector_store_path))

        return db

    except Exception as e:
        raise
