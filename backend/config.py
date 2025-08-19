from pydantic_settings import BaseSettings
from dotenv import load_dotenv
import os
import certifi
from pathlib import Path

DOTENV_PATH = Path(__file__).with_name(".env")
load_dotenv(dotenv_path=DOTENV_PATH)

os.environ['SSL_CERT_FILE'] = certifi.where()

class Settings(BaseSettings):
    OPENAI_API_KEY: str
    SERPAPI_API_KEY: str

    HUGGINGFACEHUB_API_TOKEN: str | None = None

    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    VECTOR_DB_PATH: str = "vectorstore"

    class Config:
        env_file = str(DOTENV_PATH)
        env_file_encoding = "utf-8"
        extra = "ignore"

settings = Settings()
