"""
Lee textos extraídos, divide en chunks, genera embeddings y persiste en ChromaDB.
Solo indexa documentos nuevos (incremental).
"""
import json
import logging
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
INDEX_PATH = DATA_DIR / "resoluciones_index.json"
CHROMA_DIR = DATA_DIR / "chroma_db"
COLLECTION_NAME = "resoluciones_cj"
EMBED_MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def _get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _chunk_text(text: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


def main() -> None:
    if not INDEX_PATH.exists():
        logger.error("Índice no encontrado. Ejecuta scraper y ocr_processor primero.")
        return

    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    collection = _get_collection()

    # IDs ya presentes en ChromaDB
    existing_ids: set[str] = set(collection.get(include=[])["ids"])

    new_docs = 0
    for doc_id, meta in index.items():
        if not meta.get("texto_disponible"):
            continue
        if meta.get("ocr_error"):
            continue

        text_path = Path(meta.get("texto_path", ""))
        if not text_path.exists():
            logger.warning("Texto no encontrado: %s", text_path)
            continue

        text = text_path.read_text(encoding="utf-8")
        chunks = _chunk_text(text)

        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc_id}::chunk{i}"
            if chunk_id in existing_ids:
                continue

            embedding = embed_model.encode(chunk).tolist()
            collection.add(
                ids=[chunk_id],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{
                    "doc_id": doc_id,
                    "año": meta["año"],
                    "titulo": meta.get("titulo", ""),
                    "url_pdf": meta["url_pdf"],
                }],
            )
            new_docs += 1

    logger.info("Indexados %d chunks nuevos en ChromaDB.", new_docs)
    logger.info("Total en colección: %d chunks.", collection.count())


if __name__ == "__main__":
    main()
