"""
Búsqueda semántica en ChromaDB. Retorna los N chunks más relevantes con metadata.
"""
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

CHROMA_DIR = Path("data/chroma_db")
COLLECTION_NAME = "resoluciones_cj"
EMBED_MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"
TOP_K = 5

_embed_model: SentenceTransformer | None = None
_collection: chromadb.Collection | None = None


def _get_collection() -> chromadb.Collection:
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def _get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def search(query: str, n_results: int = TOP_K) -> list[dict]:
    """
    Busca chunks relevantes para la consulta.
    Retorna lista de dicts con 'text', 'score' (similitud coseno) y 'metadata'.
    """
    collection = _get_collection()
    if collection.count() == 0:
        return []

    model = _get_embed_model()
    embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[embedding],
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    items = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        items.append({
            "text": doc,
            "score": 1 - dist,
            "metadata": meta,
        })
    return items
