# ChatBot RAG Resoluciones CJ — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Construir un chatbot RAG dockerizado que permite consultar resoluciones del Pleno del Consejo de la Judicatura del Ecuador en lenguaje natural, con actualización automática diaria.

**Architecture:** Dos contenedores Docker (chatbot + scheduler) comparten un volumen `data/` con PDFs, textos extraídos y ChromaDB. El scraper descarga PDFs estáticamente de `funcionjudicial.gob.ec`, el procesador OCR extrae texto (nativo o escaneado), el pipeline de ingesta indexa en ChromaDB, y Chainlit sirve la UI con LangChain + Claude.

**Tech Stack:** Python 3.11, requests, BeautifulSoup4, pdfminer.six, surya-ocr, sentence-transformers (paraphrase-multilingual-mpnet-base-v2), ChromaDB, LangChain, langchain-anthropic, Chainlit, APScheduler, Docker Compose.

**Spec:** `docs/superpowers/specs/2026-06-03-chatbot-rag-cj-design.md`

---

## File Map

| Archivo | Responsabilidad |
|---|---|
| `requirements.txt` | Dependencias Python completas |
| `.env.example` | Plantilla de variables de entorno |
| `Dockerfile` | Imagen base para ambos servicios |
| `docker-compose.yml` | Orquestación de servicios |
| `scraper/__init__.py` | Expone `scraper.main()` e `index_path` |
| `scraper/scraper.py` | Descarga PDFs y mantiene índice JSON |
| `scraper/ocr_processor.py` | Extrae texto (pdfminer o surya-ocr) |
| `ingestion/__init__.py` | Expone `ingest.main()` |
| `ingestion/ingest.py` | Chunking, embeddings, ChromaDB |
| `chatbot/__init__.py` | Vacío |
| `chatbot/retriever.py` | Búsqueda semántica en ChromaDB |
| `chatbot/chain.py` | Cadena RAG LangChain + Claude |
| `chatbot/app.py` | Interfaz Chainlit |
| `scheduler/__init__.py` | Vacío |
| `scheduler/scheduler.py` | APScheduler cron diario |

---

## Task 1: Scaffold — estructura de carpetas, requirements.txt y configuración

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `scraper/__init__.py`
- Create: `ingestion/__init__.py`
- Create: `chatbot/__init__.py`
- Create: `scheduler/__init__.py`
- Create: `data/.gitkeep`

- [ ] **Step 1: Crear directorios del proyecto**

```bash
mkdir -p scraper ingestion chatbot scheduler data/pdfs data/texts data/chroma_db
touch scraper/__init__.py ingestion/__init__.py chatbot/__init__.py scheduler/__init__.py
touch data/.gitkeep
```

- [ ] **Step 2: Crear `requirements.txt`**

```text
# Scraping
requests==2.32.3
beautifulsoup4==4.12.3
lxml==5.2.2

# PDF texto nativo
pdfminer.six==20231228

# OCR para PDFs escaneados
surya-ocr==0.6.3
pdf2image==1.17.0

# Embeddings
sentence-transformers==3.0.1

# Vector DB
chromadb==0.5.3

# LLM y RAG
langchain==0.2.6
langchain-anthropic==0.1.22
langchain-community==0.2.6
langchain-chroma==0.1.2
langchain-text-splitters==0.2.2
anthropic==0.30.1

# UI
chainlit==1.1.402

# Scheduler
APScheduler==3.10.4

# Utils
python-dotenv==1.0.1
tqdm==4.66.4
```

- [ ] **Step 3: Crear `.env.example`**

```bash
cat > .env.example << 'EOF'
# Copia este archivo como .env y completa los valores
ANTHROPIC_API_KEY=sk-ant-...
EOF
cp .env.example .env
```

- [ ] **Step 4: Verificar que Python 3.11+ está disponible e instalar dependencias**

```bash
python3 --version  # debe mostrar 3.11+
pip install -r requirements.txt
```

Esperado: instalación sin errores (surya-ocr puede tardar varios minutos).

- [ ] **Step 5: Commit**

```bash
git add requirements.txt .env.example scraper/__init__.py ingestion/__init__.py chatbot/__init__.py scheduler/__init__.py data/.gitkeep
git commit -m "feat: scaffold project structure and requirements"
```

---

## Task 2: `scraper/scraper.py` — descarga PDFs e índice de metadata

**Files:**
- Create: `scraper/scraper.py`
- Modify: `scraper/__init__.py`

- [ ] **Step 1: Escribir `scraper/scraper.py`**

```python
"""
Descarga todos los PDFs de resoluciones del Pleno del CJ y mantiene
un índice JSON con metadata (número, título, URL original, path local).
"""
import json
import logging
import time
from pathlib import Path
from urllib.parse import urljoin, unquote

import requests
from bs4 import BeautifulSoup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

BASE_URL = "https://www.funcionjudicial.gob.ec"
LANDING_URL = f"{BASE_URL}/resoluciones-pleno/"
DATA_DIR = Path("data")
PDF_DIR = DATA_DIR / "pdfs"
INDEX_PATH = DATA_DIR / "resoluciones_index.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; CJ-RAG-Bot/1.0; "
        "+https://www.funcionjudicial.gob.ec)"
    )
}


def _get(url: str, retries: int = 3) -> requests.Response:
    """GET con reintentos y backoff exponencial."""
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            wait = 2 ** attempt
            logger.warning("Error en %s (intento %d/%d): %s. Reintentando en %ds.",
                           url, attempt + 1, retries, exc, wait)
            time.sleep(wait)
    raise requests.RequestException(f"Falló tras {retries} intentos: {url}")


def _load_index() -> dict:
    if INDEX_PATH.exists():
        return json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    return {}


def _save_index(index: dict) -> None:
    INDEX_PATH.write_text(
        json.dumps(index, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _fetch_year_urls() -> list[str]:
    """Extrae URLs de páginas por año desde la landing page."""
    soup = BeautifulSoup(_get(LANDING_URL).text, "lxml")
    urls = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "resoluciones-" in href and href != LANDING_URL:
            full = urljoin(BASE_URL, href)
            if full not in urls:
                urls.append(full)
    logger.info("Encontradas %d páginas de año.", len(urls))
    return urls


def _parse_resolutions(year_url: str) -> list[dict]:
    """
    Parsea una página de año y retorna lista de resoluciones.
    Cada entrada: {numero, titulo, url_pdf}
    """
    soup = BeautifulSoup(_get(year_url).text, "lxml")
    results = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "/resources/pdf/resoluciones/" in href:
            url_pdf = urljoin(BASE_URL, href)
            # El número de resolución está en el texto del enlace padre o elemento anterior
            # Buscar el texto circundante más cercano como título
            parent_text = ""
            parent = a.find_parent()
            if parent:
                parent_text = parent.get_text(separator=" ", strip=True)
            results.append({
                "url_pdf": url_pdf,
                "titulo": parent_text[:300],
            })
    return results


def _download_pdf(url_pdf: str, dest: Path) -> bool:
    """
    Descarga un PDF a dest. Retorna True si descargó, False si ya existía
    con el mismo tamaño (idempotente).
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = requests.get(url_pdf, headers=HEADERS, timeout=60, stream=True)
        resp.raise_for_status()
        content_length = int(resp.headers.get("Content-Length", 0))
        if dest.exists() and content_length and dest.stat().st_size == content_length:
            logger.debug("Ya existe (mismo tamaño): %s", dest.name)
            return False
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        logger.info("Descargado: %s", dest.name)
        return True
    except requests.RequestException as exc:
        logger.warning("No se pudo descargar %s: %s", url_pdf, exc)
        return False


def main() -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    index = _load_index()
    year_urls = _fetch_year_urls()

    for year_url in year_urls:
        # Extraer año de la URL (ej. resoluciones-2025 → 2025)
        year_slug = year_url.rstrip("/").split("/")[-1]
        year = "".join(filter(str.isdigit, year_slug)) or year_slug

        try:
            resolutions = _parse_resolutions(year_url)
        except requests.RequestException as exc:
            logger.error("Error procesando %s: %s", year_url, exc)
            continue

        for res in resolutions:
            url_pdf = res["url_pdf"]
            filename = unquote(url_pdf.split("/")[-1])
            doc_id = f"{year}/{filename}"
            dest = PDF_DIR / year / filename

            downloaded = _download_pdf(url_pdf, dest)

            if doc_id not in index or downloaded:
                index[doc_id] = {
                    "id": doc_id,
                    "año": year,
                    "titulo": res["titulo"],
                    "url_pdf": url_pdf,
                    "path_local": str(dest),
                    "ocr_procesado": False,
                    "texto_disponible": False,
                }

    _save_index(index)
    logger.info("Índice guardado con %d resoluciones.", len(index))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Actualizar `scraper/__init__.py`**

```python
from .scraper import main, INDEX_PATH

__all__ = ["main", "INDEX_PATH"]
```

- [ ] **Step 3: Verificar smoke test del scraper (solo primeras 2 páginas de año)**

Ejecutar temporalmente con un límite para no descargar cientos de PDFs:

```bash
# Probar que parsea sin errores (el loop completo tardará horas en la primera ejecución)
python3 -c "
from scraper.scraper import _fetch_year_urls, _parse_resolutions
years = _fetch_year_urls()
print('Páginas de año encontradas:', len(years))
resols = _parse_resolutions(years[0])
print('Resoluciones en primera página:', len(resols))
print('Ejemplo:', resols[0] if resols else 'VACÍO')
"
```

Esperado: `Páginas de año encontradas: 15+`, `Resoluciones en primera página: 1+`, y un dict con `url_pdf` y `titulo`.

- [ ] **Step 4: Commit**

```bash
git add scraper/scraper.py scraper/__init__.py
git commit -m "feat: add PDF scraper with idempotent download and JSON index"
```

---

## Task 3: `scraper/ocr_processor.py` — extracción de texto con detección automática

**Files:**
- Create: `scraper/ocr_processor.py`

- [ ] **Step 1: Escribir `scraper/ocr_processor.py`**

```python
"""
Extrae texto de PDFs. Detecta automáticamente si el PDF es texto nativo
(usa pdfminer) o imagen escaneada (usa surya-ocr).
"""
import json
import logging
from pathlib import Path

from pdfminer.high_level import extract_text as pdfminer_extract

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
TEXT_DIR = DATA_DIR / "texts"
INDEX_PATH = DATA_DIR / "resoluciones_index.json"

MIN_NATIVE_CHARS = 100  # Umbral: menos de esto → PDF escaneado


def _extract_native(pdf_path: Path) -> str:
    """Intenta extraer texto con pdfminer."""
    try:
        text = pdfminer_extract(str(pdf_path))
        return text.strip() if text else ""
    except Exception as exc:
        logger.warning("pdfminer falló en %s: %s", pdf_path.name, exc)
        return ""


def _extract_ocr(pdf_path: Path) -> str:
    """Extrae texto con surya-ocr (para PDFs imagen)."""
    try:
        # surya-ocr opera sobre imágenes; convertimos páginas del PDF a PIL Images
        import pdf2image  # necesario para conversión
        from surya.ocr import run_ocr
        from surya.model.detection.model import load_model as load_det_model
        from surya.model.detection.processor import load_processor as load_det_processor
        from surya.model.recognition.model import load_model as load_rec_model
        from surya.model.recognition.processor import load_processor as load_rec_processor

        images = pdf2image.convert_from_path(str(pdf_path), dpi=200)

        det_model = load_det_model()
        det_processor = load_det_processor()
        rec_model = load_rec_model()
        rec_processor = load_rec_processor()

        langs = [["es"]] * len(images)
        results = run_ocr(
            images,
            langs,
            det_model,
            det_processor,
            rec_model,
            rec_processor,
        )

        lines = []
        for page_result in results:
            for text_line in page_result.text_lines:
                lines.append(text_line.text)
        return "\n".join(lines).strip()
    except Exception as exc:
        logger.error("surya-ocr falló en %s: %s", pdf_path.name, exc)
        return ""


def process_pdf(pdf_path: Path, text_path: Path) -> tuple[bool, bool]:
    """
    Procesa un PDF y guarda el texto en text_path.
    Retorna (éxito, usó_ocr).
    """
    text_path.parent.mkdir(parents=True, exist_ok=True)

    native_text = _extract_native(pdf_path)
    used_ocr = False

    if len(native_text) >= MIN_NATIVE_CHARS:
        text = native_text
        logger.info("Texto nativo (%d chars): %s", len(text), pdf_path.name)
    else:
        logger.info("PDF escaneado detectado, aplicando OCR: %s", pdf_path.name)
        text = _extract_ocr(pdf_path)
        used_ocr = True

    if not text:
        logger.error("Sin texto extraíble: %s", pdf_path.name)
        return False, used_ocr

    text_path.write_text(text, encoding="utf-8")
    return True, used_ocr


def main() -> None:
    if not INDEX_PATH.exists():
        logger.error("Índice no encontrado: %s. Ejecuta scraper primero.", INDEX_PATH)
        return

    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    updated = 0

    for doc_id, meta in index.items():
        if meta.get("texto_disponible"):
            continue  # Ya procesado

        pdf_path = Path(meta["path_local"])
        if not pdf_path.exists():
            logger.warning("PDF no encontrado: %s", pdf_path)
            continue

        year = meta["año"]
        filename = pdf_path.stem + ".txt"
        text_path = TEXT_DIR / year / filename

        success, used_ocr = process_pdf(pdf_path, text_path)

        if success:
            meta["texto_disponible"] = True
            meta["ocr_procesado"] = used_ocr
            meta["texto_path"] = str(text_path)
        else:
            meta["ocr_error"] = True

        updated += 1

    INDEX_PATH.write_text(
        json.dumps(index, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Procesados %d documentos nuevos.", updated)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verificar smoke test con un PDF de muestra**

```bash
# Descarga un PDF de prueba (resolución 2025)
python3 -c "
import requests
from pathlib import Path
url = 'https://www.funcionjudicial.gob.ec/resources/pdf/resoluciones/2025/106-2025.pdf'
Path('data/pdfs/2025').mkdir(parents=True, exist_ok=True)
r = requests.get(url, timeout=30)
Path('data/pdfs/2025/106-2025.pdf').write_bytes(r.content)
print('PDF descargado:', len(r.content), 'bytes')
"

# Probar extracción
python3 -c "
from pathlib import Path
from scraper.ocr_processor import process_pdf
pdf = Path('data/pdfs/2025/106-2025.pdf')
text_path = Path('data/texts/2025/106-2025.txt')
ok, used_ocr = process_pdf(pdf, text_path)
print('Éxito:', ok, '| OCR usado:', used_ocr)
if ok:
    print('Primeros 300 chars:', text_path.read_text()[:300])
"
```

Esperado: `Éxito: True`, texto en español visible.

- [ ] **Step 3: Commit**

```bash
git add scraper/ocr_processor.py
git commit -m "feat: add OCR processor with native/scanned PDF auto-detection"
```

---

## Task 4: `ingestion/ingest.py` — chunking, embeddings y ChromaDB

**Files:**
- Create: `ingestion/ingest.py`
- Modify: `ingestion/__init__.py`

- [ ] **Step 1: Escribir `ingestion/ingest.py`**

```python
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
```

- [ ] **Step 2: Actualizar `ingestion/__init__.py`**

```python
from .ingest import main

__all__ = ["main"]
```

- [ ] **Step 3: Verificar smoke test de ingesta**

Asegúrate de que el PDF de prueba del Task 3 fue procesado y el texto existe en `data/texts/`.

```bash
python3 -c "
# Simular índice mínimo para la prueba
import json
from pathlib import Path
idx = {
    '2025/106-2025.pdf': {
        'id': '2025/106-2025.pdf',
        'año': '2025',
        'titulo': 'Resolución No. 106-2025',
        'url_pdf': 'https://www.funcionjudicial.gob.ec/resources/pdf/resoluciones/2025/106-2025.pdf',
        'path_local': 'data/pdfs/2025/106-2025.pdf',
        'texto_disponible': True,
        'ocr_procesado': False,
        'texto_path': 'data/texts/2025/106-2025.txt',
    }
}
Path('data').mkdir(exist_ok=True)
Path('data/resoluciones_index.json').write_text(json.dumps(idx, ensure_ascii=False, indent=2))
from ingestion.ingest import main
main()
"
```

Esperado: `Indexados N chunks nuevos en ChromaDB.` donde N > 0.

- [ ] **Step 4: Commit**

```bash
git add ingestion/ingest.py ingestion/__init__.py
git commit -m "feat: add incremental ingestion pipeline with ChromaDB"
```

---

## Task 5: `chatbot/retriever.py` y `chatbot/chain.py` — RAG con Claude

**Files:**
- Create: `chatbot/retriever.py`
- Create: `chatbot/chain.py`

- [ ] **Step 1: Escribir `chatbot/retriever.py`**

```python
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
    Retorna lista de dicts con 'text', 'score' (distancia coseno) y 'metadata'.
    """
    model = _get_embed_model()
    embedding = model.encode(query).tolist()

    collection = _get_collection()
    results = collection.query(
        query_embeddings=[embedding],
        n_results=min(n_results, max(collection.count(), 1)),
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
            "score": 1 - dist,  # convertir distancia coseno a similitud
            "metadata": meta,
        })
    return items
```

- [ ] **Step 2: Escribir `chatbot/chain.py`**

```python
"""
Cadena RAG: recupera chunks relevantes y genera respuesta con Claude.
"""
from anthropic import Anthropic
from chatbot.retriever import search

CLAUDE_MODEL = "claude-sonnet-4-20250514"
MIN_SCORE = 0.3  # Si ningún chunk supera esto, responder "no encontrado"

SYSTEM_PROMPT = (
    "Eres un asistente jurídico especializado en las resoluciones del Pleno del "
    "Consejo de la Judicatura del Ecuador. Respondes únicamente en español formal. "
    "Basas tus respuestas exclusivamente en el contexto de resoluciones proporcionado. "
    "Si no encuentras información suficiente en el contexto, indicas que no dispones "
    "de esa resolución en la base de datos y sugieres consultar directamente el sitio "
    "oficial (https://www.funcionjudicial.gob.ec/resoluciones-pleno/). "
    "Siempre citas el número de resolución, la fecha y proporcionas el hipervínculo "
    "al documento original."
)

NO_INFO_RESPONSE = (
    "Lamentablemente, no dispongo de información suficiente en la base de datos "
    "para responder a su consulta. Le sugiero consultar directamente el sitio oficial "
    "del Consejo de la Judicatura: "
    "https://www.funcionjudicial.gob.ec/resoluciones-pleno/"
)

_client: Anthropic | None = None


def _get_client() -> Anthropic:
    global _client
    if _client is None:
        _client = Anthropic()
    return _client


def _build_context(chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk["metadata"]
        parts.append(
            f"[Fuente {i}]\n"
            f"Resolución: {meta.get('titulo', 'Sin título')}\n"
            f"Año: {meta.get('año', '')}\n"
            f"URL: {meta.get('url_pdf', '')}\n\n"
            f"{chunk['text']}"
        )
    return "\n\n---\n\n".join(parts)


def ask(question: str) -> dict:
    """
    Procesa una pregunta y retorna dict con 'answer' y 'sources'.
    'sources' es lista de metadatas de los chunks usados.
    """
    chunks = search(question)

    if not chunks or chunks[0]["score"] < MIN_SCORE:
        return {"answer": NO_INFO_RESPONSE, "sources": []}

    context = _build_context(chunks)
    user_message = (
        f"Contexto de resoluciones:\n\n{context}\n\n"
        f"Pregunta: {question}"
    )

    client = _get_client()
    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    answer = response.content[0].text
    # Deduplicar fuentes por doc_id
    seen = set()
    sources = []
    for chunk in chunks:
        doc_id = chunk["metadata"].get("doc_id", "")
        if doc_id not in seen:
            seen.add(doc_id)
            sources.append(chunk["metadata"])

    return {"answer": answer, "sources": sources}
```

- [ ] **Step 3: Verificar smoke test del RAG**

Requiere `ANTHROPIC_API_KEY` en `.env` y al menos 1 documento indexado (Task 4).

```bash
python3 -c "
from dotenv import load_dotenv
load_dotenv()
from chatbot.chain import ask
result = ask('¿Cuáles son las resoluciones sobre nombramientos judiciales?')
print('Respuesta:', result['answer'][:500])
print('Fuentes:', len(result['sources']))
"
```

Esperado: respuesta en español formal y lista de fuentes con metadata.

- [ ] **Step 4: Commit**

```bash
git add chatbot/retriever.py chatbot/chain.py
git commit -m "feat: add semantic retriever and RAG chain with Claude"
```

---

## Task 6: `chatbot/app.py` — interfaz Chainlit

**Files:**
- Create: `chatbot/app.py`

- [ ] **Step 1: Escribir `chatbot/app.py`**

```python
"""
Interfaz web Chainlit para el chatbot RAG de resoluciones del CJ.
"""
import chainlit as cl
from dotenv import load_dotenv

load_dotenv()

from chatbot.chain import ask

WELCOME_MESSAGE = (
    "**Bienvenido al Asistente de Resoluciones del Pleno del Consejo de la "
    "Judicatura del Ecuador.**\n\n"
    "Puede realizar consultas en lenguaje natural sobre las resoluciones públicas "
    "disponibles en nuestra base de datos. Por ejemplo:\n"
    "- *¿Cuáles son las resoluciones sobre nombramientos de jueces en 2024?*\n"
    "- *¿Qué resolvió el Pleno sobre las licencias de funcionarios judiciales?*\n\n"
    "Las respuestas se basan exclusivamente en el contenido oficial de las "
    "resoluciones del Pleno."
)


@cl.on_chat_start
async def on_chat_start():
    await cl.Message(content=WELCOME_MESSAGE).send()


@cl.on_message
async def on_message(message: cl.Message):
    # Indicador de carga
    async with cl.Step(name="Buscando resoluciones relevantes..."):
        result = await cl.make_async(ask)(message.content)

    answer = result["answer"]
    sources = result["sources"]

    # Construir texto de fuentes
    sources_text = ""
    if sources:
        lines = ["\n\n---\n**Fuentes consultadas:**"]
        for src in sources:
            titulo = src.get("titulo", "Resolución")[:120]
            url = src.get("url_pdf", "#")
            año = src.get("año", "")
            lines.append(f"- [{titulo} ({año})]({url})")
        sources_text = "\n".join(lines)

    await cl.Message(content=answer + sources_text).send()
```

- [ ] **Step 2: Probar la UI localmente**

```bash
# Desde la raíz del proyecto
ANTHROPIC_API_KEY=$(grep ANTHROPIC_API_KEY .env | cut -d= -f2) \
chainlit run chatbot/app.py --port 8000
```

Abrir `http://localhost:8000` en el navegador. Enviar la pregunta:
> *¿Cuáles son las últimas resoluciones disponibles?*

Verificar:
- Mensaje de bienvenida aparece al abrir
- La respuesta es en español formal
- Aparece la sección "Fuentes consultadas" con hipervínculos

- [ ] **Step 3: Commit**

```bash
git add chatbot/app.py
git commit -m "feat: add Chainlit UI with source citations"
```

---

## Task 7: `scheduler/scheduler.py` — cron diario con APScheduler

**Files:**
- Create: `scheduler/scheduler.py`

- [ ] **Step 1: Escribir `scheduler/scheduler.py`**

```python
"""
Scheduler diario que ejecuta el pipeline completo:
scraper → ocr_processor → ingest.

Corre automáticamente a las 2:00 AM UTC cada día.
También soporta ejecución inmediata con --run-now.
"""
import logging
import sys
from pathlib import Path

# Añadir raíz del proyecto al path para importar módulos
sys.path.insert(0, str(Path(__file__).parent.parent))

from apscheduler.schedulers.blocking import BlockingScheduler
from dotenv import load_dotenv

load_dotenv()

import scraper.scraper as scraper_mod
import scraper.ocr_processor as ocr_mod
import ingestion.ingest as ingest_mod

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("scheduler")


def run_pipeline() -> None:
    logger.info("=== Iniciando pipeline de actualización ===")
    try:
        logger.info("--- Paso 1/3: Scraper ---")
        scraper_mod.main()
    except Exception as exc:
        logger.error("Scraper falló: %s", exc)
        return

    try:
        logger.info("--- Paso 2/3: OCR Processor ---")
        ocr_mod.main()
    except Exception as exc:
        logger.error("OCR Processor falló: %s", exc)
        return

    try:
        logger.info("--- Paso 3/3: Ingesta ChromaDB ---")
        ingest_mod.main()
    except Exception as exc:
        logger.error("Ingesta falló: %s", exc)
        return

    logger.info("=== Pipeline completado exitosamente ===")


if __name__ == "__main__":
    if "--run-now" in sys.argv:
        logger.info("Ejecución manual solicitada (--run-now).")
        run_pipeline()
        sys.exit(0)

    scheduler = BlockingScheduler(timezone="UTC")
    scheduler.add_job(run_pipeline, "cron", hour=2, minute=0)
    logger.info("Scheduler iniciado. Pipeline correrá diariamente a las 02:00 UTC.")
    logger.info("Para ejecutar ahora: python scheduler/scheduler.py --run-now")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler detenido.")
```

- [ ] **Step 2: Verificar ejecución manual**

```bash
python3 scheduler/scheduler.py --run-now
```

Esperado: logs de los 3 pasos sin errores fatales.

- [ ] **Step 3: Commit**

```bash
git add scheduler/scheduler.py
git commit -m "feat: add APScheduler daily pipeline runner"
```

---

## Task 8: `Dockerfile` y `docker-compose.yml` — containerización

**Files:**
- Create: `Dockerfile`
- Create: `docker-compose.yml`
- Create: `.dockerignore`

- [ ] **Step 1: Escribir `Dockerfile`**

```dockerfile
FROM python:3.11-slim

# Dependencias del sistema para pdfminer, surya-ocr y pdf2image
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-descarga el modelo de embeddings durante el build para no hacerlo en runtime
RUN python3 -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')"
```

- [ ] **Step 2: Escribir `docker-compose.yml`**

```yaml
services:
  chatbot:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./data:/app/data
    env_file:
      - .env
    command: chainlit run chatbot/app.py --host 0.0.0.0 --port 8000
    restart: unless-stopped

  scheduler:
    build: .
    volumes:
      - ./data:/app/data
    env_file:
      - .env
    command: python3 scheduler/scheduler.py
    restart: unless-stopped
    depends_on:
      - chatbot
```

- [ ] **Step 3: Escribir `.dockerignore`**

```
.env
data/chroma_db/
data/pdfs/
data/texts/
__pycache__/
*.pyc
*.pyo
.git/
docs/
*.md
```

- [ ] **Step 4: Build y smoke test Docker**

```bash
# Asegúrate de tener .env con ANTHROPIC_API_KEY
docker compose build
docker compose up -d chatbot
```

Esperar ~60 segundos y verificar:

```bash
docker compose logs chatbot --tail=20
curl -f http://localhost:8000/  # debe responder 200
```

- [ ] **Step 5: Probar el scheduler manualmente dentro de Docker**

```bash
docker compose run --rm scheduler python3 scheduler/scheduler.py --run-now
```

Esperado: logs del pipeline completo.

- [ ] **Step 6: Commit**

```bash
git add Dockerfile docker-compose.yml .dockerignore
git commit -m "feat: add Dockerfile and docker-compose with chatbot and scheduler services"
```

---

## Task 9: Primera carga completa de datos y verificación end-to-end

**Files:** Ningún archivo nuevo — verificación operacional.

> ⚠️ Este paso descarga TODOS los PDFs disponibles (2008–2026). Puede tardar varias horas dependiendo del ancho de banda y la cantidad de PDFs escaneados.

- [ ] **Step 1: Ejecutar pipeline completo desde Docker**

```bash
docker compose run --rm scheduler python3 scheduler/scheduler.py --run-now
```

Monitorear progreso:

```bash
# En otra terminal
docker compose logs scheduler -f
```

- [ ] **Step 2: Verificar que ChromaDB tiene datos**

```bash
docker compose run --rm chatbot python3 -c "
import chromadb
from chromadb.config import Settings
client = chromadb.PersistentClient(path='data/chroma_db', settings=Settings(anonymized_telemetry=False))
col = client.get_collection('resoluciones_cj')
print('Chunks indexados:', col.count())
"
```

Esperado: número > 0.

- [ ] **Step 3: Prueba end-to-end de la UI**

```bash
docker compose up -d chatbot
```

Abrir `http://localhost:8000` y hacer las siguientes pruebas:

1. **Prueba positiva:** *"¿Cuáles son las resoluciones sobre remoción de jueces?"*
   - Esperado: respuesta en español formal con número de resolución y enlace al PDF.

2. **Prueba de ausencia:** *"¿Qué resolvió el Pleno sobre inteligencia artificial?"*
   - Esperado: mensaje educado indicando que no hay información y sugiriendo el sitio oficial.

3. **Verificar hipervínculos:** hacer clic en un enlace de "Fuentes consultadas" y confirmar que abre el PDF correcto.

- [ ] **Step 4: Commit final**

```bash
git add .
git commit -m "feat: complete RAG chatbot for CJ resoluciones - ready for delivery"
```

---

## Notas de entrega al Consejo de la Judicatura

Incluir en el README (a crear por separado):

1. **Requisitos:** Docker Desktop o Docker Engine + Docker Compose v2
2. **Configuración:** copiar `.env.example` → `.env`, añadir `ANTHROPIC_API_KEY`
3. **Primera carga:** `docker compose run --rm scheduler python3 scheduler/scheduler.py --run-now`
4. **Iniciar chatbot:** `docker compose up -d`
5. **Acceso:** `http://localhost:8000`
6. **Actualización manual:** `docker compose run --rm scheduler python3 scheduler/scheduler.py --run-now`
7. **Ver logs:** `docker compose logs -f`
8. **La actualización automática** corre diariamente a las 02:00 UTC mientras `docker compose up -d` esté activo
