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
        full = urljoin(BASE_URL, href)
        if (
            "/resoluciones-pleno/resoluciones-" in full
            or "/resoluciones-pleno/transitorio-" in full
        ) and full not in urls:
            urls.append(full)
    logger.info("Encontradas %d páginas de año.", len(urls))
    return urls


def _parse_resolutions(year_url: str) -> list[dict]:
    """
    Parsea una página de año y retorna lista de resoluciones.
    Cada entrada: {url_pdf, titulo}
    """
    soup = BeautifulSoup(_get(year_url).text, "lxml")
    results = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "/resources/pdf/resoluciones/" in href:
            url_pdf = urljoin(BASE_URL, href)
            titulo = ""
            # Walk up the DOM (max 3 levels) until we find a block
            # containing "Resolución" or a <strong> tag with meaningful text
            node = a
            for _ in range(3):
                node = node.find_parent()
                if node is None:
                    break
                block_text = node.get_text(separator=" ", strip=True)
                # Skip blocks that are just the anchor text itself
                if block_text in ("Ver Documento", ""):
                    continue
                # Prefer blocks that mention "Resolución" or have a <strong>
                if node.find("strong") or "Resolución" in block_text or "RESOLUCIÓN" in block_text:
                    titulo = block_text
                    break
                # Accept any block longer than the anchor text
                if len(block_text) > len("Ver Documento") + 5:
                    titulo = block_text
                    break
            results.append({
                "url_pdf": url_pdf,
                "titulo": titulo[:300],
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
