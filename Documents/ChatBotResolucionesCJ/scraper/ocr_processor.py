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

_det_model = None
_det_processor = None
_rec_model = None
_rec_processor = None


def _get_ocr_models():
    global _det_model, _det_processor, _rec_model, _rec_processor
    if _det_model is None:
        from surya.model.detection.model import load_model as load_det_model
        from surya.model.detection.processor import load_processor as load_det_processor
        from surya.model.recognition.model import load_model as load_rec_model
        from surya.model.recognition.processor import load_processor as load_rec_processor
        _det_model = load_det_model()
        _det_processor = load_det_processor()
        _rec_model = load_rec_model()
        _rec_processor = load_rec_processor()
    return _det_model, _det_processor, _rec_model, _rec_processor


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
        import pdf2image
        from surya.ocr import run_ocr

        images = pdf2image.convert_from_path(str(pdf_path), dpi=200)
        det_model, det_processor, rec_model, rec_processor = _get_ocr_models()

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

    # Recuperar progreso de ejecuciones anteriores interrumpidas:
    # si el archivo de texto ya existe pero el índice no lo sabe, marcarlo.
    recovered = 0
    for doc_id, meta in index.items():
        if meta.get("texto_disponible"):
            continue
        year = meta["año"]
        pdf_path = Path(meta["path_local"])
        text_path = TEXT_DIR / year / (pdf_path.stem + ".txt")
        if text_path.exists():
            meta["texto_disponible"] = True
            meta["texto_path"] = str(text_path)
            recovered += 1

    if recovered:
        logger.info("Recuperados %d textos de ejecución anterior.", recovered)
        INDEX_PATH.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")

    updated = 0
    SAVE_EVERY = 50  # Guardar índice cada 50 PDFs procesados

    for doc_id, meta in index.items():
        if meta.get("texto_disponible"):
            continue

        pdf_path = Path(meta["path_local"])
        if not pdf_path.exists():
            continue  # PDF ya borrado o no descargado

        year = meta["año"]
        filename = pdf_path.stem + ".txt"
        text_path = TEXT_DIR / year / filename

        success, used_ocr = process_pdf(pdf_path, text_path)

        if success:
            meta["texto_disponible"] = True
            meta["ocr_procesado"] = used_ocr
            meta["texto_path"] = str(text_path)
            try:
                pdf_path.unlink()
                logger.info("PDF borrado para ahorrar espacio: %s", pdf_path.name)
            except OSError as exc:
                logger.warning("No se pudo borrar %s: %s", pdf_path.name, exc)
        else:
            meta["ocr_error"] = True

        updated += 1

        # Guardar progreso periódicamente para sobrevivir interrupciones
        if updated % SAVE_EVERY == 0:
            INDEX_PATH.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.info("Progreso guardado: %d documentos procesados.", updated)

    INDEX_PATH.write_text(
        json.dumps(index, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Procesados %d documentos nuevos.", updated)


if __name__ == "__main__":
    main()
