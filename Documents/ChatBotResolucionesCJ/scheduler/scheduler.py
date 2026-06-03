"""
Scheduler diario que ejecuta el pipeline completo:
scraper → ocr_processor → ingest.

Corre automáticamente a las 2:00 AM UTC cada día.
También soporta ejecución inmediata con --run-now.
"""
import logging
import sys
from pathlib import Path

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
